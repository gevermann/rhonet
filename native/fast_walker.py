"""Python ctypes bindings for RhoNet's native C (2-limb Montgomery),
Apple Silicon Metal (4x32-bit & 5x28-bit GPU), and NVIDIA CUDA
(4x32-bit & 5x28-bit GPU) walker kernels.

All backends implement the exact rhonet-v1 step function and produce
bit-identical trajectories, checkpoints, and distinguished points to
rhonet.ec.BatchWalker.

Note on bulk dispatches (`step(num_steps)` with `num_steps > 1`):
Within a single native dispatch, a slot that hits a distinguished point or is
abandoned becomes inactive until the dispatch returns and refills it (when
`auto_replace=True`). Call `step(1)` for exact per-step replacement parity with
`ec.BatchWalker.step()`.
"""
from __future__ import annotations

from collections import deque
import ctypes
import sys
import threading
from pathlib import Path

from rhonet import ec

NATIVE_DIR = Path(__file__).resolve().parent

EVENT_CHECKPOINT = 1
EVENT_DP = 2
EVENT_ABANDONED = 3

UINT32_MAX = 0xFFFFFFFF
INT32_MAX = 0x7FFFFFFF
MAX_WALK_T = (1 << 63) - 1


class U128(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint64), ("hi", ctypes.c_uint64)]

    @classmethod
    def from_int(cls, val: int) -> "U128":
        return cls(val & 0xFFFFFFFFFFFFFFFF, (val >> 64) & 0xFFFFFFFFFFFFFFFF)

    def to_int(self) -> int:
        return (int(self.hi) << 64) | int(self.lo)


class U192(ctypes.Structure):
    _fields_ = [("v", ctypes.c_uint32 * 6)]

    @classmethod
    def from_int(cls, val: int) -> "U192":
        return cls((
            val & 0xFFFFFFFF,
            (val >> 32) & 0xFFFFFFFF,
            (val >> 64) & 0xFFFFFFFF,
            (val >> 96) & 0xFFFFFFFF,
            (val >> 128) & 0xFFFFFFFF,
            (val >> 160) & 0xFFFFFFFF,
        ))

    @classmethod
    def from_int_28(cls, val: int) -> "U192":
        """Pack a non-negative integer (< 2^140) into 5 x 28-bit limbs."""
        m = 0x0FFFFFFF
        return cls((
            val & m,
            (val >> 28) & m,
            (val >> 56) & m,
            (val >> 84) & m,
            (val >> 112) & m,
            0,
        ))

    def to_int_28(self) -> int:
        out = 0
        for i in range(4, -1, -1):
            out = (out << 28) | int(self.v[i])
        return out

    def to_int(self) -> int:
        out = 0
        for i in range(5, -1, -1):
            out = (out << 32) | int(self.v[i])
        return out


class TableEntryWire(ctypes.Structure):
    _fields_ = [
        ("rx_m", U192),
        ("ry_m", U192),
        ("cj", U192),
        ("dj", U192),
    ]


class WalkState(ctypes.Structure):
    _fields_ = [
        ("x_m", U128),
        ("y_m", U128),
        ("x_norm", U128),
        ("a", U128),
        ("b", U128),
        ("t", ctypes.c_uint64),
        ("steps", ctypes.c_uint64),
        ("active", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class TableEntry(ctypes.Structure):
    _fields_ = [
        ("rx_m", U128),
        ("ry_m", U128),
        ("cj", U128),
        ("dj", U128),
    ]


class CpuCurveParams(ctypes.Structure):
    _fields_ = [
        ("p", U128),
        ("n", U128),
        ("r2", U128),
        ("one_m", U128),
        ("n0inv", ctypes.c_uint64),
        ("w", ctypes.c_uint32),
        ("r_mask", ctypes.c_uint32),
        ("v_mask", ctypes.c_uint64),
        ("dp_mask", ctypes.c_uint64),
        ("max_len", ctypes.c_uint64),
    ]


class MetalCurveParams(ctypes.Structure):
    _fields_ = [
        ("p", U192),
        ("n", U192),
        ("p_minus_2", U192),
        ("one_m", U192),
        ("r3_m", U192),
        ("n0inv32", ctypes.c_uint32),
        ("p_bits", ctypes.c_uint32),
        ("w", ctypes.c_uint32),
        ("r_mask", ctypes.c_uint32),
        ("v_mask", ctypes.c_uint64),
        ("dp_mask", ctypes.c_uint64),
        ("max_len", ctypes.c_uint64),
        ("num_threads", ctypes.c_uint32),
        ("batch_per_thread", ctypes.c_uint32),
        ("num_steps", ctypes.c_uint32),
        ("max_events", ctypes.c_uint32),
        ("limbs", ctypes.c_uint32),
        ("limb_bits", ctypes.c_uint32),
    ]


class MetalWalkEvent(ctypes.Structure):
    _fields_ = [
        ("walk_idx", ctypes.c_uint32),
        ("kind", ctypes.c_uint32),
        ("t", ctypes.c_uint64),
        ("steps", ctypes.c_uint64),
        ("a", U192),
        ("b", U192),
        ("x", U192),
        ("y", U192),
    ]


# Shared GPU struct aliases (Metal and CUDA use identical wire layouts)
GpuCurveParams = MetalCurveParams
GpuWalkEvent = MetalWalkEvent
CudaCurveParams = MetalCurveParams
CudaWalkEvent = MetalWalkEvent


class WalkEvent(ctypes.Structure):
    _fields_ = [
        ("walk_idx", ctypes.c_uint32),
        ("kind", ctypes.c_uint32),
        ("t", ctypes.c_uint64),
        ("steps", ctypes.c_uint64),
        ("a", U128),
        ("b", U128),
        ("x", U128),
        ("y", U128),
    ]


def _validate_spec_and_table(spec: ec.RoundSpec, table, *, max_p_bits: int = 127,
                             max_n_bits: int = 128, max_r: int = 1 << 31):
    # Always validate directly-constructed specs (primality, v <= w, r power of 2, etc.)
    spec.validate(deep=False)
    if spec.negation_map:
        raise ValueError("native kernels only support plain r-adding walks (negation_map=False)")
    p, n = spec.curve.p, spec.curve.n
    if p >= (1 << max_p_bits) or (p & 1) == 0:
        raise ValueError(f"native Montgomery kernel requires odd prime p < 2^{max_p_bits}")
    if n >= (1 << max_n_bits) or n <= 1:
        raise ValueError(f"native kernel requires group order 1 < n < 2^{max_n_bits}")
    if not (1 <= spec.w <= 63):
        raise ValueError("native kernel requires 1 <= w <= 63")
    if not (1 <= spec.v <= 63):
        raise ValueError("native kernel requires 1 <= v <= 63")
    if spec.r > max_r:
        raise ValueError(f"native kernel requires r <= {max_r}")
    if ec.MAX_REPLAY_STEPS(spec) >= (1 << 64):
        raise ValueError("native kernel requires MAX_REPLAY_STEPS(spec) < 2^64")
    if len(table) != spec.r:
        raise ValueError(f"walk table length ({len(table)}) must equal spec.r ({spec.r})")
    for idx, entry in enumerate(table):
        rx, ry, cj, dj = entry
        if not (0 <= rx < p and 0 <= ry < p and 0 <= cj < n and 0 <= dj < n):
            raise ValueError(f"walk table entry {idx} has out-of-range coordinates or coefficients")


def _validate_t(t, checkpoints: dict) -> int:
    if type(t) is not int or not (0 <= t <= MAX_WALK_T):
        raise ValueError(f"walk identifier t must be a 63-bit non-negative int, got {t!r}")
    if t in checkpoints:
        raise ValueError(f"walk identifier t={t} is already active or retained in checkpoints")
    return t


def _mont_constants(p: int, r_bits: int = 128):
    R = 1 << r_bits
    one_m = R % p
    r2 = (R * R) % p
    n0inv64 = (-pow(p & 0xFFFFFFFFFFFFFFFF, -1, 1 << 64)) & 0xFFFFFFFFFFFFFFFF
    n0inv32 = (-pow(p & 0xFFFFFFFF, -1, 1 << 32)) & 0xFFFFFFFF
    return one_m, r2, n0inv64, n0inv32


def _to_mont(x: int, p: int, r_bits: int = 128) -> int:
    return (x << r_bits) % p


def _build_table(spec: ec.RoundSpec, table):
    p = spec.curve.p
    arr = (TableEntry * len(table))()
    for i, (rx, ry, cj, dj) in enumerate(table):
        arr[i].rx_m = U128.from_int(_to_mont(rx, p, 128))
        arr[i].ry_m = U128.from_int(_to_mont(ry, p, 128))
        arr[i].cj = U128.from_int(cj)
        arr[i].dj = U128.from_int(dj)
    return arr


def _build_metal_table(spec: ec.RoundSpec, table, r_bits: int, limbs: int):
    p = spec.curve.p
    pack = U192.from_int_28 if limbs == 5 else U192.from_int
    arr = (TableEntryWire * len(table))()
    for i, (rx, ry, cj, dj) in enumerate(table):
        arr[i].rx_m = pack(_to_mont(rx, p, r_bits))
        arr[i].ry_m = pack(_to_mont(ry, p, r_bits))
        arr[i].cj = pack(cj)
        arr[i].dj = pack(dj)
    return arr


_CPU_LIB = None
_METAL_LIB = None
_CUDA_LIB = None


def load_cpu_lib():
    global _CPU_LIB
    if _CPU_LIB is None:
        ext = "dylib" if sys.platform == "darwin" else "so"
        lib = ctypes.CDLL(str(NATIVE_DIR / f"librhonet_cpu.{ext}"))
        try:
            lib.rhonet_cpu_abi_version.argtypes = []
            lib.rhonet_cpu_abi_version.restype = ctypes.c_uint32
            lib.rhonet_cpu_params_size.argtypes = []
            lib.rhonet_cpu_params_size.restype = ctypes.c_uint32
        except AttributeError as exc:
            raise RuntimeError(
                f"librhonet_cpu.{ext} is outdated (missing ABI version symbols); run `make -C native`"
            ) from exc
        abi = lib.rhonet_cpu_abi_version()
        psz = lib.rhonet_cpu_params_size()
        expected_psz = ctypes.sizeof(CpuCurveParams)
        if abi != 2 or psz != expected_psz:
            raise RuntimeError(
                f"librhonet_cpu.{ext} ABI mismatch (got abi={abi}, params_size={psz}; "
                f"expected abi=2, params_size={expected_psz}); run `make -C native`"
            )
        lib.rhonet_cpu_run_batch.argtypes = [
            ctypes.POINTER(CpuCurveParams),
            ctypes.POINTER(TableEntry),
            ctypes.POINTER(WalkState),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(WalkEvent),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.rhonet_cpu_run_batch.restype = ctypes.c_uint64
        lib.rhonet_cpu_run_mt.argtypes = [
            ctypes.POINTER(CpuCurveParams),
            ctypes.POINTER(TableEntry),
            ctypes.POINTER(WalkState),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(WalkEvent),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.rhonet_cpu_run_mt.restype = ctypes.c_uint64
        _CPU_LIB = lib
    return _CPU_LIB


def load_metal_lib():
    global _METAL_LIB
    if _METAL_LIB is None:
        if sys.platform != "darwin":
            raise RuntimeError("Metal backend is only available on macOS")
        lib = ctypes.CDLL(str(NATIVE_DIR / "librhonet_metal.dylib"))
        try:
            lib.rhonet_metal_abi_version.argtypes = []
            lib.rhonet_metal_abi_version.restype = ctypes.c_uint32
            lib.rhonet_metal_params_size.argtypes = []
            lib.rhonet_metal_params_size.restype = ctypes.c_uint32
        except AttributeError as exc:
            raise RuntimeError(
                "librhonet_metal.dylib is outdated (missing ABI version symbols); run `make -C native`"
            ) from exc
        abi = lib.rhonet_metal_abi_version()
        psz = lib.rhonet_metal_params_size()
        expected_psz = ctypes.sizeof(MetalCurveParams)
        if abi != 2 or psz != expected_psz:
            raise RuntimeError(
                f"librhonet_metal.dylib ABI mismatch (got abi={abi}, params_size={psz}; "
                f"expected abi=2, params_size={expected_psz}); run `make -C native`"
            )
        lib.rhonet_metal_has_device.argtypes = []
        lib.rhonet_metal_has_device.restype = ctypes.c_int
        lib.rhonet_metal_create.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(MetalCurveParams),
            ctypes.POINTER(TableEntryWire),
            ctypes.c_uint32,
        ]
        lib.rhonet_metal_create.restype = ctypes.c_void_p
        lib.rhonet_metal_set_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(U192),
            ctypes.POINTER(U192),
            ctypes.POINTER(U192),
            ctypes.POINTER(U192),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint8,
            ctypes.c_uint8,
        ]
        lib.rhonet_metal_set_slot.restype = ctypes.c_int
        lib.rhonet_metal_get_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(U192),
            ctypes.POINTER(U192),
            ctypes.POINTER(U192),
            ctypes.POINTER(U192),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.rhonet_metal_get_slot.restype = ctypes.c_int
        lib.rhonet_metal_events_ptr.argtypes = [ctypes.c_void_p]
        lib.rhonet_metal_events_ptr.restype = ctypes.c_void_p
        lib.rhonet_metal_device_name.argtypes = [ctypes.c_void_p]
        lib.rhonet_metal_device_name.restype = ctypes.c_char_p
        lib.rhonet_metal_run.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.rhonet_metal_run.restype = ctypes.c_uint64
        lib.rhonet_metal_destroy.argtypes = [ctypes.c_void_p]
        lib.rhonet_metal_destroy.restype = None
        _METAL_LIB = lib
    return _METAL_LIB


def metal_has_device() -> bool:
    """Return True if macOS reports a Metal GPU device; False on non-macOS or headless/sandbox."""
    if sys.platform != "darwin":
        return False
    lib = load_metal_lib()
    return bool(lib.rhonet_metal_has_device())


def load_cuda_lib():
    global _CUDA_LIB
    if _CUDA_LIB is None:
        if sys.platform == "darwin":
            raise RuntimeError("CUDA backend is not available on macOS")
        lib_path = NATIVE_DIR / "librhonet_cuda.so"
        if not lib_path.exists():
            raise RuntimeError(
                "librhonet_cuda.so not found; build it with `make -C native cuda`"
            )
        lib = ctypes.CDLL(str(lib_path))
        try:
            lib.rhonet_cuda_abi_version.argtypes = []
            lib.rhonet_cuda_abi_version.restype = ctypes.c_uint32
            lib.rhonet_cuda_params_size.argtypes = []
            lib.rhonet_cuda_params_size.restype = ctypes.c_uint32
        except AttributeError as exc:
            raise RuntimeError(
                "librhonet_cuda.so is outdated (missing ABI version symbols); run `make -C native cuda`"
            ) from exc
        abi = lib.rhonet_cuda_abi_version()
        psz = lib.rhonet_cuda_params_size()
        expected_psz = ctypes.sizeof(CudaCurveParams)
        if abi != 1 or psz != expected_psz:
            raise RuntimeError(
                f"librhonet_cuda.so ABI mismatch (got abi={abi}, params_size={psz}; "
                f"expected abi=1, params_size={expected_psz}); run `make -C native cuda`"
            )
        lib.rhonet_cuda_has_device.argtypes = []
        lib.rhonet_cuda_has_device.restype = ctypes.c_int
        lib.rhonet_cuda_create.argtypes = [
            ctypes.POINTER(CudaCurveParams),
            ctypes.POINTER(TableEntryWire),
            ctypes.c_uint32,
        ]
        lib.rhonet_cuda_create.restype = ctypes.c_void_p
        lib.rhonet_cuda_set_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(U192),
            ctypes.POINTER(U192),
            ctypes.POINTER(U192),
            ctypes.POINTER(U192),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint8,
            ctypes.c_uint8,
        ]
        lib.rhonet_cuda_set_slot.restype = ctypes.c_int
        lib.rhonet_cuda_get_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(U192),
            ctypes.POINTER(U192),
            ctypes.POINTER(U192),
            ctypes.POINTER(U192),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.rhonet_cuda_get_slot.restype = ctypes.c_int
        lib.rhonet_cuda_events_ptr.argtypes = [ctypes.c_void_p]
        lib.rhonet_cuda_events_ptr.restype = ctypes.c_void_p
        lib.rhonet_cuda_device_name.argtypes = [ctypes.c_void_p]
        lib.rhonet_cuda_device_name.restype = ctypes.c_char_p
        lib.rhonet_cuda_run.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.rhonet_cuda_run.restype = ctypes.c_uint64
        lib.rhonet_cuda_destroy.argtypes = [ctypes.c_void_p]
        lib.rhonet_cuda_destroy.restype = None
        _CUDA_LIB = lib
    return _CUDA_LIB


def cuda_has_device() -> bool:
    """Return True if librhonet_cuda.so is built and a CUDA GPU device is available."""
    if sys.platform == "darwin":
        return False
    if not (NATIVE_DIR / "librhonet_cuda.so").exists():
        return False
    try:
        lib = load_cuda_lib()
    except OSError:
        return False
    return bool(lib.rhonet_cuda_has_device())


class NativeCpuWalker:
    """Drop-in accelerated BatchWalker backed by 2-limb Montgomery C kernel."""

    def __init__(self, spec: ec.RoundSpec, table, pubkey_hex: str, batch: int, rng_t,
                 max_events: int = 65536):
        _validate_spec_and_table(spec, table)
        if type(batch) is not int or not (1 <= batch <= INT32_MAX):
            raise ValueError(f"batch must be an int in [1, {INT32_MAX}]")
        if type(max_events) is not int or not (batch <= max_events <= UINT32_MAX):
            raise ValueError(f"max_events ({max_events}) must be in [batch={batch}, {UINT32_MAX}]")
        if not callable(rng_t):
            raise TypeError("rng_t must be callable")

        self._lock = threading.Lock()
        self.spec = spec
        self.p = spec.curve.p
        self.pubkey = pubkey_hex
        self.batch = batch
        self.rng_t = rng_t
        self.lib = load_cpu_lib()

        one_m, r2, n0inv64, _ = _mont_constants(self.p)
        self.params = CpuCurveParams(
            p=U128.from_int(self.p),
            n=U128.from_int(spec.curve.n),
            r2=U128.from_int(r2),
            one_m=U128.from_int(one_m),
            n0inv=n0inv64,
            w=spec.w,
            r_mask=spec.r - 1,
            v_mask=(1 << spec.v) - 1,
            dp_mask=(1 << spec.w) - 1,
            max_len=ec.MAX_REPLAY_STEPS(spec),
        )
        self.table_arr = _build_table(spec, table)
        self._walks = (WalkState * batch)()
        self._events = (WalkEvent * max_events)()
        self.max_events = max_events
        self.checkpoints = {}
        self._pending_refills = deque()
        self._pending_dps = []
        self.steps_done = 0
        self.abandoned = 0
        for i in range(batch):
            self._init_slot_unlocked(i)

    def __copy__(self):
        raise TypeError("NativeCpuWalker cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("NativeCpuWalker cannot be copied")

    def _init_slot_unlocked(self, idx: int):
        while True:
            t = _validate_t(self.rng_t(), self.checkpoints)
            a, b, P = ec.derive_start(self.spec, self.pubkey, t)
            if P is not ec.INF:
                self.checkpoints[t] = [[a, b, P[0], P[1]]]
                w = self._walks[idx]
                w.x_m = U128.from_int(_to_mont(P[0], self.p))
                w.y_m = U128.from_int(_to_mont(P[1], self.p))
                w.x_norm = U128.from_int(P[0])
                w.a = U128.from_int(a)
                w.b = U128.from_int(b)
                w.t = t
                w.steps = 0
                w.active = 1
                return

    def get_walk_state(self, idx: int) -> dict:
        with self._lock:
            if not (0 <= idx < self.batch):
                raise IndexError(idx)
            st = self._walks[idx]
            return {
                "x_norm": st.x_norm.to_int(),
                "y_m": st.y_m.to_int(),
                "a": st.a.to_int(),
                "b": st.b.to_int(),
                "t": int(st.t),
                "steps": int(st.steps),
                "active": int(st.active),
            }

    def _drain_pending_refills_unlocked(self):
        while self._pending_refills:
            self._init_slot_unlocked(self._pending_refills[0])
            self._pending_refills.popleft()

    def step(self, num_steps: int = 1, auto_replace: bool = True):
        if type(num_steps) is not int or num_steps < 0:
            raise ValueError("num_steps must be a non-negative integer")
        if num_steps == 0:
            return []
        with self._lock:
            if auto_replace and self._pending_refills:
                self._drain_pending_refills_unlocked()
            remaining = num_steps
            while remaining > 0:
                chunk = min(remaining, UINT32_MAX)
                out_ev = ctypes.c_uint32(0)
                out_iters = ctypes.c_uint32(0)
                out_err = ctypes.c_int(0)
                did = self.lib.rhonet_cpu_run_batch(
                    ctypes.byref(self.params),
                    self.table_arr,
                    self._walks,
                    self.batch,
                    chunk,
                    self._events,
                    self.max_events,
                    ctypes.byref(out_ev),
                    ctypes.byref(out_iters),
                    ctypes.byref(out_err),
                )
                if out_err.value != 0:
                    raise RuntimeError(f"rhonet_cpu_run_batch failed with error {out_err.value}")
                self.steps_done += int(did)
                for k in range(out_ev.value):
                    ev = self._events[k]
                    t = int(ev.t)
                    a, b = ev.a.to_int(), ev.b.to_int()
                    x, y = ev.x.to_int(), ev.y.to_int()
                    if ev.kind == EVENT_CHECKPOINT:
                        self.checkpoints[t].append([a, b, x, y])
                    elif ev.kind == EVENT_DP:
                        self.checkpoints[t].append([a, b, x, y])
                        self._pending_dps.append({
                            "x": x, "y": y, "a": a, "b": b, "t": t, "steps": int(ev.steps),
                            "checkpoint_root": ec.checkpoint_root(self.checkpoints[t]),
                        })
                        if auto_replace:
                            self._pending_refills.append(int(ev.walk_idx))
                    elif ev.kind == EVENT_ABANDONED:
                        self.abandoned += 1
                        self.checkpoints.pop(t, None)
                        if auto_replace:
                            self._pending_refills.append(int(ev.walk_idx))
                if auto_replace and self._pending_refills:
                    self._drain_pending_refills_unlocked()
                if out_iters.value == 0:
                    break
                remaining -= out_iters.value
            found = list(self._pending_dps)
            self._pending_dps.clear()
            return found

    def drain_pending_dps(self) -> list:
        """Return and clear any completed DPs buffered before an error (safe even if closed)."""
        with self._lock:
            out = list(self._pending_dps)
            self._pending_dps.clear()
            return out

    def open_segment(self, t: int, segment: int):
        with self._lock:
            return ec.checkpoint_opening(self.checkpoints[t], segment)


class _NativeGpuWalker:
    """Shared base class for 32-lane AoSoA GPU walkers (Metal and CUDA).

    Supports both 4x32-bit (p < 2^127, n < 2^128) and 5x28-bit deferred-carry
    (p < 2^136, n < 2^136; including ECCp-131) kernels.
    """

    _BACKEND_NAME = "GPU"
    _SYM_PREFIX = ""

    def _load_lib(self):
        raise NotImplementedError

    def _create_ctx(self, params, table_arr, table_len: int):
        raise NotImplementedError

    def _p_bits(self) -> int:
        return (self.p - 2).bit_length()

    def __init__(self, spec: ec.RoundSpec, table, pubkey_hex: str,
                 num_threads: int = 2048, batch_per_thread: int = 32,
                 rng_t=None, max_events: int | None = None, init_walks: bool = True):
        # Auto-select 4x32-bit (p < 2^127, n < 2^128) or 5x28-bit (p, n < 2^136, ECCp-131) kernel.
        if spec.curve.p < (1 << 127) and spec.curve.n < (1 << 128):
            limbs = 4
            limb_bits = 32
            r_bits = 128
            _validate_spec_and_table(spec, table, max_p_bits=127, max_n_bits=128, max_r=256)
        else:
            limbs = 5
            limb_bits = 28
            r_bits = 140
            _validate_spec_and_table(spec, table, max_p_bits=136, max_n_bits=136, max_r=256)

        if type(num_threads) is not int or not (1 <= num_threads <= UINT32_MAX):
            raise ValueError(f"num_threads must be an int in [1, {UINT32_MAX}]")
        if type(batch_per_thread) is not int or not (1 <= batch_per_thread <= INT32_MAX):
            raise ValueError(f"batch_per_thread must be an int in [1, {INT32_MAX}]")
        total_walks = num_threads * batch_per_thread
        padded_walks = (total_walks + 31) & ~31
        if padded_walks * limbs > UINT32_MAX:
            raise ValueError(
                f"AoSoA word count ({limbs} * {padded_walks}) exceeds 32-bit shader offset limit ({UINT32_MAX})"
            )
        if max_events is None:
            max_events = max(262144, 2 * total_walks)
        if type(max_events) is not int or not (1 <= max_events <= UINT32_MAX):
            raise ValueError(f"max_events must be an int in [1, {UINT32_MAX}]")
        if init_walks and not callable(rng_t):
            raise TypeError("rng_t must be callable when init_walks=True")

        self._lock = threading.Lock()
        self.spec = spec
        self.p = spec.curve.p
        self.limbs = limbs
        self.r_bits = r_bits
        self.r_inv = pow(1 << self.r_bits, -1, self.p)
        self._pack = U192.from_int_28 if limbs == 5 else U192.from_int
        self._unpack = (lambda u: u.to_int_28()) if limbs == 5 else (lambda u: u.to_int())
        self.pubkey = pubkey_hex
        self.num_threads = num_threads
        self.batch_per_thread = batch_per_thread
        self.total_walks = total_walks
        self.max_events = max_events
        self.rng_t = rng_t
        self.lib = self._load_lib()

        pfx = self._SYM_PREFIX
        self._fn_set_slot = getattr(self.lib, f"{pfx}set_slot")
        self._fn_get_slot = getattr(self.lib, f"{pfx}get_slot")
        self._fn_events_ptr = getattr(self.lib, f"{pfx}events_ptr")
        self._fn_device_name = getattr(self.lib, f"{pfx}device_name")
        self._fn_run = getattr(self.lib, f"{pfx}run")
        self._fn_destroy = getattr(self.lib, f"{pfx}destroy")

        one_m, _, _, n0inv32 = _mont_constants(self.p, self.r_bits)
        r3_m = pow(1 << self.r_bits, 3, self.p)
        pm2 = self.p - 2
        self.params = GpuCurveParams(
            p=self._pack(self.p),
            n=self._pack(spec.curve.n),
            p_minus_2=U192.from_int(pm2),
            one_m=self._pack(one_m),
            r3_m=self._pack(r3_m),
            n0inv32=n0inv32,
            p_bits=self._p_bits(),
            w=spec.w,
            r_mask=spec.r - 1,
            v_mask=(1 << spec.v) - 1,
            dp_mask=(1 << spec.w) - 1,
            max_len=ec.MAX_REPLAY_STEPS(spec),
            num_threads=num_threads,
            batch_per_thread=batch_per_thread,
            num_steps=1,
            max_events=max_events,
            limbs=limbs,
            limb_bits=limb_bits,
        )
        self.table_arr = _build_metal_table(spec, table, self.r_bits, limbs)
        self.ctx = self._create_ctx(self.params, self.table_arr, len(table))
        if not self.ctx:
            raise RuntimeError(f"Failed to initialize {self._BACKEND_NAME} walker context")

        events_addr = self._fn_events_ptr(self.ctx)
        self._events = (GpuWalkEvent * self.max_events).from_address(events_addr)
        self.device_name = self._fn_device_name(self.ctx).decode("utf-8")
        self.checkpoints = {}
        self._pending_refills = deque()
        self._pending_dps = []
        self.steps_done = 0
        self.abandoned = 0
        if init_walks:
            try:
                for i in range(self.total_walks):
                    self._init_slot_unlocked(i)
            except Exception:
                self._close_unlocked()
                raise

    def __copy__(self):
        raise TypeError(f"{type(self).__name__} cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError(f"{type(self).__name__} cannot be copied")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _write_slot_unlocked(self, idx: int, a: int, b: int, x: int, y: int, t: int,
                             steps: int = 0, active: int = 1):
        x_m = self._pack(_to_mont(x, self.p, self.r_bits))
        y_m = self._pack(_to_mont(y, self.p, self.r_bits))
        ua = self._pack(a)
        ub = self._pack(b)
        branch_j = ec.branch_index(x, self.spec.r, self.spec.w)
        rc = self._fn_set_slot(
            self.ctx, idx, ctypes.byref(x_m), ctypes.byref(y_m),
            ctypes.byref(ua), ctypes.byref(ub), t, steps, active, branch_j
        )
        if rc != 0:
            raise RuntimeError(f"{self._SYM_PREFIX}set_slot failed for idx={idx}")

    def _set_slot_raw(self, idx: int, a: int, b: int, x: int, y: int, t: int,
                      track_checkpoint: bool = False):
        """Internal raw slot setter for benchmarks/tests (bypasses PRF derivation)."""
        with self._lock:
            if not self.ctx:
                raise RuntimeError(f"{type(self).__name__} is closed")
            if not (0 <= idx < self.total_walks):
                raise IndexError(idx)
            if track_checkpoint:
                _validate_t(t, self.checkpoints)
                self.checkpoints[t] = [[a, b, x, y]]
            self._write_slot_unlocked(idx, a, b, x, y, t, steps=0, active=1)

    def _set_active_raw(self, idx: int, active: int):
        """Internal helper for trace-continuation tests."""
        if type(idx) is not int or not (0 <= idx < self.total_walks):
            raise IndexError(idx)
        if active not in (0, 1):
            raise ValueError("active must be 0 or 1")
        with self._lock:
            if not self.ctx:
                raise RuntimeError(f"{type(self).__name__} is closed")
            x_m, y_m, ua, ub = U192(), U192(), U192(), U192()
            t, steps = ctypes.c_uint64(0), ctypes.c_uint64(0)
            act, bj = ctypes.c_uint8(0), ctypes.c_uint8(0)
            if self._fn_get_slot(
                self.ctx, idx, ctypes.byref(x_m), ctypes.byref(y_m),
                ctypes.byref(ua), ctypes.byref(ub),
                ctypes.byref(t), ctypes.byref(steps), ctypes.byref(act), ctypes.byref(bj)
            ) != 0:
                raise RuntimeError(f"{self._SYM_PREFIX}get_slot failed for idx={idx}")
            if self._fn_set_slot(
                self.ctx, idx, ctypes.byref(x_m), ctypes.byref(y_m),
                ctypes.byref(ua), ctypes.byref(ub),
                t.value, steps.value, active, bj.value
            ) != 0:
                raise RuntimeError(f"{self._SYM_PREFIX}set_slot failed for idx={idx}")

    def _init_slot_unlocked(self, idx: int):
        while True:
            t = _validate_t(self.rng_t(), self.checkpoints)
            a, b, P = ec.derive_start(self.spec, self.pubkey, t)
            if P is not ec.INF:
                self.checkpoints[t] = [[a, b, P[0], P[1]]]
                self._write_slot_unlocked(idx, a, b, P[0], P[1], t, steps=0, active=1)
                return

    def get_walk_state(self, idx: int) -> dict:
        with self._lock:
            if not self.ctx:
                raise RuntimeError(f"{type(self).__name__} is closed")
            if not (0 <= idx < self.total_walks):
                raise IndexError(idx)
            x_m, y_m, ua, ub = U192(), U192(), U192(), U192()
            t, steps = ctypes.c_uint64(0), ctypes.c_uint64(0)
            act, bj = ctypes.c_uint8(0), ctypes.c_uint8(0)
            rc = self._fn_get_slot(
                self.ctx, idx, ctypes.byref(x_m), ctypes.byref(y_m),
                ctypes.byref(ua), ctypes.byref(ub),
                ctypes.byref(t), ctypes.byref(steps), ctypes.byref(act), ctypes.byref(bj)
            )
            if rc != 0:
                raise RuntimeError(f"{self._SYM_PREFIX}get_slot failed for idx={idx}")
            x_norm = (self._unpack(x_m) * self.r_inv) % self.p
            y_norm = (self._unpack(y_m) * self.r_inv) % self.p
            return {
                "x_norm": x_norm,
                "y_norm": y_norm,
                "y_m": self._unpack(y_m),
                "a": self._unpack(ua),
                "b": self._unpack(ub),
                "t": int(t.value),
                "steps": int(steps.value),
                "active": int(act.value),
            }

    def _drain_pending_refills_unlocked(self):
        while self._pending_refills:
            self._init_slot_unlocked(self._pending_refills[0])
            self._pending_refills.popleft()

    def _run_once_unlocked(self, num_steps: int, auto_replace: bool):
        out_ev = ctypes.c_uint32(0)
        out_err = ctypes.c_int(0)
        did = self._fn_run(
            self.ctx, num_steps, ctypes.byref(out_ev), ctypes.byref(out_err)
        )
        if out_err.value == -1:
            # GPU state is uncertain; invalidate context so no corrupted DP can be produced.
            self._close_unlocked()
            raise RuntimeError(f"{self._BACKEND_NAME} execution failed; walker invalidated")
        if out_err.value == -2 or out_ev.value > self.max_events:
            self._close_unlocked()
            raise RuntimeError(
                f"{self._BACKEND_NAME} event buffer overflow (max={self.max_events}); "
                "walker invalidated to prevent corrupted checkpoint chains"
            )
        self.steps_done += int(did)
        terminals = []
        for k in range(out_ev.value):
            ev = self._events[k]
            t = int(ev.t)
            a, b = ev.a.to_int(), ev.b.to_int()
            x, y = ev.x.to_int(), ev.y.to_int()
            if ev.kind == EVENT_CHECKPOINT:
                self.checkpoints[t].append([a, b, x, y])
            elif ev.kind in (EVENT_DP, EVENT_ABANDONED):
                terminals.append((int(ev.walk_idx), int(ev.kind), t, int(ev.steps), a, b, x, y))
        # On single-step dispatches, sort simultaneous multi-thread completions in
        # descending walk_idx order to match ec.BatchWalker's deterministic replacement order.
        if num_steps == 1 and len(terminals) > 1:
            terminals.sort(key=lambda item: -item[0])
        for walk_idx, kind, t, steps, a, b, x, y in terminals:
            if kind == EVENT_DP:
                self.checkpoints[t].append([a, b, x, y])
                self._pending_dps.append({
                    "x": x, "y": y, "a": a, "b": b, "t": t, "steps": steps,
                    "checkpoint_root": ec.checkpoint_root(self.checkpoints[t]),
                })
                if auto_replace:
                    self._pending_refills.append(walk_idx)
            else:
                self.abandoned += 1
                self.checkpoints.pop(t, None)
                if auto_replace:
                    self._pending_refills.append(walk_idx)
        if auto_replace and self._pending_refills:
            self._drain_pending_refills_unlocked()

    def step(self, num_steps: int = 1, auto_replace: bool = True):
        if type(num_steps) is not int or num_steps < 0:
            raise ValueError("num_steps must be a non-negative integer")
        if auto_replace and not callable(self.rng_t):
            raise TypeError("rng_t must be callable when auto_replace=True")
        if num_steps == 0:
            return []
        with self._lock:
            if not self.ctx:
                raise RuntimeError(f"{type(self).__name__} is closed")
            if auto_replace and self._pending_refills:
                self._drain_pending_refills_unlocked()

            # Worst-case events per walk over k steps is floor(k / 2^v) + 2
            # (at most ceil(k/2^v) checkpoints + 1 terminal DP/ABANDONED).
            cp_interval = 1 << self.spec.v
            if self.max_events >= 2 * self.total_walks:
                max_intervals = (self.max_events // self.total_walks) - 2
                max_safe_steps = min(
                    UINT32_MAX,
                    max(1, (max_intervals + 1) * cp_interval - 1) if max_intervals >= 0 else 1,
                )
            else:
                max_safe_steps = 1

            remaining = num_steps
            while remaining > 0:
                chunk = min(remaining, max_safe_steps)
                self._run_once_unlocked(chunk, auto_replace=auto_replace)
                remaining -= chunk
            found = list(self._pending_dps)
            self._pending_dps.clear()
            return found

    def drain_pending_dps(self) -> list:
        """Return and clear any completed DPs buffered before an error (safe even if closed)."""
        with self._lock:
            out = list(self._pending_dps)
            self._pending_dps.clear()
            return out

    def open_segment(self, t: int, segment: int):
        with self._lock:
            return ec.checkpoint_opening(self.checkpoints[t], segment)

    def _close_unlocked(self):
        if getattr(self, "ctx", None):
            self._events = None
            self._fn_destroy(self.ctx)
            self.ctx = None

    def close(self):
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                self._close_unlocked()
        else:
            self._close_unlocked()

    def __del__(self):
        self.close()


class NativeMetalWalker(_NativeGpuWalker):
    """Apple Silicon Metal GPU walker backed by 32-lane AoSoA 4x32-bit (p < 2^127)
    and 5x28-bit deferred-carry (p, n < 2^136; up to 136-bit, ECCp-131) MSL kernels."""

    _BACKEND_NAME = "Metal"
    _SYM_PREFIX = "rhonet_metal_"

    def _load_lib(self):
        return load_metal_lib()

    def _create_ctx(self, params, table_arr, table_len: int):
        shader_path = str(NATIVE_DIR / "rhonet_metal.metal").encode("utf-8")
        return self.lib.rhonet_metal_create(
            shader_path, ctypes.byref(params), table_arr, table_len
        )


class NativeCudaWalker(_NativeGpuWalker):
    """NVIDIA CUDA GPU walker backed by 4x32-bit (p < 2^127) and 5x28-bit
    deferred-carry (p, n < 2^136; up to 136-bit, ECCp-131) CUDA kernels."""

    _BACKEND_NAME = "CUDA"
    _SYM_PREFIX = "rhonet_cuda_"

    def _p_bits(self) -> int:
        return self.p.bit_length()

    def _load_lib(self):
        return load_cuda_lib()

    def _create_ctx(self, params, table_arr, table_len: int):
        return self.lib.rhonet_cuda_create(
            ctypes.byref(params), table_arr, table_len
        )
