"""Python ctypes bindings for RhoNet's native C (2-limb Montgomery) and
Apple Silicon Metal (4-limb Montgomery GPU) walker kernels.

Both backends implement the exact rhonet-v1 step function and produce
bit-identical trajectories, checkpoints, and distinguished points to
rhonet.ec.BatchWalker.
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

from rhonet import ec

NATIVE_DIR = Path(__file__).resolve().parent

EVENT_CHECKPOINT = 1
EVENT_DP = 2
EVENT_ABANDONED = 3


class U128(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint64), ("hi", ctypes.c_uint64)]

    @classmethod
    def from_int(cls, val: int) -> "U128":
        return cls(val & 0xFFFFFFFFFFFFFFFF, (val >> 64) & 0xFFFFFFFFFFFFFFFF)

    def to_int(self) -> int:
        return (int(self.hi) << 64) | int(self.lo)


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
        ("p", U128),
        ("n", U128),
        ("p_minus_2", U128),
        ("one_m", U128),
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
    ]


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


def _validate_spec_for_native(spec: ec.RoundSpec):
    if spec.negation_map:
        raise ValueError("native kernels only support plain r-adding walks (negation_map=False)")
    p, n = spec.curve.p, spec.curve.n
    if p >= (1 << 127) or (p & 1) == 0:
        raise ValueError("2-limb/4-limb Montgomery kernel requires odd prime p < 2^127")
    if n >= (1 << 128) or n <= 1:
        raise ValueError("native kernel requires group order 1 < n < 2^128")
    if not (1 <= spec.w <= 63):
        raise ValueError("native kernel requires 1 <= w <= 63")
    if not (1 <= spec.v <= 63):
        raise ValueError("native kernel requires 1 <= v <= 63")
    if ec.MAX_REPLAY_STEPS(spec) >= (1 << 64):
        raise ValueError("native kernel requires MAX_REPLAY_STEPS(spec) < 2^64")


def _mont_constants(p: int):
    R = 1 << 128
    one_m = R % p
    r2 = (R * R) % p
    n0inv64 = (-pow(p & 0xFFFFFFFFFFFFFFFF, -1, 1 << 64)) & 0xFFFFFFFFFFFFFFFF
    n0inv32 = (-pow(p & 0xFFFFFFFF, -1, 1 << 32)) & 0xFFFFFFFF
    return one_m, r2, n0inv64, n0inv32


def _to_mont(x: int, p: int) -> int:
    return (x << 128) % p


def _build_table(spec: ec.RoundSpec, table):
    p = spec.curve.p
    arr = (TableEntry * len(table))()
    for i, (rx, ry, cj, dj) in enumerate(table):
        arr[i].rx_m = U128.from_int(_to_mont(rx, p))
        arr[i].ry_m = U128.from_int(_to_mont(ry, p))
        arr[i].cj = U128.from_int(cj)
        arr[i].dj = U128.from_int(dj)
    return arr


_CPU_LIB = None
_METAL_LIB = None


def load_cpu_lib():
    global _CPU_LIB
    if _CPU_LIB is None:
        ext = "dylib" if sys.platform == "darwin" else "so"
        lib = ctypes.CDLL(str(NATIVE_DIR / f"librhonet_cpu.{ext}"))
        lib.rhonet_cpu_run_batch.argtypes = [
            ctypes.POINTER(CpuCurveParams),
            ctypes.POINTER(TableEntry),
            ctypes.POINTER(WalkState),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(WalkEvent),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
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
        lib.rhonet_metal_create.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(MetalCurveParams),
            ctypes.POINTER(TableEntry),
            ctypes.c_uint32,
        ]
        lib.rhonet_metal_create.restype = ctypes.c_void_p
        lib.rhonet_metal_walks_ptr.argtypes = [ctypes.c_void_p]
        lib.rhonet_metal_walks_ptr.restype = ctypes.c_void_p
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


class NativeCpuWalker:
    """Drop-in accelerated BatchWalker backed by 2-limb Montgomery C kernel."""

    def __init__(self, spec: ec.RoundSpec, table, pubkey_hex: str, batch: int, rng_t,
                 max_events: int = 65536):
        _validate_spec_for_native(spec)
        if batch < 1:
            raise ValueError("batch must be >= 1")
        if max_events < batch:
            raise ValueError(f"max_events ({max_events}) must be >= batch ({batch})")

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
        self.walks = (WalkState * batch)()
        self.events = (WalkEvent * max_events)()
        self.max_events = max_events
        self.checkpoints = {}
        self.steps_done = 0
        self.abandoned = 0
        for i in range(batch):
            self._init_slot(i)

    def _init_slot(self, idx: int):
        while True:
            t = self.rng_t()
            a, b, P = ec.derive_start(self.spec, self.pubkey, t)
            if P is not ec.INF:
                self.checkpoints[t] = [[a, b, P[0], P[1]]]
                w = self.walks[idx]
                w.x_m = U128.from_int(_to_mont(P[0], self.p))
                w.y_m = U128.from_int(_to_mont(P[1], self.p))
                w.x_norm = U128.from_int(P[0])
                w.a = U128.from_int(a)
                w.b = U128.from_int(b)
                w.t = t
                w.steps = 0
                w.active = 1
                return

    def step(self, num_steps: int = 1, auto_replace: bool = True):
        out_ev = ctypes.c_uint32(0)
        did = self.lib.rhonet_cpu_run_batch(
            ctypes.byref(self.params),
            self.table_arr,
            self.walks,
            self.batch,
            num_steps,
            self.events,
            self.max_events,
            ctypes.byref(out_ev),
        )
        self.steps_done += int(did)
        found = []
        for k in range(out_ev.value):
            ev = self.events[k]
            t = int(ev.t)
            a, b = ev.a.to_int(), ev.b.to_int()
            x, y = ev.x.to_int(), ev.y.to_int()
            if ev.kind == EVENT_CHECKPOINT:
                self.checkpoints[t].append([a, b, x, y])
            elif ev.kind == EVENT_DP:
                self.checkpoints[t].append([a, b, x, y])
                found.append({
                    "x": x, "y": y, "a": a, "b": b, "t": t, "steps": int(ev.steps),
                    "checkpoint_root": ec.checkpoint_root(self.checkpoints[t]),
                })
                if auto_replace:
                    self._init_slot(int(ev.walk_idx))
            elif ev.kind == EVENT_ABANDONED:
                self.abandoned += 1
                self.checkpoints.pop(t, None)
                if auto_replace:
                    self._init_slot(int(ev.walk_idx))
        return found

    def open_segment(self, t: int, segment: int):
        return ec.checkpoint_opening(self.checkpoints[t], segment)


class NativeMetalWalker:
    """Apple Silicon Metal GPU walker backed by 4-limb Montgomery MSL kernel."""

    def __init__(self, spec: ec.RoundSpec, table, pubkey_hex: str,
                 num_threads: int = 2048, batch_per_thread: int = 32,
                 rng_t=None, max_events: int = 262144, init_walks: bool = True):
        _validate_spec_for_native(spec)
        if num_threads < 1 or batch_per_thread < 1:
            raise ValueError("num_threads and batch_per_thread must be >= 1")
        if max_events < 1:
            raise ValueError("max_events must be >= 1")

        self.spec = spec
        self.p = spec.curve.p
        self.pubkey = pubkey_hex
        self.num_threads = num_threads
        self.batch_per_thread = batch_per_thread
        self.total_walks = num_threads * batch_per_thread
        self.max_events = max_events
        self.rng_t = rng_t
        self.lib = load_metal_lib()

        one_m, _, _, n0inv32 = _mont_constants(self.p)
        pm2 = self.p - 2
        self.params = MetalCurveParams(
            p=U128.from_int(self.p),
            n=U128.from_int(spec.curve.n),
            p_minus_2=U128.from_int(pm2),
            one_m=U128.from_int(one_m),
            n0inv32=n0inv32,
            p_bits=pm2.bit_length(),
            w=spec.w,
            r_mask=spec.r - 1,
            v_mask=(1 << spec.v) - 1,
            dp_mask=(1 << spec.w) - 1,
            max_len=ec.MAX_REPLAY_STEPS(spec),
            num_threads=num_threads,
            batch_per_thread=batch_per_thread,
            num_steps=1,
            max_events=max_events,
        )
        self.table_arr = _build_table(spec, table)
        shader_path = str(NATIVE_DIR / "rhonet_metal.metal").encode("utf-8")
        self.ctx = self.lib.rhonet_metal_create(
            shader_path, ctypes.byref(self.params), self.table_arr, len(table)
        )
        if not self.ctx:
            raise RuntimeError("Failed to initialize Metal walker context")

        walks_addr = self.lib.rhonet_metal_walks_ptr(self.ctx)
        events_addr = self.lib.rhonet_metal_events_ptr(self.ctx)
        self.walks = (WalkState * self.total_walks).from_address(walks_addr)
        self.events = (WalkEvent * max_events).from_address(events_addr)
        self.device_name = self.lib.rhonet_metal_device_name(self.ctx).decode("utf-8")
        self.checkpoints = {}
        self.steps_done = 0
        self.abandoned = 0
        if init_walks:
            for i in range(self.total_walks):
                self._init_slot(i)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def set_slot(self, idx: int, a: int, b: int, x: int, y: int, t: int):
        if not self.ctx:
            raise RuntimeError("NativeMetalWalker is closed")
        self.checkpoints[t] = [[a, b, x, y]]
        w = self.walks[idx]
        w.x_m = U128.from_int(_to_mont(x, self.p))
        w.y_m = U128.from_int(_to_mont(y, self.p))
        w.x_norm = U128.from_int(x)
        w.a = U128.from_int(a)
        w.b = U128.from_int(b)
        w.t = t
        w.steps = 0
        w.active = 1

    def _init_slot(self, idx: int):
        while True:
            t = self.rng_t()
            a, b, P = ec.derive_start(self.spec, self.pubkey, t)
            if P is not ec.INF:
                self.set_slot(idx, a, b, P[0], P[1], t)
                return

    def _run_once(self, num_steps: int, auto_replace: bool):
        out_ev = ctypes.c_uint32(0)
        out_err = ctypes.c_int(0)
        did = self.lib.rhonet_metal_run(
            self.ctx, num_steps, ctypes.byref(out_ev), ctypes.byref(out_err)
        )
        if out_err.value == -1:
            raise RuntimeError("Metal command buffer execution failed")
        if out_err.value == -2 or out_ev.value > self.max_events:
            raise RuntimeError(
                f"Metal event buffer overflow ({out_ev.value} > {self.max_events}); "
                "increase max_events or reduce num_steps per dispatch"
            )
        self.steps_done += int(did)
        found = []
        for k in range(out_ev.value):
            ev = self.events[k]
            t = int(ev.t)
            a, b = ev.a.to_int(), ev.b.to_int()
            x, y = ev.x.to_int(), ev.y.to_int()
            if ev.kind == EVENT_CHECKPOINT:
                self.checkpoints[t].append([a, b, x, y])
            elif ev.kind == EVENT_DP:
                self.checkpoints[t].append([a, b, x, y])
                found.append({
                    "x": x, "y": y, "a": a, "b": b, "t": t, "steps": int(ev.steps),
                    "checkpoint_root": ec.checkpoint_root(self.checkpoints[t]),
                })
                if auto_replace:
                    self._init_slot(int(ev.walk_idx))
            elif ev.kind == EVENT_ABANDONED:
                self.abandoned += 1
                self.checkpoints.pop(t, None)
                if auto_replace:
                    self._init_slot(int(ev.walk_idx))
        return found

    def step(self, num_steps: int = 1, auto_replace: bool = True):
        if not self.ctx:
            raise RuntimeError("NativeMetalWalker is closed")
        if num_steps <= 0:
            return []

        # Worst-case events per walk over k steps is floor(k / 2^v) + 2
        # (at most ceil(k/2^v) checkpoints + 1 terminal DP/ABANDONED).
        # If max_events >= 2 * total_walks, chunk num_steps so overflow is impossible.
        cp_interval = 1 << self.spec.v
        if self.max_events >= 2 * self.total_walks:
            max_intervals = (self.max_events // self.total_walks) - 2
            max_safe_steps = max(1, (max_intervals + 1) * cp_interval - 1) if max_intervals >= 0 else 1
        else:
            max_safe_steps = num_steps

        found = []
        remaining = num_steps
        while remaining > 0:
            chunk = min(remaining, max_safe_steps)
            found.extend(self._run_once(chunk, auto_replace=auto_replace))
            remaining -= chunk
        return found

    def open_segment(self, t: int, segment: int):
        return ec.checkpoint_opening(self.checkpoints[t], segment)

    def close(self):
        if getattr(self, "ctx", None):
            # Clear ctypes views into MTLBuffer memory before releasing the context.
            self.walks = None
            self.events = None
            self.lib.rhonet_metal_destroy(self.ctx)
            self.ctx = None

    def __del__(self):
        self.close()
