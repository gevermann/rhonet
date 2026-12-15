"""Validate and benchmark RhoNet's native C, Apple Silicon Metal, and NVIDIA CUDA
walker kernels against spec/vectors.json, rounds/eccp97.json (Exercise 97),
and 131-bit Curve131Fixture.
"""
from __future__ import annotations

import ctypes
import itertools
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rhonet import ec
from native import fast_walker as fw


def _check(cond: bool, msg: str):
    if not cond:
        raise RuntimeError(msg)


def validate_vectors(backends):
    print("=== 1. Validating against spec/vectors.json ===")
    with open(ROOT / "spec/vectors.json") as f:
        vec = json.load(f)

    spec = ec.RoundSpec.from_dict(vec["round"])
    table = ec.walk_table(spec)
    pk = vec["identity"]["pubkey"]
    trace = vec["trace"]
    expected_dp = vec["dp"]
    expected_chain = vec["checkpoints"]["chain"]
    expected_root = vec["checkpoints"]["root"]
    R_inv = pow(1 << 128, -1, spec.curve.p)

    for backend in backends:
        # A. 32-step trace state-by-state
        t_trace = trace["t"]
        if backend == "c":
            w = fw.NativeCpuWalker(spec, table, pk, batch=1, rng_t=iter([t_trace]).__next__)
        elif backend == "metal":
            w = fw.NativeMetalWalker(spec, table, pk, num_threads=1, batch_per_thread=1,
                                     rng_t=iter([t_trace]).__next__)
        else:
            w = fw.NativeCudaWalker(spec, table, pk, num_threads=1, batch_per_thread=1,
                                    rng_t=iter([t_trace]).__next__)
        try:
            for step_idx in range(trace["steps"]):
                if backend == "c":
                    w._walks[0].active = 1
                else:
                    w._set_active_raw(0, 1)
                w.step(1, auto_replace=False)
                st = w.get_walk_state(0)
                got_y = st["y_norm"] if backend != "c" else (st["y_m"] * R_inv) % spec.curve.p
                exp = trace["states"][step_idx + 1]
                _check(
                    [st["a"], st["b"], st["x_norm"], got_y] == exp,
                    f"{backend} trace mismatch at step {step_idx + 1}: "
                    f"got {[st['a'], st['b'], st['x_norm'], got_y]}, expected {exp}",
                )
        finally:
            if backend != "c":
                w.close()

        # B. Complete 240-step walk -> DP + 61 checkpoints + Merkle root
        t_dp = expected_dp["t"]
        t_gen = itertools.chain([t_dp], itertools.count(t_dp + 1000))
        if backend == "c":
            w = fw.NativeCpuWalker(spec, table, pk, batch=1, rng_t=t_gen.__next__)
        elif backend == "metal":
            w = fw.NativeMetalWalker(spec, table, pk, num_threads=1, batch_per_thread=1,
                                     rng_t=t_gen.__next__)
        else:
            w = fw.NativeCudaWalker(spec, table, pk, num_threads=1, batch_per_thread=1,
                                    rng_t=t_gen.__next__)
        try:
            found = w.step(expected_dp["steps"])
            _check(len(found) == 1, f"{backend}: expected 1 DP, got {len(found)}")
            dp = found[0]
            for k in ("t", "steps", "x", "y", "a", "b", "checkpoint_root"):
                _check(dp[k] == expected_dp[k], f"{backend} DP mismatch on {k}: {dp[k]} != {expected_dp[k]}")
            _check(w.checkpoints[t_dp] == expected_chain, f"{backend}: checkpoint chain mismatch")
            _check(dp["checkpoint_root"] == expected_root, f"{backend}: checkpoint root mismatch")

            for case in vec["openings"]:
                opening = w.open_segment(t_dp, case["segment"])
                ok, work = ec.verify_segment(spec, table, pk, dp, case["segment"], opening)
                _check(ok and work == case["replayed_steps"], f"{backend}: opening failed")
                _check(opening == case["opening"], f"{backend}: opening bytes differ")
        finally:
            if backend != "c":
                w.close()
        print(f"  PASS [{backend.upper()}] spec/vectors.json (32-step trace, 240-step DP, 61 checkpoints, Merkle root, openings)")


def validate_eccp97(backends):
    print("=== 2. Validating bit-exactness on Exercise 97 (rounds/eccp97.json) ===")
    spec = ec.RoundSpec.load(str(ROOT / "rounds/eccp97.json"))
    table = ec.walk_table(spec)
    pk = "11" * 32
    B = 64
    STEPS = 500
    R_inv = pow(1 << 128, -1, spec.curve.p)

    py_w = ec.BatchWalker(spec, table, pk, batch=B, rng_t=itertools.count(0).__next__)
    for _ in range(STEPS):
        py_w.step()

    for backend in backends:
        if backend == "c":
            w = fw.NativeCpuWalker(spec, table, pk, batch=B, rng_t=itertools.count(0).__next__)
            label = "C"
        elif backend == "metal":
            w = fw.NativeMetalWalker(spec, table, pk, num_threads=8, batch_per_thread=8,
                                     rng_t=itertools.count(0).__next__)
            label = f"METAL ({w.device_name})"
        else:
            w = fw.NativeCudaWalker(spec, table, pk, num_threads=8, batch_per_thread=8,
                                    rng_t=itertools.count(0).__next__)
            label = f"CUDA ({w.device_name})"
        try:
            w.step(STEPS)
            for i in range(B):
                px, py, pa, pb, pt, psteps = py_w.walks[i]
                st = w.get_walk_state(i)
                gy = st["y_norm"] if backend != "c" else (st["y_m"] * R_inv) % spec.curve.p
                _check(
                    (st["x_norm"], gy, st["a"], st["b"], st["t"], st["steps"]) == (px, py, pa, pb, pt, psteps),
                    f"{label} mismatch on Exercise 97 walk {i}",
                )
        finally:
            if backend != "c":
                w.close()
        print(f"  PASS [{label}] 64 walks x {STEPS} steps ({B * STEPS:,} ECCp-97 steps) 100% bit-identical to Python reference")


def benchmark_eccp97(backends):
    print("\n=== 3. Benchmarking on Exercise 97 (ECCp-97, 97-bit prime) ===")
    spec = ec.RoundSpec.load(str(ROOT / "rounds/eccp97.json"))
    table = ec.walk_table(spec)
    pk = "22" * 32

    # 1. Python 1-core baseline
    py_w = ec.BatchWalker(spec, table, pk, batch=64, rng_t=itertools.count(0).__next__)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 1.5:
        py_w.step()
    dt = time.perf_counter() - t0
    py_rate = py_w.steps_done / dt
    print(f"  Python reference (1 core, B=64):          {py_rate / 1e6:8.2f} M steps/s  (1.0x)")

    # 2. C 1-core
    c_w = fw.NativeCpuWalker(spec, table, pk, batch=128, rng_t=itertools.count(0).__next__)
    c_w.step(1000)  # warmup
    c_w.steps_done = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 2.0:
        c_w.step(5000)
    dt = time.perf_counter() - t0
    c1_rate = c_w.steps_done / dt
    print(f"  C 2-limb Montgomery (1 core, B=128):      {c1_rate / 1e6:8.2f} M steps/s  ({c1_rate / py_rate:6.1f}x)")

    # 3. C multi-threaded (all cores, raw kernel)
    nthreads = os.cpu_count() or 8
    B_t = 128
    total_w = nthreads * B_t
    walks_arr = (fw.WalkState * total_w)()
    a0, b0, P0 = ec.derive_start(spec, pk, 0)
    p = spec.curve.p
    n = spec.curve.n
    P = P0
    a, b = a0, b0
    for i in range(total_w):
        walks_arr[i].x_m = fw.U128.from_int(fw._to_mont(P[0], p))
        walks_arr[i].y_m = fw.U128.from_int(fw._to_mont(P[1], p))
        walks_arr[i].x_norm = fw.U128.from_int(P[0])
        walks_arr[i].a = fw.U128.from_int(a)
        walks_arr[i].b = fw.U128.from_int(b)
        walks_arr[i].t = i
        walks_arr[i].steps = 0
        walks_arr[i].active = 1
        rx, ry, cj, dj = table[i % len(table)]
        P = spec.curve.add(P, (rx, ry))
        a = (a + cj) % n
        b = (b + dj) % n

    max_ev = 4096
    events_arr = (fw.WalkEvent * (nthreads * max_ev))()
    out_ev_arr = (ctypes.c_uint32 * nthreads)()
    lib_cpu = fw.load_cpu_lib()
    lib_cpu.rhonet_cpu_run_mt(ctypes.byref(c_w.params), c_w.table_arr, walks_arr,
                              nthreads, B_t, 500, events_arr, max_ev, out_ev_arr)
    t0 = time.perf_counter()
    mt_steps = 0
    while time.perf_counter() - t0 < 2.0:
        mt_steps += int(lib_cpu.rhonet_cpu_run_mt(
            ctypes.byref(c_w.params), c_w.table_arr, walks_arr,
            nthreads, B_t, 5000, events_arr, max_ev, out_ev_arr
        ))
    dt = time.perf_counter() - t0
    cmt_rate = mt_steps / dt
    print(f"  C 2-limb Montgomery ({nthreads} cores, raw):      {cmt_rate / 1e6:8.2f} M steps/s  ({cmt_rate / py_rate:6.1f}x vs 1c Py)")

    # 4. GPU sweep (Metal and/or CUDA, raw kernel, tiled starts, auto_replace=False)
    gpu_backends = [b for b in backends if b in ("metal", "cuda")]
    if not gpu_backends:
        print("  GPU: skipped (no Metal or CUDA device available)")
        return

    pts = []
    P = P0
    a, b = a0, b0
    for i in range(1024):
        pts.append((P[0], P[1], a, b))
        rx, ry, cj, dj = table[i % len(table)]
        P = spec.curve.add(P, (rx, ry))
        a = (a + cj) % n
        b = (b + dj) % n

    for gpu in gpu_backends:
        walker_cls = fw.NativeMetalWalker if gpu == "metal" else fw.NativeCudaWalker
        label = "Metal" if gpu == "metal" else "CUDA"
        configs = [(4096, 32, 256), (4096, 64, 256), (8192, 32, 256), (8192, 64, 256)]
        if gpu == "cuda":
            configs = [(32768, 16, 256), (65280, 16, 256), (87040, 12, 256)]
        for (n_thr, b_thr, k_steps) in configs:
            with walker_cls(spec, table, pk, num_threads=n_thr, batch_per_thread=b_thr,
                            init_walks=False) as g_w:
                for idx in range(g_w.total_walks):
                    px, py, pa, pb = pts[idx & 1023]
                    g_w._set_slot_raw(idx, pa, pb, px, py, idx, track_checkpoint=False)

                out_ev = ctypes.c_uint32(0)
                out_err = ctypes.c_int(0)
                g_w._fn_run(g_w.ctx, 16, ctypes.byref(out_ev), ctypes.byref(out_err))
                _check(out_err.value == 0, f"{label} warmup error: {out_err.value}")
                m_steps = 0
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < 2.0:
                    m_steps += int(g_w._fn_run(
                        g_w.ctx, k_steps, ctypes.byref(out_ev), ctypes.byref(out_err)
                    ))
                    _check(out_err.value == 0, f"{label} run error: {out_err.value}")
                dt = time.perf_counter() - t0
                m_rate = m_steps / dt
                print(f"  {label} GPU raw ({g_w.device_name}, {n_thr}t x B={b_thr}): {m_rate / 1e6:8.2f} M steps/s  ({m_rate / py_rate:6.1f}x raw vs 1c Py)")

    # 5. 131-bit Curve131Fixture (5x28-bit GPU) benchmark vs Python reference
    print("\n=== 4. Benchmarking on 131-bit prime (Curve131Fixture, 5x28-bit GPU) ===")
    c131 = ec.Curve(
        p=1775747355316798319037564644570581702369, a=0, b=22,
        n=1775747355316798319049390984854222591521,
        gx=1394758766049773161656590864642363472636,
        gy=791016259533951101858150920176513332456,
    )
    spec131 = ec.RoundSpec(
        round_id="curve131-bench", curve=c131,
        qx=557043987402953225629657222152526351658,
        qy=1724629916988297244115143559701219897914,
        bits=131, w=32, r=32, ticket_d=33, credit_unit_log2=32,
        spot_check_rate=32, epoch_seconds=3600, quota_dps_per_epoch_base=2048,
        prize_pool_usdc=20000.0, max_walk_len_log2=35, v=20,
    )
    tbl131 = ec.walk_table(spec131)
    # Validate 131-bit GPU trajectories against Python reference before benchmarking
    py131_val = ec.BatchWalker(spec131, tbl131, pk, batch=33, rng_t=itertools.count(0).__next__)
    for _ in range(64):
        py131_val.step()
    for gpu in gpu_backends:
        walker_cls = fw.NativeMetalWalker if gpu == "metal" else fw.NativeCudaWalker
        label = "Metal" if gpu == "metal" else "CUDA"
        with walker_cls(spec131, tbl131, pk, num_threads=11, batch_per_thread=3,
                        rng_t=itertools.count(0).__next__) as g_val:
            g_val.step(64)
            for i in range(33):
                px, py, pa, pb, pt, psteps = py131_val.walks[i]
                st = g_val.get_walk_state(i)
                _check(
                    (st["x_norm"], st["y_norm"], st["a"], st["b"], st["t"], st["steps"]) == (px, py, pa, pb, pt, psteps),
                    f"{label} 131-bit validation mismatch on walk {i}",
                )
        print(f"  PASS [{label.upper()}] 33 walks x 64 steps (131-bit) 100% bit-identical to Python reference")
    py131 = ec.BatchWalker(spec131, tbl131, pk, batch=64, rng_t=itertools.count(0).__next__)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 1.5:
        py131.step()
    dt = time.perf_counter() - t0
    py131_rate = py131.steps_done / dt
    print(f"  Python reference 131-bit (1 core, B=64):  {py131_rate / 1e6:8.2f} M steps/s  (1.0x)")
    a0, b0, P0 = ec.derive_start(spec131, pk, 0)
    pts131, P, a, b = [], P0, a0, b0
    for i in range(1024):
        pts131.append((P[0], P[1], a, b))
        rx, ry, cj, dj = tbl131[i % len(tbl131)]
        P = spec131.curve.add(P, (rx, ry))
        a = (a + cj) % spec131.curve.n
        b = (b + dj) % spec131.curve.n
    for gpu in gpu_backends:
        walker_cls = fw.NativeMetalWalker if gpu == "metal" else fw.NativeCudaWalker
        label = "Metal" if gpu == "metal" else "CUDA"
        configs = [(4096, 32, 256), (8192, 16, 256), (16384, 16, 256)]
        if gpu == "cuda":
            configs = [(32768, 12, 256), (65280, 12, 256), (87040, 8, 256)]
        for (n_thr, b_thr, k_steps) in configs:
            with walker_cls(spec131, tbl131, pk, num_threads=n_thr, batch_per_thread=b_thr,
                            init_walks=False) as g_w:
                for idx in range(g_w.total_walks):
                    px, py, pa, pb = pts131[idx & 1023]
                    g_w._set_slot_raw(idx, pa, pb, px, py, idx, track_checkpoint=False)
                out_ev = ctypes.c_uint32(0)
                out_err = ctypes.c_int(0)
                g_w._fn_run(g_w.ctx, 16, ctypes.byref(out_ev), ctypes.byref(out_err))
                _check(out_err.value == 0, f"{label} 131 warmup error: {out_err.value}")
                m_steps = 0
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < 2.0:
                    m_steps += int(g_w._fn_run(
                        g_w.ctx, k_steps, ctypes.byref(out_ev), ctypes.byref(out_err)
                    ))
                    _check(out_err.value == 0, f"{label} 131 run error: {out_err.value}")
                dt = time.perf_counter() - t0
                m_rate = m_steps / dt
                print(f"  {label} GPU 5x28 raw ({g_w.device_name}, {n_thr}t x B={b_thr}): {m_rate / 1e6:8.2f} M steps/s  ({m_rate / py131_rate:6.1f}x raw vs 1c Py)")


if __name__ == "__main__":
    backends = ["c"]
    if fw.metal_has_device():
        backends.append("metal")
    if fw.cuda_has_device():
        backends.append("cuda")
    backends = tuple(backends)
    validate_vectors(backends)
    validate_eccp97(backends)
    benchmark_eccp97(backends)
