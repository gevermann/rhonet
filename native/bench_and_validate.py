"""Validate and benchmark RhoNet's native C and Apple Silicon Metal walker
kernels against spec/vectors.json and rounds/eccp97.json (Exercise 97).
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


def validate_vectors():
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

    for backend in ("c", "metal"):
        # A. 32-step trace state-by-state
        t_trace = trace["t"]
        if backend == "c":
            w = fw.NativeCpuWalker(spec, table, pk, batch=1, rng_t=iter([t_trace]).__next__)
        else:
            w = fw.NativeMetalWalker(spec, table, pk, num_threads=1, batch_per_thread=1,
                                     rng_t=iter([t_trace]).__next__)
        for step_idx in range(trace["steps"]):
            w.walks[0].active = 1
            w.step(1, auto_replace=False)
            st = w.walks[0]
            got_a = st.a.to_int()
            got_b = st.b.to_int()
            got_x = st.x_norm.to_int()
            # Recover y from Montgomery form to verify full point
            R_inv = pow(1 << 128, -1, spec.curve.p)
            got_y = (st.y_m.to_int() * R_inv) % spec.curve.p
            exp = trace["states"][step_idx + 1]
            assert [got_a, got_b, got_x, got_y] == exp, (
                f"{backend} trace mismatch at step {step_idx + 1}: "
                f"got {[got_a, got_b, got_x, got_y]}, expected {exp}"
            )
        if backend == "metal":
            w.close()

        # B. Complete 240-step walk -> DP + 61 checkpoints + Merkle root
        t_dp = expected_dp["t"]
        t_gen = itertools.chain([t_dp], itertools.count(t_dp + 1000))
        if backend == "c":
            w = fw.NativeCpuWalker(spec, table, pk, batch=1, rng_t=t_gen.__next__)
        else:
            w = fw.NativeMetalWalker(spec, table, pk, num_threads=1, batch_per_thread=1,
                                     rng_t=t_gen.__next__)
        found = w.step(expected_dp["steps"])
        assert len(found) == 1, f"{backend}: expected 1 DP, got {len(found)}"
        dp = found[0]
        for k in ("t", "steps", "x", "y", "a", "b", "checkpoint_root"):
            assert dp[k] == expected_dp[k], f"{backend} DP mismatch on {k}: {dp[k]} != {expected_dp[k]}"
        assert w.checkpoints[t_dp] == expected_chain, f"{backend}: checkpoint chain mismatch"
        assert dp["checkpoint_root"] == expected_root, f"{backend}: checkpoint root mismatch"

        # Verify openings with reference verifier
        for case in vec["openings"]:
            opening = ec.checkpoint_opening(w.checkpoints[t_dp], case["segment"])
            ok, work = ec.verify_segment(spec, table, pk, dp, case["segment"], opening)
            assert ok and work == case["replayed_steps"], f"{backend}: opening failed"
            assert opening == case["opening"], f"{backend}: opening bytes differ"

        if backend == "metal":
            w.close()
        print(f"  PASS [{backend.upper()}] spec/vectors.json (32-step trace, 240-step DP, 61 checkpoints, Merkle root, openings)")


def validate_eccp97():
    print("=== 2. Validating bit-exactness on Exercise 97 (rounds/eccp97.json) ===")
    spec = ec.RoundSpec.load(str(ROOT / "rounds/eccp97.json"))
    table = ec.walk_table(spec)
    pk = "11" * 32
    B = 64
    STEPS = 500

    py_w = ec.BatchWalker(spec, table, pk, batch=B, rng_t=itertools.count(0).__next__)
    for _ in range(STEPS):
        py_w.step()

    c_w = fw.NativeCpuWalker(spec, table, pk, batch=B, rng_t=itertools.count(0).__next__)
    c_w.step(STEPS)

    m_w = fw.NativeMetalWalker(spec, table, pk, num_threads=8, batch_per_thread=8,
                               rng_t=itertools.count(0).__next__)
    m_w.step(STEPS)

    R_inv = pow(1 << 128, -1, spec.curve.p)
    for i in range(B):
        px, py, pa, pb, pt, psteps = py_w.walks[i]
        cw = c_w.walks[i]
        cy = (cw.y_m.to_int() * R_inv) % spec.curve.p
        assert (cw.x_norm.to_int(), cy, cw.a.to_int(), cw.b.to_int(), cw.t, cw.steps) == (px, py, pa, pb, pt, psteps), (
            f"C mismatch on Exercise 97 walk {i}"
        )
        mw = m_w.walks[i]
        my = (mw.y_m.to_int() * R_inv) % spec.curve.p
        assert (mw.x_norm.to_int(), my, mw.a.to_int(), mw.b.to_int(), mw.t, mw.steps) == (px, py, pa, pb, pt, psteps), (
            f"Metal mismatch on Exercise 97 walk {i}"
        )

    dev = m_w.device_name
    m_w.close()
    print(f"  PASS [C & METAL ({dev})] 64 walks x {STEPS} steps ({B * STEPS:,} ECCp-97 steps) 100% bit-identical to Python reference")


def benchmark_eccp97():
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

    # 3. C multi-threaded (all cores)
    nthreads = os.cpu_count() or 8
    B_t = 128
    total_w = nthreads * B_t
    # Pre-initialize walks once using a single start point offset by table entries (fast setup)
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
    # warmup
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
    print(f"  C 2-limb Montgomery ({nthreads} cores, B=128/t):  {cmt_rate / 1e6:8.2f} M steps/s  ({cmt_rate / py_rate:6.1f}x)")

    # 4. Metal GPU sweep
    for (n_thr, b_thr, k_steps) in [(2048, 32, 256), (4096, 32, 256), (4096, 64, 256), (8192, 32, 256)]:
        m_w = fw.NativeMetalWalker(spec, table, pk, num_threads=n_thr, batch_per_thread=b_thr,
                                   init_walks=False)
        # Fast-fill initial walks from valid curve points
        P = P0
        a, b = a0, b0
        rx, ry, cj, dj = table[0]
        # Fill first 1024 distinct points and tile (benchmark only; every point is valid on-curve)
        pts = []
        for i in range(1024):
            pts.append((P[0], P[1], a, b))
            rx, ry, cj, dj = table[i % len(table)]
            P = spec.curve.add(P, (rx, ry))
            a = (a + cj) % n
            b = (b + dj) % n
        for idx in range(m_w.total_walks):
            px, py, pa, pb = pts[idx & 1023]
            w = m_w.walks[idx]
            w.x_m = fw.U128.from_int(fw._to_mont(px, p))
            w.y_m = fw.U128.from_int(fw._to_mont(py, p))
            w.x_norm = fw.U128.from_int(px)
            w.a = fw.U128.from_int(pa)
            w.b = fw.U128.from_int(pb)
            w.t = idx
            w.steps = 0
            w.active = 1

        # Warmup (raw kernel throughput, tiled starts, auto_replace=False)
        out_ev = ctypes.c_uint32(0)
        out_err = ctypes.c_int(0)
        lib_metal = fw.load_metal_lib()
        lib_metal.rhonet_metal_run(m_w.ctx, 16, ctypes.byref(out_ev), ctypes.byref(out_err))
        assert out_err.value == 0, f"Metal warmup error: {out_err.value}"
        m_steps = 0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 2.0:
            m_steps += int(lib_metal.rhonet_metal_run(
                m_w.ctx, k_steps, ctypes.byref(out_ev), ctypes.byref(out_err)
            ))
            assert out_err.value == 0, f"Metal run error: {out_err.value}"
        dt = time.perf_counter() - t0
        m_rate = m_steps / dt
        dev = m_w.device_name
        m_w.close()
        print(f"  Metal GPU raw ({dev}, {n_thr}t x B={b_thr}): {m_rate / 1e6:8.2f} M steps/s  ({m_rate / py_rate:6.1f}x)")


if __name__ == "__main__":
    validate_vectors()
    validate_eccp97()
    benchmark_eccp97()
