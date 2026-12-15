"""Standalone conformance and edge-case tests for native C, Metal, and CUDA walkers."""
import copy
import itertools
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rhonet import ec
from native import fast_walker as fw


def _build_native():
    # Always invoke make so source edits rebuild stale shared libraries.
    subprocess.run(["make", "-C", str(ROOT / "native")], check=True)


class NativeWalkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _build_native()
        cls.has_metal = fw.metal_has_device()
        if os.environ.get("RHONET_REQUIRE_CUDA") == "1":
            lib = fw.load_cuda_lib()
            if not lib.rhonet_cuda_has_device():
                raise RuntimeError("RHONET_REQUIRE_CUDA=1 set, but no CUDA device is available")
            cls.has_cuda = True
        else:
            cls.has_cuda = fw.cuda_has_device()
        with open(ROOT / "spec/vectors.json") as f:
            cls.vec = json.load(f)

    def _backends(self):
        out = ["c"]
        if self.has_metal:
            out.append("metal")
        if self.has_cuda:
            out.append("cuda")
        return tuple(out)

    def _gpu_backends(self):
        return tuple(b for b in self._backends() if b != "c")

    def _make_walker(self, backend, spec, table, pk, batch, rng_t, **kw):
        if backend == "c":
            return fw.NativeCpuWalker(spec, table, pk, batch=batch, rng_t=rng_t, **kw)
        if backend == "metal":
            return fw.NativeMetalWalker(spec, table, pk, num_threads=1, batch_per_thread=batch,
                                        rng_t=rng_t, **kw)
        if backend == "cuda":
            return fw.NativeCudaWalker(spec, table, pk, num_threads=1, batch_per_thread=batch,
                                       rng_t=rng_t, **kw)
        raise ValueError(f"unknown backend: {backend}")

    def _make_gpu_walker(self, backend, spec, table, pk, num_threads, batch_per_thread, rng_t, **kw):
        cls = fw.NativeMetalWalker if backend == "metal" else fw.NativeCudaWalker
        return cls(spec, table, pk, num_threads=num_threads, batch_per_thread=batch_per_thread,
                   rng_t=rng_t, **kw)

    def test_vectors_trace_and_dp_and_openings(self):
        spec = ec.RoundSpec.from_dict(self.vec["round"])
        table = ec.walk_table(spec)
        pk = self.vec["identity"]["pubkey"]
        trace = self.vec["trace"]
        expected_dp = self.vec["dp"]
        expected_chain = self.vec["checkpoints"]["chain"]
        expected_root = self.vec["checkpoints"]["root"]
        R_inv = pow(1 << 128, -1, spec.curve.p)

        for backend in self._backends():
            w = self._make_walker(backend, spec, table, pk, 1, iter([trace["t"]]).__next__)
            try:
                for step_idx in range(trace["steps"]):
                    if backend == "c":
                        w._walks[0].active = 1
                    else:
                        w._set_active_raw(0, 1)
                    w.step(1, auto_replace=False)
                    st = w.get_walk_state(0)
                    got_y = st["y_norm"] if backend != "c" else (st["y_m"] * R_inv) % spec.curve.p
                    self.assertEqual(
                        [st["a"], st["b"], st["x_norm"], got_y],
                        trace["states"][step_idx + 1],
                        f"{backend} trace mismatch at step {step_idx + 1}",
                    )
            finally:
                if backend != "c":
                    w.close()

            t_dp = expected_dp["t"]
            t_gen = itertools.chain([t_dp], itertools.count(t_dp + 1000))
            w = self._make_walker(backend, spec, table, pk, 1, t_gen.__next__)
            try:
                found = w.step(expected_dp["steps"])
                self.assertEqual(len(found), 1)
                dp = found[0]
                for k in ("t", "steps", "x", "y", "a", "b", "checkpoint_root"):
                    self.assertEqual(dp[k], expected_dp[k])
                self.assertEqual(w.checkpoints[t_dp], expected_chain)
                self.assertEqual(dp["checkpoint_root"], expected_root)
                for case in self.vec["openings"]:
                    opening = w.open_segment(t_dp, case["segment"])
                    ok, work = ec.verify_segment(spec, table, pk, dp, case["segment"], opening)
                    self.assertTrue(ok)
                    self.assertEqual(work, case["replayed_steps"])
                    self.assertEqual(opening, case["opening"])
            finally:
                if backend != "c":
                    w.close()

    def test_cpu_headroom_resumes_all_requested_steps(self):
        """With max_events == batch (1), step(240) must drain events and finish all 240 steps."""
        spec = ec.RoundSpec.from_dict(self.vec["round"])
        table = ec.walk_table(spec)
        pk = self.vec["identity"]["pubkey"]
        expected_dp = self.vec["dp"]
        t_dp = expected_dp["t"]
        t_gen = itertools.chain([t_dp], itertools.count(t_dp + 1000))
        w = fw.NativeCpuWalker(spec, table, pk, batch=1, rng_t=t_gen.__next__, max_events=1)
        found = w.step(expected_dp["steps"])
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["checkpoint_root"], expected_dp["checkpoint_root"])
        self.assertEqual(w.steps_done, expected_dp["steps"])

    def test_eccp97_bit_exact(self):
        spec = ec.RoundSpec.load(str(ROOT / "rounds/eccp97.json"))
        table = ec.walk_table(spec)
        pk = "11" * 32
        B, STEPS = 33, 200
        R_inv = pow(1 << 128, -1, spec.curve.p)

        py_w = ec.BatchWalker(spec, table, pk, batch=B, rng_t=itertools.count(0).__next__)
        for _ in range(STEPS):
            py_w.step()

        for backend in self._backends():
            if backend == "c":
                w = fw.NativeCpuWalker(spec, table, pk, batch=B, rng_t=itertools.count(0).__next__)
            else:
                # 11 threads x 3 walks = 33 crosses from AoSoA tile 0 into tile 1
                w = self._make_gpu_walker(backend, spec, table, pk, num_threads=11, batch_per_thread=3,
                                          rng_t=itertools.count(0).__next__)
            try:
                w.step(STEPS)
                for i in range(B):
                    px, py, pa, pb, pt, psteps = py_w.walks[i]
                    st = w.get_walk_state(i)
                    gy = st["y_norm"] if backend != "c" else (st["y_m"] * R_inv) % spec.curve.p
                    self.assertEqual(
                        (st["x_norm"], gy, st["a"], st["b"], st["t"], st["steps"]),
                        (px, py, pa, pb, pt, psteps),
                    )
            finally:
                if backend != "c":
                    w.close()

    def test_eccp131_gpu_bit_exact(self):
        gpu_backends = self._gpu_backends()
        if not gpu_backends:
            self.skipTest("No GPU device (Metal or CUDA) available")
        c131 = ec.Curve(
            p=1775747355316798319037564644570581702369,
            a=0, b=22,
            n=1775747355316798319049390984854222591521,
            gx=1394758766049773161656590864642363472636,
            gy=791016259533951101858150920176513332456,
        )
        spec131 = ec.RoundSpec(
            round_id="eccp131-test", curve=c131,
            qx=557043987402953225629657222152526351658,
            qy=1724629916988297244115143559701219897914,
            bits=131, w=32, r=32, ticket_d=33, credit_unit_log2=32,
            spot_check_rate=32, epoch_seconds=3600, quota_dps_per_epoch_base=2048,
            prize_pool_usdc=20000.0, max_walk_len_log2=35, v=20,
        )
        table = ec.walk_table(spec131)
        pk = "22" * 32
        B, STEPS = 33, 200
        py_w = ec.BatchWalker(spec131, table, pk, batch=B, rng_t=itertools.count(0).__next__)
        for _ in range(STEPS):
            py_w.step()

        spec131_dp = ec.RoundSpec(
            round_id="eccp131-dp-test", curve=c131,
            qx=557043987402953225629657222152526351658,
            qy=1724629916988297244115143559701219897914,
            bits=131, w=8, r=32, ticket_d=9, credit_unit_log2=8,
            spot_check_rate=32, epoch_seconds=3600, quota_dps_per_epoch_base=2048,
            prize_pool_usdc=0.0, max_walk_len_log2=11, v=4,
        )
        tbl_dp = ec.walk_table(spec131_dp)

        for backend in gpu_backends:
            # 11 threads x 3 walks = 33 crosses from AoSoA tile 0 into tile 1
            with self._make_gpu_walker(backend, spec131, table, pk, num_threads=11, batch_per_thread=3,
                                       rng_t=itertools.count(0).__next__) as w:
                self.assertEqual(w.limbs, 5)
                w.step(STEPS)
                for i in range(B):
                    px, py, pa, pb, pt, psteps = py_w.walks[i]
                    st = w.get_walk_state(i)
                    self.assertEqual(
                        (st["x_norm"], st["y_norm"], st["a"], st["b"], st["t"], st["steps"]),
                        (px, py, pa, pb, pt, psteps),
                        f"{backend} 131-bit mismatch on walk {i}",
                    )

            # Also verify end-to-end 131-bit DPs, checkpoints, and ec.verify_segment
            with self._make_gpu_walker(backend, spec131_dp, tbl_dp, pk, num_threads=2, batch_per_thread=8,
                                       rng_t=itertools.count(0).__next__) as w:
                found = w.step(512)
                self.assertGreaterEqual(len(found), 5)
                for dp in found[:5]:
                    segs = (dp["steps"] + 15) // 16
                    for seg in range(segs):
                        ok, _ = ec.verify_segment(spec131_dp, tbl_dp, pk, dp, seg, w.open_segment(dp["t"], seg))
                        self.assertTrue(ok, f"{backend} 131-bit segment {seg} failed verify_segment")

    def test_auto_replace_and_all_segments_verify(self):
        spec = ec.RoundSpec.load(str(ROOT / "rounds/r32.json"))
        table = ec.walk_table(spec)
        pk = "33" * 32

        for backend in self._backends():
            w = self._make_walker(backend, spec, table, pk, 16, itertools.count(0).__next__)
            try:
                found = []
                for _ in range(20):
                    found.extend(w.step(100))
                    if len(found) >= 10:
                        break
                self.assertGreaterEqual(len(found), 5, f"{backend} should find multiple DPs")
                seg_len = 1 << spec.v
                for dp in found[:5]:
                    segs = (dp["steps"] + seg_len - 1) // seg_len
                    for seg in range(segs):
                        opening = w.open_segment(dp["t"], seg)
                        ok, _ = ec.verify_segment(spec, table, pk, dp, seg, opening)
                        self.assertTrue(ok, f"{backend} segment {seg} failed verification")
            finally:
                if backend != "c":
                    w.close()

    def test_degenerate_rx_equals_x1_abandoned_and_telemetry_matches_reference(self):
        spec = ec.RoundSpec.load(str(ROOT / "rounds/r32.json"))
        table = ec.walk_table(spec)
        pk = "44" * 32
        rx, ry, cj, dj = table[0]
        const_table = [(rx, ry, cj, dj)] * len(table)

        for backend in self._backends():
            w = self._make_walker(backend, spec, const_table, pk, 2, itertools.count(0).__next__)
            try:
                if backend == "c":
                    w._walks[0].x_m = fw.U128.from_int(fw._to_mont(rx, spec.curve.p))
                    w._walks[0].y_m = fw.U128.from_int(fw._to_mont(ry, spec.curve.p))
                    w._walks[0].x_norm = fw.U128.from_int(rx)
                else:
                    st0 = w.get_walk_state(0)
                    w._set_slot_raw(0, st0["a"], st0["b"], rx, ry, st0["t"], track_checkpoint=False)
                w.step(1, auto_replace=False)
                self.assertEqual(w.abandoned, 1)
                self.assertEqual(w.get_walk_state(0)["active"], 0)
                # Matches ec.BatchWalker: both active slots in the batch count toward steps_done.
                self.assertEqual(w.steps_done, 2)
            finally:
                if backend != "c":
                    w.close()

    def test_validation_bounds_and_copy_and_t_reuse(self):
        spec = ec.RoundSpec.load(str(ROOT / "rounds/r32.json"))
        table = ec.walk_table(spec)
        pk = "55" * 32

        # Short table rejected
        with self.assertRaises(ValueError):
            fw.NativeCpuWalker(spec, table[:-1], pk, batch=1, rng_t=itertools.count(0).__next__)

        # max_events < batch rejected
        with self.assertRaises(ValueError):
            fw.NativeCpuWalker(spec, table, pk, batch=16, rng_t=itertools.count(0).__next__, max_events=8)

        # Duplicate walk identifier rejected
        with self.assertRaises(ValueError):
            fw.NativeCpuWalker(spec, table, pk, batch=2, rng_t=iter([7, 7]).__next__)

        # Out-of-range walk identifier rejected
        with self.assertRaises(ValueError):
            fw.NativeCpuWalker(spec, table, pk, batch=1, rng_t=iter([1 << 63]).__next__)

        # Negative num_steps rejected and copy disallowed
        w_cpu = fw.NativeCpuWalker(spec, table, pk, batch=1, rng_t=itertools.count(0).__next__)
        with self.assertRaises(ValueError):
            w_cpu.step(-1)
        with self.assertRaises(TypeError):
            copy.copy(w_cpu)

        # Directly-constructed composite-modulus spec rejected
        bad_curve = ec.Curve(p=15, a=1, b=1, n=13, gx=1, gy=1)
        bad_spec = ec.RoundSpec(
            round_id="bad", curve=bad_curve, qx=1, qy=1, bits=4, w=1, r=2,
            ticket_d=2, credit_unit_log2=1, spot_check_rate=1, epoch_seconds=1,
            quota_dps_per_epoch_base=1, prize_pool_usdc=0.0, max_walk_len_log2=3, v=1,
        )
        with self.assertRaises(ValueError):
            fw.NativeCpuWalker(bad_spec, [(1, 1, 1, 1), (2, 2, 1, 1)], pk, batch=1,
                               rng_t=itertools.count(0).__next__)

        # Out-of-range table coefficient rejected
        bad_table = list(table)
        rx0, ry0, cj0, dj0 = bad_table[0]
        bad_table[0] = (rx0, ry0, cj0 + spec.curve.n, dj0)
        with self.assertRaises(ValueError):
            fw.NativeCpuWalker(spec, bad_table, pk, batch=1, rng_t=itertools.count(0).__next__)

        # GPU bounds, copy, and close checks (Metal and/or CUDA)
        for backend in self._gpu_backends():
            # Oversized AoSoA word count (limbs * padded_walks > UINT32_MAX) rejected
            with self.assertRaises(ValueError):
                self._make_gpu_walker(backend, spec, table, pk, num_threads=1 << 25, batch_per_thread=33,
                                      rng_t=itertools.count(0).__next__)

            # Missing rng_t with init_walks=True rejected before creating context
            with self.assertRaises(TypeError):
                self._make_gpu_walker(backend, spec, table, pk, num_threads=1, batch_per_thread=1,
                                      rng_t=None, init_walks=True)

            # Oversized dimensions rejected
            with self.assertRaises(ValueError):
                self._make_gpu_walker(backend, spec, table, pk, num_threads=1 << 32, batch_per_thread=1,
                                      rng_t=itertools.count(0).__next__)

            w = self._make_gpu_walker(backend, spec, table, pk, num_threads=1, batch_per_thread=1,
                                      rng_t=itertools.count(0).__next__)
            with self.assertRaises(TypeError):
                copy.copy(w)
            w.close()
            self.assertIsNone(w._events)
            with self.assertRaises(RuntimeError):
                w.step(1)
            with self.assertRaises(RuntimeError):
                w.get_walk_state(0)

    def test_refill_exception_preserves_dp_and_recovers_slot(self):
        """If rng_t fails during refill after a DP (including across multiple chunks),
        all completed DPs are preserved and returned on the next successful step()."""
        spec = ec.RoundSpec.from_dict(self.vec["round"])
        table = ec.walk_table(spec)
        pk = self.vec["identity"]["pubkey"]
        expected_dp = self.vec["dp"]
        t_dp = expected_dp["t"]
        # Two-completion multi-chunk test (max_events=1 forces chunking):
        # walk t_dp completes & refills with t_dp+1, then t_dp+1 completes & raises on duplicate t_dp+1.
        ids = iter([t_dp, t_dp + 1, t_dp + 1, t_dp + 2])
        w = fw.NativeCpuWalker(spec, table, pk, batch=1, rng_t=ids.__next__, max_events=1)
        with self.assertRaises(ValueError):
            w.step(5000)
        recovered = w.step(5)
        self.assertGreaterEqual(len(recovered), 2)
        self.assertEqual(recovered[0]["t"], t_dp)
        self.assertEqual(recovered[0]["checkpoint_root"], expected_dp["checkpoint_root"])
        self.assertEqual(recovered[1]["t"], t_dp + 1)
        self.assertEqual(w.get_walk_state(0)["t"], t_dp + 2)

    def test_gpu_event_overflow_raises_and_invalidates_walker(self):
        gpu_backends = self._gpu_backends()
        if not gpu_backends:
            self.skipTest("No GPU device (Metal or CUDA) available")
        spec = ec.RoundSpec.load(str(ROOT / "rounds/r32.json"))
        table = ec.walk_table(spec)
        pk = "66" * 32
        for backend in gpu_backends:
            # max_events=1 with 8 walks stepping past 2^v guarantees >1 checkpoint event -> overflow
            with self._make_gpu_walker(backend, spec, table, pk, num_threads=1, batch_per_thread=8,
                                       rng_t=itertools.count(0).__next__, max_events=1) as w:
                with self.assertRaises(RuntimeError):
                    w.step(1 << spec.v)
                # Walker MUST be invalidated after overflow so corrupted chains cannot be used.
                self.assertIsNone(w.ctx)
                with self.assertRaises(RuntimeError):
                    w.step(1)

    def test_127bit_4x32_divsteps5_and_uninitialized_slot(self):
        """127-bit prime in the 4x32 kernel (exercises p_bits >= 118 -> divsteps30_5limb
        path on CUDA) plus init_walks=False zeroed-slot check."""
        gpu_backends = self._gpu_backends()
        if not gpu_backends:
            self.skipTest("No GPU device (Metal or CUDA) available")
        p127 = (1 << 127) - 9421
        c127 = ec.Curve(
            p=p127, a=0, b=3,
            n=170141183460469231719510334215504014953,
            gx=1, gy=170141183460469231731687303715884096305,
        )
        spec127 = ec.RoundSpec(
            round_id="eccp127-test", curve=c127,
            qx=138500491514363326408723847371840323693,
            qy=50073703425686746919235429336557917691,
            bits=127, w=32, r=32, ticket_d=33, credit_unit_log2=32,
            spot_check_rate=32, epoch_seconds=3600, quota_dps_per_epoch_base=2048,
            prize_pool_usdc=0.0, max_walk_len_log2=35, v=20,
        )
        spec127.validate()
        table = ec.walk_table(spec127)
        pk = "77" * 32
        B, STEPS = 12, 80
        py_w = ec.BatchWalker(spec127, table, pk, batch=B, rng_t=itertools.count(0).__next__)
        for _ in range(STEPS):
            py_w.step()

        for backend in gpu_backends:
            with self._make_gpu_walker(backend, spec127, table, pk, num_threads=4, batch_per_thread=3,
                                       rng_t=itertools.count(0).__next__) as w:
                self.assertEqual(w.limbs, 4)
                w.step(STEPS)
                for i in range(B):
                    px, py, pa, pb, pt, psteps = py_w.walks[i]
                    st = w.get_walk_state(i)
                    self.assertEqual(
                        (st["x_norm"], st["y_norm"], st["a"], st["b"], st["t"], st["steps"]),
                        (px, py, pa, pb, pt, psteps),
                        f"{backend} 127-bit mismatch on walk {i}",
                    )

            # Uninitialized slot (init_walks=False) must return clean zeroed state.
            with self._make_gpu_walker(backend, spec127, table, pk, num_threads=2, batch_per_thread=2,
                                       rng_t=None, init_walks=False) as w:
                st = w.get_walk_state(0)
                self.assertEqual(
                    (st["x_norm"], st["y_norm"], st["a"], st["b"], st["t"], st["steps"], st["active"]),
                    (0, 0, 0, 0, 0, 0, 0),
                )

    def test_gpu_large_batch_multiblock_and_global_pref(self):
        """Exercise B=33 (use_reg_active=false, global d_pref fallback on CUDA) and
        num_threads=129 (multi-block) for both 4x32 and 5x28 kernels."""
        gpu_backends = self._gpu_backends()
        if not gpu_backends:
            self.skipTest("No GPU device (Metal or CUDA) available")

        spec97 = ec.RoundSpec.load(str(ROOT / "rounds/eccp97.json"))
        tbl97 = ec.walk_table(spec97)
        c131 = ec.Curve(
            p=1775747355316798319037564644570581702369,
            a=0, b=22,
            n=1775747355316798319049390984854222591521,
            gx=1394758766049773161656590864642363472636,
            gy=791016259533951101858150920176513332456,
        )
        spec131 = ec.RoundSpec(
            round_id="eccp131-multiblock", curve=c131,
            qx=557043987402953225629657222152526351658,
            qy=1724629916988297244115143559701219897914,
            bits=131, w=32, r=32, ticket_d=33, credit_unit_log2=32,
            spot_check_rate=32, epoch_seconds=3600, quota_dps_per_epoch_base=2048,
            prize_pool_usdc=0.0, max_walk_len_log2=35, v=20,
        )
        tbl131 = ec.walk_table(spec131)
        pk = "88" * 32

        # 1) B=33, num_threads=129 (4257 walks > 1 block, B > 32 -> global d_pref & active_buf)
        # Step 4 times and spot-check threads in block 0 (0, 31, 127) and block 1 (128) across batches.
        T, B, STEPS = 129, 33, 4
        check_indices = [0, 127, 128, 32 * T + 0, 32 * T + 128]
        for label, spec, table, expected_limbs in (
            ("4x32", spec97, tbl97, 4),
            ("5x28", spec131, tbl131, 5),
        ):
            # Reference single-walk replay for the sampled indices
            ref = {}
            for idx in check_indices:
                pw = ec.BatchWalker(spec, table, pk, batch=1, rng_t=iter([idx]).__next__)
                for _ in range(STEPS):
                    pw.step()
                ref[idx] = pw.walks[0]

            for backend in gpu_backends:
                with self._make_gpu_walker(backend, spec, table, pk, num_threads=T, batch_per_thread=B,
                                           rng_t=itertools.count(0).__next__) as w:
                    self.assertEqual(w.limbs, expected_limbs)
                    w.step(STEPS)
                    for idx in check_indices:
                        px, py, pa, pb, pt, psteps = ref[idx]
                        st = w.get_walk_state(idx)
                        self.assertEqual(
                            (st["x_norm"], st["y_norm"], st["a"], st["b"], st["t"], st["steps"]),
                            (px, py, pa, pb, pt, psteps),
                            f"{backend} {label} B=33/T=129 mismatch at slot {idx}",
                        )

    def test_gpu_default_max_events_scales_with_total_walks(self):
        """Default max_events must be >= 2 * total_walks so synchronized checkpoints
        cannot overflow and step(k) does not degrade to 1-step dispatches."""
        gpu_backends = self._gpu_backends()
        if not gpu_backends:
            self.skipTest("No GPU device (Metal or CUDA) available")
        spec = ec.RoundSpec.load(str(ROOT / "rounds/r32.json"))
        table = ec.walk_table(spec)
        pk = "99" * 32
        for backend in gpu_backends:
            with self._make_gpu_walker(backend, spec, table, pk, num_threads=128, batch_per_thread=8,
                                       rng_t=itertools.count(0).__next__) as w:
                self.assertGreaterEqual(w.max_events, 2 * w.total_walks)
                # Step past the first synchronized checkpoint (2^v) without overflow
                w.step(1 << spec.v)
                self.assertIsNotNone(w.ctx)
                self.assertGreater(w.steps_done, 0)
            # Large walk count (> 262144/2) must scale default max_events to 2 * total_walks
            with self._make_gpu_walker(backend, spec, table, pk, num_threads=16384, batch_per_thread=16,
                                       rng_t=None, init_walks=False) as w_big:
                self.assertEqual(w_big.max_events, 2 * w_big.total_walks)

    def test_cuda_c_abi_rejects_malformed_params_and_slots(self):
        """Direct C ABI must reject bad n0inv32 upper bits (5x28), noncanonical residues,
        zero Montgomery constants, and out-of-range slot inputs."""
        if not self.has_cuda:
            self.skipTest("CUDA device not available")
        import ctypes
        lib = fw.load_cuda_lib()
        c131 = ec.Curve(
            p=1775747355316798319037564644570581702369, a=0, b=22,
            n=1775747355316798319049390984854222591521,
            gx=1394758766049773161656590864642363472636,
            gy=791016259533951101858150920176513332456,
        )
        spec131 = ec.RoundSpec(
            round_id="eccp131-abi", curve=c131,
            qx=557043987402953225629657222152526351658,
            qy=1724629916988297244115143559701219897914,
            bits=131, w=32, r=32, ticket_d=33, credit_unit_log2=32,
            spot_check_rate=32, epoch_seconds=3600, quota_dps_per_epoch_base=2048,
            prize_pool_usdc=0.0, max_walk_len_log2=35, v=20,
        )
        tbl131 = ec.walk_table(spec131)
        pk = "aa" * 32
        with fw.NativeCudaWalker(spec131, tbl131, pk, num_threads=1, batch_per_thread=1,
                                 rng_t=None, init_walks=False) as w:
            # 1) Flip upper nibble bits 28..31 of n0inv32 in 5x28 mode -> must reject
            for bit in (28, 29, 30, 31):
                bad_p = fw.CudaCurveParams.from_buffer_copy(w.params)
                bad_p.n0inv32 ^= (1 << bit)
                self.assertIsNone(lib.rhonet_cuda_create(ctypes.byref(bad_p), w.table_arr, len(tbl131)))

            # 2) Zero one_m -> must reject
            bad_p = fw.CudaCurveParams.from_buffer_copy(w.params)
            bad_p.one_m = fw.U192.from_int_28(0)
            self.assertIsNone(lib.rhonet_cuda_create(ctypes.byref(bad_p), w.table_arr, len(tbl131)))

            # 3) Noncanonical table entry (rx_m == p) -> must reject
            bad_tbl = (fw.TableEntryWire * len(tbl131)).from_buffer_copy(w.table_arr)
            bad_tbl[0].rx_m = fw.U192.from_int_28(c131.p)
            self.assertIsNone(lib.rhonet_cuda_create(ctypes.byref(w.params), bad_tbl, len(tbl131)))

            # 4) set_slot rejects x_m >= p, a >= n, active > 1, and active with steps >= max_len
            zero = fw.U192.from_int_28(0)
            p_val = fw.U192.from_int_28(c131.p)
            n_val = fw.U192.from_int_28(c131.n)
            self.assertEqual(lib.rhonet_cuda_set_slot(
                w.ctx, 0, ctypes.byref(p_val), ctypes.byref(zero), ctypes.byref(zero), ctypes.byref(zero),
                0, 0, 1, 0), -1)
            self.assertEqual(lib.rhonet_cuda_set_slot(
                w.ctx, 0, ctypes.byref(zero), ctypes.byref(zero), ctypes.byref(n_val), ctypes.byref(zero),
                0, 0, 1, 0), -1)
            self.assertEqual(lib.rhonet_cuda_set_slot(
                w.ctx, 0, ctypes.byref(zero), ctypes.byref(zero), ctypes.byref(zero), ctypes.byref(zero),
                0, 0, 2, 0), -1)
            self.assertEqual(lib.rhonet_cuda_set_slot(
                w.ctx, 0, ctypes.byref(zero), ctypes.byref(zero), ctypes.byref(zero), ctypes.byref(zero),
                0, w.params.max_len, 1, 0), -1)


if __name__ == "__main__":
    unittest.main()
