"""Standalone conformance and edge-case tests for native C and Metal walkers."""
import copy
import itertools
import json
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
        with open(ROOT / "spec/vectors.json") as f:
            cls.vec = json.load(f)

    def _backends(self):
        return ("c", "metal") if self.has_metal else ("c",)

    def _make_walker(self, backend, spec, table, pk, batch, rng_t, **kw):
        if backend == "c":
            return fw.NativeCpuWalker(spec, table, pk, batch=batch, rng_t=rng_t, **kw)
        return fw.NativeMetalWalker(spec, table, pk, num_threads=1, batch_per_thread=batch,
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
                    got_y = st["y_norm"] if backend == "metal" else (st["y_m"] * R_inv) % spec.curve.p
                    self.assertEqual(
                        [st["a"], st["b"], st["x_norm"], got_y],
                        trace["states"][step_idx + 1],
                        f"{backend} trace mismatch at step {step_idx + 1}",
                    )
            finally:
                if backend == "metal":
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
                if backend == "metal":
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
                w = fw.NativeMetalWalker(spec, table, pk, num_threads=11, batch_per_thread=3,
                                         rng_t=itertools.count(0).__next__)
            try:
                w.step(STEPS)
                for i in range(B):
                    px, py, pa, pb, pt, psteps = py_w.walks[i]
                    st = w.get_walk_state(i)
                    gy = st["y_norm"] if backend == "metal" else (st["y_m"] * R_inv) % spec.curve.p
                    self.assertEqual(
                        (st["x_norm"], gy, st["a"], st["b"], st["t"], st["steps"]),
                        (px, py, pa, pb, pt, psteps),
                    )
            finally:
                if backend == "metal":
                    w.close()

    def test_eccp131_metal_bit_exact(self):
        if not self.has_metal:
            self.skipTest("Metal device not available")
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
        # 11 threads x 3 walks = 33 crosses from AoSoA tile 0 into tile 1
        with fw.NativeMetalWalker(spec131, table, pk, num_threads=11, batch_per_thread=3,
                                  rng_t=itertools.count(0).__next__) as w:
            self.assertEqual(w.limbs, 5)
            w.step(STEPS)
            for i in range(B):
                px, py, pa, pb, pt, psteps = py_w.walks[i]
                st = w.get_walk_state(i)
                self.assertEqual(
                    (st["x_norm"], st["y_norm"], st["a"], st["b"], st["t"], st["steps"]),
                    (px, py, pa, pb, pt, psteps),
                )

        # Also verify end-to-end 131-bit DPs, checkpoints, and ec.verify_segment
        spec131_dp = ec.RoundSpec(
            round_id="eccp131-dp-test", curve=c131,
            qx=557043987402953225629657222152526351658,
            qy=1724629916988297244115143559701219897914,
            bits=131, w=8, r=32, ticket_d=9, credit_unit_log2=8,
            spot_check_rate=32, epoch_seconds=3600, quota_dps_per_epoch_base=2048,
            prize_pool_usdc=0.0, max_walk_len_log2=11, v=4,
        )
        tbl_dp = ec.walk_table(spec131_dp)
        with fw.NativeMetalWalker(spec131_dp, tbl_dp, pk, num_threads=2, batch_per_thread=8,
                                  rng_t=itertools.count(0).__next__) as w:
            found = w.step(512)
            self.assertGreaterEqual(len(found), 5)
            for dp in found[:5]:
                segs = (dp["steps"] + 15) // 16
                for seg in range(segs):
                    ok, _ = ec.verify_segment(spec131_dp, tbl_dp, pk, dp, seg, w.open_segment(dp["t"], seg))
                    self.assertTrue(ok, f"131-bit segment {seg} failed verify_segment")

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
                if backend == "metal":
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
                if backend == "metal":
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

        # Oversized AoSoA word count (limbs * padded_walks > UINT32_MAX) rejected
        if self.has_metal:
            with self.assertRaises(ValueError):
                fw.NativeMetalWalker(spec, table, pk, num_threads=1 << 25, batch_per_thread=33,
                                     rng_t=itertools.count(0).__next__)

        if self.has_metal:
            # Missing rng_t with init_walks=True rejected before creating context
            with self.assertRaises(TypeError):
                fw.NativeMetalWalker(spec, table, pk, num_threads=1, batch_per_thread=1,
                                     rng_t=None, init_walks=True)

            # Oversized dimensions rejected
            with self.assertRaises(ValueError):
                fw.NativeMetalWalker(spec, table, pk, num_threads=1 << 32, batch_per_thread=1,
                                     rng_t=itertools.count(0).__next__)

            w = fw.NativeMetalWalker(spec, table, pk, num_threads=1, batch_per_thread=1,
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

    def test_metal_event_overflow_raises_and_invalidates_walker(self):
        if not self.has_metal:
            self.skipTest("Metal device not available")
        spec = ec.RoundSpec.load(str(ROOT / "rounds/r32.json"))
        table = ec.walk_table(spec)
        pk = "66" * 32
        # max_events=1 with 8 walks stepping past 2^v guarantees >1 checkpoint event -> overflow
        with fw.NativeMetalWalker(spec, table, pk, num_threads=1, batch_per_thread=8,
                                  rng_t=itertools.count(0).__next__, max_events=1) as w:
            with self.assertRaises(RuntimeError):
                w.step(1 << spec.v)
            # Walker MUST be invalidated after overflow so corrupted chains cannot be used.
            self.assertIsNone(w.ctx)
            with self.assertRaises(RuntimeError):
                w.step(1)


if __name__ == "__main__":
    unittest.main()
