"""Standalone conformance and edge-case tests for native C and Metal walkers."""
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


def _ensure_built():
    ext = "dylib" if sys.platform == "darwin" else "so"
    if not (ROOT / "native" / f"librhonet_cpu.{ext}").exists():
        subprocess.run(["make", "-C", str(ROOT / "native")], check=True)


def _metal_available():
    if sys.platform != "darwin":
        return False
    try:
        spec = ec.RoundSpec.load(str(ROOT / "rounds/r32.json"))
        table = ec.walk_table(spec)
        w = fw.NativeMetalWalker(spec, table, "00" * 32, num_threads=1, batch_per_thread=1,
                                 rng_t=itertools.count(0).__next__)
        w.close()
        return True
    except Exception:
        return False


class NativeWalkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_built()
        cls.has_metal = _metal_available()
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
                    w.walks[0].active = 1
                    w.step(1, auto_replace=False)
                    st = w.walks[0]
                    got_y = (st.y_m.to_int() * R_inv) % spec.curve.p
                    self.assertEqual(
                        [st.a.to_int(), st.b.to_int(), st.x_norm.to_int(), got_y],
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

    def test_eccp97_bit_exact(self):
        spec = ec.RoundSpec.load(str(ROOT / "rounds/eccp97.json"))
        table = ec.walk_table(spec)
        pk = "11" * 32
        B, STEPS = 32, 300
        R_inv = pow(1 << 128, -1, spec.curve.p)

        py_w = ec.BatchWalker(spec, table, pk, batch=B, rng_t=itertools.count(0).__next__)
        for _ in range(STEPS):
            py_w.step()

        for backend in self._backends():
            if backend == "c":
                w = fw.NativeCpuWalker(spec, table, pk, batch=B, rng_t=itertools.count(0).__next__)
            else:
                w = fw.NativeMetalWalker(spec, table, pk, num_threads=4, batch_per_thread=8,
                                         rng_t=itertools.count(0).__next__)
            try:
                w.step(STEPS)
                for i in range(B):
                    px, py, pa, pb, pt, psteps = py_w.walks[i]
                    st = w.walks[i]
                    gy = (st.y_m.to_int() * R_inv) % spec.curve.p
                    self.assertEqual(
                        (st.x_norm.to_int(), gy, st.a.to_int(), st.b.to_int(), st.t, st.steps),
                        (px, py, pa, pb, pt, psteps),
                    )
            finally:
                if backend == "metal":
                    w.close()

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

    def test_degenerate_rx_equals_x1_abandoned(self):
        spec = ec.RoundSpec.load(str(ROOT / "rounds/r32.json"))
        table = ec.walk_table(spec)
        pk = "44" * 32
        # Find a table entry R_j whose branch_index(R_j.x) == j, or construct state with x == R_j.x
        # Pick any j and set a walk's x to R_j.x; find one where branch_index(R_j.x) == j
        # If none, we can pick a custom 1-entry table or check all 32 entries.
        # Even simpler: check if we find one, or make a minimal table of identical R_0.
        rx, ry, cj, dj = table[0]
        const_table = [(rx, ry, cj, dj)] * len(table)

        for backend in self._backends():
            w = self._make_walker(backend, spec, const_table, pk, 2, itertools.count(0).__next__)
            try:
                # Force slot 0 to have x = rx, y = ry (so Rx == x1 -> degenerate -> abandoned)
                w.walks[0].x_m = fw.U128.from_int(fw._to_mont(rx, spec.curve.p))
                w.walks[0].y_m = fw.U128.from_int(fw._to_mont(ry, spec.curve.p))
                w.walks[0].x_norm = fw.U128.from_int(rx)
                w.step(1, auto_replace=False)
                self.assertEqual(w.abandoned, 1)
                self.assertEqual(w.walks[0].active, 0)
            finally:
                if backend == "metal":
                    w.close()

    def test_parameter_validation_and_close_safety(self):
        spec = ec.RoundSpec.load(str(ROOT / "rounds/r32.json"))
        table = ec.walk_table(spec)
        pk = "55" * 32

        with self.assertRaises(ValueError):
            fw.NativeCpuWalker(spec, table, pk, batch=16, rng_t=itertools.count(0).__next__, max_events=8)

        if self.has_metal:
            w = fw.NativeMetalWalker(spec, table, pk, num_threads=1, batch_per_thread=1,
                                     rng_t=itertools.count(0).__next__)
            w.close()
            self.assertIsNone(w.walks)
            self.assertIsNone(w.events)
            with self.assertRaises(RuntimeError):
                w.step(1)
            with self.assertRaises(RuntimeError):
                w.set_slot(0, 1, 1, spec.curve.gx, spec.curve.gy, 0)

    def test_metal_event_overflow_raises(self):
        if not self.has_metal:
            self.skipTest("Metal not available")
        spec = ec.RoundSpec.load(str(ROOT / "rounds/r32.json"))
        table = ec.walk_table(spec)
        pk = "66" * 32
        # max_events=1 with 8 walks stepping past 2^v guarantees >1 checkpoint event -> overflow
        with fw.NativeMetalWalker(spec, table, pk, num_threads=1, batch_per_thread=8,
                                  rng_t=itertools.count(0).__next__, max_events=1) as w:
            with self.assertRaises(RuntimeError):
                w.step(1 << spec.v)


if __name__ == "__main__":
    unittest.main()
