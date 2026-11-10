"""Amendment A: the strata constants are pinned, and the motion-label logic (chain, speed, label) behaves on synthetic tracks."""
import hashlib
import unittest
from pathlib import Path

import numpy as np
import yaml

from detect import motion_labels as M

REPO = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((REPO / "configs/v4_strata.yaml").read_text())


def boxes_for(rows, per_row):
    return {r: {"vru": np.array(per_row(r))} for r in rows}


class StrataPinTest(unittest.TestCase):
    def test_config_hash_is_the_registered_one(self):
        self.assertEqual(hashlib.sha256((REPO / "configs/v4_strata.yaml").read_bytes()).hexdigest(), M.REGISTERED_SHA256)
        self.assertEqual(M.strata_config()[1], M.REGISTERED_SHA256)

    def test_registered_hash_is_in_the_amendment(self):
        self.assertIn(M.REGISTERED_SHA256, (REPO / "docs/designs/v4-amendment-strata.md").read_text())


class MotionTest(unittest.TestCase):
    ts = np.arange(40) * 0.2
    valid = np.ones(40, bool)

    def run_track(self, vx, row=20, rows=range(40), noise=None):
        b = boxes_for(rows, lambda r: [[vx * self.ts[r], 0.0]])
        t, xy = M.chain((vx * self.ts[row], 0.0), row, "vru", b, self.ts, self.valid, CFG)
        return t, xy

    def test_walker_is_moving(self):
        t, xy = self.run_track(1.3)
        self.assertEqual(len(t), 11)
        self.assertAlmostEqual(M.speed_of(t, xy), 1.3, places=6)
        self.assertEqual(M.label_of(M.speed_of(t, xy), len(t), CFG), "moving")

    def test_standing_is_stopped_only_with_nine_samples(self):
        t, xy = self.run_track(0.0)
        self.assertEqual(M.label_of(M.speed_of(t, xy), len(t), CFG), "stopped")
        self.assertEqual(M.label_of(0.0, 8, CFG), "unknown")        # 7-8 samples: not enough to call stopped
        self.assertEqual(M.label_of(0.0, 9, CFG), "stopped")

    def test_in_between_speed_and_short_track_are_unknown(self):
        self.assertEqual(M.label_of(0.45, 11, CFG), "unknown")
        self.assertEqual(M.label_of(1.3, 6, CFG), "unknown")
        self.assertEqual(M.label_of(1.3, 7, CFG), "moving")

    def test_gap_breaks_the_track(self):
        t, _ = self.run_track(1.0, rows=[r for r in range(40) if r != 22])       # no box at row 22: forward chain stops at 21
        self.assertEqual(len(t), 7)     # backward 5 (rows 15-19) + the box + row 21

    def test_gate_rejects_a_jump(self):
        b = boxes_for(range(40), lambda r: [[0.0, 0.0]] if r < 23 else [[5.0, 0.0]])
        t, _ = M.chain((0.0, 0.0), 20, "vru", b, self.ts, self.valid, CFG)
        self.assertEqual(t.max(), self.ts[22])

    def test_invalid_pose_stops_the_chain(self):
        v = self.valid.copy()
        v[18] = False
        b = boxes_for(range(40), lambda r: [[0.0, 0.0]])
        t, _ = M.chain((0.0, 0.0), 20, "vru", b, self.ts, v, CFG)
        self.assertEqual(t.min(), self.ts[19])

    def test_single_sample_has_no_speed(self):
        self.assertTrue(np.isnan(M.speed_of(np.array([0.0]), np.zeros((1, 2)))))

    def test_world_transform(self):
        x, y = M.to_world(1.0, 0.0, (10.0, 5.0, np.pi / 2))
        self.assertAlmostEqual(x, 10.0)
        self.assertAlmostEqual(y, 6.0)


if __name__ == "__main__":
    unittest.main()
