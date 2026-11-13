"""detect/motion_rubric.py: the track is the one detect.motion_labels builds, the answer parser, and the row phase keeps shown rows off the label grid (no data needed)."""
import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("IQ1M_DATA", str(REPO))        # iq1m_paths needs an existing root; nothing is read

import numpy as np  # noqa: E402

from detect import motion_labels as ML  # noqa: E402
from detect import motion_rubric as MR  # noqa: E402


def scene():
    """A walker (x = 1.0 m/s) and a stander in 13 rows 0.2 s apart; row 0 first. Boxes in the world frame = sensor frame (identity pose)."""
    boxes, world = {}, {}
    for r in range(13):
        w = [(2.0 + 0.2 * r, 0.0), (6.0, 3.0)]
        boxes[r] = [{"group": "vru", "x": x, "y": y, "src_cls": "pedestrian"} for x, y in w]
        world[r] = {"vru": np.array(w)}
    return boxes, world


class TrackTests(unittest.TestCase):
    def test_track_is_motion_labels_chain(self):
        boxes, world = scene()
        valid = np.ones(13, bool)
        cfg = {"motion": {"window_rows": 5, "gate_m": {"vru": 0.8, "vehicle": 3.0}}}
        ts = np.arange(13) * 0.2
        tr = MR.track_of(6, 0, boxes, world, valid, 0.8)
        t, xy = ML.chain((world[6]["vru"][0, 0], world[6]["vru"][0, 1]), 6, "vru", {r: {"vru": world[r]["vru"]} for r in world}, ts, valid, cfg)
        np.testing.assert_allclose(np.array([p for _, _, p in tr]), xy)
        self.assertEqual(len(tr), 11)
        self.assertAlmostEqual(ML.speed_of(np.array([ts[r] for r, _, _ in tr]), np.array([p for _, _, p in tr])), 1.0, places=6)

    def test_track_stays_on_the_stander(self):
        boxes, world = scene()
        tr = MR.track_of(6, 1, boxes, world, np.ones(13, bool), 0.8)
        self.assertTrue(all(k == 1 for _, k, _ in tr))

    def test_track_stops_at_invalid_pose(self):
        boxes, world = scene()
        valid = np.ones(13, bool)
        valid[8] = False
        rows = [r for r, _, _ in MR.track_of(6, 0, boxes, world, valid, 0.8)]
        self.assertEqual(rows, [1, 2, 3, 4, 5, 6, 7])


class SheetTests(unittest.TestCase):
    def test_shown_rows_are_off_the_label_grid(self):
        # v3.1 label rows are every 4th row (rows % 4 == 0); rows with PHASE keep t-5, t, t+5 off it
        for t in range(MR.PHASE, 200, 4):
            self.assertTrue(all(r % 4 != 0 for r in (t - MR.HALF, t, t + MR.HALF)))

    def test_parse_answer(self):
        self.assertEqual(MR.parse_answer('{"answer": "Moving", "displacement_m": 2.0, "reason": "x"}')["answer"], "moving")
        self.assertEqual(MR.parse_answer('Sure: {"answer": "maybe"}')["answer"], "?")
        self.assertEqual(MR.parse_answer("no json")["answer"], "?")

    def test_prompt_has_no_automatic_speed(self):
        low = MR.PILOT_PROMPT.lower()
        for w in ("doppler", "radar", "speed"):
            self.assertNotIn(w, low)

    def test_categories_have_unique_ids_and_known_answers(self):
        ids = [c[0] for c in MR.CATEGORIES]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue({c[2] for c in MR.CATEGORIES} <= {"moving", "stopped", "unsure", "ignore"})


if __name__ == "__main__":
    unittest.main()
