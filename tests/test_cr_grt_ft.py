"""explore/robust_ft/cr_grt_ft.py: the draw mapping, the pre-registered reading rule and the det-path routing (no data, no GPU)."""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from explore.robust_ft import cr_grt_ft as FT  # noqa: E402


class Draws(unittest.TestCase):
    def test_inputs(self):
        self.assertEqual(FT.draw_inputs(None, -1), {"camera": "clean", "radar": "clean", "keep_cam": 1.0, "keep_rad": 1.0})
        self.assertEqual(FT.draw_inputs("rain_s2", 0), {"camera": "rain_s2", "radar": "rain_s2", "keep_cam": 0.0, "keep_rad": 1.0})
        self.assertEqual(FT.draw_inputs("snow_s1", 1), {"camera": "snow_s1", "radar": "snow_s1", "keep_cam": 1.0, "keep_rad": 0.0})

    def test_schedule_is_v5r(self):
        from sbev.v5r import assign, schedule
        order, clean, drop, a = FT.draws(1000)
        c2, d2 = schedule(len(order), 2, 0)
        self.assertTrue(np.array_equal(clean, c2) and np.array_equal(drop, d2) and np.array_equal(a, assign(1000, 0)))
        self.assertEqual(len(order), FT.STEPS * 40)
        self.assertAlmostEqual(clean.mean(), 0.25, delta=0.01)
        self.assertEqual(set(np.unique(drop)), {-1, 0, 1})

    def test_dataset_spec_and_resume_offset(self):
        FtSet = FT.ft_dataset()
        order, clean, drop, a = FT.draws(50)
        items = [("outdoor/x", r, {}) for r in range(50)]
        full, res = FtSet(items, order, clean, drop, a), FtSet(items, order, clean, drop, a, offset=400)
        self.assertEqual(len(full) - len(res), 400)
        for j in (0, 7, 123):
            self.assertEqual(res.spec(j), full.spec(j + 400))
        g = next(k for k in range(len(order)) if not clean[k])
        self.assertEqual(full.spec(g)[1]["radar"], ("rain_s1", "rain_s2", "snow_s1", "snow_s2")[a[order[g]]])


class Reading(unittest.TestCase):
    def test_rule(self):
        self.assertEqual(FT.read_row({"diff": 0.1, "ci": [0.05, 0.15]}, 0.60, 0.62), "recovered")
        self.assertEqual(FT.read_row({"diff": 0.1, "ci": [0.05, 0.15]}, 0.50, 0.62), "partial")
        self.assertEqual(FT.read_row({"diff": 0.02, "ci": [-0.01, 0.05]}, 0.70, 0.62), "not recovered")
        self.assertEqual(FT.read_row({"diff": -0.1, "ci": [-0.15, -0.05]}, 0.40, 0.62), "not recovered")
        self.assertEqual(FT.verdict(["recovered", "recovered"]), "recovered")
        self.assertEqual(FT.verdict(["not recovered", "not recovered"]), "not recovered")
        self.assertEqual(FT.verdict(["recovered", "not recovered"]), "partial")
        self.assertEqual(FT.verdict(["partial", "partial"]), "partial")

    def test_rows(self):
        rows = [r for _, r in FT.score_rows()]
        self.assertIn("rain_s3_rc", rows)
        self.assertNotIn("clean_rc", rows)
        self.assertEqual(len(rows), 16 * 2 + 5 + 2)


class Routing(unittest.TestCase):
    def test_only_this_column_moves(self):
        import sbev.forward_v5 as FV
        formal = FV.det_path
        try:
            FT.route_det_paths()
            FT.route_det_paths()
            self.assertEqual(FV.det_path("cr_grt", 0, "clean", "outdoor/fifth"), formal("cr_grt", 0, "clean", "outdoor/fifth"))
            p = FV.det_path(FT.COLUMN, 0, "clean", "outdoor/fifth")
            self.assertEqual(p, FT.exp_root() / "det" / FT.COLUMN / "clean" / "outdoor/fifth" / "det.npz")
            self.assertIn("explore", p.parts)
        finally:
            FV.det_path = formal


if __name__ == "__main__":
    unittest.main()
