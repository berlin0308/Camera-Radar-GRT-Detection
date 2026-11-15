"""Real capture batch A labels (realworld/det_stage.py, det_views.py, det_second.py, det_claude.py): the pure rules and the page template."""
import math
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from realworld import det_second as D2
from realworld import det_stage as DS

REPO = Path(__file__).resolve().parents[1]


class Config(unittest.TestCase):
    def test_approved_constants(self):
        rw = yaml.safe_load(open(REPO / "configs/det_protocol_rw.yaml"))
        self.assertEqual((rw["version"], rw["batch"]), ("det-gt-rw-A-v1", "A"))
        self.assertEqual(rw["claude"]["cap_usd"], 25.0)                                # D6
        self.assertEqual((rw["gpu"]["stop_h"], rw["gpu"]["compute_cap"], rw["gpu"]["ledger"]), (1.0, "8.6", "rwdet"))
        self.assertEqual((rw["second_rater"]["gold_per_page"], rw["second_rater"]["gold_min_correct"]), (10, 9))   # D2
        self.assertEqual(rw["second_rater"]["scope"], "all_items")                     # D1
        self.assertTrue(rw["rows"]["exclude_static"])                                  # D8
        self.assertEqual(sum(rw["pilot"]["per_condition"].values()), rw["pilot"]["n"])


class Brightness(unittest.TestCase):
    def test_gamma(self):
        self.assertEqual(DS.gamma_for(100.0), 1.0)
        self.assertEqual(DS.gamma_for(60.0), 1.0)
        self.assertEqual(DS.gamma_for(float("nan")), 1.0)
        g = DS.gamma_for(15.4)
        self.assertAlmostEqual(255 * (15.4 / 255) ** g, 90.0, places=6)
        img = np.full((4, 4, 3), 15, np.uint8)
        self.assertEqual(DS.apply_gamma(img, 1.0) is img, True)
        self.assertGreater(int(DS.apply_gamma(img, g)[0, 0, 0]), 80)


class LabelRows(unittest.TestCase):
    def test_rules(self):
        rows = np.array([0, 4, 8, 12, 16])
        lts = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        scans = np.array([0.0, 1.0, 2.0005, 3.5, 4.0, 5.0])        # row 8 within 1 ms; row 12 has no scan within 1 ms
        keep = np.array([True, True, True, True, False])
        static = np.array([False, True, False, False, False])
        out = DS.label_rows(rows, lts, lts, scans, keep, static, set(), 1e-3)
        self.assertEqual(out.tolist(), [0, 8])
        out = DS.label_rows(rows, lts, lts, scans, keep, static, {0.0}, 1e-3)    # sparse scan dropped
        self.assertEqual(out.tolist(), [8])
        out = DS.label_rows(rows, lts, lts, scans, keep, static, set(), 1e-3, covered_ts=np.array([2.0005]))
        self.assertEqual(out.tolist(), [8])


class Pages(unittest.TestCase):
    def test_make_pages(self):
        items = [f"{i:06x}" for i in range(1000)]
        pages = D2.make_pages(items, 450, 10, 61)
        self.assertEqual([len(p["ids"]) for p in pages], [440, 440, 120])
        self.assertEqual(sorted(i for p in pages for i in p["ids"]), items)
        self.assertEqual(pages, D2.make_pages(items, 450, 10, 61))

    def test_gate(self):
        gold = {f"g{i}": "pedestrian" for i in range(10)}
        ans = dict(gold)
        self.assertTrue(D2.gate(ans, gold, 9)["pass"])
        ans["g0"] = "unclear"
        self.assertTrue(D2.gate(ans, gold, 9)["pass"])
        ans["g1"] = "other"
        r = D2.gate(ans, gold, 9)
        self.assertEqual((r["correct"], r["pass"]), (8, False))
        self.assertFalse(D2.gate({}, {}, 9)["pass"])

    def test_draw_gold_mix(self):
        pool = {f"p{i}": "pedestrian" for i in range(20)} | {f"v{i}": "vehicle" for i in range(20)}
        g = D2.draw_gold(pool, 10, np.random.default_rng(0))
        self.assertEqual(len(set(g)), 10)
        self.assertEqual(sum(pool[x] == "pedestrian" for x in g), 6)
        with self.assertRaises(AssertionError):
            D2.draw_gold({"p": "pedestrian"}, 2, np.random.default_rng(0))

    def test_fresh_ids(self):
        taken = {"000001"}
        ids = D2.fresh_ids(np.random.default_rng(0), 50, taken)
        self.assertEqual(len(set(ids)), 50)
        self.assertNotIn("000001", ids)

    def test_draw_pilot_stratified(self):
        key = {}
        k = 0
        for trace, cond in (("t/day", "day_dusk"), ("t/night", "night")):
            for src in ("openbox", "voxelnext"):
                for r in (5.0, 15.0):
                    for _ in range(30):
                        key[f"{k:06x}"] = {"trace": trace, "source": src, "range": r}
                        k += 1
        cond = {"t/day": "day_dusk", "t/night": "night"}
        ids = D2.draw_pilot(key, cond, set(), {"day_dusk": 20, "night": 20}, 67)
        self.assertEqual(len(ids), 40)
        c = Counter((key[i]["trace"], key[i]["source"], key[i]["range"] < 10) for i in ids)
        self.assertEqual(set(c.values()), {5})
        few = {i: v for i, v in key.items() if not (v["source"] == "voxelnext" and v["trace"] == "t/night")}
        ids = D2.draw_pilot(few, cond, set(), {"day_dusk": 20, "night": 20}, 67)
        self.assertEqual(len(ids), 40)


class PageTemplate(unittest.TestCase):
    def test_placeholders_and_db(self):
        page = (REPO / "realworld/det_second_page.html").read_text()
        for t in ("/*__TITLE__*/", "/*__CONFIG__*/{}", "/*__DATA__*/[]"):
            self.assertEqual(page.count(t), 1, t)
        self.assertIn('claude.use("db")', page)
        self.assertIn('rater + "__" + id', page)
        self.assertNotIn("window.claude.db", page)
        self.assertNotIn("claude", page.split("const LABELS")[0].split("<script>")[1])   # nothing reads claude before the labels table


class ClaudeDirs(unittest.TestCase):
    def test_ensure_dirs(self):
        import tempfile
        from realworld.det_claude import ensure_dirs
        with tempfile.TemporaryDirectory() as t:
            cl = Path(t) / "work/claude"
            ensure_dirs(cl)
            ensure_dirs(cl)                                     # idempotent
            self.assertTrue((cl / "raw").is_dir() and (cl / "api").is_dir())
            (cl / "raw" / "batch_0067.txt").write_text("ok")    # the write that failed on 11/15


class BevView(unittest.TestCase):
    def test_bev_points_draws(self):
        from realworld.det_views import bev_points
        b = {"x": 5.0, "y": 0.0, "z": 0.0, "l": 0.6, "w": 0.6, "h": 1.7, "yaw": 0.0}
        img = bev_points(np.array([[5.0, 0.0], [5.2, 0.1], [40.0, 0.0]], np.float16), b)
        self.assertEqual(img.shape, (320, 320, 3))
        self.assertTrue((img == 235).all(-1).any())
        self.assertTrue(math.isfinite(float(img.mean())))


if __name__ == "__main__":
    unittest.main()
