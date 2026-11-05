"""Example slides (weather x severity): text read from the config and the store, losing frames reported as such, source-mode partition."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("deck_examples", REPO / "scripts" / "deck_examples.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
CFG = yaml.safe_load(open(REPO / "configs/degradation.yaml"))
ROWS = [f"{c}_s{i}" for c in E.CONDS for i in (1, 2, 3, 4)]


def fake_gate(capra_cd: float = 0.5, failing: str = "mud_s4") -> dict:
    g = {}
    for f in E.FOLDS:
        for s in E.SEEDS:
            for r in ["clean"] + ROWS:
                for k, cd in (("raa_rc|CR", capra_cd), ("ralf|CR", 0.6), ("R|R", 0.7), ("C|C", 0.9)):
                    g[f"{f}|{s}|{k}|{r}"] = {"cd": cd, "f": 0.7, "cd_fixed": 1.79, "state": "below" if (r == failing and k == "raa_rc|CR" and f == "fifth") else "pass"}
    return g


def fake_numbers(lose: str = "rain_s3") -> dict:
    out = {}
    for c in E.CONDS:
        rows = {r: {"frames": 100, "share_better_grlf": 0.7, "median_gain_grlf": 0.05, "share_better_grt": 0.9, "share_better_c": 0.95,
                    "share_better_both": 0.85, "frame_gain_grlf": 0.1, "frame_pct": 80.0} for r in ROWS if r.startswith(c + "_")}
        maps = {r: {"CAPRA R+C (ours)": {"cd": 0.9 if r == lose else 0.3, "f": 0.8, "p": 0.75, "r": 0.9, "cells": 5000, "in_grt": 0.8, "in_cam": 0.5},
                    "GRLF R+C": {"cd": 0.4, "f": 0.7, "p": 0.6, "r": 0.9, "cells": 6000, "in_grt": 0.7, "in_cam": 0.6}} for r in rows}
        out[c] = {"frame": 1234, "gt_cells": 2000, "gain_mean_s1_s4": 0.1, "rule": "p80", "rows": rows, "maps": maps}
    return out


def visible(html: str) -> str:
    return html.split("<aside>")[0]


class ExampleSlidesTest(unittest.TestCase):
    def setUp(self):
        self.blobs = {f"ex_{r}": f"{i:032x}" for i, r in enumerate(ROWS)}
        self.slides = E.build(fake_numbers(), self.blobs, fake_gate(), CFG)

    def test_one_slide_per_weather_and_severity_plus_intro_summary_takeaways(self):
        self.assertEqual(len(self.slides), 23)
        for r in ROWS:
            sid = "ex-" + r.replace("_", "-")
            self.assertIn(f"/_blob/{self.blobs['ex_' + r]}", self.slides[sid])
            self.assertIn('id="' + sid + '"', self.slides[sid])
        self.assertTrue(all(s.startswith("ex-") for s in self.slides))     # deck_latest.py leaves these without a version line

    def test_slides_never_use_text_under_24px(self):
        import re
        for sid, html in self.slides.items():
            sizes = [int(x) for x in re.findall(r"font-size:(\d+)px", html)]
            self.assertGreaterEqual(min(sizes), 24, sid)

    def test_weather_text_is_read_from_the_config(self):
        cam, rad = E.weather(CFG, "rain", 3)
        self.assertIn(f"{CFG['camera']['rain']['rate_mm_h'][2]} mm/h", cam)
        self.assertIn(f"{CFG['camera']['rain']['lens_drops'][2]} 顆", cam)
        self.assertIn(f"{CFG['radar']['rain']['cover_two_way_db'][2]} dB", rad)
        self.assertIn(f"{CFG['camera']['mud']['coverage'][3]:.0%}", E.weather(CFG, "mud", 4)[0])
        self.assertEqual(E.weather(CFG, "night", 2)[1], "不變")        # low light leaves the radar alone
        self.assertIn(f"1/{round(1 / CFG['camera']['night']['exposure'][3])}", E.weather(CFG, "night", 4)[0])

    def test_a_frame_where_capra_loses_is_listed_under_improve_not_wins(self):
        html = visible(self.slides["ex-rain-s3"])
        wins, improve = html.index("CAPRA 好在哪"), html.index("可以加強")
        self.assertGreater(html.index("輸，第"), improve)
        self.assertNotIn("這一幀", html[wins:improve])
        self.assertIn("這一幀 CAPRA 0.30", visible(self.slides["ex-rain-s2"]))      # a winning frame sits in the wins card

    def test_gate_failure_is_shown_and_full_pass_is_not(self):
        self.assertIn("Gate 4/6 pass", visible(self.slides["ex-mud-s4"]))      # fifth seeds 0 and 1 below
        self.assertNotIn("Gate ", visible(self.slides["ex-mud-s3"]))
        self.assertIn("mud S4", visible(self.slides["ex-takeaways"]))

    def test_takeaways_title_follows_the_gate(self):
        self.assertIn("mud S4 還過不了 gate", visible(self.slides["ex-takeaways"]))
        clean = E.build(fake_numbers(), self.blobs, fake_gate(failing="none"), CFG)
        self.assertIn("每一行都過 gate", visible(clean["ex-takeaways"]))

    def test_signed_percent(self):
        self.assertEqual(E.signed_pct(0.25), "−25%")
        self.assertEqual(E.signed_pct(-0.1), "+10%")

    def test_capra_worse_than_grlf_is_not_reported_as_a_gain(self):
        slides = E.build(fake_numbers(), self.blobs, fake_gate(capra_cd=0.65), CFG)
        self.assertIn("+8%", visible(slides["ex-summary"]))
        self.assertIn("0/20 行", visible(slides["ex-takeaways"]))


class SourcePartsTest(unittest.TestCase):
    def test_fusion_cells_are_split_by_the_single_sensors_that_also_predict_them(self):
        spec = importlib.util.spec_from_file_location("deck_figures", REPO / "eval" / "deck_figures.py")
        F = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(F)
        rng = np.random.default_rng(0)
        pred, grt, cam = (rng.random((8, 8)) > 0.5 for _ in range(3))
        parts = F.source_parts(pred, grt, cam)
        self.assertEqual([k for _, k in parts], [None, "R", "C", "R+C"])
        total = sum(p.astype(int) for p, _ in parts)
        self.assertTrue(np.array_equal(total, pred.astype(int)))         # disjoint, and together exactly the prediction
        self.assertTrue((parts[3][0] <= (grt & cam)).all())
        self.assertEqual(F.source_parts(pred, grt, cam, "R"), [(pred, "R")])


if __name__ == "__main__":
    unittest.main()
