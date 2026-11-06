"""Detection-pilot slides (exploratory): built only from the extract file, no stray markup, coordinates as the pilot's LiDAR frame."""
import importlib.util
import re
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


D = load("deck_detsem_slides", "scripts/deck_detsem_slides.py")
F = load("deck_detsem", "eval/deck_detsem.py")
CI = {"point": 0.2, "ci95": [0.1, 0.3]}


def fake() -> dict:
    ex = lambda **t: {"trace": "outdoor/fifth", "row": 10, "split": "test", "K": 100, "teacher": [], "top_k": {}, "pool": 7, "target": {"x": 3.0, "y": 1.0, "h": 1.2, **t}}
    share = lambda p: {"p": p, "n": 60}
    run = lambda v: {"ped_0-10_ignore": v, "ped_0-10_teacher": v, "veh_0-10_teacher": v}
    return {"explore_commit": "abc1234", "rules": {"short": True, "in_vehicle": False},
            "examples": {"gain": ex(), "miss": ex(), "copy": ex(stratum=[{"stratum": "short", "h": 0.4}]), "wrong": ex(stratum=[{"stratum": "gained", "arm": "h2"}])},
            "numbers": {"gain": {f"{a}|{s}|{m}": CI for a in ("h1", "h2") for s in ("xval", "test") for m in ("stored", "v31")},
                        "h3_vs_h2": {"xval": CI, "test": CI}, "h3_vs_h0": {"xval": CI, "test": CI},
                        "person_share": {"h0_matched": {"p": 0.97, "n": 30}, "h1_gained": share(0.91), "h2_gained": share(0.95), "h3_gained_over_h2": share(0.56), "h3_gained_over_h0": share(0.77)},
                        "known_wrong_recall": {r: {"not": {"n": 33, "recall": v}, "person": {"n": 63, "recall": 0.5}} for r, v in (("h0x_s0", 0.06), ("h2x_s0", 0.09), ("h3x_s0", 0.24))},
                        "stage2_verdict": "FAIL", "h0x_ap": {"xval": 0.34, "test": 0.39},
                        "test_rows": {r: {"h0x_s0": run(0.6), "h2x_s0": run(0.5)} for r in ("clean", "night_s3", "rain_s3", "smoke_s3", "mud_s3")},
                        "stage0_G": {"stored": {"G": 0.18, "G_ci": [0.13, 0.24], "recall_budget": {"corrected": 0.56}}, "v31": {}}}}


class SlidesTest(unittest.TestCase):
    def setUp(self):
        self.d = fake()
        self.slides = D.build(self.d, {f"detsem_{k}": f"{i:032x}" for i, k in enumerate(("gain", "miss", "copy", "wrong", "numbers"))})

    def test_seven_slides_all_marked_exploratory_and_current(self):
        self.assertEqual(list(self.slides), ["det-question", "det-ex-gain", "det-ex-miss", "det-ex-copy", "det-ex-wrong", "det-numbers", "det-meaning"])
        for sid, html in self.slides.items():
            self.assertIn("EXPLORATORY", html, sid)
            self.assertIn("abc1234", html, sid)
        latest = load("deck_latest", "scripts/deck_latest.py")
        self.assertTrue(all(s.startswith(latest.CURRENT) for s in self.slides))     # no version line is added to them

    def test_no_stray_angle_brackets_and_no_small_text(self):
        for sid, html in self.slides.items():
            visible = re.sub(r"<[^>]+>", "", html.split("<aside>")[0])
            self.assertNotIn("<", visible, sid)
            self.assertGreaterEqual(min(int(x) for x in re.findall(r"font-size:(\d+)px", html)), 24, sid)

    def test_numbers_come_from_the_extract(self):
        self.d["numbers"]["person_share"]["h3_gained_over_h2"]["p"] = 0.123
        slides = D.build(self.d, {f"detsem_{k}": "0" * 32 for k in ("gain", "miss", "copy", "wrong", "numbers")})
        self.assertIn("0.12", slides["det-numbers"])
        self.assertIn("pool" and "7 個", slides["det-ex-gain"])

    def test_short_box_note_follows_the_stratum(self):
        self.assertIn("不計分", self.slides["det-ex-copy"].split("<aside>")[0])
        self.d["examples"]["copy"]["target"]["stratum"] = [{"stratum": "tall", "h": 1.3}]
        html = D.build(self.d, {f"detsem_{k}": "0" * 32 for k in ("gain", "miss", "copy", "wrong", "numbers")})["det-ex-copy"]
        self.assertNotIn("不計分", html.split("<aside>")[0])


    def test_crop_descriptions_only_for_the_frames_they_were_written_for(self):
        self.assertNotIn("郵筒", self.slides["det-ex-gain"])              # the fake frame is not the one looked at
        self.d["examples"]["gain"].update(trace="outdoor/fifth", row=10892)
        html = D.build(self.d, {f"detsem_{k}": "0" * 32 for k in ("gain", "miss", "copy", "wrong", "numbers")})["det-ex-gain"]
        self.assertIn("郵筒", html)


class GeometryTest(unittest.TestCase):
    def test_lidar_left_is_plot_left_and_forward_is_up(self):
        x, y = F.plot_xy(5.0, 2.0)          # 5 m ahead, 2 m to the left
        self.assertEqual((float(x), float(y)), (-2.0, 5.0))

    def test_box_corners_keep_length_and_width(self):
        c = F.box_corners({"x": 4.0, "y": 0.0, "l": 2.0, "w": 1.0, "yaw": 0.3})
        side = np.hypot(*(c[1] - c[0])), np.hypot(*(c[2] - c[1]))
        self.assertAlmostEqual(side[0], 1.0, places=6)
        self.assertAlmostEqual(side[1], 2.0, places=6)
        self.assertTrue(np.allclose(c.mean(0), F.plot_xy(4.0, 0.0)))


if __name__ == "__main__":
    unittest.main()
