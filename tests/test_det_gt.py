"""det-v1 GT pipeline (docs/designs/detection-protocol.md §2.3, §3.1, §3.3): candidates, routing, final states, dedup, reply parsing.
No data: synthetic boxes only."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from detect import gt_build as B  # noqa: E402
from detect import gt_candidates as C  # noqa: E402
from detect.gt_claude import parse_text  # noqa: E402


def box(source="openbox", group="vru", x=5.0, y=0.0, l=0.5, w=0.5, e=1.5, in_vehicle=False, score=0.9, cls=None):
    return {"source": source, "group": group, "x": x, "y": y, "z": 0.0, "l": l, "w": w, "h": 1.0, "yaw": 0.0, "e": e, "score": score,
            "in_vehicle": in_vehicle, "range": float(np.hypot(x, y)), "src_cls": cls or ("pedestrian" if group == "vru" else "car"), "src_idx": 0}


class Candidates(unittest.TestCase):
    def test_rows_of_frames_tolerance(self):
        lts = np.array([0.0, 0.2, 0.4, 0.6])
        r = C.rows_of_frames(np.array([0.2, 0.2005, 0.3, 0.5995]), lts, 0.001)
        self.assertEqual(r.tolist(), [1, 1, -1, 3])                        # 0.1 s off: dropped

    def test_footprint_filter(self):
        surface = box(group="vehicle", x=6.0, l=0.5, w=1.6)                 # OpenBox surface box of a car seen side-on
        whole = box("voxelnext", "vehicle", x=8.3, l=1.8, w=4.5)            # the whole car behind it
        self.assertTrue(C.matches_openbox(whole, [surface]))
        far = box("voxelnext", "vehicle", x=12.0, l=1.8, w=4.5)
        self.assertFalse(C.matches_openbox(far, [surface]))
        self.assertFalse(C.matches_openbox(box("voxelnext", "vru", x=5.0), [surface]))   # other group never matches

    def test_group_nms_and_twins(self):
        bs = [box("voxelnext", x=5.0, score=0.9), box("voxelnext", x=5.2, score=0.8, cls="bicycle"), box("voxelnext", x=7.0, score=0.7)]
        kept = C.group_nms(bs)
        self.assertEqual(sorted(b["x"] for b in kept), [5.0, 7.0])           # class-blind within the group
        self.assertAlmostEqual(C.twin_share({0: [box(x=5.0), box(x=5.1)]}), 1.0)
        self.assertEqual(C.twin_share({0: [box(x=5.0), box(x=6.0)]}), 0.0)

    def test_extent(self):
        self.assertEqual(C.extent(np.zeros((0, 3)), {**box(), "h": 0.37}, 1.1), (0.37, -1))     # OpenBox: its own h
        v = box("voxelnext", x=5.0, l=0.6, w=0.6)
        z = np.linspace(-0.8, 0.6, 21)                                            # a person-like column 0.3-1.7 m above ground
        col = np.c_[np.full(21, 5.0), np.zeros(21), z]
        tree = np.c_[np.full(5, 5.1), np.zeros(5), np.full(5, 2.5)]              # canopy above max_height: dropped
        wall = np.c_[np.full(5, 5.6), np.zeros(5), np.full(5, 1.0)]              # outside the unpadded footprint: dropped
        e, n = C.extent(np.r_[col, tree, wall].astype(np.float32), v, 1.1)
        self.assertEqual(n, 21)
        self.assertAlmostEqual(e, 1.4 * 0.9, places=4)                              # p5-p95 of a uniform column
        self.assertEqual(C.extent(col[:1].astype(np.float32), v, 1.1)[0], 0.2)    # floor


class Routing(unittest.TestCase):
    def test_routes(self):
        hi, md = {"label": "pedestrian", "confidence": "high"}, {"label": "pedestrian", "confidence": "medium"}
        self.assertEqual(B.route(box(in_vehicle=True), None), "geometry")
        self.assertEqual(B.route(box(), hi), "accepted")
        self.assertEqual(B.route(box(x=5.0), md), "queue")                    # near VRU
        self.assertEqual(B.route(box(x=15.0), md), "unresolved")              # far VRU
        self.assertEqual(B.route(box(group="vehicle", x=5.0), md), "unresolved")
        self.assertEqual(B.route(box("voxelnext", x=5.0), None), "queue")     # missing answer = low
        self.assertEqual(B.route(box("voxelnext", x=15.0), hi, high_only_candidates=True), "queue")

    def test_final_label(self):
        hi = {"label": "other", "confidence": "high"}
        self.assertEqual(B.final_label(box(), hi, None, "accepted"), "other")
        self.assertEqual(B.final_label(box(), hi, {"label": "pedestrian"}, "queue"), "pedestrian")
        self.assertIsNone(B.final_label(box(), hi, {"skipped": True}, "queue"))
        self.assertIsNone(B.final_label(box(), hi, None, "unresolved"))


class States(unittest.TestCase):
    def kinds(self, b, label, scoring="S0"):
        return [(t.group, t.kind, t.tag) for t in B.state(b, label, scoring)]

    def test_table(self):
        self.assertEqual(self.kinds(box(e=1.2), "pedestrian"), [("vru", "counted", "counted")])
        self.assertEqual(self.kinds(box(e=0.3), "pedestrian"), [("vru", "ignore", "occluded")])
        self.assertEqual(self.kinds(box(e=0.3), "pedestrian", "S1"), [("vru", "counted", "counted")])
        self.assertEqual(self.kinds(box(group="vehicle"), "vehicle"), [("vehicle", "counted", "counted")])
        self.assertEqual(self.kinds(box(), "vehicle"), [("vehicle", "counted", "counted")])      # class change
        self.assertEqual(self.kinds(box(), "in_vehicle"), [("vru", "ignore", "in_vehicle")])
        self.assertEqual(self.kinds(box(), "depiction"), [])
        self.assertEqual(self.kinds(box(), "reflection", "S2"), [("vru", "ignore", "removed")])
        self.assertEqual(self.kinds(box(), "unclear"), [("vru", "ignore", "unclear")])
        self.assertEqual(self.kinds(box(), None), [("vru", "ignore", "unresolved")])
        self.assertEqual(self.kinds(box("voxelnext"), None), [])                                 # candidate: background
        self.assertEqual(self.kinds(box("voxelnext"), "unclear", "S3"), [("vru", "ignore", "unclear")])

    def test_group_region_cap(self):
        t = B.state(box(group="vehicle", l=11.0, w=0.6), "vehicle")[0]
        self.assertEqual(t.cap, 2)
        self.assertEqual(B.state(box(), "unclear")[0].cap, 1)

    def test_dedup(self):
        a, v = box(x=5.0), box("voxelnext", x=5.4, score=0.99)
        ts = B.state(a, "pedestrian") + B.state(v, "pedestrian")
        kept = B.dedup(ts, [a, v])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].x, 5.0)                                                         # the OpenBox box stays


class Replies(unittest.TestCase):
    def test_parse(self):
        txt = '{"id": "a1", "label": "pedestrian", "confidence": "high", "rider": true, "reason": "x"}\nnoise\n' \
              '{"id": "b2", "label": "dog", "confidence": "high", "reason": "y"}\n{"id": "zz", "label": "other", "confidence": "low"}'
        got, bad = parse_text(txt, ["a1", "b2", "c3"])
        self.assertEqual(list(got), ["a1"])
        self.assertTrue(got["a1"]["rider"])
        self.assertEqual(bad, ["b2", "c3"])

    def test_parse_string_rider_and_braces(self):
        txt = '{"id": "a1", "label": "pedestrian", "confidence": "high", "rider": "false", "reason": "box {partly} on a person"}\n' \
              '{"id": "b2", "label": "pedestrian", "confidence": "low", "rider": "true", "reason": "x"}'
        got, bad = parse_text(txt, ["a1", "b2"])
        self.assertEqual(bad, [])
        self.assertFalse(got["a1"]["rider"])
        self.assertTrue(got["b2"]["rider"])
        self.assertIn("{partly}", got["a1"]["reason"])


if __name__ == "__main__":
    unittest.main()


class ApiPrompt(unittest.TestCase):
    def test_api_text_differs_from_agent_prompt_only_in_the_read_lines(self):
        import difflib
        from detect import gt_claude_api as A
        from detect.gt_claude import prompt_for
        for src in ("openbox", "voxelnext"):
            b = {"source": src, "ids": ["aaaaaa", "bbbbbb"]}
            diff = [ln for ln in difflib.unified_diff(prompt_for(b).splitlines(), A.api_text(b).splitlines(), lineterm="", n=0)
                    if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
            self.assertEqual(len(diff), 4, diff)                       # two lines out, two lines in
            self.assertTrue(any("Read tool" in ln for ln in diff if ln.startswith("-")))
            self.assertTrue(any("follow below" in ln for ln in diff if ln.startswith("+")))
            self.assertNotIn("Read tool", A.api_text(b))

    def test_usd(self):
        from detect import gt_claude_api as A
        self.assertAlmostEqual(A.usd(1_000_000, 0), 2.0)
        self.assertAlmostEqual(A.usd(0, 1_000_000), 10.0)
