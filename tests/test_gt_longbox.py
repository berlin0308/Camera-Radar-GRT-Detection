"""detect/gt_longbox.py (proposed long-pedestrian-box fix, unapplied) and its hook in gt_build.state. Synthetic data only."""
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("IQ1M_DATA", str(REPO))

from detect import gt_build as GB  # noqa: E402
from detect import gt_longbox as LB  # noqa: E402


def long_box(**k):
    b = {"id": "x", "source": "openbox", "group": "vru", "x": 8.5, "y": 0.0, "z": 0.0, "l": 7.0, "w": 0.4, "h": 1.0, "yaw": 0.0,
         "e": 1.0, "range": 8.5, "az": 0.0, "trace": "t", "row": 0, "in_vehicle": False}
    b.update(k)
    return b


def cluster(x, n, rng):
    return np.stack([x + rng.uniform(-0.2, 0.2, n), rng.uniform(-0.15, 0.15, n), rng.uniform(-0.4, 0.4, n)], 1)


class Decide(unittest.TestCase):
    def test_far_dense_cluster_is_refitted_there(self):
        rng = np.random.default_rng(0)
        pts = np.concatenate([cluster(5.5, 6, rng), cluster(11.8, 40, rng), [[30.0, 5.0, 0.0]]])   # last point is outside the box
        d = LB.decide(long_box(), pts)
        self.assertEqual(d["action"], "refit")
        self.assertEqual((d["n_near"], d["n_far"]), (6, 40))
        self.assertAlmostEqual(d["geom"]["x"], 11.8, delta=0.2)
        self.assertLessEqual(d["geom"]["l"], LB.MAX_L_M)

    def test_balanced_or_gapless_split_is_ignored_at_both_clusters(self):
        rng = np.random.default_rng(1)
        d = LB.decide(long_box(), np.concatenate([cluster(5.5, 30, rng), cluster(11.8, 35, rng)]))
        self.assertEqual(d["action"], "ignore")
        self.assertEqual(len(d["centres"]), 2)
        line = np.stack([np.linspace(5.2, 11.9, 80), np.zeros(80), np.zeros(80)], 1)                # no gap
        self.assertEqual(LB.decide(long_box(), line)["action"], "ignore")

    def test_only_long_openbox_vru_boxes(self):
        self.assertTrue(LB.is_long(long_box()))
        self.assertFalse(LB.is_long(long_box(l=1.5)))
        self.assertFalse(LB.is_long(long_box(source="voxelnext")))
        self.assertFalse(LB.is_long(long_box(group="vehicle")))


class Apply(unittest.TestCase):
    def test_refit_moves_the_box_and_ignore_becomes_regions_in_state(self):
        a, b = long_box(id="a"), long_box(id="b")
        plan = {"a": {"action": "refit", "geom": {"x": 11.8, "y": 0.0, "z": 0.0, "l": 0.5, "w": 0.4, "h": 1.6, "yaw": 0.0}},
                "b": {"action": "ignore", "centres": [[5.5, 0.0], [11.8, 0.0]]}}
        self.assertEqual(LB.apply([a, b, long_box(id="c")], plan), 2)
        self.assertEqual((a["x"], a["l"], a["long_fix"]["orig"]["x"]), (11.8, 0.5, 8.5))
        self.assertEqual((a["range"], a["e"], a["long_fix"]["orig"]["range"]), (11.8, 1.6, 8.5))   # derived fields follow the refit
        ta = GB.state(a, "pedestrian")
        self.assertEqual([(t.kind, t.x) for t in ta], [("counted", 11.8)])
        tb = GB.state(b, "pedestrian")
        self.assertEqual([(t.kind, t.x, t.tag) for t in tb], [("ignore", 5.5, "long_box"), ("ignore", 11.8, "long_box")])
        self.assertEqual(GB.state(b, "other"), [])                 # a removal stays a removal
        self.assertEqual([t.kind for t in GB.state(long_box(), "pedestrian")], ["counted"])   # no plan: unchanged

    def test_a_refit_box_with_little_height_becomes_occluded(self):
        a = long_box(id="a")
        LB.apply([a], {"a": {"action": "refit", "geom": {"x": 11.8, "y": 0.0, "z": 0.0, "l": 0.5, "w": 0.4, "h": 0.3, "yaw": 0.0}}})
        self.assertEqual([(t.kind, t.tag) for t in GB.state(a, "pedestrian")], [("ignore", "occluded")])

    def test_freeze_order_keeps_the_routing_of_the_labelled_geometry(self):
        """A queue item refitted beyond 10 m keeps Po-Lin's label: assign_final runs before apply (11/14 re-freeze bug)."""
        b = long_box(id="q", x=9.0, range=9.0)
        claude = {"q": {"label": "pedestrian", "confidence": "medium"}}
        plan = {"q": {"action": "refit", "geom": {"x": 11.8, "y": 0.0, "z": 0.0, "l": 0.5, "w": 0.4, "h": 1.6, "yaw": 0.0}}}
        GB.assign_final([b], claude, {}, {"q": {"label": "pedestrian"}}, {"q"})
        LB.apply([b], plan)
        self.assertEqual((b["routing"], b["final"], b["range"]), ("queue", "pedestrian", 11.8))
        c = long_box(id="q", x=9.0, range=9.0)
        LB.apply([c], plan)                                                       # the wrong order loses the label
        GB.assign_final([c], claude, {}, {"q": {"label": "pedestrian"}}, {"q"})
        self.assertNotEqual(c["routing"], "queue")

    def test_a_plan_for_a_short_box_is_refused(self):
        with self.assertRaises(AssertionError):
            LB.apply([long_box(id="s", l=1.0)], {"s": {"action": "ignore", "centres": [[1, 0]]}})


class Plan(unittest.TestCase):
    def test_a_plan_under_other_thresholds_is_refused(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "plan.json"
            json.dump({"rule": LB.rule(), "items": {"a": {"action": "ignore", "centres": [[1, 0]]}}}, open(f, "w"))
            self.assertEqual(list(LB.load_plan(f)), ["a"])
            json.dump({"rule": {**LB.rule(), "gap_m": 0.5}, "items": {}}, open(f, "w"))
            with self.assertRaises(AssertionError):
                LB.load_plan(f)

    def test_thresholds_are_amendment_5(self):
        self.assertEqual((LB.MIN_L_M, LB.GAP_M, LB.DENSER, LB.MIN_PTS, LB.MAX_L_M), (2.0, 1.0, 2.0, 8.0, 2.0))


class Truth(unittest.TestCase):
    def test_truth_reads_test_and_validation_rows_only(self):
        import json
        import tempfile
        from unittest import mock
        recs = [{**long_box(id="a", l=0.6, row=4), "final": "pedestrian", "score": 0.9}, {**long_box(id="b", l=0.6, row=8), "final": "pedestrian", "score": 0.9},
                {**long_box(id="c", l=0.6, row=99), "final": "pedestrian", "score": 0.9}]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "v").mkdir()
            json.dump(recs, open(Path(d) / "v/boxes.json", "w"))
            with mock.patch.object(GB, "ROOT", Path(d)), mock.patch.object(GB, "verify", return_value=[]), \
                    mock.patch("detect.gt_candidates.label_rows_with_teacher", return_value=([0, 4], [])), \
                    mock.patch("detect.gt_candidates.val_label_rows", return_value=([8], [])):
                T = GB.truth("v")
        self.assertEqual(sorted(T), [("t", 0), ("t", 4), ("t", 8)])                # row 99 is neither: left out
        self.assertEqual([len(T[k]) for k in sorted(T)], [0, 1, 1])


if __name__ == "__main__":
    unittest.main()
