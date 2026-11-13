"""detect/gt_audit.py (det-v1 A5 draws): strata, one item per 10 s block, only accepted boxes. Synthetic data only."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("IQ1M_DATA", str(REPO))

from detect import gt_audit as GA  # noqa: E402


def box(**k):
    b = {"id": "x", "source": "openbox", "group": "vru", "range": 5.0, "e": 1.5, "in_vehicle": False, "x": 5.0, "y": 0.0, "trace": "t", "row": 0}
    b.update(k)
    return b


class Strata(unittest.TestCase):
    def test_each_registered_stratum(self):
        self.assertEqual(GA.stratum(box(), "pedestrian"), "ob_vru_near")
        self.assertEqual(GA.stratum(box(range=15.0), "pedestrian"), "ob_vru_far")
        self.assertIsNone(GA.stratum(box(range=23.0), "pedestrian"))
        self.assertEqual(GA.stratum(box(group="vehicle"), "vehicle"), "ob_vehicle")
        self.assertEqual(GA.stratum(box(source="voxelnext"), "pedestrian"), "vxn_added")
        self.assertEqual(GA.stratum(box(source="voxelnext", group="vehicle"), "vehicle"), "vxn_added")
        self.assertIsNone(GA.stratum(box(source="voxelnext"), "unclear"))
        for lab in ("depiction", "reflection", "other"):
            self.assertEqual(GA.stratum(box(), lab), "removal")
            self.assertEqual(GA.stratum(box(source="voxelnext"), lab), "removal")
        self.assertEqual(GA.stratum(box(e=0.3), "pedestrian"), "occluded")
        self.assertIsNone(GA.stratum(box(), "unclear"))
        self.assertIsNone(GA.stratum(box(), "in_vehicle"))

    def test_strata_are_the_registered_six(self):
        self.assertEqual(GA.A["box_strata"], ["ob_vru_near", "ob_vru_far", "ob_vehicle", "vxn_added", "removal", "occluded"])


class Blocks(unittest.TestCase):
    def test_one_item_per_block_seeded(self):
        items = [(f"i{k}", "t", k) for k in range(100)]
        block = {("t", k): k // 10 for k in range(100)}          # 10 blocks of 10 rows
        a = GA.one_per_block(items, block, 30, np.random.default_rng(1))
        self.assertEqual(len(a), 10)                              # only 10 blocks exist
        self.assertEqual(len({block[("t", int(i[1:]))] for i in a}), 10)
        self.assertEqual(a, GA.one_per_block(items, block, 30, np.random.default_rng(1)))
        self.assertEqual(len(GA.one_per_block(items, block, 4, np.random.default_rng(1))), 4)


class Pools(unittest.TestCase):
    def test_only_accepted_or_agreed_boxes_inside_the_region(self):
        recs = [box(id="a"), box(id="q"), box(id="u", range=15.0), box(id="g", x=-5.0), box(id="s")]
        claude = {"a": {"label": "pedestrian", "confidence": "high"}, "q": {"label": "pedestrian", "confidence": "medium"},
                  "u": {"label": "pedestrian", "confidence": "low"}, "g": {"label": "pedestrian", "confidence": "high"},
                  "s": {"label": "pedestrian", "confidence": "low"}}
        sec = {"s": {"route": "accepted"}}                        # agreed with the second rater (primary bucket)
        with mock.patch.object(GA.S, "in_region", side_effect=lambda x, y: x > 0):
            p = GA.pools(recs, claude, sec)
        self.assertEqual(sorted(i for i, _, _ in p["ob_vru_near"]), ["a", "s"])   # q is queued, u unresolved, g outside the region
        self.assertEqual(p["ob_vru_far"], [])


if __name__ == "__main__":
    unittest.main()


class Score(unittest.TestCase):
    """The box-audit score: an error is a change of §2.3 state, not of label name; a skipped item is not audited."""

    def setUp(self):
        geo = {"l": 0.6, "w": 0.6, "yaw": 0.0}
        self.recs = [box(id=f"b{k}", **geo) for k in range(4)] + [box(id="v", group="vehicle", **geo)]
        self.claude = {r["id"]: {"label": "pedestrian", "confidence": "high"} for r in self.recs}
        self.claude["b3"] = {"label": "other", "confidence": "high"}
        self.claude["v"] = {"label": "vehicle", "confidence": "high"}
        self.smp = {"strata": {s: [] for s in GA.A["box_strata"]}}
        self.smp["strata"]["ob_vru_near"] = ["b0", "b1", "b2"]
        self.smp["strata"]["removal"] = ["b3"]
        self.smp["strata"]["ob_vehicle"] = ["v"]

    def test_state_change_is_an_error_and_label_synonyms_are_not(self):
        human = {"b0": {"label": "pedestrian"}, "b1": {"label": "unclear"}, "b2": {"skipped": True},
                 "b3": {"label": "reflection"}, "v": {"label": "vehicle"}}
        r = GA.score(self.smp, self.recs, self.claude, {}, human)
        self.assertEqual((r["ob_vru_near"]["n"], r["ob_vru_near"]["skipped"], r["ob_vru_near"]["errors"]), (2, 1, 1))
        self.assertEqual(r["removal"]["errors"], 0)            # other -> reflection: both are background
        self.assertTrue(r["ob_vru_near"]["pass"])
        human["b0"] = {"label": "vehicle"}
        self.assertFalse(GA.score(self.smp, self.recs, self.claude, {}, human)["ob_vru_near"]["pass"])

    def test_wilson_matches_the_design_bounds(self):
        self.assertAlmostEqual(GA.wilson(30, 30)[0], 0.886, places=2)   # §3.6: 0 errors -> 0.89
        self.assertAlmostEqual(GA.wilson(29, 30)[0], 0.833, places=2)   # 1 error -> 0.83
        self.assertEqual(GA.wilson(0, 0), (0.0, 1.0))
