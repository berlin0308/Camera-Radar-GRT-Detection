"""eval.strata_score: outcome rule, statements across scorings and folds, minimum cell, motion strata through demoted truth, paired mean, config hash. Stub data, no store."""
import unittest

import numpy as np

from detect import gt_build as G
from eval import det_score as S
from eval import strata_score as SS


def rec(row, x, y, motion_key, final="pedestrian"):
    return {"trace": "t", "row": row, "source": "openbox", "src_idx": motion_key, "x": x, "y": y, "l": 0.5, "w": 0.5, "yaw": 0.0, "z": 0.0, "h": 1.7,
            "e": 1.7, "score": 0.9, "final": final, "range": float(np.hypot(x, y)), "group": "vru"}


def det(x, y, score=0.9, group="vru"):
    return (group, score, x, y, 0.5, 0.5, 0.0)


class Rules(unittest.TestCase):
    def test_outcome_boundaries(self):
        self.assertEqual(SS.outcome(-0.1, 0.049, 0.05), "good_enough")
        self.assertEqual(SS.outcome(-0.1, 0.05, 0.05), "unresolved")       # upper bound must be strictly below the margin
        self.assertEqual(SS.outcome(0.05, 0.2, 0.05), "grt_needed")        # lower bound at the margin counts
        self.assertEqual(SS.outcome(0.049, 0.2, 0.05), "unresolved")

    def test_statements(self):
        self.assertEqual(SS.stated({"S0": "good_enough", "S1": "good_enough"}), "good_enough")
        self.assertEqual(SS.stated({"S0": "good_enough", "S1": "unresolved"}), "unresolved")
        self.assertEqual(SS.across_folds({"a": "grt_needed", "b": "grt_needed", "c": "grt_needed"}), "grt_needed")
        self.assertEqual(SS.across_folds({"a": "grt_needed", "b": "unresolved", "c": "grt_needed"}), "fold-dependent")

    def test_minimum_cell(self):
        cell = {"min_boxes": 40, "min_blocks": 15}
        self.assertFalse(SS.too_small(40, 15, cell))
        self.assertTrue(SS.too_small(39, 15, cell))
        self.assertTrue(SS.too_small(40, 14, cell))

    def test_unknown_gate(self):
        st = {"motion": {"unknown_share_max_for_outcome": 0.40}}
        self.assertTrue(SS.unknown_share_gate(41, 100, st))
        self.assertFalse(SS.unknown_share_gate(40, 100, st))
        self.assertFalse(SS.unknown_share_gate(0, 0, st))

    def test_registered_config_loads(self):
        cfg, sha = SS.strata()
        self.assertEqual(cfg["version"], "v4-strata-A")
        self.assertEqual(len(sha), 64)


class Motion(unittest.TestCase):
    def setUp(self):
        self.recs = [rec(0, 3.0, 0.0, 0), rec(0, 6.0, 1.0, 1)]
        self.motion = {("t", 0, "openbox", 0): "moving", ("t", 0, "openbox", 1): "stopped"}
        self.rows = {"t": [0]}

    def truth(self, keep):
        return G.truth_from_records(self.recs, "S0", self.rows, SS.demote_other(self.motion, keep))

    def test_demoted_box_is_ignored_not_counted(self):
        all_ = self.truth(None)[("t", 0)]
        mov = self.truth("moving")[("t", 0)]
        self.assertEqual([t.kind for t in all_], ["counted", "counted"])
        self.assertEqual(sorted(t.kind for t in mov), ["counted", "ignore"])
        n, nb = SS.cell_support(self.truth("moving"), {("t", 0): 0}, "vru", "near")
        self.assertEqual((n, nb), (1, 1))

    def test_detection_on_other_motion_box_is_neither_right_nor_wrong(self):
        d = [det(3.0, 0.0, 0.9), det(6.0, 1.0, 0.8)]
        blocks = {("t", 0): 0}
        s_all = SS.series([("t", 0, d)], self.truth(None), blocks, 1, "vru", "near")
        s_mov = SS.series([("t", 0, d)], self.truth("moving"), blocks, 1, "vru", "near")
        self.assertEqual(s_all.tp.tolist(), [True, True])
        self.assertEqual(s_mov.tp.tolist(), [True])                      # the detection on the stopped box is absorbed, not a false positive
        self.assertAlmostEqual(s_mov.value(), 1.0)

    def test_unmatched_detection_is_a_false_positive_in_every_motion_cell(self):
        d = [det(3.0, 0.0, 0.9), det(8.0, -2.0, 0.95)]                    # the second matches nothing
        blocks = {("t", 0): 0}
        for keep in ("moving", "stopped", None):
            s = SS.series([("t", 0, d)], self.truth(keep), blocks, 1, "vru", "near")
            self.assertEqual(int((~s.tp).sum()), 1, keep)


class Twins(unittest.TestCase):
    def test_a_twin_dropped_by_dedup_does_not_come_back_in_another_cell(self):
        a = rec(0, 3.0, 0.0, 0)                                           # OpenBox, moving
        b = dict(rec(0, 3.2, 0.0, 0), source="voxelnext", score=0.5)       # its VoxelNeXt twin within the radius, always unknown
        motion = {("t", 0, "openbox", 0): "moving", ("t", 0, "voxelnext", 0): "unknown"}
        for keep, counted in (("moving", 1), ("unknown", 0), (None, 1)):
            T = G.truth_from_records([a, b], "S0", {"t": [0]}, SS.demote_other(motion, keep))[("t", 0)]
            self.assertEqual(sum(t.kind == "counted" for t in T), counted, keep)


class Paired(unittest.TestCase):
    def test_equal_series_have_zero_difference(self):
        blocks = {("t", i): i for i in range(20)}
        truth = {("t", i): [S.Truth("vru", 3.0, 0.1 * i, 0.5, 0.5, 0.0)] for i in range(20)}
        frames = [("t", i, [det(3.0, 0.1 * i)]) for i in range(20)]
        a = SS.series(frames, truth, blocks, 20, "vru", "near")
        W = S.boot_weights(20, n=200)
        r = SS.paired_mean([(a, a)], W)
        self.assertEqual(r["diff"], 0.0)
        self.assertEqual(r["ci"], [0.0, 0.0])

    def test_mean_over_severities_and_small_cell(self):
        blocks = {("t", i): i for i in range(20)}
        truth = {("t", i): [S.Truth("vru", 3.0, 0.1 * i, 0.5, 0.5, 0.0)] for i in range(20)}
        hit = SS.series([("t", i, [det(3.0, 0.1 * i)]) for i in range(20)], truth, blocks, 20, "vru", "near")
        miss = SS.series([("t", i, []) for i in range(20)], truth, blocks, 20, "vru", "near")
        W = S.boot_weights(20, n=200)
        r = SS.paired_mean([(hit, miss), (hit, hit)], W)
        self.assertAlmostEqual(r["diff"], 0.5, places=6)                 # (1 - 0 + 1 - 1) / 2
        st = {"cell": {"min_boxes": 40, "min_blocks": 15}, "good_enough": {"margin_ap": 0.05, "margin_ap_sensitivity": [0.025, 0.1]}}
        self.assertEqual(SS.cell_result({"S0": [(hit, miss)]}, (39, 20), W, st)["status"], "n too small")
        c = SS.cell_result({"S0": [(hit, miss)]}, (40, 20), W, st)
        self.assertEqual(c["primary"]["statement"], "grt_needed")
        self.assertEqual(SS.counts([c, {"status": "n too small"}]), {"grt_needed": 1, "n too small": 1})


if __name__ == "__main__":
    unittest.main()
