"""eval/v5_score.py and the det.npz-reading recipe gate (sbev/gate_v5.py): synthetic series and synthetic det files only, never real forwards or labels."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from eval import det_score as S


def series(tps: list, n: int, nb: int = 10) -> "S.Series":
    """One entry per (block, tp) with decreasing scores; n counted boxes spread over the blocks."""
    s = S.Series(nb)
    per = [[] for _ in range(nb)]
    for i, tp in enumerate(tps):
        per[i % nb].append((1.0 - i * 1e-3, tp))
    for b in range(nb):
        s.add(per[b], n // nb + (1 if b < n % nb else 0), b, ("t", b))
    return s.freeze()


def C():
    from eval.v5_score import constants
    return constants()


class Cells(unittest.TestCase):
    def setUp(self):
        self.W = S.boot_weights(10, n=200)
        self.c = C()

    def test_constants_agree_with_v4_strata(self):
        c = self.c
        self.assertEqual(c["margin"], 0.05)
        self.assertEqual(c["sensitivities"], [0.025, 0.10])
        self.assertEqual(c["skill_margin"], 0.05)

    def test_outcome_words_and_skill_guard(self):
        from eval.v5_score import compare
        good, half = series([True] * 40, 40), series([True, False] * 20, 40)
        sc = ("S0", "S1", "S2", "S3")
        need = compare({s: [(good, half)] for s in sc}, self.W, self.c, prior_ap=0.0)
        self.assertEqual(need["primary"]["statement"], "grt_needed")
        same = compare({s: [(good, good)] for s in sc}, self.W, self.c, prior_ap=0.0)
        self.assertEqual(same["primary"]["statement"], "good_enough")
        guarded = compare({s: [(half, half)] for s in sc}, self.W, self.c, prior_ap=0.95)
        self.assertEqual(guarded["primary"]["statement"], "no_skill")     # never "good enough" below the prior + 0.05
        mixed = compare({"S0": [(good, half)], "S1": [(good, good)]}, self.W, self.c)
        self.assertEqual(mixed["primary"]["statement"], "unresolved")     # scorings disagree

    def test_radar_used_guard(self):
        from eval.v5_score import radar_used
        good, none = series([True] * 40, 40), series([], 40)
        used = radar_used({"cr_grt": {"S0": [(good, none)]}, "cr_cfar": {"S0": [(none, none)]}}, self.W, self.c)
        self.assertTrue(used["radar_used"])
        unused = radar_used({"cr_grt": {"S0": [(none, none)]}, "cr_cfar": {"S0": [(none, none)]}}, self.W, self.c)
        self.assertFalse(unused["radar_used"])

    def test_d3_row_max_and_min(self):
        from eval.v5_score import d3_row
        good, half, bad = series([True] * 40, 40), series([True, False] * 20, 40), series([False] * 10 + [True] * 5, 40)
        ok = d3_row({"S0": good}, {"S0": half}, {"S0": bad}, self.W, 0.05)
        self.assertEqual(ok["row"], "ok")
        worse = d3_row({"S0": bad}, {"S0": good}, {"S0": half}, self.W, 0.05)
        self.assertEqual(worse["row"], "worse")
        # min rule compares with the worse single sensor
        self.assertEqual(d3_row({"S0": half}, {"S0": good}, {"S0": bad}, self.W, 0.05, "min")["row"], "ok")

    def test_did_m(self):
        from eval.v5_score import did_m
        good, half = series([True] * 40, 40), series([True, False] * 20, 40)
        r = did_m({"moving": half, "stopped": good}, {"moving": good, "stopped": half}, self.W, True)
        self.assertLess(r["did_m"], 0)
        self.assertEqual(r["words"], "supported")
        self.assertFalse(r["claim"])
        self.assertEqual(did_m({"moving": half, "stopped": good}, {"moving": good, "stopped": half}, self.W, False)["words"], "descriptive")

    def test_nuscenes_style_ap_clipping(self):
        from eval.v5_score import nuscenes_ap_of
        self.assertAlmostEqual(nuscenes_ap_of(series([True] * 40, 40)), 1.0, places=6)
        self.assertEqual(nuscenes_ap_of(series([False] * 40, 40)), 0.0)
        self.assertEqual(nuscenes_ap_of(series([True] * 3, 40)), 0.0)        # recall below 0.1: clipped to 0
        self.assertLess(nuscenes_ap_of(series([True, False] * 20, 40)), S.ap(*(lambda s: (s.sc, s.tp, 40))(series([True, False] * 20, 40))))


class Verdicts(unittest.TestCase):
    F3 = ("fifth", "central", "ptbreeze")

    def folds(self, st, **kw):
        return {f: {"statement": st, "radar_used": True, "gt_source": {"openbox": st, "voxelnext": "n too small"}, **kw} for f in self.F3}

    def test_d1_pass_kill_and_not_decided(self):
        from eval.v5_score import d1_verdict
        self.assertEqual(d1_verdict(self.folds("grt_needed"), "grt_needed", {})["verdict"], "PASS")
        ctl_ok = {f: {"vs_cfar_1": "good_enough", "grt_5_vs_cfar": "unresolved"} for f in self.F3}
        self.assertEqual(d1_verdict(self.folds("good_enough"), "good_enough", ctl_ok)["verdict"], "KILL")
        ctl_sweep = dict(ctl_ok, central={"vs_cfar_1": "grt_needed", "grt_5_vs_cfar": "good_enough"})
        r = d1_verdict(self.folds("good_enough"), "good_enough", ctl_sweep)
        self.assertEqual(r["verdict"], "NOT DECIDED")
        self.assertTrue(any("sweep-attributed" in x for x in r["reasons"]))
        self.assertEqual(d1_verdict(self.folds("good_enough"), "good_enough", {})["verdict"], "NOT DECIDED")        # controls missing
        self.assertEqual(d1_verdict(self.folds("grt_needed"), "good_enough", {})["verdict"], "NOT DECIDED")        # seeds disagree
        self.assertEqual(d1_verdict(self.folds("grt_needed"), None, {})["verdict"], "NOT DECIDED")                 # seed 1 missing
        f = self.folds("grt_needed")
        f["central"]["radar_used"] = False
        self.assertIn("central: radar not used by the network", d1_verdict(f, "grt_needed", {})["reasons"])
        f = self.folds("grt_needed")
        f["ptbreeze"]["gt_source"] = {"openbox": "grt_needed", "voxelnext": "good_enough"}
        r = d1_verdict(f, "grt_needed", {})
        self.assertEqual(r["verdict"], "NOT DECIDED")
        self.assertTrue(any("depends on the GT source" in x for x in r["reasons"]))
        self.assertEqual(r["wording"], "not resolved on the development folds")

    def test_d2_family_count(self):
        from eval.v5_score import d2_verdict
        need = {fam: {f: "grt_needed" for f in self.F3} for fam in ("rain", "snow", "smoke")}
        self.assertEqual(d2_verdict({**need, "mud": {f: "unresolved" for f in self.F3}})["verdict"], "PASS")
        good = {fam: {f: "good_enough" for f in self.F3} for fam in ("night", "rain", "snow")}
        self.assertEqual(d2_verdict(good)["verdict"], "KILL")
        two = {fam: {f: "grt_needed" for f in self.F3} for fam in ("rain", "snow")}
        self.assertEqual(d2_verdict({**two, "mud": {"fifth": "grt_needed", "central": "grt_needed"}})["verdict"], "NOT DECIDED")  # mud lacks a fold

    def test_d3_counts(self):
        from eval.v5_score import d3_verdict
        rows = [f"r{i}" for i in range(21)]
        ok = {f: {r: ("ok" if i < 19 else "neither") for i, r in enumerate(rows)} for f in self.F3}
        self.assertEqual(d3_verdict(ok)["verdict"], "PASS")
        worse = {f: {r: ("worse" if i < 3 else "neither") for i, r in enumerate(rows)} for f in self.F3}
        self.assertEqual(d3_verdict(worse)["verdict"], "KILL")
        short = dict(ok, central={r: "ok" for r in rows[:20]})
        self.assertEqual(d3_verdict(short)["verdict"], "NOT DECIDED")


class Hashes(unittest.TestCase):
    def test_scorer_in_provenance_not_in_weights(self):
        from sbev.common import code_hashes
        from sbev.common_v5 import code_hashes_v5, fingerprint, weight_hashes_v5
        self.assertIn("eval/v5_score.py", code_hashes_v5())
        self.assertNotIn("eval/v5_score.py", weight_hashes_v5())
        self.assertEqual(fingerprint(code_hashes()), "c37e0a77cc5f")


class Guards(unittest.TestCase):
    def test_config_and_provisional(self):
        from eval.v5_score import check_config, label_set
        self.assertTrue(check_config().startswith("ceca7e99"))
        with self.assertRaises(SystemExit):
            label_set("provisional:ignore")                                  # provisional_allowed: false
        with mock.patch("sbev.common_v5.config_sha256", return_value="0" * 64), self.assertRaises(SystemExit):
            check_config()

    def test_frozen_set_must_verify(self):
        from eval.v5_score import label_set
        with mock.patch("detect.gt_build.verify", return_value=["boxes.json hash mismatch"]), self.assertRaises(SystemExit):
            label_set("det-gt-v1-dev")


def truths(n_rows: int, rng: np.random.Generator) -> list:
    """One counted VRU per row, near and inside the region."""
    return [[S.Truth("vru", float(rng.uniform(3, 9)), float(rng.uniform(-1, 1)), 0.6, 0.6, 0.0)] for _ in range(n_rows)]


class Pipeline(unittest.TestCase):
    """score() on synthetic det.npz files under a temporary V5_ROOT: C+R-GRT finds every VRU, C+R-CFAR half of them, C none, the R-GRT head half."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.env = mock.patch.dict(os.environ, {"V5_ROOT": tmp.name})
        self.env.start()
        self.addCleanup(self.env.stop)

    def build(self):
        from sbev.common import ROWS21
        from sbev.det_decode import save_det
        from sbev.forward_v5 import det_path
        from sbev.gate_v5 import FOLD_TRACES
        from eval.v5_score import Fold, SCORINGS
        rng = np.random.default_rng(0)
        folds = {}
        for f, traces in FOLD_TRACES.items():
            rows = {t: list(range(0, 240, 4)) for t in traces}
            keys = [(t, r) for t in traces for r in rows[t]]
            blocks = {k: i // 3 for i, k in enumerate(keys)}
            tr = dict(zip(keys, truths(len(keys), rng)))
            quality = {"cr_grt": 1.0, "cr_cfar": 0.5, "c": 0.0, "r_grt": 0.5, "cr_cfar_1": 0.5, "cr_grt_5": 1.0}
            for col, q in quality.items():
                for seed in ((0, 1) if f == "fifth" and col in ("cr_grt", "cr_cfar") else (0,)):
                    for row in ROWS21:
                        for t in traces:
                            dets = []
                            for i, r in enumerate(rows[t]):
                                b = tr[(t, r)][0]
                                dets.append([("vru", 0.9, b.x, b.y)] if (i % 10) < q * 10 else [("vru", 0.3, 20.0, 0.0)])
                            save_det(det_path(col, seed, row, t), rows[t], np.arange(len(rows[t]), dtype=float), dets)
            F = Fold(f, [], "synthetic", rows=rows, blocks=blocks, nms={(c, s): {"vru": 0.0, "vehicle": 0.0} for c in quality for s in (0, 1)}, prior_dets=[])
            F.W = S.boot_weights(F.nb, n=60)
            for sc in SCORINGS:
                F._truth[(sc, None)] = tr
                F._truth[(sc, "openbox")] = tr
                F._truth[(sc, "voxelnext")] = {k: [] for k in tr}         # no VoxelNeXt-origin boxes: "n too small"
            folds[f] = F
        return folds

    def test_score_end_to_end(self):
        from eval import v5_score as V
        folds = self.build()
        with mock.patch.object(V, "label_set", return_value=([], {"version": "synthetic", "manifest_sha256": None, "provisional": True})):
            out = V.score("synthetic", folds=folds)
        self.assertEqual(out["d1"]["verdict"]["verdict"], "PASS", out["d1"]["verdict"])
        self.assertEqual(out["d1"]["fifth"]["gt_source"]["voxelnext"], "n too small")
        self.assertTrue(out["d1"]["central"]["radar_used"]["radar_used"])
        self.assertEqual(out["d2"]["verdict"]["verdict"], "PASS")
        self.assertEqual(out["d3"]["verdict"]["verdict"], "PASS")
        self.assertEqual(set(out["table_a"]["fifth"]), {"vru_near", "vru_far", "vehicle_near", "vehicle_far"})
        self.assertTrue(out["provenance"]["provisional"])
        self.assertTrue(out["provenance"]["config_sha256"].startswith("ceca7e99"))
        self.assertEqual(out["d1"]["controls"]["fifth"], {"vs_cfar_1": "grt_needed", "grt_5_vs_cfar": "grt_needed"})
        ns = out["nuscenes_style"]["fifth"]
        self.assertGreater(ns["cr_grt"]["vru"]["mean"], ns["cr_cfar"]["vru"]["mean"])
        self.assertEqual(ns["c"]["vru"]["mean"], 0.0)

    def test_column_without_validation_files_is_not_available(self):
        from eval import v5_score as V
        folds = self.build()
        F = folds["fifth"]
        F._nms.pop(("r_grt", 0))
        with mock.patch("sbev.gate_v5.val_rows_v5", return_value={"outdoor/shadyside.central": [0]}):
            self.assertFalse(F.has("r_grt", 0, "clean"))                      # test files exist, validation files do not
            self.assertTrue(F.has("cr_grt", 0, "clean"))                      # NMS already set

    def test_missing_rows_are_refused(self):
        from eval.v5_score import frames_of
        from sbev.det_decode import save_det
        from sbev.forward_v5 import det_path
        save_det(det_path("cr_grt", 0, "clean", "outdoor/fifth"), [0, 4], [0.0, 1.0], [[], []])
        with self.assertRaises(SystemExit):
            frames_of("cr_grt", 0, "clean", [("outdoor/fifth", 0), ("outdoor/fifth", 8)], {"vru": 0.0, "vehicle": 0.0})

    def test_gate_reads_validation_det_files(self):
        from sbev import gate_v5 as G
        from sbev.det_decode import save_det
        from sbev.forward_v5 import det_path
        rows = {"outdoor/shadyside.central": [0, 4, 8], "bike/ptbreeze.back": [0, 4]}
        with mock.patch.object(G, "val_rows_v5", return_value=rows):
            with self.assertRaises(SystemExit):
                G.val_dets("c", 0, "fifth")                                   # nothing written yet
            for t, rs in rows.items():
                save_det(det_path("c", 0, "val_clean", t), rs, np.zeros(len(rs)), [[("vru", 0.5, 5.0, 0.0)]] * len(rs))
            d = G.val_dets("c", 0, "fifth")
            self.assertEqual(len(d), 5)
            self.assertEqual(d[("bike/ptbreeze.back", 4)], [("vru", 0.5, 5.0, 0.0)])


if __name__ == "__main__":
    unittest.main()
