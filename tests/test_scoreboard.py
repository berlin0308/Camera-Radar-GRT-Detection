"""Scoreboard data: metric definitions, quantiser, baselines, skill and the tests named in docs/designs/scoreboard-data.md.

Run from a checkout with the GRT env python. Tests marked "real data" read the stride-4 caches and skip if they are not there.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
_TMP = tempfile.TemporaryDirectory()
os.environ["SCOREBOARD_ROOT"] = _TMP.name  # nothing here touches the real store

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scoreboard import baselines as B, defs as D, metrics as M, store as S  # noqa: E402
from scoreboard.gate import skill_arrays, state  # noqa: E402

REAL = (D.DATA / "cache/lidar_bev/clean/outdoor/fifth/occ.npy").exists()


def grid(p, seed=0):
    return (np.random.default_rng(seed).random((D.N_AZ, D.N_RNG)) < p) & D.FOVM[:, None]


def frame_df(chamfer, f, trace="outdoor/fifth", dt=0.2):
    n = len(chamfer)
    return pd.DataFrame({"chamfer_m": chamfer, "f05": f, "trace": trace, "frame": np.arange(n), "ts": np.arange(n) * dt})


class MetricTest(unittest.TestCase):
    def test_chamfer_equals_nrdk(self):
        import torch
        from eval.polar_chamfer import PolarChamfer2D
        m = PolarChamfer2D(mode="chamfer")
        for p, q in ((0.001, 0.02), (0.02, 0.001), (0.1, 0.01)):
            a, b = grid(p, 1), grid(q, 2)
            ref = float(m(torch.from_numpy(a)[None], torch.from_numpy(b)[None])[0])
            self.assertAlmostEqual(M.frame_record(a, b)[M.COL["chamfer_m"]] / D.RES, ref, places=3)

    def test_same_as_chamfer_f(self):
        from eval.fscore_eval import ChamferF
        cf = ChamferF(0.5 / D.RES)
        a, b = grid(0.01, 3), grid(0.02, 4)
        ch, p, r = cf.frame(a, b)
        rec = M.frame_record(a, b)
        self.assertAlmostEqual(rec[M.COL["chamfer_m"]], ch * D.RES, places=3)
        self.assertAlmostEqual(rec[M.COL["p05"]], p, places=5)
        self.assertAlmostEqual(rec[M.COL["r05"]], r, places=5)

    def test_empty_output_pays_on_empty(self):
        rec = M.frame_record(np.zeros((D.N_AZ, D.N_RNG), bool), grid(0.01))
        self.assertAlmostEqual(float(rec[M.COL["chamfer_m"]]), 5.592, places=3)
        self.assertEqual(rec[M.COL["on_empty"]], 1.0)
        self.assertEqual(rec[M.COL["f05"]], 0.0)
        self.assertTrue(np.isnan(rec[M.COL["d_gt_m"]]) and np.isnan(rec[M.COL["d_pred_m"]]))

    def test_directed_terms_and_identity(self):
        a = grid(0.01)
        rec = M.frame_record(a, a)
        self.assertEqual(rec[M.COL["chamfer_m"]], 0.0)
        self.assertEqual(rec[M.COL["f05"]], 1.0)
        self.assertEqual(rec[M.COL["fh_mae_m"]], 0.0)
        self.assertEqual(rec[M.COL["fh_cov"]], 1.0)
        b = grid(0.02, 9)
        rec = M.frame_record(a, b)
        self.assertAlmostEqual(rec[M.COL["chamfer_m"]], (rec[M.COL["d_gt_m"]] + rec[M.COL["d_pred_m"]]) / 2, places=4)

    def test_bucket_rule_searches_whole_other_set(self):
        b10 = int(10 / D.RES)
        col = D.FOV_COLS[100]
        p, g = np.zeros((D.N_AZ, D.N_RNG), bool), np.zeros((D.N_AZ, D.N_RNG), bool)
        p[col, b10 + 1] = True      # just past 10 m
        g[col, b10] = True          # just inside
        rec = M.frame_record(p, g)
        self.assertEqual(rec[M.COL["b0_10_r05"]], 1.0)        # GT inside the bucket is matched from across the edge
        self.assertEqual(rec[M.COL["b0_10_p05"]], 0.0)        # no predicted point in the bucket
        self.assertEqual(rec[M.COL["b0_10_on_empty"]], 1.0)
        self.assertAlmostEqual(float(rec[M.COL["b0_10_chamfer_m"]]), 5.592, places=3)
        self.assertEqual(rec[M.COL["b10_22_cells_gt"]], 0)
        self.assertEqual(rec[M.COL["cells_pred"]], 1)

    def test_first_hit(self):
        col = D.FOV_COLS[10]
        p, g = np.zeros((D.N_AZ, D.N_RNG), bool), np.zeros((D.N_AZ, D.N_RNG), bool)
        p[col, 50], g[col, 40], g[col, 90] = True, True, True
        g[D.FOV_COLS[20], 70] = True
        p[D.FOV_COLS[30], 70] = True
        mae, cov, false, r05 = M.first_hit(p, g)
        self.assertAlmostEqual(mae, 10 * D.RES, places=5)
        self.assertEqual((cov, false, r05), (0.5, 0.5, 0.0))

    def test_threshold_curve_equals_frame_record(self):
        lv = np.random.default_rng(0).integers(0, 140, (D.N_FOV, D.N_RNG)).astype(np.uint8)
        g = grid(0.005, 5)
        c = M.threshold_curve(lv, g)
        for t in (-8.0, -4.5, -3.0, 2.0):
            k = list(D.GRID).index(t)
            rec = M.frame_record(D.to_full(lv >= D.threshold_level(t)), g)
            for v in ("chamfer_m", "d_gt_m", "d_pred_m", "cells_pred", "p05", "r05", "f05", "f10"):
                self.assertAlmostEqual(c[k, M.CURVE_VARS.index(v)], rec[M.COL[v]], places=3, msg=(t, v))

    def test_curve_on_a_custom_grid(self):
        lv = np.random.default_rng(1).integers(0, 140, (D.N_FOV, D.N_RNG)).astype(np.uint8)
        g = grid(0.005, 6)
        fine = np.arange(1, 161)
        c = M.threshold_curve(lv, g, grid_levels=fine)
        rec = M.frame_record(D.to_full(lv >= 55), g)
        self.assertAlmostEqual(c[54, M.CURVE_VARS.index("chamfer_m")], rec[M.COL["chamfer_m"]], places=3)
        self.assertEqual(c[-1, M.CURVE_VARS.index("cells_pred")], 0)     # nothing above level 160

    def test_ap_with_prediction_skips_empty_frames(self):
        i = M.CURVE_VARS.index
        c = np.zeros((2, 2, len(M.CURVE_VARS)), np.float32)    # 2 frames, 2 thresholds ascending
        c[0, :, i("cells_pred")], c[0, :, i("p05")], c[0, :, i("r05")] = (10, 5), (.5, 1.), (.8, .4)
        c[1, 0, i("cells_pred")], c[1, 0, i("p05")], c[1, 0, i("r05")] = 10, .5, .8    # frame 2 is empty at the top threshold
        self.assertAlmostEqual(M.ap_with_prediction(c), 0.2 * 1.0 + 0.6 * 0.5, places=5)

    def test_tolerance_ap(self):
        # thresholds ascending: recall falls. High to low: (0.1 - 0) * .9 + (0.2 - 0.1) * .8 = 0.17
        self.assertAlmostEqual(M.tolerance_ap(np.array([.8, .9]), np.array([.2, .1])), 0.17)


class QuantiserTest(unittest.TestCase):
    def test_threshold_exact_including_ties(self):
        # bf16-like values: exact ties on the thresholds are the case that matters
        v = np.array([-4.5, -4.5 + 1 / 32, -4.5 - 1 / 32, -8.0, 3.0, 2.96875, -10.0, -11.0, -9.9, 20.0], np.float32)
        lv = D.quantise(v)
        for t in (-8.0, -4.5, -4.0, 3.0, -3.0):
            self.assertTrue(np.array_equal(lv >= D.threshold_level(t), v > t), t)

    def test_random_logits(self):
        v = np.random.default_rng(0).normal(-5, 4, 200000).astype(np.float32)
        lv = D.quantise(v)
        for t in D.GRID:
            self.assertTrue(np.array_equal(lv >= D.threshold_level(float(t)), v > t), t)
        inside = (lv > 0) & (lv < 255)
        self.assertLessEqual(np.abs(D.dequantise(lv)[inside] - v[inside]).max(), 0.0501)

    def test_writer_reader_roundtrip_atomic(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "shard"
            frames = np.random.default_rng(0).integers(0, 255, (3, D.N_FOV, D.N_RNG), dtype=np.uint8)
            with mock.patch.object(S, "manifest_add"):   # the manifest needs a path under the store
                w = S.LogitWriter(folder, np.array([0, 2, 4]), np.array([0.0, 0.2, 0.4]), {"x": 1})
                w.add(frames[:2])
                self.assertFalse(folder.exists(), "a shard must not be visible before close()")
                w.add(frames[2:])
                w.close()
            self.assertTrue(S.logit_done(folder))
            r = S.LogitReader(folder)
            self.assertTrue(np.array_equal(r.frame(1), frames[1]))
            self.assertEqual(list(r.rows), [0, 2, 4])
            r.close()


class KeyTest(unittest.TestCase):
    def test_counts(self):
        c = D.stored_columns()
        counts = {k: len({D.input_key(r, k[1]) for r in v}) for k, v in c.items()}
        self.assertEqual(counts, {("raa_rc", "CR"): 22, ("raa_rc", "R"): 17, ("raa_rcl", "CLR"): 31, ("raa_rcl", "CR"): 1, ("ralf", "CLR"): 31, ("ralf", "CR"): 22, ("ralf", "R"): 17})

    def test_rows_is_the_report(self):
        from scripts.protocol_v3_report import TIERS
        self.assertEqual(sorted(sum(TIERS.values(), [])), sorted(D.SCEN))
        self.assertEqual(len(D.SCEN), 31)

    def test_hsmoke_camera_only_aliases_smoke(self):
        self.assertEqual(D.input_key("hsmoke_s3", "CR"), D.input_key("smoke_s3", "CR"))
        self.assertTrue(D.nc_derived("hsmoke_s3"))
        self.assertFalse(D.nc_derived("smoke_s3"))

    def test_reference_only(self):
        self.assertTrue(D.reference_only("L", "L", "night_s2"))
        self.assertTrue(D.reference_only("ralf", "CLR", "clean"))
        self.assertFalse(D.reference_only("ralf", "CLR", "mud_s3"))
        self.assertFalse(D.reference_only("raa_rc", "CR", "clean"))

    def test_spec_of_equals_the_protocols(self):
        from fusion.g1_protocol import spec_of
        for s in ["clean"] + [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (2, 3)]:
            self.assertEqual(D.spec_of(s), spec_of(s), s)

    def test_validation_logit_folder_is_the_view(self):
        from scoreboard.load import logit_folder
        self.assertEqual(logit_folder("raa_rc", "CR", None, "fifth", 0, "bike/ptbreeze.out", "val_assigned").parts[-3:], ("raa_rc_CR", "assigned", "bike_ptbreeze.out"))
        self.assertEqual(logit_folder("grt", None, None, "central", None, "bike/ptbreeze.out", "val_clean").parts[-3:], ("grt", "clean", "bike_ptbreeze.out"))
        self.assertEqual(logit_folder("grt", None, "mud_s3", "fifth", None, "outdoor/fifth").parts[-3:], ("grt", "r-mud_s3", "outdoor_fifth"))

    def test_no_final_trace_gets_through(self):
        for t in D.FINAL_TRACES:
            with self.assertRaises(ValueError):
                D.dev_only([t])
            with self.assertRaises(ValueError):
                D.gt_array(t)


class SkillTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.cd = rng.gamma(4, 0.4, 2000)
        self.f = rng.beta(4, 4, 2000)

    def test_fixed_map_against_itself_is_zero(self):
        s = skill_arrays(frame_df(self.cd, self.f), frame_df(self.cd, self.f), frame_df(self.cd, self.f))
        self.assertEqual(s["ss_cd"], 0.0)
        self.assertEqual(s["ss_f"], 0.0)
        self.assertEqual(s["ss_cd_ci"], (0.0, 0.0))
        self.assertEqual(state(s, "raa_rc", "CR", "mud_s3"), "unresolved")

    def test_perfect_prediction_is_one(self):
        s = skill_arrays(frame_df(np.zeros(2000), np.ones(2000)), frame_df(self.cd, self.f), frame_df(self.cd, self.f))
        self.assertEqual(s["ss_cd"], 1.0)
        self.assertEqual(s["ss_f"], 1.0)
        self.assertEqual(state(s, "raa_rc", "CR", "mud_s3"), "pass")
        self.assertEqual(state(s, "L", "L", "clean"), "reference")

    def test_empty_output_negative_skill(self):
        empty = np.full(2000, D.ON_EMPTY * D.RES)
        s = skill_arrays(frame_df(empty, np.zeros(2000)), frame_df(self.cd, self.f), frame_df(self.cd, self.f))
        self.assertLess(s["ss_cd"], 0)
        self.assertLess(s["ss_f"], 0)
        self.assertAlmostEqual(s["cd"], 5.592, places=3)
        self.assertEqual(state(s, "raa_rc", "CR", "mud_s3"), "below")

    def test_skill_joins_on_frames(self):
        a = frame_df(self.cd[:1000], self.f[:1000])
        s = skill_arrays(a, frame_df(self.cd, self.f), frame_df(self.cd, self.f))
        self.assertEqual(s["n"], 1000)
        self.assertEqual(s["ss_cd"], 0.0)


@unittest.skipUnless(REAL, "stride-4 caches not available")
class RealDataTest(unittest.TestCase):
    """Sampled frames of fifth: fast, and on the real caches."""

    def gt(self, r, t="outdoor/fifth"):
        return B.gt_frame(t, r)

    def test_fold_rows_are_separated(self):
        for fold, test in D.FOLDS.items():
            tr, va = D.assign_rows(fold, "train"), D.assign_rows(fold, "val")
            tt, tv = {x[0] for x in tr}, {x[0] for x in va}
            self.assertFalse((tt | tv) & set(test), "a baseline's traces overlap its test traces")
            self.assertFalse((tt | tv) & D.FINAL_TRACES)
            self.assertFalse({(t, r) for t, r, _ in tr} & {(t, r) for t, r, _ in va})
            self.assertGreater(len(tr), 1000)
            self.assertGreater(len(va), 500)

    def test_clean_lidar_on_clean_is_near_perfect(self):
        L = np.load(D.DATA / "cache/lidar_bev/u_clean/outdoor/fifth/occ.npy", mmap_mode="r")
        rows = np.arange(0, len(L), 400)
        cd, f = [], []
        for r in rows:
            g = self.gt(int(r))
            if not g.any():
                continue
            rec = M.frame_record(D.unpack(L[r]) & D.FOVM[:, None], g)
            cd.append(rec[M.COL["chamfer_m"]]), f.append(rec[M.COL["f05"]])
        fixed_cd, fixed_f = np.full(len(cd), 1.7), np.full(len(cd), 0.3)
        s = skill_arrays(frame_df(np.array(cd), np.array(f), dt=80.0), frame_df(fixed_cd, fixed_f, dt=80.0), frame_df(fixed_cd, fixed_f, dt=80.0))
        self.assertGreater(s["ss_cd"], 0.95)
        self.assertGreater(s["ss_f"], 0.95)

    def test_fixed_map_self_through_the_record_writer(self):
        g = self.gt(100)
        rec = M.frame_record(g, g)
        self.assertEqual(rec[M.COL["chamfer_m"]], 0.0)
        with tempfile.TemporaryDirectory() as d:
            order = np.argsort(-g[D.FOV_COLS].ravel().astype(int), kind="stable")
            np.save(Path(d) / "o.npy", order)
            n = int(g.sum())
            c = B.curve_frame((str(Path(d) / "o.npy"), (n,), "outdoor/fifth", 100))
            self.assertAlmostEqual(c[0, M.CURVE_VARS.index("chamfer_m")], 0.0, places=5)
            self.assertAlmostEqual(c[0, M.CURVE_VARS.index("f05")], 1.0, places=5)

    def test_recompute_reproduces_stored_metrics(self):
        for sensor, name in (("R", "v3_single_R_mud_s3"), ("C", "v3_single_C_night_s3"), ("L", "v3_single_L_mud_s3")):
            row = {"R": "mud_s3", "C": "night_s3", "L": "mud_s3"}[sensor]
            spec = D.SCEN[row]
            sub, k = {"R": ("radar_bev", "radar"), "C": ("camera_bev", "camera"), "L": ("lidar_bev", "lidar")}[sensor]
            arr = np.load(D.DATA / "cache" / sub / spec[k] / "outdoor/fifth" / ("prob.npy" if sensor == "R" else "occ.npy"), mmap_mode="r")
            z = np.load(D.DATA / "results/chamfer" / name / "outdoor/fifth/metrics.npz")
            for r in range(0, len(arr), 800):
                p = (np.asarray(arr[r]) >= 3) if sensor == "R" else D.unpack(arr[r])
                rec = M.frame_record(p & D.FOVM[:, None], self.gt(r))
                self.assertAlmostEqual(float(rec[M.COL["chamfer_m"]]), float(z["chamfer_m"][r]), places=4, msg=(sensor, r))
                self.assertAlmostEqual(float(rec[M.COL["f05"]]), float(z["f05"][r]), places=4, msg=(sensor, r))

    def test_shuffled_frames_lower_the_skill(self):
        L = np.load(D.DATA / "cache/lidar_bev/u_clean/outdoor/fifth/occ.npy", mmap_mode="r")
        rows = np.arange(500, len(L) - 500, 300)
        match, shuf = [], []
        for r in rows:
            r = int(r)
            p = D.unpack(L[r]) & D.FOVM[:, None]
            match.append(M.frame_record(p, self.gt(r))[M.COL["f05"]])
            shuf.append(M.frame_record(p, self.gt((r + 3000) % len(L)))[M.COL["f05"]])
        self.assertLess(np.mean(shuf) + 0.3, np.mean(match))

    def test_row_shift_degrades(self):
        L = np.load(D.DATA / "cache/lidar_bev/u_clean/outdoor/fifth/occ.npy", mmap_mode="r")
        r = 2000
        self.assertLess(M.frame_record(D.unpack(L[r]) & D.FOVM[:, None], self.gt(r + 20))[M.COL["f05"]], M.frame_record(D.unpack(L[r]) & D.FOVM[:, None], self.gt(r))[M.COL["f05"]])


_STORE = D.SWEEP_ROOT / "scoreboard"


@unittest.skipUnless((_STORE / "reports/gate_tier1.md").exists(), "the finished store is not available")
class FinishedStoreTest(unittest.TestCase):
    """The tests named in the brief, on the real records (read-only)."""

    def base(self, fold, variant, split="test"):
        z = np.load(_STORE / "records" / split / fold / f"baseline__{variant}.npz")
        c = [str(x) for x in z["columns"]]
        return pd.DataFrame({"chamfer_m": z["rec"][:, c.index("chamfer_m")], "f05": z["rec"][:, c.index("f05")], "trace": z["trace"].astype(str), "frame": z["row"], "ts": z["ts"]})

    def single(self, fold, sensor, variant, trace):
        z = np.load(_STORE / "records/test" / fold / f"{sensor}__{variant}__{trace.replace('/', '_')}.npz")
        c = [str(x) for x in z["columns"]]
        return pd.DataFrame({"chamfer_m": z["rec"][:, c.index("chamfer_m")], "f05": z["rec"][:, c.index("f05")], "trace": trace, "frame": z["row"], "ts": z["ts"]})

    def test_every_baseline_pair_against_itself_is_zero(self):
        for fold in D.FOLDS:
            for v in ("fixed", "ring", "platform", "onetrace"):
                for target in ("cd", "f"):
                    b = self.base(fold, f"{v}_{target}")
                    s = skill_arrays(b, b, b)
                    self.assertEqual((s["ss_cd"], s["ss_f"]), (0.0, 0.0), (fold, v, target))

    def test_clean_lidar_on_clean_row_is_near_one(self):
        for fold, traces in D.FOLDS.items():
            m = pd.concat([self.single(fold, "L", "u_clean", t) for t in traces], ignore_index=True)
            s = skill_arrays(m, self.base(fold, "fixed_cd"), self.base(fold, "fixed_f"))
            self.assertGreater(s["ss_cd"], 0.98, fold)
            self.assertGreater(s["ss_f"], 0.98, fold)

    def test_lidar_dropout_is_empty_and_negative(self):
        for fold, traces in D.FOLDS.items():
            m = pd.concat([self.single(fold, "L", "full_dropout", t) for t in traces], ignore_index=True)
            s = skill_arrays(m, self.base(fold, "fixed_cd"), self.base(fold, "fixed_f"))
            self.assertAlmostEqual(s["cd"], 5.592, places=3)
            self.assertLess(s["ss_cd"], 0)
            self.assertLess(s["ss_f"], 0)

    def test_stored_timestamps_equal_gt(self):
        for fold, traces in D.FOLDS.items():
            for t in traces:
                f = _STORE / "logits/test" / fold / "s0/raa_rc_CR" / D.input_key("mud_s3", "CR") / t.replace("/", "_")
                ts = np.load(D.DATA / "cache/lidar_bev/clean" / t / "ts.npy")
                self.assertTrue(np.array_equal(np.load(f / "ts.npy"), ts[np.load(f / "rows.npy")]))

    def test_swap_lowers_the_score_of_a_real_map(self):
        for fold, traces in D.FOLDS.items():
            f = _STORE / "records/test" / fold / "s0/raa_rc_CR__swap" / f"{D.input_key('clean', 'CR')}__{traces[0].replace('/', '_')}.npz"
            r = _STORE / "records/test" / fold / "s0/raa_rc_CR__r1" / f"{D.input_key('clean', 'CR')}__{traces[0].replace('/', '_')}.npz"
            sw, ma = np.load(f), np.load(r)
            c = [str(x) for x in sw["columns"]].index("f05")
            matched = ma["rec"][np.isin(ma["row"], sw["row"]), c].mean()
            self.assertLess(sw["rec"][:, c].mean() + 0.2, matched, fold)

    def test_validation_logits_and_records_read_from_the_store(self):
        import scoreboard.load as L
        with mock.patch.object(L, "ROOT", _STORE):
            row, _, lv = next(L.logits("raa_rc", "CR", None, "ptbreeze", 0, "outdoor/fifth", split="val_assigned", decode=False))
            self.assertEqual(lv.shape, (D.N_FOV, D.N_RNG))
            next(L.logits("grt", None, None, "ptbreeze", None, "outdoor/fifth", split="val_clean"))
            self.assertEqual(sorted(set(L.records("raa_rc", "CR", None, "ptbreeze", 0, split="val_clean", columns=["f05"])["trace"])), L.val_traces("ptbreeze"))
            with self.assertRaises(FileNotFoundError):    # a missing validation shard must not shrink the result
                L.records("raa_rc", "CR", None, "ptbreeze", 7, split="val_clean", columns=["f05"])

    def test_selection_never_saw_a_test_or_final_trace(self):
        import json
        for fold, test in D.FOLDS.items():
            s = json.load(open(_STORE / "baselines" / fold / "selection.json"))
            for v in ("fixed", "ring", "platform"):
                self.assertFalse(set(s[v]["val_traces"]) & (set(test) | D.FINAL_TRACES), (fold, v))
            z = np.load(_STORE / "baselines" / fold / "trace_sums.npz")
            self.assertFalse({str(t) for t in z["traces"]} & (set(test) | D.FINAL_TRACES), fold)


if __name__ == "__main__":
    unittest.main()
