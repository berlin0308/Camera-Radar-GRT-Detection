"""The robust C+R pair (docs/designs/v5-robust-train.md section 0a): the draws (section 0's assignment, two modalities), the dataset's specs and inputs
(GRT maps, CFAR meta, resume), the trainer and forward wrappers, the C+L columns' hashes untouched, the guard's arithmetic and the CFAR build's helpers.
CPU only, synthetic data."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CLEAN = {"camera": "clean", "radar": "clean", "keep_cam": 1.0, "keep_rad": 1.0}


class DrawTest(unittest.TestCase):
    def test_draw_specs(self):
        from sbev.v5r_cr import draw_spec
        self.assertEqual(draw_spec(None, None), CLEAN)
        self.assertEqual(draw_spec("snow_s2", None), {"camera": "snow_s2", "radar": "snow_s2", "keep_cam": 1.0, "keep_rad": 1.0})
        self.assertEqual(draw_spec("rain_s1", "camera"), {"camera": "rain_s1", "radar": "rain_s1", "keep_cam": 0.0, "keep_rad": 1.0})
        self.assertEqual(draw_spec(None, "radar"), {**CLEAN, "keep_rad": 0.0})
        for bad in (("rain_s3", None), ("smoke_s1", None), ("mud_s2", None), (None, "lidar")):
            with self.assertRaises(AssertionError):
                draw_spec(*bad)

    def test_summary_two_modalities_and_section_0_assignment(self):
        from sbev.v5r import assign
        from sbev.v5r_cr import MODS, summary
        s = summary(0, 43680, 200_000)
        self.assertEqual(s["modalities"], ["camera", "radar"])
        self.assertEqual(list(MODS), ["camera", "radar"])
        self.assertEqual(s["assigned"], {c: 10920 for c in ("rain_s1", "rain_s2", "snow_s1", "snow_s2")})
        import hashlib
        self.assertEqual(s["assign_sha256"], hashlib.sha256(assign(43680, 0).tobytes()).hexdigest())   # the C+L columns' assignment
        self.assertAlmostEqual(s["draws_clean"], 0.25, delta=0.005)
        for m in MODS:
            self.assertAlmostEqual(s["draws_drop"][m], 0.25, delta=0.005)


class RowSetTest(unittest.TestCase):
    def make(self, n_items=50, n_draws=400):
        from sbev.v5r_cr import rowset_class
        cls = rowset_class(0, n_items, n_draws)
        items = [("bike/x", 8 * i, CLEAN) for i in range(n_items)]
        return cls, items, np.random.default_rng(0).integers(0, n_items, n_draws)

    def test_resume_keeps_each_draws_spec(self):
        cls, items, draws = self.make()
        full = cls(items, "grt", order=draws)
        for off in (0, 40, 395):
            part = cls(items, "cfar", order=draws[off:])
            for j in range(min(5, len(draws) - off)):
                self.assertEqual(part.spec_of(j), full.spec_of(off + j))

    def test_specs_match_the_schedule(self):
        from sbev.v5r import SEEN, assign, schedule
        cls, items, draws = self.make()
        ds = cls(items, "grt", order=draws)
        a = assign(50, 0)
        clean, drop = schedule(400, 2, 0)
        for j in range(400):
            i, s = ds.spec_of(j)
            want = "clean" if clean[j] else SEEN[a[i]]
            self.assertEqual((s["camera"], s["radar"]), (want, want))
            self.assertEqual((s["keep_cam"], s["keep_rad"]), (0.0 if drop[j] == 0 else 1.0, 0.0 if drop[j] == 1 else 1.0))

    def test_validation_is_clean_and_other_kinds_are_refused(self):
        cls, items, _ = self.make()
        val = cls(items[:5], "cfar")
        self.assertFalse(val.training)
        self.assertTrue(all(val.spec_of(j)[1] == CLEAN for j in range(5)))
        for kind in ("none", "lgrt", "grt5"):
            with self.assertRaises(AssertionError):
                cls(items, kind, order=np.arange(400) % 50)
        with self.assertRaises(AssertionError):
            cls(items[:-1], "grt", order=np.arange(400) % 49)


class SourcesTest(unittest.TestCase):
    def setUp(self):
        from sbev.common_v5 import DEGRADATION_V5, config_sha256
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "v5"
        rows = np.array([0, 8, 16])
        for sub, name, arr in (("frames/rain_s1", "rgb", np.full((3, 240, 448, 3), 7, np.uint8)),
                               ("radar_bev/rain_s1", "prob", np.arange(3, dtype=np.uint8)[:, None, None].repeat(1024, 1).repeat(256, 2))):
            d = self.root / "v5r/cache" / sub / "bike/x"
            d.mkdir(parents=True)
            np.save(d / f"{name}.npy", arr)
            np.save(d / "rows.npy", rows)
        self.stamp_ok = json.dumps({"sha256": config_sha256(DEGRADATION_V5)})
        (self.root / "v5r/cache/radar_bev/rain_s1/bike/x/v5_degradation.json").write_text(self.stamp_ok)
        self.meta_dir = self.root / "v5r/cache/cfar_meta/rain_s1/bike/x"
        self.meta_dir.mkdir(parents=True)
        q = mock.patch.dict(os.environ, {"V5_ROOT": str(self.root)})
        q.start()
        self.addCleanup(q.stop)

    def sources(self, radar):
        from sbev.data_v5 import SourcesV5
        from sbev.v5r_cr import sources_class
        p = mock.patch.object(SourcesV5, "__init__", lambda self, r, grt5_set=None: (setattr(self, "radar", r), None)[1])
        p.start()
        self.addCleanup(p.stop)
        return sources_class()(radar)

    def test_grt_reads_the_section_0_store(self):
        src = self.sources("grt")
        self.assertEqual(int(src.image("bike/x", 8, "rain_s1")[0, 0, 0]), 7)
        self.assertEqual(int(src.prob("bike/x", 16, "rain_s1")[0, 0]), 2)
        with self.assertRaises(KeyError):
            src.prob("bike/x", 4, "rain_s1")

    def test_cfar_meta_reads_the_new_store_only_when_stamped(self):
        from sbev.radar_meta import MetaSource
        src = self.sources("cfar")
        calls = []
        with mock.patch.object(MetaSource, "meta", lambda self, v, t, row: calls.append((str(self.cache), v, t, row)) or np.ones((4, 224, 384), np.float32)):
            with self.assertRaises(SystemExit):
                src.meta("bike/x", 8, "rain_s1")                                   # not stamped yet
            (self.meta_dir / "v5_degradation.json").write_text(self.stamp_ok)
            src = self.sources("cfar")
            self.assertEqual(src.meta("bike/x", 8, "rain_s1").shape, (4, 224, 384))
        self.assertEqual(calls, [(str(self.root / "v5r/cache/cfar_meta"), "rain_s1", "bike/x", 8)])

    def test_clean_and_unseen_variants_go_to_the_clean_trained_readers(self):
        from sbev.data_v5 import SourcesV5
        src = self.sources("cfar")
        with mock.patch.object(SourcesV5, "meta", lambda self, t, row, v: ("base", v)), mock.patch.object(SourcesV5, "prob", lambda self, t, row, v: ("base", v)):
            self.assertEqual(src.meta("bike/x", 8, "clean"), ("base", "clean"))
            self.assertEqual(src.prob("bike/x", 8, "rain_s3"), ("base", "rain_s3"))


class WrapperTest(unittest.TestCase):
    def test_hashes_extend_v5_and_leave_the_c_l_columns_alone(self):
        from sbev.common_v5 import weight_hashes_v5
        from sbev.v5r import V5R_FILES, weight_hashes_v5r
        from sbev.v5r_cr import V5R_CR_FILES, weight_hashes_v5r_cr
        h = weight_hashes_v5r_cr()
        self.assertEqual({k: v for k, v in h.items() if k not in V5R_CR_FILES}, weight_hashes_v5())
        self.assertEqual(V5R_FILES, ["sbev/v5r.py", "sbev/train_v5r.py"])
        self.assertNotIn("sbev/v5r_cr.py", weight_hashes_v5r())

    def test_c_l_runs_still_match_their_recorded_hashes(self):
        """sbev/v5r.py and sbev/train_v5r.py are unchanged: the trained C+L runs' recorded v5r hashes still equal the checkout's (where the store exists)."""
        from sbev.v5r import weight_hashes_v5r
        try:
            from sbev.v5r import v5r_root
            cfg = v5r_root() / "runs/c_l_v5r_fifth_s0/run_config.json"
        except Exception:
            self.skipTest("no v5 store")
        if not cfg.exists():
            self.skipTest("no c_l_v5r run here")
        rec = json.loads(cfg.read_text())["code"]
        now = weight_hashes_v5r()
        for f in ("sbev/v5r.py", "sbev/train_v5r.py"):
            self.assertEqual(rec[f], now[f], f)

    def test_trainer_refuses_other_columns_folds_and_seeds(self):
        from sbev.train_v5r_cr import main
        for argv in (["--column", "cr_grt", "--fold", "fifth"], ["--column", "c_l_v5r", "--fold", "fifth"],
                     ["--column", "cr_grt_v5r", "--fold", "central"], ["--column", "cr_cfar_v5r", "--fold", "fifth", "--seed", "1"]):
            with self.assertRaises(SystemExit):
                main(argv)

    def test_names_are_restored_and_the_run_config_records_the_draws(self):
        import fusion.dev_split as DS
        import sbev.data_v5 as D
        import sbev.train_v5 as T
        from sbev.train_v5r_cr import v5r_cr_names
        before = (T.COLUMNS_V5, D.RowSetV5, T.weight_hashes_v5, DS.write_run_config)
        got = {}
        with mock.patch("sbev.v5r.train_items", lambda fold="fifth": [None] * 100), mock.patch.object(DS, "write_run_config", lambda *a, **k: got.update(k)):
            with v5r_cr_names("cr_cfar_v5r", 0, True):
                self.assertEqual(T.COLUMNS_V5["cr_cfar_v5r"][1], "cfar")
                self.assertEqual(D.RowSetV5.__name__, "RowSetV5rCr")
                DS.write_run_config("d", [], [], [], training="clean frames only, uniform draws")
            before_inner = (T.COLUMNS_V5, D.RowSetV5, T.weight_hashes_v5)
        self.assertEqual(before[:3], before_inner)
        self.assertTrue(got["training"].startswith("v5r option C (section 0a)"))
        self.assertEqual(got["v5r"]["mirrors"], "cr_cfar")
        self.assertEqual(got["v5r"]["modalities"], ["camera", "radar"])

    def test_forward_refuses_other_columns(self):
        from sbev.forward_v5r_cr import main
        for argv in (["--column", "cr_grt", "--fold", "fifth", "--split", "test"], ["--column", "cr_grt_v5r", "--fold", "central", "--split", "test"]):
            with self.assertRaises(SystemExit):
                main(argv)


class GuardTest(unittest.TestCase):
    def done(self, trained=(), smoke=(), fwd=()):
        from sbev.v5r_cr_guard import COLUMNS
        return {"trained": {c: c in trained for c in COLUMNS}, "smoke": {c: c in smoke for c in COLUMNS}, "forwarded": {c: c in fwd for c in COLUMNS}}

    def test_window_starts_at_step_300_of_the_process_and_closes_after_an_hour(self):
        from sbev.v5r_cr_guard import step_window
        rows = [{"step": 12550, "steps_per_s": 0.1}]
        st, r = step_window({}, rows, 0.0)
        self.assertEqual((st["step0"], st.get("ref"), r), (12500, None, None))
        st, r = step_window(st, rows + [{"step": 12800}], 100.0)
        self.assertEqual((st["ref"], r), ([100.0, 12800], None))
        st, r = step_window(st, rows + [{"step": 13800}], 2000.0)
        self.assertIsNone(r)                                                       # under an hour
        st, r = step_window(st, rows + [{"step": 15000}], 3700.0)
        self.assertAlmostEqual(r, 2200 / 3600)
        self.assertEqual(st["rates"], [r])

    def test_other_runs_and_fixed_rest(self):
        from sbev.v5r_cr_guard import FALLBACK_RATE, SLACK, fixed_rest, other_runs
        d = self.done()
        self.assertAlmostEqual(other_runs(d, "cr_grt_v5r", []), 25000 / FALLBACK_RATE / 3600 * SLACK)
        self.assertAlmostEqual(other_runs(d, "cr_grt_v5r", [0.6, 0.5]), 25000 / 0.5 / 3600 * SLACK)
        self.assertEqual(other_runs(self.done(trained=("cr_cfar_v5r",)), "cr_grt_v5r", [0.5]), 0)
        self.assertAlmostEqual(fixed_rest(d), 2 * (0.15 + 0.8))
        self.assertAlmostEqual(fixed_rest(self.done(smoke=("cr_grt_v5r",), fwd=("cr_grt_v5r",))), 0.95)

    def test_watch_verdicts(self):
        from sbev.v5r_cr_guard import watch
        tmp = Path(tempfile.mkdtemp())
        log = tmp / "log.jsonl"
        log.write_text("\n".join(json.dumps({"step": s, "steps_per_s": 0.6}) for s in range(50, 2001, 50)) + "\n")
        active = {"cr_grt_v5r": {"log": str(log), "skip": 0, "start": 0.0, "gpu": 2}}
        d = self.done(smoke=("cr_grt_v5r", "cr_cfar_v5r"))
        v, st, rates = watch("cr_grt_v5r", 3600.0, 0.5, active, d, {}, {})
        self.assertTrue(v.startswith("wait"), v)
        st = {"step0": 0, "ref": [0.0, 300], "rates": []}
        v, st, rates = watch("cr_grt_v5r", 3600.0, 0.5, active, d, st, {})     # 1700 steps in 1 h: 0.47 steps/s
        self.assertTrue(v.startswith("ok"), v)
        self.assertEqual(len(rates["cr_grt_v5r"]), 1)
        st = {"step0": 0, "ref": [0.0, 300], "rates": [0.2]}
        log.write_text("\n".join(json.dumps({"step": s, "steps_per_s": 0.1}) for s in range(50, 801, 50)) + "\n")
        v, *_ = watch("cr_grt_v5r", 3600.0, 0.5, active, d, st, {})             # 500 steps in 1 h: two windows under 0.25
        self.assertTrue(v.startswith("stop: two window rates"), v)
        v, *_ = watch("cr_grt_v5r", 3600.0, 40.9, active, d, {}, {})            # booked + elapsed + forwards pass 41.3
        self.assertTrue(v.startswith("stop: booked"), v)

    def test_projection_for_a_new_run(self):
        from sbev.v5r_cr_guard import project_new
        p, ok = project_new("cr_cfar_v5r", 14.0, self.done(trained=("cr_grt_v5r",), smoke=("cr_grt_v5r", "cr_cfar_v5r"), fwd=("cr_grt_v5r",)), {"cr_grt_v5r": [0.58]})
        self.assertAlmostEqual(p, 14.0 + 25000 / 0.58 / 3600 * 1.1 + 0.8)
        self.assertTrue(ok)
        p, ok = project_new("cr_cfar_v5r", 30.0, self.done(trained=("cr_grt_v5r",)), {"cr_grt_v5r": [0.58]})
        self.assertFalse(ok)


class BuildTest(unittest.TestCase):
    def test_same_plan(self):
        from sbev.v5r_cr_build import same_plan
        a = {"rain_s1": {"bike/x": np.array([0, 8])}, "snow_s1": {"bike/y": np.array([4])}}
        self.assertTrue(same_plan(a, {k: dict(v) for k, v in a.items()}))
        self.assertFalse(same_plan(a, {"rain_s1": {"bike/x": np.array([0, 12])}, "snow_s1": {"bike/y": np.array([4])}}))
        self.assertFalse(same_plan(a, {"rain_s1": a["rain_s1"]}))

    def test_finished_needs_the_planned_rows(self):
        from sbev.v5r_cr_build import finished
        d = Path(tempfile.mkdtemp())
        self.assertFalse(finished(d, np.array([0, 8])))
        np.save(d / "rows.npy", np.array([0, 8]))
        self.assertTrue(finished(d, np.array([0, 8])))
        self.assertFalse(finished(d, np.array([0, 12])))

    def test_compare_meta(self):
        from sbev.v5r_cr_build import compare_meta
        tmp = Path(tempfile.mkdtemp())
        for name, last in (("a", 1.0), ("b", 2.0)):
            d = tmp / name
            d.mkdir()
            np.save(d / "frames.npy", np.array([10, 11]))
            np.save(d / "rts.npy", np.array([0.0, 0.05]))
            np.save(d / "offs.npy", np.array([0, 1, 2]))
            np.save(d / "dets.npy", np.array([[1.0] * 6, [last] * 6]))
            np.save(d / "rows.npy", np.array([0]))
        self.assertEqual(compare_meta(tmp / "a", tmp / "a"), (2, 0))
        self.assertEqual(compare_meta(tmp / "a", tmp / "b"), (2, 1))


if __name__ == "__main__":
    unittest.main()
