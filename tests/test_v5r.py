"""v5 robust training, option C (docs/designs/v5-robust-train.md): the assignment, the per-draw mixture and dropout, the dataset's specs and inputs (resume
included), the trainer and forward wrappers, the guard's arithmetic, the memory bound and the builder's helpers. CPU only, synthetic data."""
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]


class AssignmentTest(unittest.TestCase):
    def test_balanced_deterministic_and_seeded(self):
        from sbev.v5r import SEEN, assign
        a = assign(43680, 0)
        self.assertEqual(np.bincount(a).tolist(), [10920] * len(SEEN))
        self.assertTrue(np.array_equal(a, assign(43680, 0)))
        self.assertFalse(np.array_equal(a, assign(43680, 1)))
        b = assign(10, 0)
        self.assertLessEqual(np.bincount(b, minlength=4).max() - np.bincount(b, minlength=4).min(), 1)

    def test_seen_conditions_are_rain_and_snow_s1_s2_only(self):
        from sbev.v5r import SEEN
        self.assertEqual(SEEN, ("rain_s1", "rain_s2", "snow_s1", "snow_s2"))

    def test_schedule_rates(self):
        from sbev.v5r import P_CLEAN, P_MD, schedule
        n = 1_000_000
        for m in (2, 3):
            clean, drop = schedule(n, m, 0)
            self.assertAlmostEqual(clean.mean(), P_CLEAN, delta=0.003)
            self.assertAlmostEqual((drop >= 0).mean(), P_MD, delta=0.003)
            for k in range(m):
                self.assertAlmostEqual((drop == k).mean(), P_MD / m, delta=0.003)
            self.assertEqual(set(np.unique(drop).tolist()), set(range(-1, m)))
        c2, d2 = schedule(1000, 3, 0)
        c3, d3 = schedule(1000, 3, 0)
        self.assertTrue(np.array_equal(c2, c3) and np.array_equal(d2, d3))

    def test_mixture_and_dropout_are_independent_of_the_draws(self):
        """The draws (which frame) are train_v5's default_rng(seed); the v5r streams use other seeds, so the clean-trained runs' frame order is kept."""
        from sbev.v5r import schedule
        draws = np.random.default_rng(0).integers(0, 43680, 1000)
        clean, _ = schedule(1000, 2, 0)
        self.assertFalse(np.array_equal(clean, np.random.default_rng(0).random(1000) < 0.25))
        self.assertTrue(np.array_equal(draws, np.random.default_rng(0).integers(0, 43680, 1000)))


class SpecTest(unittest.TestCase):
    def test_draw_specs(self):
        from sbev.v5r import draw_spec
        self.assertEqual(draw_spec(None, None), {"camera": "clean", "radar": "clean", "lidar": "u_clean", "keep_cam": 1.0, "keep_rad": 1.0})
        self.assertEqual(draw_spec("snow_s2", None), {"camera": "snow_s2", "radar": "snow_s2", "lidar": "u_snow_s2", "keep_cam": 1.0, "keep_rad": 1.0})
        self.assertEqual(draw_spec("rain_s1", "camera")["keep_cam"], 0.0)
        self.assertEqual(draw_spec("rain_s1", "radar")["keep_rad"], 0.0)
        self.assertEqual(draw_spec(None, "lidar")["lidar"], "full_dropout")          # the full_dropout row's empty map
        self.assertEqual(draw_spec("rain_s2", "lidar")["camera"], "rain_s2")
        for bad in (("rain_s3", None), ("smoke_s1", None), ("mud_s2", None), (None, "gps")):
            with self.assertRaises(AssertionError):
                draw_spec(*bad)

    def test_held_out_conditions_never_appear(self):
        from sbev.v5r import MODALITIES, SEEN, assign, draw_spec, schedule
        a = assign(500, 0)
        clean, drop = schedule(4000, 3, 0)
        seen = set()
        for g in range(4000):
            s = draw_spec(None if clean[g] else SEEN[a[g % 500]], None if drop[g] < 0 else MODALITIES["lgrt"][drop[g]])
            seen |= {s["camera"], s["radar"], s["lidar"]}
        self.assertEqual(seen - {"clean", "u_clean", "full_dropout"}, set(SEEN) | {"u_" + c for c in SEEN})


class RowSetTest(unittest.TestCase):
    """RowSetV5r on fake sources: what a draw reads, and that a resume (order = draws[offset:]) keeps every draw's spec."""

    def make(self, kind="lgrt", n_items=50, n_draws=400):
        from sbev.v5r import rowset_class
        cls = rowset_class(0, n_items, n_draws)
        items = [("bike/x", 8 * i, {"camera": "clean", "radar": "clean", "keep_cam": 1.0, "keep_rad": 1.0}) for i in range(n_items)]
        draws = np.random.default_rng(0).integers(0, n_items, n_draws)
        return cls, items, draws

    def test_resume_keeps_each_draws_spec(self):
        cls, items, draws = self.make()
        full = cls(items, "lgrt", order=draws)
        for off in (0, 40, 395):
            part = cls(items, "lgrt", order=draws[off:])
            for j in range(min(5, len(draws) - off)):
                self.assertEqual(part.spec_of(j), full.spec_of(off + j))

    def test_validation_is_clean(self):
        cls, items, _ = self.make()
        val = cls(items[:5], "lgrt")
        self.assertFalse(val.training)
        for j in range(5):
            self.assertEqual(val.spec_of(j)[1]["lidar"], "u_clean")
            self.assertEqual(val.spec_of(j)[1]["camera"], "clean")

    def test_two_modalities_for_c_l(self):
        cls, items, draws = self.make("l")
        ds = cls(items, "l", order=draws)
        specs = [ds.spec_of(j)[1] for j in range(len(draws))]
        self.assertTrue(all(s["keep_rad"] == 1.0 for s in specs))                  # C+L has no radar to drop
        self.assertTrue(any(s["keep_cam"] == 0.0 for s in specs) and any(s["lidar"] == "full_dropout" for s in specs))

    def test_item_count_must_match(self):
        cls, items, draws = self.make()
        with self.assertRaises(AssertionError):
            cls(items[:-1], "lgrt", order=draws)


class SourcesTest(unittest.TestCase):
    def setUp(self):
        from sbev.common_v5 import DEGRADATION_V5, config_sha256
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "v5"
        rows = np.array([0, 8, 16])
        self.occ = np.zeros((3, 1024, 256), bool)
        self.occ[1, 5, 7] = True
        for sub, name, arr in (("frames/rain_s1", "rgb", np.full((3, 240, 448, 3), 7, np.uint8)),
                               ("lidar_bev/u_rain_s1", "occ", np.packbits(self.occ, axis=-1)),
                               ("radar_bev/rain_s1", "prob", np.arange(3, dtype=np.uint8)[:, None, None].repeat(1024, 1).repeat(256, 2))):
            d = self.root / "v5r/cache" / sub / "bike/x"
            d.mkdir(parents=True)
            np.save(d / f"{name}.npy", arr)
            np.save(d / "rows.npy", rows)
        self.stamp = self.root / "v5r/cache/radar_bev/rain_s1/bike/x/v5_degradation.json"
        self.stamp.write_text(json.dumps({"sha256": config_sha256(DEGRADATION_V5)}))

    def sources(self):
        """The SourcesV5r class inside rowset_class, with SourcesV5xl's own readers stubbed."""
        from sbev.data_v5xl import SourcesV5xl
        from sbev.v5r import rowset_class
        cls = rowset_class(0, 3, 10)
        p = mock.patch.object(SourcesV5xl, "__init__", lambda self, kind: (setattr(self, "kind", kind), setattr(self, "_lidar", {}), None)[2])
        p.start()
        self.addCleanup(p.stop)
        q = mock.patch.dict(os.environ, {"V5_ROOT": str(self.root)})
        q.start()
        self.addCleanup(q.stop)
        return cls.Sources("lgrt")

    def test_reads(self):
        src = self.sources()
        self.assertEqual(int(src.image("bike/x", 8, "rain_s1")[0, 0, 0]), 7)
        self.assertTrue(np.array_equal(src.lidar("bike/x", 8, "u_rain_s1"), self.occ[1].astype(np.uint8)))
        self.assertEqual(int(src.prob("bike/x", 16, "rain_s1")[0, 0]), 2)
        with self.assertRaises(KeyError):
            src.prob("bike/x", 4, "rain_s1")                                       # a row the store does not hold

    def test_unstamped_radar_is_refused(self):
        self.stamp.write_text(json.dumps({"sha256": "0" * 64}))
        src = self.sources()
        with self.assertRaises(SystemExit):
            src.prob("bike/x", 0, "rain_s1")


class WrapperTest(unittest.TestCase):
    def test_weight_hashes_cover_v5xl_and_v5r_and_survive_the_forward_swap(self):
        from sbev.forward_v5r import v5r_forward_names
        from sbev.train_v5xl import V5XL_FILES, weight_hashes_v5xl
        from sbev.v5r import V5R_FILES, weight_hashes_v5r
        h = weight_hashes_v5r()
        self.assertTrue(set(V5XL_FILES + V5R_FILES) <= set(h))
        self.assertEqual({k: v for k, v in h.items() if k not in V5R_FILES}, weight_hashes_v5xl())
        with v5r_forward_names():
            import sbev.train_v5xl as TL
            self.assertEqual(TL.weight_hashes_v5xl(), h)                            # no recursion through the swapped name
            self.assertEqual(sorted(TL.COLUMNS_V5XL), ["c_l_v5r", "cl_r_grt_v5r"])
        import sbev.train_v5xl as TL
        self.assertIn("c_l", TL.COLUMNS_V5XL)

    def test_forward_checks_todays_hashes_exactly(self):
        """A v5r run records today's hashes; v5x_equiv's audited map (for the older v5x runs) must not rewrite them (the 11/19 smoke failure)."""
        import sbev.v5x_equiv as EQ
        from sbev.forward_v5r import v5r_forward_names
        from sbev.v5r import weight_hashes_v5r
        h = weight_hashes_v5r()
        with v5r_forward_names():
            from sbev.v5x_equiv import check_weight_code       # as forward_v5xl.main imports it
            check_weight_code(dict(h), h, "v5xl")
            bad = {**h, "sbev/v5r.py": "0" * 64}
            with self.assertRaises(SystemExit):
                check_weight_code(bad, h, "v5xl")
        self.assertIsNot(EQ.check_weight_code, check_weight_code)  # restored

    def test_trainer_refuses_other_columns_folds_and_seeds(self):
        from sbev.train_v5r import main
        for argv in (["--column", "c_l", "--fold", "fifth"], ["--column", "c_l_v5r", "--fold", "central"],
                     ["--column", "c_l_v5r", "--fold", "fifth", "--seed", "1"]):
            with self.assertRaises(SystemExit):
                main(argv)

    def test_names_are_restored(self):
        import fusion.dev_split as DS
        import sbev.data_v5 as D
        import sbev.train_v5 as T
        from sbev.train_v5r import v5r_names
        before = (T.COLUMNS_V5, D.RowSetV5, T.weight_hashes_v5, DS.write_run_config)
        with mock.patch("sbev.v5r.train_items", lambda fold="fifth": [None] * 43680):
            with v5r_names("cl_r_grt_v5r", 0, True):
                self.assertEqual(T.COLUMNS_V5["cl_r_grt_v5r"][1], "lgrt")
                self.assertEqual(D.RowSetV5.__name__, "RowSetV5r")
        self.assertEqual(before, (T.COLUMNS_V5, D.RowSetV5, T.weight_hashes_v5, DS.write_run_config))

    def test_run_config_records_the_draws(self):
        import fusion.dev_split as DS
        from sbev.train_v5r import v5r_names
        got = {}
        with mock.patch("sbev.v5r.train_items", lambda fold="fifth": [None] * 100), mock.patch.object(DS, "write_run_config", lambda *a, **k: got.update(k)):
            with v5r_names("c_l_v5r", 0, True):
                DS.write_run_config("d", [], [], [], training="clean frames only, uniform draws")
        self.assertTrue(got["training"].startswith("v5r option C"))
        self.assertEqual(got["v5r"]["modalities"], ["camera", "lidar"])
        self.assertEqual(got["v5r"]["mirrors"], "c_l")
        self.assertEqual(sum(got["v5r"]["assigned"].values()), 100)


class GuardTest(unittest.TestCase):
    def test_window_rate(self):
        from sbev.v5r_guard import window_rate
        rows = [{"step": 50}, {"step": 300}]
        self.assertEqual(window_rate(rows[:1], None, 0, 200, 100), (None, None))       # not past --after
        r, ref = window_rate(rows, None, 1000, 200, 100)
        self.assertIsNone(r)
        self.assertEqual(ref, (1000, 300))
        r, ref2 = window_rate(rows + [{"step": 350}], ref, 1050, 200, 100)              # inside the window
        self.assertIsNone(r)
        r, ref3 = window_rate(rows + [{"step": 400}], ref, 1200, 200, 100)
        self.assertAlmostEqual(r, 0.5)
        self.assertEqual(ref3[:2], (1200, 400))
        r, _ = window_rate(rows + [{"step": 410}], ref3, 1250, 200, 100)                # last window's rate until the next one ends
        self.assertAlmostEqual(r, 0.5)

    def test_projection(self):
        from sbev.v5r_guard import FALLBACK_RATE, FORWARD_H, projection
        tmp = Path(tempfile.mkdtemp())
        log = tmp / "log.jsonl"
        log.write_text(json.dumps({"step": 5000, "steps_per_s": 0.5}) + "\n")
        runs = {"a": {"log": str(log), "skip": 0, "start": 0.0}}
        p = projection(10.0, runs, {"a": 0.5}, 3600.0, 25000)
        self.assertAlmostEqual(p, 10 + FORWARD_H + 1 + 20000 / 0.5 / 3600)
        p_cum = projection(10.0, runs, {}, 3600.0, 25000)                               # no window rate: the trainer's own
        self.assertAlmostEqual(p_cum, p)
        p_new = projection(10.0, runs, {"a": 0.5}, 3600.0, 25000, new="b")
        self.assertAlmostEqual(p_new - p, 25000 / 0.5 / 3600)
        self.assertAlmostEqual(projection(0.0, {}, {}, 0, 25000, new="b"), FORWARD_H + 25000 / FALLBACK_RATE / 3600)


class MemcapTest(unittest.TestCase):
    def test_bounds(self):
        spec = importlib.util.spec_from_file_location("v5r_memcap", REPO / "scripts/v5r_memcap/sitecustomize.py")
        m = importlib.util.module_from_spec(spec)
        with mock.patch.dict(os.environ, {}, clear=True):
            spec.loader.exec_module(m)
        self.assertIsNone(m.bound_gb(["python", "-m", "sbev.train_v5r"], {}))
        env = {"V5R_MEM_GB": "35", "V5R_FWD_MEM_GB": "45"}
        self.assertEqual(m.bound_gb(["python", "-m", "sbev.train_v5r", "--column", "cl_r_grt_v5r"], env), 35.0)
        self.assertEqual(m.bound_gb(["python", "-m", "sbev.forward_v5r", "--column", "c_l_v5r"], env), 45.0)
        self.assertEqual(m.bound_gb(["python", "-m", "sbev.forward_v5r"], {"V5R_MEM_GB": "35"}), 35.0)


class BuildHelpersTest(unittest.TestCase):
    def test_scale_rows_are_degraders(self):
        from sbev.v5r_build import N_SCALE_ROWS, scale_rows
        self.assertTrue(np.array_equal(scale_rows(8953), np.linspace(0, 8952, 60).astype(int)))
        self.assertEqual(N_SCALE_ROWS, 60)

    def test_finished_and_rows_store(self):
        from sbev.v5r_build import Rows, finish, finished
        d = Path(tempfile.mkdtemp())
        rows = np.array([3, 9])
        self.assertFalse(finished(d, rows))
        np.save(d / "x.npy", np.arange(2)[:, None] * np.ones((2, 4)))
        finish(d, rows)
        self.assertTrue(finished(d, rows))
        with self.assertRaises(AssertionError):
            finished(d, np.array([3, 10]))
        self.assertEqual(Rows(d, "x")[9].tolist(), [1, 1, 1, 1])

    def test_throttle_sleeps_to_the_rate(self):
        from sbev.v5r_build import Throttle
        t = Throttle(1.0)                       # 1 MB/s
        with mock.patch("time.sleep") as sl:
            t(0.5e6)
            self.assertTrue(sl.called)
            self.assertLessEqual(sl.call_args[0][0], 0.5)

    def test_degrader_depth_path(self):
        from iq1m_paths import DATA
        from sbev.v5r_build import depth_clean_name, root
        self.assertEqual((DATA / "cache/camera_depth" / depth_clean_name()).resolve(), (root() / "cache/camera_depth/clean").resolve())


if __name__ == "__main__":
    unittest.main()
