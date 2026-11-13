"""Protocol v4 on the red-rover captures (docs/designs/v4-realworld.md): window labels, pose maths, the forward's guard, the capture root, the readout."""
import json
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]


class TestSegments(unittest.TestCase):
    def test_sun_elevation(self):
        from realworld.segments import sun_elevation
        # 2026-06-21 17:00 UTC (13:00 EDT): near the summer-solstice maximum at 40.4 N (~73 deg); 2026-06-21 05:00 UTC (01:00 EDT): night
        self.assertAlmostEqual(sun_elevation(1782061200.0), 73.0, delta=1.5)
        self.assertLess(sun_elevation(1782018000.0), -15)

    def test_condition_of(self):
        from realworld.segments import condition_of
        c = {"day_min_deg": 6.0, "night_max_deg": -6.0}
        self.assertEqual([condition_of(x, c) for x in (20.0, 6.5, 0.0, -1.6, -6.5, -25.0)], ["day", "day", "dusk", "dusk", "night", "night"])

    def test_labels(self):
        from realworld.segments import label_windows
        c = {"static_speed_max": 0.2, "pitch_range_deg": [-9.5, 10.5], "roll_range_deg": [-10.0, 10.0]}
        w = {"speed": [1.2, 1.2, 0.05, np.nan, 1.0], "pitch": [0.0, 0.0, 0.0, 20.0, 0.0], "roll": [0.0, 0.0, 0.0, 0.0, -12.0]}
        self.assertEqual(label_windows(w, c)["indoor"], [False] * 5)
        lab = label_windows(w, c, [[1, 1]])
        self.assertEqual(lab["indoor"], [False, True, False, False, False])
        self.assertEqual(lab["static"], [False, False, True, False, False])           # a missing pose is never static
        self.assertEqual(lab["tilted"], [False, False, False, True, True])
        self.assertEqual(lab["primary"], [True, False, False, False, False])

    def test_config(self):
        cfg = yaml.safe_load(open(REPO / "configs/realworld_v4.yaml"))
        self.assertEqual(set(cfg["captures"].values()), {"day", "dusk", "night"})
        self.assertNotIn("dryrun_fifth", cfg["captures"])
        self.assertEqual(cfg["analysis"]["fold"], "fifth")
        self.assertEqual(cfg["analysis"]["seed"], 0)


class TestPose(unittest.TestCase):
    def test_relative_and_smooth(self):
        from realworld.kiss_pose import planar, relative, smooth
        t = np.arange(0, 20, 0.1)
        yaw = 0.3 + 0.0 * t
        pos = np.stack([1.5 * t * np.cos(yaw), 1.5 * t * np.sin(yaw), 0 * t], 1)
        rot = np.zeros((len(t), 3, 3))
        rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = np.cos(yaw), -np.sin(yaw), np.sin(yaw), np.cos(yaw), 1
        p = planar(pos, rot)
        r = relative(p, np.array([10]), np.array([12]))           # 0.2 s earlier, walking forward at 1.5 m/s: 0.3 m behind, straight
        np.testing.assert_allclose(r[0], [-0.3, 0.0, 0.0], atol=1e-9)
        ps, rs = smooth(t, pos, rot, (3.0, 1.0))                          # a straight line is unchanged by an order-2 Savitzky-Golay filter
        np.testing.assert_allclose(ps[:, :2], pos[:, :2], atol=1e-9)
        np.testing.assert_allclose(rs, rot, atol=1e-9)

    def test_matches_cfar_sweeps(self):
        """realworld.kiss_pose.relative is the motion bev/cfar_sweeps.to_reference applies to a point at the sensor origin."""
        from bev.cfar_sweeps import to_reference
        from realworld.kiss_pose import relative
        p = np.array([[1.0, 2.0, 0.4], [1.3, 2.1, 0.5]])
        r = relative(p, np.array([0]), np.array([1]))[0]
        q = to_reference(np.zeros((1, 2)), tuple(p[0]), tuple(p[1]))[0]
        np.testing.assert_allclose(r[:2], q, atol=1e-12)


class TestForwardGuard(unittest.TestCase):
    def test_capture_names(self):
        from realworld.v4_forward import capture_traces
        self.assertEqual(len(capture_traces()), 5)
        with self.assertRaises(SystemExit):
            capture_traces(["dryrun_fifth"])
        with self.assertRaises(SystemExit):
            capture_traces(["../outdoor/fifth"])

    def test_check_run(self):
        from realworld.v4_forward import check_run
        common = types.SimpleNamespace(code_hashes=lambda: {"sbev/model.py": "a", "sbev/data.py": "b"})
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "sbev_grt_fifth_s0"
            run.mkdir()
            json.dump({"code": {"sbev/model.py": "a", "sbev/data.py": "b"}, "commit": "x"}, open(run / "run_config.json", "w"))
            with self.assertRaises(SystemExit):                    # not trained
                check_run(common, run)
            (run / "trained.ok").touch()
            self.assertEqual(check_run(common, run)["commit"], "x")
            for code in ({"sbev/model.py": "a", "sbev/data.py": "c"}, {"sbev/model.py": "a"}, {"sbev/model.py": "a", "sbev/data.py": "b", "bev/ra_to_bev.py": "d"}):
                json.dump({"code": code, "commit": "x"}, open(run / "run_config.json", "w"))
                with self.assertRaises(SystemExit):                # a changed, missing or extra hashed file
                    check_run(common, run)

    def test_check_store(self):
        from iq1m_paths import SWEEP_DATA
        from realworld.v4_forward import check_store
        cap = SWEEP_DATA / "realworld_v4"
        with self.assertRaises(SystemExit):
            check_store(types.SimpleNamespace(sb_root_v4=lambda: SWEEP_DATA / "scoreboard_v4"), cap)
        with self.assertRaises(SystemExit):                        # inputs from the formal root
            check_store(types.SimpleNamespace(sb_root_v4=lambda: cap / "scoreboard_v4"), SWEEP_DATA)
        check_store(types.SimpleNamespace(sb_root_v4=lambda: cap / "scoreboard_v4"), cap)

    def test_window_sets(self):
        from realworld.v4_score import primary_mask
        seg = {"t0_unix": 0.0, "window_s": 10.0, "labels": {"primary": [True, False, False], "indoor": [False, False, True]}}
        ts = np.array([1.0, 11.0, 21.0])
        np.testing.assert_array_equal(primary_mask(ts, seg), [True, False, False])
        np.testing.assert_array_equal(primary_mask(ts, seg, "sensitivity"), [True, True, False])

    def test_rows(self):
        from realworld.v4_forward import row_names
        self.assertEqual(row_names("rgrt", "grt"), ["clean", "cpcal"])
        self.assertEqual(row_names("sbev_c", "none"), ["clean"])
        self.assertEqual(row_names("sbev_cfar", "cfar"), ["clean", "camera_absent", "radar_absent"])
        self.assertEqual(row_names("sbev_grt", "grt"), ["clean", "camera_absent", "radar_absent", "cpcal"])
        self.assertEqual(row_names("rgrt", "grt", "realworld/2026-10-29.15-49-40"), ["clean", "cpcal", "yawfix"])
        self.assertEqual(row_names("rgrt", "grt", "realworld/2026-11-05.19-11-08"), ["clean", "cpcal"])
        self.assertEqual(row_names("sbev_cfar", "cfar", "realworld/2026-10-29.15-49-40"), ["clean", "camera_absent", "radar_absent"])


class TestPrepare(unittest.TestCase):
    def test_root_links_only(self):
        from realworld.v4_prepare import make_root, test_rows
        with tempfile.TemporaryDirectory() as d:
            raw, root, ck = Path(d) / "raw", Path(d) / "root", Path(d) / "ck"
            cap = raw / "realworld" / "cap1"
            for n in ("radar", "lidar", "camera", "imu"):
                (cap / n).mkdir(parents=True)
            (cap / "config.yaml").write_text("x")
            ck.mkdir()
            before = sorted(p.name for p in cap.iterdir())
            make_root(root, raw, ["cap1"], ck)
            make_root(root, raw, ["cap1"], ck)                     # idempotent
            (root / "iq1m/realworld/cap1/config.yaml").unlink()
            (root / "iq1m/realworld/cap1/config.yaml").write_text("copied")
            with self.assertRaises(SystemExit):                    # a real file where the link goes
                make_root(root, raw, ["cap1"], ck)
            (root / "iq1m/realworld/cap1/config.yaml").unlink()
            make_root(root, raw, ["cap1"], ck)
            self.assertEqual(sorted(p.name for p in cap.iterdir()), before)
            dst = root / "iq1m/realworld/cap1"
            self.assertTrue(all((dst / n).is_symlink() for n in ("radar", "lidar", "camera", "imu", "config.yaml")))
            self.assertTrue((dst / "_radar").is_dir() and not (dst / "_radar").is_symlink())
            self.assertTrue((root / "iq1m-checkpoints").is_symlink())
            with self.assertRaises(SystemExit):
                make_root(root, raw, ["missing"], ck)
        np.testing.assert_array_equal(test_rows(10), [0, 4, 8])


class TestCPCalib(unittest.TestCase):
    def test_identity_and_yaw(self):
        from realworld.cp_calib import resample, source_coords
        rng = np.random.default_rng(0)
        m = rng.integers(0, 256, (1024, 256)).astype(np.uint8)
        same = resample(m, source_coords({"yaw_deg": 0.0, "t_xy_m": [0.0, 0.0], "range_offset_m": 0.0}))
        np.testing.assert_array_equal(same[:, 1:], m[:, 1:])
        # a point straight ahead of a radar yawed 2.75 deg to the left appears at BEV azimuth -2.75 (left) in the LiDAR frame
        dot = np.zeros((1024, 256), np.uint8)
        dot[np.argmin(np.abs(np.linspace(-90, 90, 1024))), 100] = 255
        moved = resample(dot, source_coords({"yaw_deg": 2.75, "t_xy_m": [0.0, 0.0], "range_offset_m": 0.0}))
        az = np.linspace(-90, 90, 1024)[np.argmax(moved.max(1))]
        self.assertAlmostEqual(az, -2.75, delta=0.3)
        # range offset: a return at raw bin 100 sits 0.183 m (~2 bins) nearer
        shifted = resample(dot, source_coords({"yaw_deg": 0.0, "t_xy_m": [0.0, 0.0], "range_offset_m": 0.183}))
        self.assertIn(int(np.argmax(shifted.max(0))), (97, 98))

    def test_config(self):
        cfg = yaml.safe_load(open(REPO / "configs/realworld_v4.yaml"))["calibration"]
        self.assertEqual(cfg["primary"], "iq1m")
        self.assertEqual(sorted(cfg["secondary_columns"]), ["rgrt", "sbev_grt"])


class TestReadout(unittest.TestCase):
    def test_primary_mask(self):
        from realworld.v4_score import primary_mask
        seg = {"t0_unix": 100.0, "window_s": 10.0, "labels": {"primary": [True, False, True]}}
        np.testing.assert_array_equal(primary_mask(np.array([100.0, 109.9, 110.0, 125.0, 131.0, 99.0]), seg), [True, True, False, True, False, False])

    def test_paired_and_verdict(self):
        from realworld.v4_score import Cond, contrast, paired, verdict
        rng = np.random.default_rng(1)
        ts = {"realworld/a": np.arange(0, 600, 0.8)}
        c = Cond(ts, 0)
        n = c.n
        base = rng.normal(1.0, 0.2, n)
        worse = paired(c, base + 0.5, base)
        self.assertGreater(worse["ci"][0], 0)
        same = paired(c, base + rng.normal(0, 0.05, n), base)
        self.assertLess(same["ci"][0], 0)
        self.assertGreater(same["ci"][1], 0)
        up, down, zero = ({"est": e, "ci": ci} for e, ci in ((0.4, [0.2, 0.6]), (-0.3, [-0.5, -0.1]), (0.0, [-0.1, 0.1])))
        self.assertEqual(verdict(up, down, down)["verdict"], "reproduce")
        self.assertEqual(verdict(zero, down, down)["verdict"], "unresolved")
        self.assertEqual(verdict(down, down, down)["verdict"], "not reproduce")
        self.assertEqual(verdict(up, up, down)["verdict"], "not reproduce")
        d = contrast({"est": 1.0, "boot": np.ones(10)}, {"est": 0.2, "boot": np.zeros(10)})
        self.assertAlmostEqual(d["est"], 0.8)
        self.assertEqual(d["ci"], [1.0, 1.0])

    def test_keys(self):
        from realworld.v4_score import key_of
        self.assertEqual(key_of("sbev_c"), "c-clean")
        self.assertEqual(key_of("rgrt"), "r-clean")
        self.assertEqual(key_of("sbev_grt"), "c-clean__r-clean")
        self.assertEqual(key_of("sbev_cfar", "camera_absent"), "c-none__r-clean")
        from sbev.data import row_spec, shard_key
        for col, kind in (("sbev_c", "none"), ("rgrt", "radar"), ("sbev_grt", "grt"), ("sbev_cfar", "cfar")):
            self.assertEqual(key_of(col), shard_key(row_spec("clean"), kind))
        self.assertEqual(key_of("sbev_grt", "radar_absent"), shard_key(row_spec("radar_absent"), "grt"))
        self.assertEqual(key_of("sbev_grt", "camera_absent"), shard_key(row_spec("camera_absent"), "grt"))



class TestDetQualRule(unittest.TestCase):
    """realworld/det_qual.py frame rule: evenly spaced rows, then teacher-only VRU picks with a time gap."""

    def test_even(self):
        from realworld.det_qual import even
        self.assertEqual(even(100, 4), [12, 37, 62, 87])
        self.assertEqual(even(3, 8), [0, 1, 2])

    def test_teacher_picks(self):
        from realworld.det_qual import pick_teacher, vru_rank
        cands = [("realworld/a", r, float(r)) for r in range(0, 100, 4)]
        vru = lambda d: ("vru", "pedestrian", 0.9, d, 0.0, 0, 0.5, 0.5, 1.7, 0.0)
        boxes = {("realworld/a", 8): [vru(3.0), vru(5.0)], ("realworld/a", 12): [vru(2.0), vru(4.0)], ("realworld/a", 40): [vru(9.0)],
                 ("realworld/a", 60): [vru(15.0)], ("realworld/a", 80): [("vehicle", "car", 0.9, 3.0, 0, 0, 4, 2, 1.5, 0)]}
        ranked = vru_rank(cands, boxes)
        self.assertEqual([x[3] for x in ranked], [12, 8, 40])          # two VRUs (nearest first), then one; beyond 10 m and vehicles never
        self.assertEqual(pick_teacher(ranked, []), [("realworld/a", 12), ("realworld/a", 40)])     # row 8 is 4 s from row 12
        self.assertEqual(pick_teacher(ranked, [("realworld/a", 38.0)]), [("realworld/a", 12)])


class TestGrtVru(unittest.TestCase):
    """realworld/grt_vru.py footprint geometry and the per-box measurement on a synthetic frame."""

    def test_footprint_and_measure(self):
        from eval.figures import N_AZ, N_RNG, RES
        from realworld.grt_vru import COLS, Grid, in_box_xy, measure_frame
        full = Grid(N_AZ, N_RNG, RES)
        pool = Grid(N_AZ // 4, N_RNG, RES, np.linspace(-90, 90, N_AZ).reshape(N_AZ // 4, 4).mean(1))
        box = (6.0, -1.0, 0.6, 0.6, 0.3)                    # 6 m ahead, 1 m right
        sa, sr, k = full.inside(box, 0.0)
        xs, ys = full.x[sa, sr][k], full.y[sa, sr][k]
        self.assertTrue(k.any())
        self.assertLess(np.abs(np.hypot(xs - 6.0, ys + 1.0)).max(), np.hypot(0.3, 0.3) + 1e-6)
        self.assertGreater(full.inside(box, 0.25)[2].sum(), k.sum())
        self.assertEqual(in_box_xy(np.array([[6.0, -1.0], [6.5, -1.0], [9.0, 0.0]]), box, 0.0), 1)
        self.assertEqual(in_box_xy(np.array([[6.0, -1.0], [6.5, -1.0], [9.0, 0.0]]), box, 0.25), 2)
        prob = np.zeros((N_AZ, N_RNG), np.uint8)
        sub = prob[sa, sr]
        sub[k] = 200
        prob[sa, sr] = sub
        prob[full.fov & (np.abs(full.r[None, :] - np.hypot(6, 1)) <= 0.5) & (prob == 0)] = 5
        gt = prob == 200
        rows = measure_frame(prob, gt, np.array([[6.0, -1.0, 0, 0, 0, 0, 0]]), [("vru", 0.9, *box)], full, pool)
        c = {n: i for i, n in enumerate(COLS[1:])}
        r = rows[0]
        self.assertEqual(r[c["group"]], 0)
        self.assertAlmostEqual(r[c["max_full_m00"]], 200 / 255, places=5)
        self.assertAlmostEqual(r[c["mean_full_m00"]], 200 / 255, places=5)
        self.assertAlmostEqual(r[c["max_pool_m25"]], 200 / 255, places=5)
        self.assertEqual(r[c["cfar_m00"]], 1)
        self.assertEqual(r[c["gt_cells_m00"]], int(k.sum()))
        self.assertAlmostEqual(r[c["bg_mean_m00"]], 5 / 255, places=5)      # the ring outside the box only

if __name__ == "__main__":
    unittest.main()


class TestF05(unittest.TestCase):
    """F@0.5 paired differences and metric agreement (added after the readout, 2026-11-11)."""

    def test_favours_and_agreement(self):
        from realworld.v4_score import agreement, favours
        lo, hi, zero = {"ci": [-0.5, -0.1]}, {"ci": [0.1, 0.5]}, {"ci": [-0.1, 0.1]}
        self.assertEqual(favours(lo, False), 1)          # Chamfer a - b below 0: a is better
        self.assertEqual(favours(lo, True), -1)          # F a - b below 0: b is better
        self.assertEqual(favours(zero, True), 0)
        self.assertEqual(agreement(lo, hi), "agree")     # Chamfer lower and F higher for a
        self.assertEqual(agreement(lo, lo), "disagree")
        self.assertEqual(agreement(lo, zero), "Chamfer only")
        self.assertEqual(agreement(zero, hi), "F only")
        self.assertEqual(agreement(zero, zero), "neither")

    def test_pairs_share_weights_and_questions(self):
        from realworld.v4_score import Cond, f05_questions, pair_stats, paired
        rng = np.random.default_rng(2)
        c = Cond({"realworld/a": np.arange(0, 600, 0.8)}, 0)
        base = rng.normal(1.0, 0.2, c.n)
        data = {}
        for col, off in (("sbev_c", 0.6), ("rgrt", 0.1), ("sbev_cfar", 0.4), ("sbev_grt", 0.0)):
            data[(col, "clean", "cd")] = base + off
            data[(col, "clean", "f")] = 0.8 - base * 0.1 - off / 2
        s = pair_stats(c, data)
        self.assertEqual(set(s), {"grt_minus_cfar", "rgrt_minus_c", "grt_minus_rgrt", "c_minus_rgrt"})
        self.assertAlmostEqual(s["grt_minus_cfar"]["cd"]["est"], -0.4)
        self.assertAlmostEqual(s["grt_minus_cfar"]["f"]["est"], 0.2)
        ref = paired(c, data[("sbev_grt", "clean", "cd")], data[("sbev_cfar", "clean", "cd")])
        np.testing.assert_array_equal(ref["boot"], s["grt_minus_cfar"]["cd"]["boot"])      # same weights as the Chamfer statistic of `report`
        day = pair_stats(c, {k: v if k[0] != "sbev_c" else v - 0.5 for k, v in data.items()})
        q = f05_questions(s, day)
        self.assertEqual(set(q), {"A", "B", "C"})
        self.assertAlmostEqual(q["A"]["cd"]["est"], 0.5)
        self.assertNotIn("boot", q["B"]["cd"])
        json.dumps(q)

    def test_frozen_hashes(self):
        from realworld.v4_score import frozen_hashes
        h = frozen_hashes()
        self.assertEqual(len(h), 5)
        self.assertEqual(h["2026-11-05.19-11-08.json"], "629a91ad9baa217761dc55b9a06d5d91c322dc3d67de204e69b7f628be68538e")


class TestFigureRule(unittest.TestCase):
    def test_pick_median(self):
        from realworld.v4_figure import pick
        c = [("realworld/b", 0, 0.5), ("realworld/a", 3, -0.1), ("realworld/a", 1, 0.1), ("realworld/a", 2, 0.0), ("realworld/b", 1, 2.0)]
        best, med = pick(c)
        self.assertEqual(med, 0.1)
        self.assertEqual(best[:2], ("realworld/a", 1))
        best, _ = pick([("realworld/b", 0, 1.0), ("realworld/a", 5, 1.0)])      # tie -> earliest (trace, row)
        self.assertEqual(best[:2], ("realworld/a", 5))
