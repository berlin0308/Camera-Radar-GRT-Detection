"""Protocol v5 Phase 0 code (sbev/common_v5.py, targets_v5.py, det_decode.py, grt5.py, gate_v5.py) on synthetic inputs: no GPU, no model, no data."""
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]


class CommonV5(unittest.TestCase):
    def test_columns_are_separate_from_v4(self):
        from sbev import common, common_v5
        self.assertEqual(set(common_v5.COLUMNS_V5), {"c", "cr_cfar", "cr_grt", "cr_cfar_1", "cr_grt_5", "cr_ra"})
        self.assertFalse(set(common_v5.COLUMNS_V5) & set(common.COLUMNS))
        self.assertIsNot(common_v5.COLUMNS_V5, common.COLUMNS)

    def test_code_hashes_cover_new_and_v4_files(self):
        from sbev.common import code_hashes
        from sbev.common_v5 import V5_PLANNED, code_hashes_v5, fingerprint
        h = code_hashes_v5()
        for f in ("sbev/targets_v5.py", "sbev/det_decode.py", "sbev/common_v5.py", "sbev/grt5.py", "sbev/gate_v5.py", "configs/degradation_v5.yaml",
                  "configs/degradation.yaml", "augment/radar_degrade.py", "configs/v5_detection.yaml", "configs/det_protocol.yaml"):
            self.assertIn(f, h)
            self.assertNotEqual(h[f], "absent", f)
        self.assertTrue(set(code_hashes()) <= set(h), set(code_hashes()) - set(h))   # every v4-hashed file is covered
        for f in V5_PLANNED:
            self.assertIn(f, h)
        self.assertEqual(len(fingerprint(h)), 12)

    def test_v4_fingerprint_is_unchanged(self):
        from sbev.common import code_hashes
        from sbev.common_v5 import fingerprint
        self.assertEqual(fingerprint(code_hashes()), "c37e0a77cc5f")

    def test_store_roots_and_links(self):
        from sbev import common_v5 as C
        with tempfile.TemporaryDirectory() as t:
            data = Path(t)
            v4c = data / "scoreboard_v4/cache"
            for d in ["rows", "frames/clean", "frames/rain_s1", "radar_bev/smoke_s1", "radar_bev/rain_s1"] + [f"{c}/{v}" for c in ("cfar_meta", "ra") for v in ("clean", "rain_s1")]:
                (v4c / d).mkdir(parents=True)
            with mock.patch.object(C, "DATA", data), mock.patch.object(C, "LINKED_RADAR", ("smoke_s1",)), mock.patch.dict(os.environ, {"V5_ROOT": ""}):
                self.assertEqual(C.sb_root_v5(), data / "scoreboard_v5")
                with mock.patch.dict(os.environ, {"V5_ROOT": str(data / "scoreboard_v4")}):
                    with self.assertRaises(SystemExit):
                        C.sb_root_v5()
                (v4c / "cfar_meta/smoke_s1").mkdir()
                (v4c / "ra/smoke_s1").mkdir()
                made = C.link_v4()
                names = {str(l.relative_to(data / "scoreboard_v5/cache")) for l, _ in made}
                self.assertIn("frames/rain_s1", names)                       # camera rows are shared
                self.assertNotIn("radar_bev/rain_s1", names)                 # rebuilt radar rows are never linked
                self.assertNotIn("cfar_meta/rain_s1", names)
                self.assertIn("cfar_meta/clean", names)
                self.assertIn("radar_bev/smoke_s1", names)
                self.assertEqual(C.link_v4(), [])                            # idempotent
                with self.assertRaises(SystemExit):                          # writing through a link into v4 is refused
                    C.writable(data / "scoreboard_v5/cache/frames/clean/x.npy")
                self.assertEqual(C.writable(data / "scoreboard_v5/cache/radar_bev/rain_s1/t"), data / "scoreboard_v5/cache/radar_bev/rain_s1/t")

    def test_stamp_needs_the_v5_config(self):
        from sbev import common_v5 as C
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "scoreboard_v5/cache/cfar_meta/rain_s1/outdoor/fifth"
            d.mkdir(parents=True)
            with mock.patch.object(C, "DATA", Path(t)):
                with mock.patch.dict(os.environ, {"IQ1M_DEGRADATION_CONFIG": str(REPO / "configs/degradation.yaml")}):
                    with self.assertRaises(SystemExit):
                        C.stamp(d)
                with mock.patch.dict(os.environ, {"IQ1M_DEGRADATION_CONFIG": str(REPO / "configs/degradation_v5.yaml")}):
                    f = C.stamp(d)
                self.assertEqual(json.loads(f.read_text())["sha256"], C.config_sha256(C.DEGRADATION_V5))


class Targets(unittest.TestCase):
    def test_grid_matches_the_model(self):
        import sbev.model as M
        from sbev import targets_v5 as T
        self.assertEqual((T.XB, T.ZB, T.NX, T.NZ), (M.XB, M.ZB, M.X, M.Z))
        self.assertAlmostEqual((T.XB[1] - T.XB[0]) / T.NX, T.CELL)

    def test_centre_peak_and_frame(self):
        from sbev.targets_v5 import rasterise
        # VRU at x = 5.05 m forward, y = -2.05 m (right): Z = 5.05 -> row 50 (centre 5.05), X = +2.05 -> column (2.05 + 19.2) / 0.1 - 0.5 = 212
        t = rasterise(np.array([[0, 5.05, -2.05, 0.6, 0.6, 0.0]]))
        self.assertEqual(np.unravel_index(t["centre"].argmax(), t["centre"].shape), (50, 212))
        self.assertAlmostEqual(float(t["centre"][50, 212]), 1.0)
        sig = 0.4 / 0.1
        self.assertAlmostEqual(float(t["centre"][50, 216]), math.exp(-16 / (2 * sig * sig)), places=5)
        self.assertEqual(int(t["mask"][1].sum()), 0)
        e = rasterise(np.array([[0, 5.0, -2.0, 0.6, 0.6, 0.0]]))           # centred on a cell corner: 0.6 x 0.6 m = 6 x 6 cells
        self.assertEqual(int(e["mask"][0].sum()), 36)
        self.assertEqual(t["mask"][0, 50, 212], 1)
        self.assertEqual(tuple(t["offset"][:, 50, 213]), (1.0, 0.0))        # official sign: cell minus centre, (X, Z)
        self.assertEqual(tuple(t["offset"][:, 52, 212]), (0.0, 2.0))
        self.assertEqual(float(t["offset"][0, 60, 212]), 0.0)                 # outside the footprint

    def test_rotated_vehicle_and_overlap(self):
        from sbev.targets_v5 import rasterise
        car = [1, 10.0, 0.0, 4.0, 2.0, math.pi / 2]                            # yaw 90 deg: long side along y (X); centred on a cell corner
        t = rasterise(np.array([car]))
        rows, cols = np.nonzero(t["mask"][1])
        self.assertEqual(cols.max() - cols.min() + 1, 40)                     # 4 m across X
        self.assertEqual(rows.max() - rows.min() + 1, 20)                     # 2 m along Z
        two = rasterise(np.array([[0, 5.05, 0.05, 0.6, 0.6, 0.0], [0, 5.05, -0.45, 0.6, 0.6, 0.0]]))
        self.assertLessEqual(two["centre"].max(), 1.0)
        self.assertAlmostEqual(float(two["centre"][50, 191]), 1.0)
        self.assertAlmostEqual(float(two["centre"][50, 196]), 1.0)

    def test_vxn_rows_and_grid_filter(self):
        from sbev import targets_v5 as T
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            d = root / "voxelnext_detv1_train/outdoor/x"
            d.mkdir(parents=True)
            # labels: 9 = pedestrian, 1 = car (detect.run_lidar_detector.CLASSES order)
            np.savez(d / "det.npz", frames=np.array([0, 1, 2]), frame_ts=np.array([10.0, 10.1, 10.2]),
                     boxes=np.array([[5, 1, 0, .6, .6, 1.7, 0, 0, 0], [5, 30, 0, .6, .6, 1.7, 0, 0, 0], [8, 2, 0, 4, 2, 1.5, 0, 0, 0], [8, 2, 0, 4, 2, 1.5, 0, 0, 0]], np.float32),
                     scores=np.array([0.9, 0.9, 0.3, 0.9], np.float32), labels=np.array([9, 9, 1, 1], np.int16), frame=np.array([0, 0, 1, 1]), ts=np.zeros(4))
            with mock.patch.object(T, "lidar_ts", lambda tr: np.array([10.0, 10.1, 10.2, 10.3])), mock.patch.object(T, "_guard", lambda tr: tr):
                v = T.VxnTrace("outdoor/x", caches=("voxelnext_detv1_train",), root=root)
            self.assertEqual(sorted(v.rows), [0, 1, 2])                      # frame 2 ran and found nothing: empty targets, not missing
            self.assertIsNone(v.of(3))                                        # no run: occupancy loss only
            self.assertEqual(len(v.of(0)), 1)                                 # the 30 m pedestrian is outside the grid
            self.assertEqual(len(v.of(1)), 1)                                 # the 0.3 car is below its 0.5 threshold
            self.assertEqual(len(v.of(2)), 0)
            (d / "meta.json").write_text('{"sparse_frames_no_boxes": [2]}')      # frame 2 was too sparse for the top-K decode
            with mock.patch.object(T, "lidar_ts", lambda tr: np.array([10.0, 10.1, 10.2, 10.3])), mock.patch.object(T, "_guard", lambda tr: tr):
                v = T.VxnTrace("outdoor/x", caches=("voxelnext_detv1_train",), root=root)
            self.assertIsNone(v.of(2))                                        # no targets, not empty ones
            with mock.patch.object(T, "lidar_ts", lambda tr: np.array([10.0, 10.1, 10.1, 10.3])), mock.patch.object(T, "_guard", lambda tr: tr):
                v = T.VxnTrace("outdoor/x", caches=("voxelnext_detv1_train",), root=root)
            self.assertEqual(len(v.of(2)), 1)                                 # row 2 repeats row 1's LiDAR scan: the same boxes
            self.assertEqual(v.sparse["voxelnext_detv1_train"], 1)


class Decode(unittest.TestCase):
    def blank(self):
        return np.zeros((224, 384), np.float32), np.zeros((2, 224, 384), np.float32)

    def test_synthetic_peak_to_scorer_frame(self):
        from sbev.det_decode import decode
        c, m = self.blank()
        c[50, 212] = 0.9
        c[49:52, 211:214] = np.maximum(c[49:52, 211:214], 0.5)
        c[50, 212] = 0.9
        m[0, 50, 212], m[1, 50, 212] = 0.8, 0.3
        (g, s, x, y), = decode(c, m)
        self.assertEqual(g, "vru")
        self.assertAlmostEqual(s, 0.72, places=5)
        self.assertAlmostEqual(x, 5.05, places=6)                             # Z of the cell centre
        self.assertAlmostEqual(y, -2.05, places=6)                            # -X of the cell centre (right of the sensor = negative y)
        from eval.det_score import az_deg
        self.assertGreater(az_deg(x, y), 0)                                   # det_score: az = -atan2(y, x) > 0 to the right

    def test_targets_round_trip(self):
        from sbev.det_decode import decode
        from sbev.targets_v5 import rasterise
        t = rasterise(np.array([[1, 12.35, 3.15, 4.0, 1.8, 0.4]]))
        c, m = t["centre"], t["mask"].astype(np.float32)
        (g, s, x, y), = decode(c, m)
        self.assertEqual(g, "vehicle")
        self.assertAlmostEqual(x, 12.35, places=5)
        self.assertAlmostEqual(y, 3.15, places=5)

    def test_plateau_floor_topk_and_ties(self):
        from sbev.det_decode import decode, peak_cells
        c, m = self.blank()
        c[10, 10:13] = 0.5                                                    # one plateau of three equal cells -> its first cell row-major
        c[11, 13] = 0.5                                                       # diagonal: still the same plateau
        self.assertEqual(peak_cells(c).tolist(), [[10, 10]])
        c[100, 100] = 0.005                                                   # below the floor
        m[1] = 1.0
        self.assertEqual(len(decode(c, m)), 1)
        c2, _ = self.blank()
        for k in range(70):
            c2[5 + 3 * (k // 20), 5 + 3 * (k % 20)] = 0.02 + k * 1e-4
        self.assertEqual(len(decode(c2, m)), 60)
        self.assertAlmostEqual(min(d[1] for d in decode(c2, m)), 0.02 + 10e-4, places=6)
        c3, m3 = self.blank()
        c3[20, 20] = 0.6
        m3[:, 20, 20] = 0.5                                                   # equal masks -> VRU
        self.assertEqual(decode(c3, m3)[0][0], "vru")

    def test_nms_is_the_scorers(self):
        from eval.det_score import nms as ref
        from sbev.det_decode import nms
        d = [("vru", 0.9, 1.0, 0.0), ("vru", 0.8, 1.3, 0.0), ("vru", 0.7, 2.5, 0.0), ("vehicle", 0.6, 1.0, 0.0)]
        self.assertEqual(nms(d, {"vru": 0.5, "vehicle": 1.0}), ref(d, {"vru": 0.5, "vehicle": 1.0}))
        self.assertEqual(len(nms(d, {"vru": 0.5, "vehicle": 1.0})), 3)

    def test_save_load(self):
        from sbev import common_v5 as C
        from sbev.det_decode import load_det, save_det
        with tempfile.TemporaryDirectory() as t, mock.patch.object(C, "DATA", Path(t)):
            p = save_det(Path(t) / "scoreboard_v5/det/cr_grt/clean/outdoor_fifth/det.npz", [4, 8], [1.0, 2.0], [[("vru", 0.5, 1.0, 2.0)], []])
            self.assertEqual(load_det(p), {4: [("vru", 0.5, 1.0, 2.0)], 8: []})


class GRT5(unittest.TestCase):
    def test_identity_warp_is_exact(self):
        from sbev.grt5 import warp_bilinear
        rng = np.random.default_rng(0)
        src = rng.normal(size=(1024, 256)).astype(np.float32)
        v, ok = warp_bilinear(src, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        np.testing.assert_allclose(v[ok], src[ok], atol=1e-4)
        self.assertGreater(ok.mean(), 0.99)

    def test_forward_motion_moves_range(self):
        from sbev.grt5 import RES, warp_bilinear
        src = np.zeros((1024, 256), np.float32)
        src[511:514, 100] = 1.0                                               # a target straight ahead at range bin 100 in the past frame
        step = 10 * RES                                                       # the sensor moved 10 bins forward since
        v, ok = warp_bilinear(src, (0.0, 0.0, 0.0), (step, 0.0, 0.0))
        self.assertEqual(int(np.argmax(v[512])), 90)                          # it is 10 bins closer now
        self.assertFalse(ok[512, 250:].all())                                 # far cells now look beyond the past frame's range

    def test_combine_mean_and_invalid(self):
        from sbev import grt5 as G

        class Pose:
            valid = np.array([True] * 5 + [False] + [True] * 4)
            x = y = yaw = np.zeros(10)

        class T:
            ridx = np.array([9])
            trace = "x"
            pose = Pose()
        lib = np.stack([np.full((1024, 256), float(i), np.float32) for i in range(10)])
        pos = {i: i for i in range(10)}
        mean, mx, used = G.combine_row(lib, pos, T, 0)                        # frames 9, 8, 7, 6 (5 has no valid pose)
        self.assertEqual(used, 4)
        np.testing.assert_allclose(mean[512, 50], (9 + 8 + 7 + 6) / 4, atol=1e-4)
        self.assertAlmostEqual(float(mx[512, 50]), 9.0)
        T.pose.valid = np.array([True] * 9 + [False])                         # current frame without a pose: current frame only
        mean, _, used = G.combine_row(lib, pos, T, 0)
        self.assertEqual(used, 1)
        self.assertAlmostEqual(float(mean[512, 50]), 9.0)

    def test_prob_convention(self):
        from sbev.grt5 import to_prob
        import torch
        lg = np.linspace(-12, 12, 1001, dtype=np.float32)
        ref = (torch.sigmoid(torch.from_numpy(lg)) * 255).to(torch.uint8).numpy()   # bev/grt_to_bev.py
        self.assertLessEqual(int(np.abs(to_prob(lg).astype(int) - ref.astype(int)).max()), 1)
        self.assertEqual(int(to_prob(np.array([0.0]))[0]), 127)


class Gate(unittest.TestCase):
    def test_rule(self):
        from sbev.gate_v5 import gate
        g = gate({"c": 0.30, "cr_grt": 0.40, "cr_cfar": 0.36}, prior_ap=0.20)
        self.assertTrue(g["pass"])
        self.assertFalse(g["radar_not_used"])
        g = gate({"c": 0.30, "cr_grt": 0.34, "cr_cfar": 0.33}, prior_ap=0.20)
        self.assertTrue(g["pass"])
        self.assertTrue(g["radar_not_used"])
        g = gate({"c": 0.24, "cr_grt": 0.40, "cr_cfar": 0.36}, prior_ap=0.20)
        self.assertFalse(g["pass"])
        self.assertIn("repair", g["next"])
        with self.assertRaises(ValueError):
            gate({"c": 0.3}, prior_ap=0.2)


if __name__ == "__main__":
    unittest.main()
