"""detect/head_a3.py (det-v1 Amendment 3 heads): targets with ignore regions, the masked focal loss, the polar CFAR input, guards, output paths and the
NMS / threshold selection on synthetic data. One data-backed check (skipped without the data root): the training-row counts are Amendment 3's."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from eval import det_score as S

REPO = Path(__file__).resolve().parents[1]


class Targets(unittest.TestCase):
    def test_positive_ignore_and_region(self):
        from detect import head_a3 as H
        from detect.bev_box_head import GROUPS, cell_xy
        xy = cell_xy()
        pos_box = S.Truth("vru", 6.0, 0.0, 0.6, 0.6, 0.0)
        ign_box = S.Truth("vru", 8.0, 1.0, 0.8, 0.8, 0.0, kind="ignore")
        veh = S.Truth("vehicle", 12.0, -2.0, 4.0, 1.8, 0.2, kind="ignore")
        pos, ign = H.targets_a3([pos_box, ign_box, veh])
        self.assertEqual(pos, [("vru", 6.0, 0.0, 0.6, 0.6, 0.0)])
        self.assertTrue(ign[GROUPS.index("vru")][H.footprint_cells(ign_box, xy)].all())
        self.assertTrue(ign[GROUPS.index("vehicle")][H.footprint_cells(veh, xy)].all())
        self.assertFalse(ign[GROUPS.index("vehicle")][H.footprint_cells(ign_box, xy) & ~H.footprint_cells(veh, xy) & H.region_mask()].any())
        self.assertTrue((ign[:, ~H.region_mask()] == 1).all())               # outside the scoring region: no heatmap loss
        k = np.unravel_index(np.argmin((xy[..., 0] - 6) ** 2 + xy[..., 1] ** 2), xy.shape[:2])
        self.assertEqual(ign[0][k], 0)                                         # the positive's cell is never ignored
        out = S.Truth("vru", 3.0, 30.0, 0.6, 0.6, 0.0)                        # counted but outside the region: an ignore region
        pos, ign = H.targets_a3([out])
        self.assertEqual(pos, [])

    def test_masked_focal(self):
        from detect.bev_box_head import focal
        from detect.head_a3 import focal_masked
        torch.manual_seed(0)
        lg = torch.randn(2, 2, 256, 256)
        gt = torch.zeros(2, 2, 256, 256)
        gt[0, 0, 10, 10] = 1
        gt[1, 1, 50, 60] = 1
        self.assertAlmostEqual(float(focal_masked(lg, gt, torch.zeros_like(gt))), float(focal(lg, gt)), places=4)
        ign = torch.zeros_like(gt)
        ign[:, :, 100:, :] = 1
        lg2 = lg.clone()
        lg2[:, :, 100:, :] = 50.0                                              # confident false positives where ignored: no change
        self.assertAlmostEqual(float(focal_masked(lg2, gt, ign)), float(focal_masked(lg, gt, ign)), places=4)
        ign[0, 0, 10, 10] = 1                                                  # a positive is never ignored
        self.assertAlmostEqual(float(focal_masked(lg, gt, ign)), float(focal_masked(lg, gt, ign * (1 - gt))), places=5)


class Batches(unittest.TestCase):
    def test_loader_batches_follow_the_draws(self):
        from torch.utils.data import DataLoader
        from detect.bev_box_head import targets
        from detect.head_a3 import A3Set
        maps = np.random.default_rng(0).random((5, 1, 256, 256)).astype(np.float16)
        pos = [[("vru", 5.0 + k, 0.0, 0.6, 0.6, 0.0)] for k in range(5)]
        ign = [np.full((2, 256, 256), k, np.float32) for k in range(5)]
        draws = np.array([3, 1, 4, 1, 0, 2])
        b = list(DataLoader(A3Set(maps, pos, ign, draws), batch_size=3, shuffle=False, drop_last=True, num_workers=0))
        self.assertEqual(len(b), 2)
        x, hm, reg, mask, ig = b[1]
        self.assertTrue(torch.equal(x, torch.from_numpy(maps[[1, 0, 2]].astype(np.float32))))
        self.assertTrue(torch.equal(hm[0], targets(pos[1], "cpu")[0]))
        self.assertEqual([float(ig[i, 0, 0, 0]) for i in range(3)], [1.0, 0.0, 2.0])


class CfarPolar(unittest.TestCase):
    def test_channels_cell_and_newest_wins(self):
        from bev.cfar_sweeps import COLS
        from detect.head_a3 import cfar_polar
        from detect.bev_box_head import NA
        from eval.figures import RES
        I = {c: k for k, c in enumerate(COLS)}

        def pt(x, y, p, d, dt):
            v = np.zeros(len(COLS))
            v[I["x"]], v[I["y"]], v[I["power_db"]], v[I["doppler"]], v[I["dt"]] = x, y, p, d, dt
            return v
        pts = np.stack([pt(5.0, 0.0, 100.0, 1.5, 0.2), pt(5.0, 0.0, 110.0, -0.5, 0.0), pt(0.0, 10.0, 95.0, 0.0, 0.0)])
        m = cfar_polar(pts).astype(np.float32)
        ia, ir = NA // 2, int(np.floor(5.0 / RES))
        self.assertIn(m[0, ia - 1:ia + 1, ir].max(), (1.0,))
        a = ia if m[0, ia, ir] else ia - 1
        self.assertAlmostEqual(m[1, a, ir], 2.0, places=2)                     # (110 - 90) / 10: the newest sweep (dt 0) owns the cell
        self.assertAlmostEqual(m[2, a, ir], -0.5, places=2)
        self.assertEqual(m[0, 0].max(), 1.0)                                   # y = +10 (left) -> azimuth -90, column 0
        self.assertEqual(cfar_polar(pts, (0,)).shape, (1, 256, 256))
        self.assertEqual(cfar_polar(np.zeros((0, len(COLS)))).sum(), 0)


class Guards(unittest.TestCase):
    def test_grt5_folds_and_sets(self):
        from detect.head_a3 import grt5_set_of
        self.assertEqual([grt5_set_of("r_grt_5_mean", "fifth", s) for s in ("train", "selection", "test")], ["a3_fifth_train", "fifth_val", "fifth_test"])
        self.assertIsNone(grt5_set_of("r_cfar_5", "central", "train"))
        with self.assertRaises(SystemExit):
            grt5_set_of("r_grt_5_max", "central", "train")                    # Phase 2

    def test_labels_frozen_only(self):
        from detect.head_a3 import labels
        with self.assertRaises(SystemExit):
            labels("provisional:ignore", smoke=False)
        with self.assertRaises(SystemExit):
            labels("det-gt-v1-other", smoke=False)
        with mock.patch("detect.gt_build.verify", return_value=["boxes.json changed"]), self.assertRaises(SystemExit):
            labels("det-gt-v1-dev", smoke=False)

    def test_output_paths(self):
        from detect.head_a3 import det_file, run_dir
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"V5_ROOT": d}):
            self.assertEqual(det_file("r_grt", "fifth", 0, "clean", "outdoor/fifth").relative_to(d).as_posix(), "det/r_grt/clean/outdoor/fifth/det.npz")
            self.assertEqual(run_dir("r_cfar_5", "central", 0).relative_to(d).as_posix(), "heads/r_cfar_5_central_s0")
            self.assertIn("results/det_v1/heads_a3/r_fifth_s0", run_dir("r", "fifth", 0).as_posix())
            self.assertTrue(str(det_file("r_grt", "fifth", 0, "clean", "outdoor/fifth", Path(d) / "smoke")).startswith(str(Path(d) / "smoke")))

    def test_shared_with_det_v1_and_v5(self):
        from detect.head_a3 import DET_V1_METHODS, V5_METHODS, Maps
        self.assertIn("r", DET_V1_METHODS)
        self.assertEqual(set(V5_METHODS), {"r_grt", "r_cfar_5", "r_cfar_1", "r_cfar_occ", "r_ra", "r_grt_5_mean", "r_grt_5_max"})
        self.assertEqual({m: Maps.CHANNELS[m] for m in ("r_cfar_5", "r_cfar_1", "r_cfar_occ")}, {"r_cfar_5": 3, "r_cfar_1": 3, "r_cfar_occ": 1})


class Selection(unittest.TestCase):
    def test_nms_then_threshold(self):
        from detect import head_a3 as H
        keys = [("outdoor/shadyside.central", r) for r in range(0, 160, 4)]
        truth = {k: [S.Truth("vru", 6.0, 0.0, 0.6, 0.6, 0.0)] for k in keys}
        # per frame a true detection, a duplicate 0.3 m away that outranks the next frames' true detections (so it costs AP; a VRU NMS radius of 0.5 m
        # removes it, 1.0 m too: the tie goes to the smaller radius), and one far false positive
        dets = {k: [("vru", 0.9 - 0.01 * i, 6.0, 0.0), ("vru", 0.9 - 0.01 * i - 0.005, 6.3, 0.0), ("vru", 0.2, 15.0, 3.0)] for i, k in enumerate(keys)}
        with mock.patch("eval.det_rescore.frame_blocks", return_value={k: i // 4 for i, k in enumerate(keys)}):
            sel = H.select(dets, truth, keys, ["outdoor/shadyside.central"])
        self.assertEqual(sel["vru"]["nms"], 0.5)
        self.assertGreaterEqual(sel["vru"]["thr"], 0.2)                        # 1 FP per frame at 0.2 is above 0.1 FP / frame


@unittest.skipUnless((Path(os.environ.get("IQ1M_DATA", "/nonexistent")) / "scoreboard_v31/logits/val_clean").exists(), "needs the data root")
class AmendmentThreeRows(unittest.TestCase):
    def test_counts_before_the_gap(self):
        from detect.head_a3 import LOCATIONS, train_rows, trace_train_rows
        want = {"fifth": 6287, "central": 5984, "ptbreeze": 4937}
        for f, n in want.items():
            tr = train_rows(f)
            self.assertEqual(sum(len(trace_train_rows(t)[1]) for t in tr), n, f)
            self.assertFalse(set(tr) & set(LOCATIONS[f]))                       # never the scored location


if __name__ == "__main__":
    unittest.main()
