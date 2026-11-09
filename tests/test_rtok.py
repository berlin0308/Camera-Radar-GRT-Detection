"""R-tok (docs/designs/r-tok.md): output placement, the unpatch control, ignore-masked focal loss, Amendment 3 row split. Synthetic data only."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from detect import rtok as R  # noqa: E402
from detect.bev_box_head import NA, NR, cell_xy, focal  # noqa: E402
from eval import det_score as S  # noqa: E402


class Placement(unittest.TestCase):
    def test_depth_to_space_places_each_subcell(self):
        c = 2
        y = torch.zeros(1, c * R.SA * R.SR, R.NPA, R.NPR)
        k, sa, sr, a, r = 1, 3, 5, 7, 9
        y[0, (k * R.SA + sa) * R.SR + sr, a, r] = 1.0
        out = R.depth_to_space(y, c)
        self.assertEqual(tuple(out.shape), (1, c, NA, NR))
        self.assertEqual(out.sum().item(), 1.0)
        self.assertEqual(out[0, k, a * R.SA + sa, r * R.SR + sr].item(), 1.0)

    def test_head_shapes_and_budget(self):
        m = R.TokHead(512).eval()
        hm, reg = m(torch.randn(2, 512, R.NPA, R.NPR))
        self.assertEqual(tuple(hm.shape), (2, 2, NA, NR))
        self.assertEqual(tuple(reg.shape), (2, 6, NA, NR))
        self.assertLess(sum(p.numel() for p in m.parameters()) / 1e6, 3.0)

    def test_smoothing_starts_as_identity(self):
        m = R.TokHead(512).eval()
        x = torch.randn(1, 512, R.NPA, R.NPR)
        hm, reg = m(x)
        h = m.stem(torch.cat([x, m.pos], 1))
        for b in m.blocks:
            h = torch.relu(h + b(h))
        self.assertTrue(torch.allclose(hm, R.depth_to_space(m.hm(h), 2), atol=1e-5))
        self.assertTrue(torch.allclose(reg, R.depth_to_space(m.reg(h), 6), atol=1e-5))

    def test_logits_control_is_a_frozen_1x1_conv_then_the_same_trunk(self):
        w, b = torch.randn(256, 512), torch.randn(256)
        m = R.TokHead(512, unpatch=(w, b)).eval()
        self.assertEqual(m.stem[0].in_channels, 256 + 2)
        self.assertFalse(any(n.startswith("pre") for n, _ in m.named_parameters()))   # buffers, not parameters: never trained
        x = torch.randn(1, 512, R.NPA, R.NPR)
        ref = torch.einsum("oc,bchw->bohw", w, x) + b[None, :, None, None]
        got = torch.nn.functional.conv2d(x, m.pre_w, m.pre_b)
        self.assertTrue(torch.allclose(ref, got, atol=1e-4))
        a, b_ = R.TokHead(512), R.TokHead(512, unpatch=(w, b))
        self.assertEqual(sum(p.numel() for p in a.parameters()) - sum(p.numel() for p in b_.parameters()), 256 * 128)   # only the stem differs


class Loss(unittest.TestCase):
    def test_masked_focal_equals_focal_without_ignore(self):
        torch.manual_seed(0)
        p, g = torch.randn(1, 2, 16, 16), torch.zeros(1, 2, 16, 16)
        g[0, 0, 3, 3] = 1.0
        self.assertAlmostEqual(R.focal_masked(p, g).item(), focal(p, g).item(), places=5)
        self.assertAlmostEqual(R.focal_masked(p, g, torch.ones_like(g)).item(), focal(p, g).item(), places=5)

    def test_ignored_cells_carry_no_negative_loss(self):
        p = torch.full((1, 2, 16, 16), 3.0)            # confident everywhere: every negative is costly
        g = torch.zeros_like(p)
        g[0, 0, 0, 0] = 1.0
        v = torch.ones_like(p)
        v[0, 0, 8:, :] = 0
        self.assertLess(R.focal_masked(p, g, v).item(), R.focal_masked(p, g).item())
        self.assertGreater(R.focal_masked(p, g, v).item(), 0)

    def test_ignore_valid_masks_the_class_near_the_region_only(self):
        xy = cell_xy()
        ia, ir = 128, 100
        x, y = float(xy[ia, ir, 0]), float(xy[ia, ir, 1])
        t = S.Truth("vru", x, y, 0.6, 0.6, 0.0, kind="ignore", cap=1)
        v = R.ignore_valid([t], xy)
        self.assertEqual(v.shape, (2, NA, NR))
        self.assertEqual(v[0, ia, ir], 0)
        self.assertEqual(v[1].min(), 1)                 # the vehicle channel is untouched
        self.assertEqual(v[0, 10, 10], 1)
        counted = S.Truth("vru", x, y, 0.6, 0.6, 0.0)
        self.assertEqual(R.ignore_valid([counted], xy).min(), 1)

    def test_counted_boxes_skip_ignore_and_out_of_region(self):
        a = S.Truth("vru", 5.0, 0.0, 0.6, 0.6, 0.0)
        b = S.Truth("vehicle", 5.0, 1.0, 4.0, 2.0, 0.0, kind="ignore")
        c = S.Truth("vru", -5.0, 0.0, 0.6, 0.6, 0.0)    # behind the sensor: outside the region
        self.assertEqual(R.counted_boxes([a, b, c]), [("vru", 5.0, 0.0, 0.6, 0.6, 0.0)])


class FrozenTruth(unittest.TestCase):
    def test_truth_covers_validation_shard_rows_too(self):
        """Selection rows are validation shard rows (decision (a)); a frozen set has records on them, and truth() must not KeyError."""
        import json
        import tempfile
        from unittest import mock

        from detect import gt_build as GB
        rec = lambda row, src: {"trace": "outdoor/fifth", "row": row, "x": 6.0, "y": 0.0, "l": 0.6, "w": 0.6, "yaw": 0.0, "e": 1.7, "group": "vru",
                                "source": src, "score": 0.9, "final": "pedestrian"}
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "v").mkdir()
            with open(Path(d) / "v/boxes.json", "w") as f:
                json.dump([rec(100, "openbox"), rec(101, "openbox")], f)
            with mock.patch.object(GB, "ROOT", Path(d)), mock.patch.object(GB, "verify", return_value=[]), \
                    mock.patch("detect.gt_candidates.label_rows_with_teacher", return_value=(np.array([100, 104]), 0)), \
                    mock.patch("detect.gt_candidates.val_label_rows", return_value=(np.array([101]), 0)):
                t = GB.truth("v", "S0")
        self.assertEqual(sorted(k[1] for k in t), [100, 101, 104])
        self.assertEqual(len(t[("outdoor/fifth", 101)]), 1)
        self.assertEqual(t[("outdoor/fifth", 104)], [])


class Report(unittest.TestCase):
    def test_outcome_labels_follow_the_ci_and_unresolved_is_not_no_difference(self):
        from eval.rtok_report import outcome
        self.assertEqual(outcome([0.01, 0.2]), "better")
        self.assertEqual(outcome([-0.3, -0.02]), "worse")
        self.assertEqual(outcome([-0.04, 0.08]), "unresolved (±0.06)")


class Prior(unittest.TestCase):
    def test_prior_counts_cell_of_each_counted_centre(self):
        t = {("a", 1): [S.Truth("vru", 8.0, 0.0, 0.6, 0.6, 0.0), S.Truth("vehicle", 6.0, 1.0, 4, 2, 0.0, kind="ignore")], ("a", 2): [S.Truth("vru", 8.0, 0.0, 0.6, 0.6, 0.0)]}
        c = R.prior_counts([("a", 1), ("a", 2)], t)
        self.assertEqual(c.sum(), 2.0)
        self.assertEqual(c[0].max(), 2.0)
        self.assertEqual(c[1].sum(), 0.0)


class Rows(unittest.TestCase):
    def test_split_rows_stops_a_gap_before_the_window(self):
        lts = np.arange(1000) * 0.2                     # 5 Hz
        rows = np.arange(0, 1000, 4)
        got = R.split_rows(rows, lts, (800, 999), 10.0)
        self.assertEqual(max(got), 748)                 # 800 -> 160.0 s; < 150.0 s needs row <= 749 -> grid row 748
        self.assertTrue(all(r < 800 for r in got))
        self.assertEqual(R.split_rows(rows, lts, (800, 999), 0.0)[-1], 796)


if __name__ == "__main__":
    unittest.main()
