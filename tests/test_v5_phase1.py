"""Protocol v5 Phase 1 code (sbev/model_v5.py, released_init_v5.py, loss_v5.py, data_v5.py, train_v5.py, forward_v5.py).

CPU: the loss against the official Simple-BEV functions (train_nuscenes.py's balanced_mse_loss and utils.basic.reduce_masked_mean, read from the vendored
source), the occupancy-only rule, rows, paths and guards. GPU (skipped without CUDA): the model's output contract, its occupancy channel bitwise equal to
Track A's SimpleBEVOcc with the same weights, the init's re-initialised set, and one training-mode backward."""
import ast
import types
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]


def official(name: str):
    """A function from the vendored train_nuscenes.py, exec'd from its source with the vendored utils (no nuScenes import)."""
    from sbev.model import _import_segnet
    _, basic = _import_segnet()
    src = (REPO / "third_party/simple_bev/train_nuscenes.py").read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"F": torch.nn.functional, "torch": torch, "utils": types.SimpleNamespace(basic=basic)}
    exec(compile(ast.Module([node], []), "train_nuscenes.py", "exec"), ns)
    return ns[name]


def fake_model():
    p = lambda: torch.nn.Parameter(torch.tensor(0.0))  # noqa: E731
    net = types.SimpleNamespace(ce_weight=p(), center_weight=p(), offset_weight=p())
    return types.SimpleNamespace(net=net, mask_weight=p())


def batch(B=3, seed=0):
    from sbev.model import N_AZ, N_RNG
    g = torch.Generator().manual_seed(seed)
    out = {"occ": torch.randn(B, 638, N_RNG, generator=g), "seg": torch.randn(B, 3, 224, 384, generator=g),
           "centre": torch.rand(B, 1, 224, 384, generator=g), "offset": torch.randn(B, 2, 224, 384, generator=g)}
    gt = torch.rand(B, N_AZ, N_RNG, generator=g) > 0.9
    mask = (torch.rand(B, 2, 224, 384, generator=g) > 0.97).to(torch.uint8)
    centre = torch.rand(B, 224, 384, generator=g) ** 8
    offset = torch.randn(B, 2, 224, 384, generator=g) * mask
    return out, gt, mask, centre, offset


class LossV5(unittest.TestCase):
    def test_terms_match_the_official_code(self):
        from sbev.loss_v5 import loss_v5
        from sbev.model import FOV_COLS
        from sbev.train import official_ce
        m = fake_model()
        out, gt, mask, centre, offset = batch()
        total, comp = loss_v5(m, out, gt, mask, centre, offset, torch.ones(3))
        bmse = official("balanced_mse_loss")
        from sbev.model import _import_segnet
        basic = _import_segnet()[1]
        c_ref = bmse(out["centre"], centre[:, None])
        l1 = torch.abs(out["offset"] - offset).sum(dim=1, keepdim=True)
        union = mask.float().amax(1, keepdim=True)
        o_ref = basic.reduce_masked_mean(l1, union)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(out["seg"][:, 1:3], mask.float(), pos_weight=torch.tensor(2.13), reduction="none").mean()
        self.assertAlmostEqual(float(comp["centre"]), float(c_ref), places=6)
        self.assertAlmostEqual(float(comp["offset"]), float(o_ref), places=5)
        self.assertAlmostEqual(float(comp["mask"]), float(bce), places=6)
        occ = official_ce(out["occ"], gt[:, FOV_COLS], m.net.ce_weight)
        # all log-variances 0: total = occ + 10 bce + centre / 2 + offset / 2
        self.assertAlmostEqual(float(total), float(occ + 10 * bce + c_ref / 2 + o_ref / 2), places=4)
        total.backward()
        for p in (m.mask_weight, m.net.center_weight, m.net.offset_weight, m.net.ce_weight):
            self.assertIsNotNone(p.grad)

    def test_frames_without_targets_are_occupancy_only(self):
        from sbev.loss_v5 import loss_v5
        m = fake_model()
        out, gt, mask, centre, offset = batch()
        none, comp = loss_v5(m, out, gt, mask, centre, offset, torch.zeros(3))
        self.assertNotIn("mask", comp)
        self.assertAlmostEqual(float(none), float(comp["occ"]), places=6)
        # one sample with targets: the object terms are those of that sample alone
        _, comp1 = loss_v5(m, out, gt, mask, centre, offset, torch.tensor([0.0, 1.0, 0.0]))
        sub = {k: v[1:2] for k, v in out.items()}
        _, comp_sub = loss_v5(m, sub, gt[1:2], mask[1:2], centre[1:2], offset[1:2], torch.ones(1))
        for k in ("mask", "centre", "offset"):
            self.assertAlmostEqual(float(comp1[k]), float(comp_sub[k]), places=5, msg=k)


class RowsAndGuards(unittest.TestCase):
    def test_row_specs_and_kinds(self):
        from sbev.data import row_spec
        from sbev.data_v5 import model_kind_v5, row_spec_v5
        rc = row_spec_v5("rain_s2_rc")
        self.assertEqual(rc["radar"], "clean")
        self.assertEqual(rc["camera"], row_spec("rain_s2")["camera"])
        self.assertEqual(row_spec_v5("rain_s2"), row_spec("rain_s2"))
        self.assertEqual([model_kind_v5(k) for k in ("none", "grt", "cfar", "cfar1", "ra", "grt5")], ["none", "grt", "cfar", "cfar", "grt", "grt"])

    def test_test_rows_and_det_paths(self):
        from sbev.forward_v5 import det_path, test_rows_of_v5
        self.assertEqual(len(test_rows_of_v5("c")), 21)
        names = [r for r, _ in test_rows_of_v5("cr_grt")]
        self.assertEqual(len(names), 21 + 2 + 16)
        self.assertIn("mud_s4_rc", names)
        from sbev.common_v5 import sb_root_v5
        self.assertEqual(det_path("cr_grt", 0, "clean", "outdoor/fifth").relative_to(sb_root_v5()).as_posix(), "det/cr_grt/clean/outdoor/fifth/det.npz")
        self.assertIn("cr_grt_s1", det_path("cr_grt", 1, "clean", "outdoor/fifth").as_posix())

    def test_config_registered_and_grt5_fifth_only(self):
        from sbev.common_v5 import config_sha256
        from sbev.train_v5 import REGISTERED_CONFIG_SHA256, SPEEDUPS, grt5_sets
        self.assertEqual(config_sha256(), REGISTERED_CONFIG_SHA256)
        self.assertEqual(grt5_sets("grt5", "fifth"), ("fifth_train", "fifth_val"))
        self.assertEqual(grt5_sets("cfar", "central"), (None, None))
        with self.assertRaises(SystemExit):
            grt5_sets("grt5", "central")
        self.assertFalse(any(SPEEDUPS.values()))

    def test_phase1_files_are_hashed_and_track_a_untouched(self):
        from sbev.common import code_hashes
        from sbev.common_v5 import code_hashes_v5, fingerprint
        h = code_hashes_v5()
        for f in ("sbev/model_v5.py", "sbev/released_init_v5.py", "sbev/loss_v5.py", "sbev/data_v5.py", "sbev/train_v5.py", "sbev/forward_v5.py", "sbev/forward.py"):
            self.assertNotEqual(h.get(f, "absent"), "absent", f)
        self.assertEqual(fingerprint(code_hashes()), "c37e0a77cc5f")
        for f in code_hashes():        # no Track A file imports the v5 code or a speed-up
            text = (REPO / f).read_text(errors="ignore")
            for name in ("model_v5", "train_v5", "loss_v5", "data_v5", "fast_lift"):
                self.assertNotIn(name, text, f)

    def test_weight_hashes_leave_out_forward_and_scoring(self):
        from sbev.common_v5 import NOT_WEIGHT_FILES, code_hashes_v5, weight_hashes_v5
        w, h = weight_hashes_v5(), code_hashes_v5()
        self.assertTrue(set(NOT_WEIGHT_FILES) <= set(h))
        self.assertFalse(set(NOT_WEIGHT_FILES) & set(w))
        for f in ("sbev/model_v5.py", "sbev/released_init_v5.py", "sbev/loss_v5.py", "sbev/data_v5.py", "sbev/train_v5.py", "sbev/targets_v5.py",
                  "sbev/grt5.py", "configs/v5_detection.yaml", "sbev/model.py", "sbev/train.py", "third_party/simple_bev/nets/segnet.py"):
            self.assertIn(f, w)

    def test_no_speedup_in_v5_code(self):
        for f in ("sbev/model_v5.py", "sbev/train_v5.py", "sbev/loss_v5.py", "sbev/data_v5.py", "sbev/forward_v5.py"):
            text = (REPO / f).read_text()
            self.assertNotIn("torch.compile(", text, f)
            self.assertNotIn("DistributedDataParallel", text, f)
            self.assertNotIn("import fast_lift", text, f)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class ModelV5(unittest.TestCase):
    def test_outputs_and_occupancy_equals_track_a(self):
        from sbev import model as M
        from sbev.model_v5 import SimpleBEVDet
        torch.manual_seed(0)
        a = M.SimpleBEVOcc("grt").cuda().eval()
        b = SimpleBEVDet("grt").cuda().eval()
        sd = {k: v for k, v in a.state_dict().items()}
        own = b.state_dict()
        for k, v in sd.items():
            if k.startswith("net.decoder.segmentation_head.3."):
                own[k][:1] = v
            else:
                own[k] = v
        b.load_state_dict(own)
        img = torch.randint(0, 256, (2, 3, *M.IMG), dtype=torch.uint8, device="cuda")
        rad = torch.rand(2, M.N_AZ, M.N_RNG, device="cuda")
        kc, kr = torch.ones(2, device="cuda"), torch.ones(2, device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            occ_a = a(img, rad, None, kc, kr)
            out = b(img, rad, None, kc, kr)
        self.assertEqual(tuple(out["seg"].shape), (2, 3, M.Z, M.X))
        self.assertEqual(tuple(out["centre"].shape), (2, 1, M.Z, M.X))
        self.assertEqual(tuple(out["offset"].shape), (2, 2, M.Z, M.X))
        self.assertEqual(tuple(out["occ"].shape), tuple(occ_a.shape))
        self.assertTrue(torch.equal(out["occ"], occ_a))
        self.assertTrue(bool(((out["centre"] >= 0) & (out["centre"] <= 1)).all()))

    def test_init_reinitialises_compressor_and_last_seg_conv_only(self):
        from sbev import model as M
        from sbev.model_v5 import SimpleBEVDet
        from sbev.released_init_v5 import load_state_v5
        release = M.SimpleBEVOcc("none").cuda().net.state_dict()       # the camera-only release's layout (1-channel segmentation head)
        for kind in ("grt", "cfar"):
            m = SimpleBEVDet(kind).cuda()
            info = load_state_v5(m, release)
            prefixes = {"bev_compressor" if k.startswith("bev_compressor.") else k.rsplit(".", 1)[0] if "." in k else k for k in info["reinitialised"]}
            self.assertEqual(prefixes, {"bev_compressor", "decoder.segmentation_head.3", "ce_weight", "center_weight", "offset_weight"}, kind)
            own = m.net.state_dict()
            for k in ("decoder.instance_center_head.0.weight", "decoder.instance_offset_head.3.weight", "decoder.segmentation_head.0.weight"):
                self.assertTrue(torch.equal(own[k], release[k]), k)
            for k in ("ce_weight", "center_weight", "offset_weight"):     # configs/v5_detection.yaml log_variance_init: 0
                self.assertEqual(float(own[k]), 0.0, k)
            self.assertEqual(float(m.mask_weight), 0.0)

    def test_training_backward(self):
        from sbev import model as M
        from sbev.loss_v5 import loss_v5
        from sbev.model_v5 import SimpleBEVDet
        m = SimpleBEVDet("cfar").cuda().train()
        B = 2
        img = torch.randint(0, 256, (B, 3, *M.IMG), dtype=torch.uint8, device="cuda")
        radar = (torch.rand(B, 4, M.Z, M.X, device="cuda") > 0.99).float()
        out_, gt, mask, centre, offset = batch(B)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(img, radar, np.random.default_rng(0), torch.ones(B, device="cuda"), torch.ones(B, device="cuda"))
        total, comp = loss_v5(m, out, gt.cuda(), mask.cuda(), centre.cuda(), offset.cuda(), torch.tensor([1.0, 0.0], device="cuda"))
        total.backward()
        self.assertTrue(torch.isfinite(total))
        for n, p in (("mask_weight", m.mask_weight), ("centre head", m.net.decoder.instance_center_head[-2].weight),
                     ("offset head", m.net.decoder.instance_offset_head[-1].weight), ("seg head", m.net.decoder.segmentation_head[-1].weight)):
            self.assertIsNotNone(p.grad, n)
            self.assertTrue(bool(torch.isfinite(p.grad).all()), n)


if __name__ == "__main__":
    unittest.main()
