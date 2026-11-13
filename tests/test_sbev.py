"""Simple-BEV baseline adapter (docs/designs/simple-bev-baseline.md): geometry, radar resampling, flips, input scaling, determinism, stores.

CPU tests run anywhere with torch; the ones that need a GPU, the data root or envs/cfar skip without them.
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sbev import model as M  # noqa: E402
from sbev.common import COLUMNS, ROWS21, code_hashes, degrade_arg, sb_root_v4  # noqa: E402

DATA = Path(os.environ.get("IQ1M_DATA", REPO.parent / "data_s4"))
HAS_DATA = (DATA / "cache/lidar_bev/clean/outdoor/fifth/ts.npy").exists()
CKPT = DATA / "checkpoints/simple_bev/rgb12_model-000025000.pth"


class Geometry(unittest.TestCase):
    def test_pixel_of_a_cylinder_ray_is_its_pixel(self):
        """A ray at camnet's column-j azimuth and row-i elevation (bev/camera_geometry.cylinder_maps) lands on (j, i)."""
        h, w = M.IMG
        az = np.linspace(*M.FOV_DEG, w)
        el = np.linspace(M.EL_DEG[1], M.EL_DEG[0], h)
        for j, i in ((0, 0), (w - 1, h - 1), (111, 37), (300, 200)):
            a, e = np.radians(az[j]), np.radians(el[i])
            xyz = torch.tensor([[np.sin(a) * np.cos(e), -np.sin(e), np.cos(a) * np.cos(e)]], dtype=torch.float64) * 7.0
            u, v = M.az_el_to_pixel(xyz, M.IMG)
            self.assertAlmostEqual(float(u), j, places=6)
            self.assertAlmostEqual(float(v), i, places=6)

    def test_upsampled_pixel_follows_bilinear_centres(self):
        xyz = torch.tensor([[1.0, 0.2, 5.0]], dtype=torch.float64)
        u0, v0 = M.az_el_to_pixel(xyz, M.IMG)
        u2, v2 = M.az_el_to_pixel(xyz, (M.IMG[0] * 2, M.IMG[1] * 2))
        self.assertAlmostEqual(float(u2), 2 * (float(u0) + 0.5) - 0.5, places=9)
        self.assertAlmostEqual(float(v2), 2 * (float(v0) + 0.5) - 0.5, places=9)

    def test_a_lit_column_band_lifts_to_its_azimuths(self):
        """Left is left: features lit in image columns of one azimuth band reach only voxels at those azimuths (and no voxel behind)."""
        vox = M.CylVox((M.IMG[0] * 2, M.IMG[1] * 2))
        Hf, Wf = 60, 112
        feat = torch.zeros(1, 1, Hf, Wf)
        band = (-40.0, -30.0)                      # degrees, on the left
        az_cols = np.linspace(*M.FOV_DEG, Wf)      # approximately: feature column centres
        feat[..., (az_cols >= band[0]) & (az_cols <= band[1])] = 1.0
        out = vox.unproject_image_to_mem(feat, torch.eye(4)[None], torch.eye(4)[None], M.Z, M.Y, M.X)[0, 0]
        lit = out.sum(1) > 0                       # [Z, X]
        z = (np.arange(M.Z) + 0.5) * (M.ZB[1] - M.ZB[0]) / M.Z + M.ZB[0]
        x = (np.arange(M.X) + 0.5) * (M.XB[1] - M.XB[0]) / M.X + M.XB[0]
        az = np.degrees(np.arctan2(x[None], z[:, None]))
        self.assertTrue(lit.any())
        self.assertTrue((az[lit.numpy()] < band[1] + 2.5).all() and (az[lit.numpy()] > band[0] - 2.5).all(), "lifted outside the lit band")
        self.assertTrue((az[lit.numpy()] < 0).all(), "a left band lifted to the right")


class Radar(unittest.TestCase):
    def test_grt_prob_resampling_keeps_a_smooth_field(self):
        r = M.RadarToCart()
        az = np.radians(M.AZ_DEG)[:, None]
        rng = ((np.arange(M.N_RNG) + 0.5) * M.RES)[None]
        field = (0.5 + 0.02 * rng * np.cos(az)) * np.ones_like(az * rng)          # 0.5 + 0.02 z, smooth
        out = r(torch.from_numpy(field[None].astype(np.float32)))[0, 0].numpy()
        z = ((np.arange(M.Z) + 0.5) * 0.1)[:, None] * np.ones((1, M.X))
        x = ((np.arange(M.X) + 0.5) * 0.1 + M.XB[0])[None] * np.ones((M.Z, 1))
        r = np.hypot(x, z)
        inside = (r > 0.1) & (r < (M.N_RNG - 0.5) * M.RES)
        self.assertLess(np.abs(out - (0.5 + 0.02 * z))[inside].max(), 2e-3)
        self.assertEqual(float(np.abs(out[r > M.N_RNG * M.RES + 0.1]).max()), 0.0)     # past 22.4 m there is no radar

    def test_output_resampling_reads_cartesian_at_polar_centres(self):
        x = (np.arange(M.X) + 0.5) * 0.1 + M.XB[0]
        z = (np.arange(M.Z) + 0.5) * 0.1 + M.ZB[0]
        cart = torch.from_numpy((x[None] + 2 * z[:, None])[None, None].astype(np.float32))
        out = torch.nn.functional.grid_sample(cart, M.cart_grid_for_polar(), align_corners=True, padding_mode="border")[0, 0].numpy()
        px, pz = M._polar_centres(M.FOV_COLS)
        ok = pz > 0.06                             # inside the first cell centre the field is clamped
        self.assertLess(np.abs(out - (px + 2 * pz))[ok].max(), 1e-3)


class Flips(unittest.TestCase):
    def test_front_back_flip_is_off_and_draws_are_seeded(self):
        a, b = M._FlipDraws(), M._FlipDraws()
        a.arm(np.random.default_rng((0, 7)))
        b.arm(np.random.default_rng((0, 7)))
        da = [a.random.choice([0, 1], 16) for _ in range(3)]
        db = [b.random.choice([0, 1], 16) for _ in range(3)]
        for x, y in zip(da, db):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(da[2].any(), "front-back flip drawn")
        self.assertIs(a.float32, np.float32)

    def test_segnet_uses_numpy_only_for_the_three_flip_draws(self):
        text = (REPO / "third_party/simple_bev/nets/segnet.py").read_text()
        uses = [ln.strip() for ln in text.splitlines() if "np." in ln]
        self.assertEqual(len(uses), 3, uses)
        self.assertTrue(all("np.random.choice([0,1]" in u for u in uses), uses)
        order = [u.split("=")[0].strip() for u in uses]
        self.assertEqual(order, ["self.rgb_flip_index", "self.bev_flip1_index", "self.bev_flip2_index"])
        self.assertIn("feat_mem[self.bev_flip2_index] = torch.flip(feat_mem[self.bev_flip2_index], [-3])", text)   # -3 = Z of [B, C, Z, Y, X]


class Names(unittest.TestCase):
    def test_rows_and_specs(self):
        from sbev.data import row_spec, shard_key
        self.assertEqual(len(ROWS21), 21)
        self.assertEqual(row_spec("night_s3"), {"camera": "night_s3", "radar": "clean", "keep_cam": 1.0, "keep_rad": 1.0})     # night radar = clean by construction
        self.assertEqual(row_spec("mud_s2")["radar"], "mud_s2")
        self.assertEqual(row_spec("camera_absent")["keep_cam"], 0.0)
        self.assertEqual(row_spec("radar_absent")["keep_rad"], 0.0)
        keys = {r: shard_key(row_spec(r), "grt") for r in ROWS21}
        self.assertEqual(len(set(keys.values())), 21)                                         # 21 distinct inputs
        self.assertEqual(len({shard_key(row_spec(r), "none") for r in ROWS21}), 21)           # camera only: still 21 images
        self.assertEqual(len({shard_key(row_spec(r), "radar") for r in ROWS21}), 17)          # radar only: night rows share the clean radar
        self.assertEqual(shard_key(row_spec("radar_absent"), "none"), shard_key(row_spec("clean"), "none"))
        self.assertEqual(degrade_arg("smoke_s4"), "smoke:4")
        self.assertIsNone(degrade_arg("clean"))

    def test_v4_root_refuses_the_v3_stores(self):
        from iq1m_paths import DATA as D
        for formal in ("scoreboard", "scoreboard_v31", "scoreboard_v31_sbev"):
            os.environ["V4_ROOT"] = str(D / formal)
            try:
                with self.assertRaises(SystemExit):
                    sb_root_v4()
            finally:
                del os.environ["V4_ROOT"]

    def test_the_21_rows_are_the_scoreboard_rows_with_the_right_inputs(self):
        from scoreboard.defs import SCEN
        for r in ROWS21:
            self.assertIn(r, SCEN)
            cond = r.rsplit("_s", 1)[0]
            self.assertEqual(SCEN[r]["radar"], "clean" if cond in ("clean", "night") else r)
            self.assertEqual(SCEN[r]["camera"], "tc_" + r)

    def test_code_hashes_cover_the_adapter_and_vendored_code(self):
        h = code_hashes()
        for f in ("sbev/model.py", "sbev/data.py", "sbev/train.py", "bev/cfar_sweeps.py", "bev/cfar_to_bev.py", "third_party/simple_bev/nets/segnet.py", "augment/radar_degrade.py"):
            self.assertIn(f, h)

    def test_columns(self):
        self.assertEqual({c: k for c, (_, k) in COLUMNS.items()}, {"sbev_c": "none", "sbev_cfar": "cfar", "sbev_grt": "grt", "sbev_grt_md": "grt", "rgrt": "grt", "sbev_cfar1": "cfar1", "sbev_ra": "ra"})
        from sbev.common import model_kind
        self.assertEqual([model_kind(k) for k in ("none", "cfar", "grt", "cfar1", "ra")], ["none", "cfar", "grt", "cfar", "grt"])

    def test_official_loss_matches_simple_bevs_simpleloss(self):
        """sbev.train.official_ce = 10 * SimpleLoss(2.13) / exp(w) + w / 2 with all cells valid (train_nuscenes.py)."""
        sys.path.insert(0, str(REPO / "third_party/simple_bev"))
        import importlib.util
        from sbev.train import official_ce
        torch.manual_seed(0)
        lg, gt, w = torch.randn(3, 20, 30), torch.rand(3, 20, 30) > 0.8, torch.tensor(-0.5)
        ref = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.13]), reduction="none")(lg, gt.float()).mean()
        self.assertAlmostEqual(float(official_ce(lg, gt, w)), float(10 * ref / torch.exp(w) + 0.5 * w), places=6)
        del importlib


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class OnGpu(unittest.TestCase):
    def test_input_scaling_and_deterministic_evaluation(self):
        """Segnet gets the image in -0.5..0.5 at 2x size; two evaluation forwards give identical bytes (no flip draws)."""
        m = M.SimpleBEVOcc("grt").cuda().eval()
        seen = {}
        orig = m.net.forward

        def spy(rgb, *a, **k):
            seen["rgb"] = rgb
            return orig(rgb, *a, **k)
        m.net.forward = spy
        img = torch.randint(0, 256, (2, 3, *M.IMG), dtype=torch.uint8, device="cuda")
        img[:, :, :, :10] = 255
        img[:, :, :, -10:] = 0
        rad = torch.rand(2, M.N_AZ, M.N_RNG, device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            a, b = m(img, rad), m(img, rad)
        self.assertTrue(torch.equal(a, b))
        r = seen["rgb"]
        self.assertEqual(tuple(r.shape), (2, 1, 3, M.IMG[0] * 2, M.IMG[1] * 2))
        self.assertAlmostEqual(float(r[:, :, :, :, :16].max()), 0.5, places=5)
        self.assertAlmostEqual(float(r[:, :, :, :, -16:].min()), -0.5, places=5)
        self.assertEqual(tuple(a.shape), (2, len(M.FOV_COLS), M.N_RNG))

    def test_absent_modalities(self):
        """A camera marked absent gives zero lifted features; a radar marked absent gives an empty radar input; both per sample."""
        m = M.SimpleBEVOcc("cfar").cuda().eval()
        feats = {}
        orig = m.vox.unproject_image_to_mem

        def spy(rgb, *a, **k):
            feats["f"] = orig(rgb, *a, **k)
            return feats["f"]
        m.vox.unproject_image_to_mem = spy
        radar_in = {}
        orig_net = m.net.forward

        def spy_net(rgb, p, c, v, rad):
            radar_in["r"] = rad
            return orig_net(rgb, p, c, v, rad)
        m.net.forward = spy_net
        img = torch.randint(0, 256, (2, 3, *M.IMG), dtype=torch.uint8, device="cuda")
        radar = (torch.rand(2, 4, M.Z, M.X, device="cuda") > 0.99).float()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            m(img, radar, None, torch.tensor([1.0, 0.0], device="cuda"), torch.tensor([0.0, 1.0], device="cuda"))
        self.assertGreater(float(feats["f"][0].abs().sum()), 0)
        self.assertEqual(float(feats["f"][1].abs().sum()), 0.0)
        self.assertEqual(float(radar_in["r"][0].abs().sum()), 0.0)
        self.assertGreater(float(radar_in["r"][1].abs().sum()), 0)
        self.assertEqual(radar_in["r"].shape[1], 16)                                  # the official metaradar layout, 4 channels filled
        self.assertEqual(float(radar_in["r"][1, 4:].abs().sum()), 0.0)

    @unittest.skipUnless(CKPT.exists(), "needs the released checkpoint")
    def test_checkpoint_rule_is_the_same_for_every_column(self):
        """Every column loads the same encoder and decoder tensors and re-initialises only the compressor."""
        from sbev.released_init import load_checkpoint
        infos = {k: load_checkpoint(M.SimpleBEVOcc(k), CKPT) for k in ("none", "grt", "cfar")}
        self.assertEqual({tuple(i["reinitialised"]) for i in infos.values()}, {("bev_compressor.0.weight",)})
        self.assertEqual({i["loaded_tensors"] for i in infos.values()}, {676})
        m = M.SimpleBEVOcc("grt")
        sd = torch.load(CKPT, map_location="cpu", weights_only=True)["model_state_dict"]
        load_checkpoint(m, CKPT)
        for k in ("encoder.depth_layer.weight", "decoder.segmentation_head.3.weight", "ce_weight"):
            torch.testing.assert_close(m.net.state_dict()[k].cpu(), sd[k])
        self.assertFalse(torch.equal(m.net.state_dict()["bev_compressor.0.weight"].cpu()[:, :1024], sd["bev_compressor.0.weight"]))   # re-initialised


@unittest.skipUnless(HAS_DATA, "needs the data root")
class OnData(unittest.TestCase):
    def test_prob_levels_are_monotone_pseudo_logits_of_the_stored_level(self):
        from sbev.forward import prob_levels
        k = np.arange(256, dtype=np.uint8)[None, :, None] * np.ones((1, 1, 4), np.uint8)
        full = np.zeros((1, M.N_AZ, 4), np.uint8)
        full[:, :256] = k
        lv = prob_levels(full, np.arange(256))[0, :, 0].astype(int)
        self.assertTrue((np.diff(lv) >= 0).all())
        from scoreboard.defs import threshold_level
        # a threshold of -4.5 (level 55) keeps k >= 3, GRT's own operating point of 3/255
        keep = lv >= threshold_level(-4.5)
        self.assertEqual(int(np.argmax(keep)), 3)


if __name__ == "__main__":
    unittest.main()
