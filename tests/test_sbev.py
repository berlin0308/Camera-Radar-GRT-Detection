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
from sbev.common import degrade_arg, sb_root, variants  # noqa: E402

DATA = Path(os.environ.get("IQ1M_DATA", REPO.parent / "data_s4"))
HAS_DATA = (DATA / "cache/lidar_bev/clean/outdoor/fifth/ts.npy").exists()
CFAR_PY = REPO.parent / "envs/cfar/bin/python"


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
    def test_one_cfar_cell_is_one_point(self):
        r = M.RadarToCart("points")
        polar = torch.zeros(1, M.N_AZ, M.N_RNG)
        ia, ir = 400, 100                          # left of centre, 8.8 m
        polar[0, ia, ir] = 1
        out = r(polar)[0, 0]
        self.assertEqual(int(out.sum()), 1)
        iz, ix = map(int, torch.nonzero(out)[0])
        a, rr = np.radians(M.AZ_DEG[ia]), (ir + 0.5) * M.RES
        self.assertEqual(ix, int(np.floor((rr * np.sin(a) - M.XB[0]) / 0.1)))
        self.assertEqual(iz, int(np.floor((rr * np.cos(a) - M.ZB[0]) / 0.1)))

    def test_grt_prob_resampling_keeps_a_smooth_field(self):
        r = M.RadarToCart("prob")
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
    def test_variants(self):
        self.assertEqual(variants("night_s3"), ("night_s3", "clean"))
        self.assertEqual(variants("mud_s2"), ("mud_s2", "mud_s2"))
        self.assertEqual(variants("clean"), ("clean", "clean"))
        self.assertEqual(degrade_arg("smoke_s4"), "smoke:4")
        self.assertIsNone(degrade_arg("clean"))

    def test_pilot_root_refuses_the_formal_stores(self):
        from iq1m_paths import DATA as D
        for formal in ("scoreboard", "scoreboard_v31"):
            os.environ["SBEV_ROOT"] = str(D / formal)
            try:
                with self.assertRaises(SystemExit):
                    sb_root()
            finally:
                del os.environ["SBEV_ROOT"]

    def test_tiers_equal_the_v31_report(self):
        from sbev.report import TIERS
        src = (REPO / "scoreboard/v31_report.py").read_text()
        import ast
        tree = ast.parse(src)
        node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "TIERS")
        ns = {}
        exec(compile(ast.Module([node], []), "tiers", "exec"), ns)
        self.assertEqual(ns["TIERS"], TIERS)

    def test_logit_files_are_hashed(self):
        from sbev.plan import LOGIT_FILES
        own = {p.stem for p in (REPO / "sbev").glob("*.py")} - {"__init__", "plan", "report"}
        self.assertEqual(set(LOGIT_FILES), own)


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


@unittest.skipUnless(HAS_DATA, "needs the data root")
class OnData(unittest.TestCase):
    def test_precomputed_image_equals_the_on_the_fly_one(self):
        """A degraded validation frame written by sbev.frames equals camnet's CamBevSet made on the fly (the test path). Night and mud only:
        rain, snow and smoke use bev/camera_to_bev.Projector.ground_height, whose RANSAC draws from one generator per instance, so their
        images depend on how many frames that instance processed before (finding in docs/simple-bev-pilot-results.md)."""
        from camnet.data import CamBevSet, TraceFrames
        from sbev.data import RowStore, _cambev_row
        t = "outdoor/shadyside.central"
        for cam, deg in (("night_s2", "night:2"), ("mud_s3", "mud:3")):
            d = sb_root() / "cache/frames" / cam / t
            if not (d / "rows.npy").exists():
                self.skipTest("frames not precomputed yet")
            st, row = RowStore(d, "rgb"), int(np.load(d / "rows.npy")[5])
            x, _ = _cambev_row(CamBevSet({t: TraceFrames(t, need_gt=False)}, [], degrade=deg), t, row)
            np.testing.assert_array_equal(x.permute(1, 2, 0).numpy(), st[row])

    def test_image_mix_columns_follow_the_bev_sector(self):
        from augment.lidar_corrupt import sector_mask
        from sbev.data import image_mix_columns
        lts = np.load(DATA / "cache/lidar_bev/clean/outdoor/fifth/lidar_ts.npy", mmap_mode="r")
        cols = image_mix_columns("outdoor/fifth", 4000, 60.0)
        bev = sector_mask(float(lts[4000]), 60.0)
        az = np.linspace(*M.FOV_DEG, M.IMG[1])
        self.assertTrue(cols.any())
        centre = np.mean(np.linspace(-90, 90, 1024)[bev])
        self.assertTrue((np.abs(az[cols] - centre) <= 30.3).all())

    @unittest.skipUnless(CFAR_PY.exists(), "needs envs/cfar")
    def test_cfar_rows_equal_the_v31_rcfar_cache(self):
        """sbev/cfar_rows.py imports bev/cfar_to_bev.py's detector: on shared rows it equals protocol v3.1's cache/rcfar bit for bit."""
        ref = DATA / "scoreboard_v31/cache/rcfar"
        if not (ref / "rain_s2/outdoor/fifth/occ.npy").exists():
            self.skipTest("no v3.1 rcfar cache")
        with tempfile.TemporaryDirectory() as tmp:
            for v in ("clean", "rain_s2"):
                subprocess.run([str(CFAR_PY), "-m", "sbev.cfar_rows", "--only", v, "outdoor/fifth", "--rows", "0", "4", "4000", "--jobs", "1", "--out", tmp],
                               cwd=REPO, check=True, capture_output=True, env=os.environ | {"IQ1M_DATA": str(DATA)})
                a = np.load(Path(tmp) / v / "outdoor/fifth/occ.npy")
                b = np.load(ref / v / "outdoor/fifth/occ.npy", mmap_mode="r")
                for i, r in enumerate((0, 4, 4000)):
                    np.testing.assert_array_equal(a[i], b[r // 4])


if __name__ == "__main__":
    unittest.main()
