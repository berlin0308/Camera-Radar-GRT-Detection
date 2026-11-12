"""sbev.fast_lift (opt-in, off by default): forward bitwise equal to sbev.model.CylVox, input gradient matches fp64, and Track A's hashed code never imports it."""
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from sbev import fast_lift
from sbev.common import code_hashes
from sbev.model import IMG, UPSAMPLE, X, Y, Z, CylVox, az_el_to_pixel

REPO = Path(__file__).resolve().parents[1]


def lift(vox, feat, keep):
    vox.keep = keep
    eye = torch.eye(4, dtype=torch.float32).expand(feat.shape[0], 4, 4)
    return vox.unproject_image_to_mem(feat, eye, eye, Z, Y, X)


class FastLiftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw = (IMG[0] * UPSAMPLE, IMG[1] * UPSAMPLE)
        torch.manual_seed(0)
        cls.feat = torch.randn(2, 3, 6, 8, dtype=torch.float64)
        cls.keep = torch.tensor([1.0, 0.0])
        cls.gout = torch.randn(2, 3, Z, Y, X, dtype=torch.float64)

    def run_path(self, fast: bool, dtype):
        vox = CylVox(self.hw)
        if fast:
            vox.__class__ = fast_lift.FastCylVox
        f = self.feat.to(dtype).requires_grad_(True)
        out = lift(vox, f, self.keep)
        out.backward(self.gout.to(dtype))
        return out.detach(), f.grad

    def test_forward_bitwise_and_gradient_fp32(self):
        o_old, g_old = self.run_path(False, torch.float32)
        o_new, g_new = self.run_path(True, torch.float32)
        self.assertTrue(torch.equal(o_old, o_new))
        _, g_ref = self.run_path(False, torch.float64)
        rel = lambda g: ((g.double() - g_ref).abs().max() / g_ref.abs().max()).item()  # noqa: E731
        self.assertLess(rel(g_new), 1e-4)                     # fp32 sums
        self.assertLess(rel(g_old), 1e-4)
        self.assertTrue(torch.all(g_new[1] == 0))            # camera absent in sample 1: no gradient reaches its features

    def test_bf16_forward_bitwise_gradient_not_worse(self):
        o_old, g_old = self.run_path(False, torch.bfloat16)
        o_new, g_new = self.run_path(True, torch.bfloat16)
        self.assertTrue(torch.equal(o_old, o_new))
        # reference: fp64 at the same bf16 sample positions, upstream gradient and masks (built as CylVox builds them)
        vox = CylVox(self.hw)
        H, W = self.feat.shape[2:]
        u, v = az_el_to_pixel(vox.xyz, vox.img_hw)
        x, y = u * (W / vox.img_hw[1]), v * (H / vox.img_hw[0])
        valid = ((x > -0.5) & (x < W - 0.5) & (y > -0.5) & (y < H - 0.5) & (vox.xyz[:, 2] > 0)).reshape(1, 1, Z, Y, X).double()
        gy, gx = vox.basic.normalize_grid2d(y, x, H, W)
        grid = torch.stack([gx, gy, torch.zeros_like(gx)], -1).reshape(1, Z, Y, X, 3).expand(2, -1, -1, -1, -1).to(torch.bfloat16).double()
        f = self.feat.to(torch.bfloat16).double().requires_grad_(True)
        out = F.grid_sample(f.unsqueeze(2), grid, align_corners=False) * valid * self.keep.double().reshape(2, 1, 1, 1, 1)
        out.backward(self.gout.to(torch.bfloat16).double())
        ref = f.grad
        err = lambda g: ((g.double() - ref).abs().max() / ref.abs().max()).item()  # noqa: E731
        self.assertLessEqual(err(g_new), err(g_old) + 1e-12)
        self.assertLess(err(g_new), 1e-2)                    # one bf16 rounding of an fp32 sum

    def test_enable_swaps_class_only(self):
        from types import SimpleNamespace
        vox = CylVox(self.hw)
        m = SimpleNamespace(vox=vox)
        self.assertEqual(fast_lift.enable(m), {"fast_lift": True})
        self.assertTrue(m.fast_lift)
        self.assertIs(m.vox, vox)
        self.assertIsInstance(m.vox, fast_lift.FastCylVox)

    def test_track_a_code_does_not_import_it(self):
        for f in code_hashes():
            self.assertNotIn("fast_lift", (REPO / f).read_text(errors="ignore"), f)


if __name__ == "__main__":
    unittest.main()
