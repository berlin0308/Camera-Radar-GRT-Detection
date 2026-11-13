"""Opt-in faster camera lift for Simple-BEV training (infra item 2, 2026-11-12). OFF by default; nothing in Track A imports it, and `sbev.common.code_hashes()` does not change.

Under the recipe's bf16 autocast, `CylVox.unproject_image_to_mem` (sbev/model.py) samples the bf16 encoder features with a bf16 grid. Its backward then sums about 1.9 M
bilinear taps per channel into 60 x 112 feature pixels with bf16 atomic adds. On an A6000 that is about 130 ms per micro-batch (19 % of a step). It also loses most of the
gradient's precision (mean relative error about 0.19 against fp64 on random upstream gradients; scripts/profile_train_step.py, docs/infra-throughput.md).

`enable(model)` swaps the model's CylVox for `FastCylVox`. The forward is the same bf16 `grid_sample` at the same bf16 sample positions, bitwise equal. The backward is the
same input gradient, computed by `aten.grid_sampler_3d_backward` in fp32 and rounded to the input dtype once.

It is a PRECISION CHANGE to the backward, not a numerically equivalent rewrite: weights drift from the old path's by more than the old path's own run-to-run spread
(tests/test_fast_lift.py, docs/infra-throughput.md). Using it in a formal recipe needs Po-Lin; a run that uses it must record `fast_lift: true`
(the dict `enable` returns; `model.fast_lift` is set too).
"""
import torch
import torch.nn.functional as F

from sbev.model import CylVox, X, Y, Z, az_el_to_pixel


class _Lift(torch.autograd.Function):
    """grid_sample(input [B, C, 1, H, W], grid [B, Z, Y, X, 3], zeros, align_corners=False) with the input gradient accumulated in fp32. The grid takes no gradient."""

    @staticmethod
    def forward(ctx, inp, grid):
        ctx.save_for_backward(inp, grid)
        return F.grid_sample(inp, grid, align_corners=False)

    @staticmethod
    def backward(ctx, g):
        inp, grid = ctx.saved_tensors
        gi = torch.ops.aten.grid_sampler_3d_backward(g.float(), inp.float(), grid.float(), 0, 0, False, [True, False])[0]
        return gi.to(inp.dtype), None


class FastCylVox(CylVox):
    """CylVox with the lift's input gradient in fp32. The forward repeats sbev/model.py's CylVox.unproject_image_to_mem line for line; only the sampling call differs
    (`_Lift.apply` for `F.grid_sample`). tests/test_fast_lift.py pins it bitwise against the original, so a change to model.py that this copy misses fails that test."""

    def unproject_image_to_mem(self, rgb_camB, pixB_T_camA, camB_T_camA, Z_, Y_, X_, assert_cube=False, xyz_camA=None):
        assert (Z_, Y_, X_) == (Z, Y, X)
        eye = torch.eye(4, device=camB_T_camA.device, dtype=camB_T_camA.dtype)
        assert torch.allclose(camB_T_camA, eye.expand_as(camB_T_camA)), "extrinsics are assumed identity"
        B, C, H, W = rgb_camB.shape
        xyz = self.xyz.to(rgb_camB.device)
        u, v = az_el_to_pixel(xyz, self.img_hw)
        x, y = u * (W / self.img_hw[1]), v * (H / self.img_hw[0])
        valid = (x > -0.5) & (x < W - 0.5) & (y > -0.5) & (y < H - 0.5) & (xyz[:, 2] > 0)
        gy, gx = self.basic.normalize_grid2d(y, x, H, W)
        grid = torch.stack([gx, gy, torch.zeros_like(gx)], -1).reshape(1, Z, Y, X, 3).expand(B, -1, -1, -1, -1)
        values = _Lift.apply(rgb_camB.unsqueeze(2), grid.to(rgb_camB.dtype))
        out = values.reshape(B, C, Z, Y, X) * valid.reshape(1, 1, Z, Y, X).to(values.dtype)
        if self.keep is not None:
            out = out * self.keep.to(out.device, out.dtype).reshape(B, 1, 1, 1, 1)
        return out


def enable(model) -> dict:
    """Switch a SimpleBEVOcc's lift to FastCylVox in place (same state: voxel centres, image size, keep mask). Returns the run-config entry a trainer must write."""
    model.vox.__class__ = FastCylVox
    model.fast_lift = True
    return {"fast_lift": True}
