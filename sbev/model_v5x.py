# NOT FOR THE OSHKOSH DELIVERABLE: builds on Simple-BEV weights trained on nuScenes (CC BY-NC-SA 4.0 terms)
"""v5 extra 1, C+R-tok (docs/designs/v5-extra-rtok.md section 2): C+R-GRT's network with GRT's occ2d decoder tokens as the radar input.

New file only: sbev/model_v5.py, sbev/model.py and the vendored Segnet are not edited. `SimpleBEVDetTok` is `SimpleBEVDet` built on Segnet's metaradar path
(16 radar channels, C+R-CFAR's `bev_compressor` shape) with one new module outside `net`:
  TokToCart  tokens [B, 1024, 512] (64 azimuth x 16 range patches, index a * 16 + r) -> LayerNorm(512) -> 1 x 1 conv 512 -> 16 x 4 x 16 on the patch grid
             -> R-tok's depth-to-space (detect.rtok.depth_to_space) -> polar [B, 16, 256 azimuth (native x 4), 256 range] -> bilinear to the Cartesian grid
             [B, 16, Z, X] (C+R-GRT's warp, sbev.model.polar_grid_for_cart, at the 256-column azimuth spacing).
The 16 channels sit in height bin META_Y, as C+R-CFAR's meta channels; keep_rad = 0 zeroes them (every v5 radar column's rule). The forward is
SimpleBEVDet.forward with that one branch added.
"""
import numpy as np
import torch
import torch.nn.functional as F

from sbev.model import AZ_DEG, FLIPS, META_CH, META_Y, N_AZ, N_RNG, RES, X, XB, Y, Z, ZB
from sbev.model_v5 import SimpleBEVDet

N_TOK, D_TOK = 1024, 512
NPA, NPR = 64, 16            # token patches: azimuth, range
SA, SR = 4, 16               # sub-patch outputs per token: pooled azimuth columns, range bins (R-tok's layout)
NA_T = NPA * SA              # 256 pooled azimuth columns (native 1024 / 4)
POOL_T = N_AZ // NA_T        # 4


def polar256_grid_for_cart() -> torch.Tensor:
    """grid_sample grid [1, Z, X, 2] that reads a [B, C, 256, 256] polar map (pooled azimuth column k = native columns 4k..4k+3, range bin j native) at the
    Cartesian cell centres (align_corners=True), as sbev.model.polar_grid_for_cart does for the native 1024-column map."""
    e = lambda b, n: (np.linspace(b[0], b[1], n + 1)[:-1] + np.linspace(b[0], b[1], n + 1)[1:]) / 2  # noqa: E731
    z, x = np.meshgrid(e(ZB, Z), e(XB, X), indexing="ij")
    ia = (np.rad2deg(np.arctan2(x, z)) - AZ_DEG[0]) / (AZ_DEG[-1] - AZ_DEG[0]) * (N_AZ - 1)    # native column, continuous
    ip = (ia - (POOL_T - 1) / 2) / POOL_T                                                     # pooled column k has its centre at native 4k + 1.5
    ir = np.hypot(x, z) / RES - 0.5
    g = np.stack([ir / (N_RNG - 1) * 2 - 1, ip / (NA_T - 1) * 2 - 1], -1)
    return torch.from_numpy(g[None].astype(np.float32))


class TokToCart(torch.nn.Module):
    """GRT decoder tokens [B, 1024, 512] -> radar features [B, ch, Z, X] on the Cartesian grid."""

    def __init__(self, ch: int = META_CH) -> None:
        super().__init__()
        self.ch = ch
        self.norm = torch.nn.LayerNorm(D_TOK)
        self.proj = torch.nn.Conv2d(D_TOK, ch * SA * SR, kernel_size=1)
        self.register_buffer("grid", polar256_grid_for_cart(), persistent=False)

    def polar(self, tok: torch.Tensor) -> torch.Tensor:
        """[B, 1024, 512] -> [B, ch, 256, 256] (pooled azimuth column a * 4 + sa, range bin r * 16 + sr)."""
        from detect.rtok import depth_to_space
        b = tok.shape[0]
        x = self.norm(tok.float()).view(b, NPA, NPR, D_TOK).permute(0, 3, 1, 2)
        return depth_to_space(self.proj(x), self.ch)

    def forward(self, tok: torch.Tensor) -> torch.Tensor:
        p = self.polar(tok)
        return F.grid_sample(p.float(), self.grid.expand(p.shape[0], -1, -1, -1), align_corners=True)


class SimpleBEVDetTok(SimpleBEVDet):
    def __init__(self) -> None:
        super().__init__("cfar")                  # Segnet's metaradar path: 16 radar channels x Y into bev_compressor
        self.kind = "tok"
        self.tok = TokToCart(META_CH)

    def forward(self, img: torch.Tensor, radar: torch.Tensor | None = None, flip_rng: np.random.Generator | None = None,
                keep_cam: torch.Tensor | None = None, keep_rad: torch.Tensor | None = None) -> dict:
        """SimpleBEVDet.forward (sbev/model_v5.py) line for line, with the token branch in place of the GRT / CFAR branches."""
        B = img.shape[0]
        self.net.rand_flip = self.training
        if self.training:
            assert flip_rng is not None, "training needs a seeded flip generator"
            FLIPS.arm(flip_rng)
        rgb = img.float() / 255.0 - 0.5
        rgb = F.interpolate(rgb, size=self.img_hw, mode="bilinear", align_corners=False)
        eye = torch.eye(4, device=img.device).expand(B, 1, 4, 4)
        self.vox.keep = keep_cam
        feat = self.tok(radar)
        rad = torch.zeros(B, META_CH, Z, Y, X, device=img.device, dtype=feat.dtype)
        rad[:, :, :, META_Y] = feat
        if keep_rad is not None:
            rad = rad * keep_rad.to(rad.device, rad.dtype).reshape(B, 1, 1, 1, 1)
        _, _, seg, centre, offset = self.net(rgb[:, None], eye, eye, self.vox, rad)
        occ = F.grid_sample(seg[:, :1].float(), self.out_grid.expand(B, -1, -1, -1), align_corners=True, padding_mode="border")
        return {"occ": occ[:, 0], "seg": seg, "centre": centre, "offset": offset}
