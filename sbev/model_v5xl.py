# NOT FOR THE OSHKOSH DELIVERABLE: builds on Simple-BEV weights trained on nuScenes (CC BY-NC-SA 4.0 terms)
"""v5 extra 2, C+L and C+L+R (docs/designs/v5-extra-lidar.md section 2): C+R-GRT's network with a LiDAR input, one input path for every column.

New file only (sbev/model_v5.py, sbev/model_v5x.py and Segnet are not edited). Every column is SimpleBEVDet built on Segnet's metaradar path (16 channels
x 8 heights into bev_compressor, C+R-CFAR's shape), so C+L and C+L+R differ only in what fills the radar channels:
  LiDAR   the u_* occupancy map (packed polar [1024, 256], bev/lidar_to_bev, band -0.3 ... 0.6 m about the sensor) -> C+R-GRT's bilinear polar -> Cartesian
          warp -> channel LIDAR_CH (15) in the height bins LIDAR_Y that the band covers (y = -z: bins 2, 3, 4)
  radar   "none" (C+L): nothing; "grt" (C+L+R-GRT): GRT's probability map, warped the same way, channel 0 at META_Y (the value C+R-GRT feeds);
          "tok" (C+L+R-tok): sbev.model_v5x.TokToCart with 15 output channels, channels 0-14 at META_Y
keep_rad = 0 zeroes the radar channels only. The LiDAR has no keep flag: the full_dropout row is an empty map.
Input layout per frame (`radar` argument, packed by sbev/data_v5xl.py): "none" [1024, 256] LiDAR 0/1; "grt" [2, 1024, 256] (LiDAR 0/1, GRT prob 0-255);
"tok" [1024, 768] = tokens [1024, 512] then LiDAR rows [1024, 256] (0/1), fp16.
"""
import numpy as np
import torch
import torch.nn.functional as F

from sbev.model import FLIPS, META_CH, META_Y, X, Y, YB, Z, RadarToCart
from sbev.model_v5 import SimpleBEVDet
from sbev.model_v5x import D_TOK, TokToCart

LIDAR_CH = META_CH - 1
LIDAR_BAND_Z = (-0.3, 0.6)          # bev/lidar_to_bev.CorruptedOccupancy2D z_min / z_max (cache meta.json), metres about the sensor, z up


def lidar_height_bins() -> list:
    """Segnet height bins (y down, edges YB) whose centres lie in the LiDAR band (y = -z)."""
    edges = np.linspace(YB[0], YB[1], Y + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    return [int(i) for i in np.flatnonzero((centres >= -LIDAR_BAND_Z[1]) & (centres <= -LIDAR_BAND_Z[0]))]


LIDAR_Y = lidar_height_bins()


class SimpleBEVDetL(SimpleBEVDet):
    def __init__(self, radar: str) -> None:
        assert radar in ("none", "grt", "tok"), radar
        super().__init__("cfar")                  # Segnet's metaradar path for every column of this family
        self.kind, self.radar_kind = {"none": "l", "grt": "lgrt", "tok": "ltok"}[radar], radar
        self.warp = RadarToCart()                 # C+R-GRT's polar -> Cartesian warp, for the LiDAR and the GRT map
        self.tok = TokToCart(LIDAR_CH) if radar == "tok" else None

    def split(self, x: torch.Tensor) -> tuple:
        """Packed input -> (LiDAR [B, 1024, 256] 0/1 float, radar part or None)."""
        if self.radar_kind == "none":
            return x.float(), None
        if self.radar_kind == "grt":
            return x[:, 0].float(), x[:, 1].float() / 255.0
        return x[:, :, D_TOK:].float(), x[:, :, :D_TOK]

    def forward(self, img: torch.Tensor, radar: torch.Tensor | None = None, flip_rng: np.random.Generator | None = None,
                keep_cam: torch.Tensor | None = None, keep_rad: torch.Tensor | None = None) -> dict:
        """SimpleBEVDet.forward (sbev/model_v5.py) line for line, with the LiDAR and radar channels built here."""
        B = img.shape[0]
        self.net.rand_flip = self.training
        if self.training:
            assert flip_rng is not None, "training needs a seeded flip generator"
            FLIPS.arm(flip_rng)
        rgb = img.float() / 255.0 - 0.5
        rgb = F.interpolate(rgb, size=self.img_hw, mode="bilinear", align_corners=False)
        eye = torch.eye(4, device=img.device).expand(B, 1, 4, 4)
        self.vox.keep = keep_cam
        lidar, rpart = self.split(radar)
        rad = torch.zeros(B, META_CH, Z, Y, X, device=img.device)
        if rpart is not None:
            r = self.warp(rpart) if self.radar_kind == "grt" else self.tok(rpart)             # [B, 1 or 15, Z, X]
            if keep_rad is not None:
                r = r * keep_rad.to(r.device, r.dtype).reshape(B, 1, 1, 1)
            rad[:, :r.shape[1], :, META_Y] = r.to(rad.dtype)
        lid = self.warp(lidar)[:, 0]                                                          # [B, Z, X]
        for y in LIDAR_Y:
            rad[:, LIDAR_CH, :, y] = lid
        _, _, seg, centre, offset = self.net(rgb[:, None], eye, eye, self.vox, rad)
        occ = F.grid_sample(seg[:, :1].float(), self.out_grid.expand(B, -1, -1, -1), align_corners=True, padding_mode="border")
        return {"occ": occ[:, 0], "seg": seg, "centre": centre, "offset": offset}
