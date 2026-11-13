"""Protocol v5 network (docs/designs/v5-detection-first.md section 3.1; configs/v5_detection.yaml `network.outputs`): Track A's SimpleBEVOcc with all of Segnet's heads.

The vendored Segnet and sbev/model.py are not edited. `SimpleBEVDet` is built as `SimpleBEVOcc`. The last conv of the official segmentation head
(`net.decoder.segmentation_head[-1]`, 1 channel) is then replaced by a 3-channel 1 x 1 conv: occupancy, VRU mask, vehicle mask. It is re-initialised by
sbev/released_init_v5.py. The forward is SimpleBEVOcc.forward line for line; it also returns what Segnet already computes and Track A drops:
  occ     [B, 638, 256]       occupancy logits on the polar FOV columns: segmentation channel 0 resampled exactly as Track A (supervised as Track A)
  seg     [B, 3, 224, 384]    segmentation logits (occupancy, VRU, vehicle), Cartesian, rows Z forward 0 ... 22.4 m, columns X right -19.2 ... 19.2 m, 0.1 m
  centre  [B, 1, 224, 384]    official instance-centre head (sigmoid inside the head), class agnostic
  offset  [B, 2, 224, 384]    official instance-offset head, (X, Z) in cells; trained, not decoded
Segnet's decoder flips its features back before the heads, so every output is in the unflipped frame and the targets are never flipped (official).
`mask_weight` is the one new learned log-variance (the two mask BCEs; section 3.1), beside Segnet's ce_weight, center_weight and offset_weight; it starts at 0.
tests/test_v5_model.py pins the forward against SimpleBEVOcc (occupancy channel bitwise equal with the same weights).
"""
import numpy as np
import torch
import torch.nn.functional as F

from sbev.model import FLIPS, META_CH, META_Y, X, Y, Z, SimpleBEVOcc

SEG_CHANNELS = ("occupancy", "vru", "vehicle")


class SimpleBEVDet(SimpleBEVOcc):
    def __init__(self, radar: str) -> None:
        super().__init__(radar)
        last = self.net.decoder.segmentation_head[-1]
        assert isinstance(last, torch.nn.Conv2d) and last.out_channels == 1, last
        self.net.decoder.segmentation_head[-1] = torch.nn.Conv2d(last.in_channels, len(SEG_CHANNELS), kernel_size=1, padding=0)
        self.mask_weight = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, img: torch.Tensor, radar: torch.Tensor | None = None, flip_rng: np.random.Generator | None = None,
                keep_cam: torch.Tensor | None = None, keep_rad: torch.Tensor | None = None) -> dict:
        """As SimpleBEVOcc.forward (sbev/model.py), returning every head."""
        B = img.shape[0]
        self.net.rand_flip = self.training
        if self.training:
            assert flip_rng is not None, "training needs a seeded flip generator"
            FLIPS.arm(flip_rng)
        rgb = img.float() / 255.0 - 0.5
        rgb = F.interpolate(rgb, size=self.img_hw, mode="bilinear", align_corners=False)
        eye = torch.eye(4, device=img.device).expand(B, 1, 4, 4)
        self.vox.keep = keep_cam
        rad = None
        if self.kind == "grt":
            rad = torch.zeros(B, 1, Z, Y, X, device=img.device)
            rad[:, :, :, 0] = self.grt(radar)
        elif self.kind == "cfar":
            rad = torch.zeros(B, META_CH, Z, Y, X, device=img.device)
            rad[:, :radar.shape[1], :, META_Y] = radar.float()
        if rad is not None and keep_rad is not None:
            rad = rad * keep_rad.to(rad.device, rad.dtype).reshape(B, 1, 1, 1, 1)
        _, _, seg, centre, offset = self.net(rgb[:, None], eye, eye, self.vox, rad)
        occ = F.grid_sample(seg[:, :1].float(), self.out_grid.expand(B, -1, -1, -1), align_corners=True, padding_mode="border")
        return {"occ": occ[:, 0], "seg": seg, "centre": centre, "offset": offset}
