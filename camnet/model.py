"""Trained camera model: cylindrical RGB image -> polar BEV occupancy logits inside the camera FOV.

The camera counterpart of GRT for the radar: supervised by the LiDAR BEV ground truth, no depth
supervision and no extrinsics (the network learns the geometry). Image columns are uniform in
azimuth, so an image column and a BEV azimuth column look in the same direction; what has to be
learned is the vertical position -> range relation:

  ResNet-34 (ImageNet) -> FPN at stride 4 [F, 60, 112] -> collapse the height with one
  (60 x 1) convolution into [B x R0] channels, read as a polar feature map [B, R0 = 64 range, 112 az]
  -> two 2x upsampling blocks -> logits [256 range, 448 az] -> resample to the FOV's BEV columns.
"""
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from fusion.model import _block

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class CamBEV(nn.Module):
    def __init__(self, n_az: int, n_rng: int = 256, image_size: tuple[int, int] = (240, 448),
                 feat: int = 96, bev: int = 32, rng0: int = 64, pretrained: bool = True) -> None:
        super().__init__()
        r = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.l1, self.l2, self.l3 = r.layer1, r.layer2, r.layer3
        self.lat = nn.ModuleList(nn.Conv2d(c, feat, 1) for c in (64, 128, 256))
        self.smooth = _block(feat, feat)
        self.collapse = nn.Conv2d(feat, bev * rng0, (image_size[0] // 4, 1))
        self.dec = nn.ModuleList([_block(bev, 32), _block(32, 24), _block(24, 16)])
        self.head = nn.Conv2d(16, 1, 1)
        self.n_az, self.n_rng, self.bev, self.rng0 = n_az, n_rng, bev, rng0
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1) * 255)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """uint8 / float RGB [B, 3, H, W] in 0..255 -> logits [B, n_az, n_rng] (FOV columns only)."""
        x = (img.float() - self.mean) / self.std
        c1 = self.l1(self.stem(x))
        c2 = self.l2(c1)
        c3 = self.l3(c2)
        p = self.lat[2](c3)
        p = self.lat[1](c2) + F.interpolate(p, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p = self.lat[0](c1) + F.interpolate(p, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        p = self.smooth(p)
        b = self.collapse(p)  # [B, bev * rng0, 1, W / 4]
        b = b.view(b.shape[0], self.bev, self.rng0, b.shape[-1])
        b = self.dec[0](b)
        b = self.dec[1](F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False))
        b = self.dec[2](F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False))
        z = self.head(b)  # [B, 1, rng, az]
        z = F.interpolate(z, size=(self.n_rng, self.n_az), mode="bilinear", align_corners=False)
        return z[:, 0].transpose(1, 2)
