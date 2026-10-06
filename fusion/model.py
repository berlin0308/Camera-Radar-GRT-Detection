"""Fusion heads on GRT's polar BEV grid ([7 or 17, 1024 az, 256 rng] -> logit [1024, 256]).

`FusionUNet`: small 2D U-Net over the stacked inputs (black box, the reference).
`GatedFusion`: one expert per sensor + a gate with explicit per-cell sensor weights (added
2026-09-30 for Oshkosh: show that the weight moves to the sensor that still works).
Zero padding at the azimuth edges is correct here: the grid spans ±90°, it does not wrap around.
"""

import torch
from torch import nn


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True),
    )


class FusionUNet(nn.Module):
    def __init__(self, in_channels: int = 7, base_channels: int = 16, depth: int = 4) -> None:
        super().__init__()
        chans = [base_channels * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList([_block(in_channels, chans[0])])
        self.down.extend(_block(chans[i], chans[i + 1]) for i in range(depth))
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(chans[i + 1], chans[i], 2, stride=2) for i in reversed(range(depth)))
        self.dec = nn.ModuleList(_block(2 * chans[i], chans[i]) for i in reversed(range(depth)))
        self.head = nn.Conv2d(chans[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)[:, 0]  # logits [B, 1024, 256]


class GatedFusion(nn.Module):
    """Mixture of single-sensor experts with an explicit, per-cell weight for each sensor.

        z = sum_m w_m * z_m,   w = softmax_m(a_m),   a_m = -inf where sensor m is absent

    Expert m sees only its own sensor's BEV (+ the FOV mask), so z_m is that sensor's own
    occupancy estimate. The gate sees everything (all BEVs, present flags, FOV) and decides, cell by
    cell, whose estimate to use. A sensor that is absent (present flag 0), and the camera outside
    its FOV, get weight 0 by construction, not by learning. The weights are the read-out Oshkosh
    asked for: they sum to 1 in every cell and can be averaged per condition.
    Limits: the fused logit is a convex combination of the experts, so the head cannot reason
    across sensors beyond choosing between them; the black-box `FusionUNet` is the reference for
    what that costs.

    `residual=True` (2026-10-06): every expert is anchored on GRT radar's own logit,
        base = logit(p_R) - logit(radar_tau)   (> 0 where radar alone, at its validation threshold, says occupied)
        z_m  = base + delta_m                   (delta_m = expert output, zero at initialisation)
    and the gate gets a 4th option "keep radar" (z = base). The untrained model equals radar alone, and
    the gate can always fall back to it, so C+R cannot be worse than radar by construction of the head
    (only through the learned weights). Without radar, base is a learned constant. The 3 weights
    returned keep the R / L / C read-out: "keep radar" is added to the radar weight (`last_w4` has all 4).
    """

    def __init__(self, in_channels: int = 7, base_channels: int = 16, depth: int = 4,
                 expert_channels: int = 12, expert_depth: int = 3,
                 expert_inputs: list[list[int]] | None = None, residual: bool = False,
                 radar_tau: float = 0.01) -> None:
        super().__init__()
        # channels each expert reads: its own map + FOV (+ its own availability evidence and the
        # range coordinate with `inputs: availability`, see fusion/dataset.py); never another sensor
        self.expert_inputs = expert_inputs or EXPERT_INPUTS["base"]
        self.experts = nn.ModuleList(FusionUNet(len(ch), expert_channels, expert_depth) for ch in self.expert_inputs)
        self.gate = FusionUNet(in_channels, base_channels, depth)
        self.residual = residual
        self.gate.head = nn.Conv2d(base_channels, 4 if residual else 3, 1)
        if residual:
            self.radar_offset = float(torch.logit(torch.tensor(radar_tau)))
            self.base_absent = nn.Parameter(torch.tensor(-4.0))  # logit used as the anchor when radar is off
            for e in self.experts:  # start as radar alone
                nn.init.zeros_(e.head.weight)
                nn.init.zeros_(e.head.bias)

    def parts(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """-> fused logits [B, H, W], weights [B, 3, H, W] (R, L, C), expert logits [B, 3, H, W]."""
        fov = x[:, 6:7]
        z = torch.stack([e(x[:, ch]) for ch, e in zip(self.expert_inputs, self.experts)], 1)
        g = self.gate
        h, skips = x, []
        for i, block in enumerate(g.down):
            h = block(h if i == 0 else g.pool(h))
            skips.append(h)
        skips.pop()
        for up, dec in zip(g.up, g.dec):
            h = dec(torch.cat([up(h), skips.pop()], dim=1))
        a = g.head(h).float()
        present = x[:, 3:6] > 0.5  # constant planes
        present = present & torch.cat([torch.ones_like(fov[:, :1]), torch.ones_like(fov[:, :1]), fov], 1).bool()
        if self.residual:
            radar_on = present[:, :1]
            p = x[:, 0].float().clamp(1 / 510, 1 - 1 / 510)
            base = torch.where(radar_on[:, 0], torch.logit(p) - self.radar_offset, self.base_absent.float())
            z = base[:, None] + z.float()
        mask = getattr(self, "mask", None)
        if mask and x.shape[1] >= 17:  # hard availability mask (2026-10-04), thresholds chosen on validation
            # LiDAR: cells beyond the column's reach while its ground beams are gone (fusion/dataset.py 8, 10, 16)
            lidar_out = (x[:, 16] > x[:, 10] + mask["lidar_reach_margin_m"] / 22.37) & (x[:, 8] < mask["lidar_ground_floor"])
            camera_out = x[:, 11] < mask["camera_brightness_floor"]  # brightness, 0..1
            out = torch.stack([torch.zeros_like(lidar_out), lidar_out, camera_out], 1)
            if mask.get("gate_below", 1.0) < 1.0:  # soft mask (2026-10-05): only where the gate already doubts the expert
                p0 = torch.cat([present, radar_on], 1) if self.residual else present
                w0 = torch.softmax(a.masked_fill(~p0, float("-inf")), dim=1)[:, :3]
                out = out & (w0 < mask["gate_below"])
            present = present & ~out
        if self.residual:
            present4 = torch.cat([present, radar_on], 1)
            a = a.masked_fill(~present4, float("-inf"))
            none = ~present4.any(1, keepdim=True)  # nothing at all: the "keep" option with the constant anchor
            a = torch.where(none & (torch.arange(4, device=a.device).view(1, 4, 1, 1) == 3), torch.zeros_like(a), a)
            w4 = torch.softmax(a, dim=1)
            self.last_w4 = w4
            fused = (w4[:, :3] * z).sum(1) + w4[:, 3] * base
            w = torch.cat([w4[:, :1] + w4[:, 3:], w4[:, 1:3]], 1)
            return fused, w, z
        a = a.masked_fill(~present, float("-inf"))
        none = ~present.any(1, keepdim=True)  # nothing to fuse in this cell: fall back to radar
        a = torch.where(none & (torch.arange(3, device=a.device).view(1, 3, 1, 1) == 0), torch.zeros_like(a), a)
        w = torch.softmax(a, dim=1)
        return (w * z.float()).sum(1), w, z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.parts(x)[0]


# radar / lidar / camera expert input channels per input layout (fusion/dataset.py)
EXPERT_INPUTS = {"base": [[0, 6], [1, 6], [2, 6]],
                 "availability": [[0, 6, 14, 15, 16], [1, 6, 7, 8, 9, 10, 16], [2, 6, 11, 12, 13, 16]]}
N_INPUTS = {"base": 7, "availability": 17}


def build(cfg: dict, inputs: str = "base") -> nn.Module:
    cfg = dict(cfg)
    kind = cfg.pop("type", "unet")
    for k in ("aux_weight", "gate_weight", "gate_tau", "gate_pos"):  # training-time options (fusion/train.py)
        cfg.pop(k, None)
    if kind == "gated":
        return GatedFusion(N_INPUTS[inputs], expert_inputs=EXPERT_INPUTS[inputs], **cfg)
    return FusionUNet(N_INPUTS[inputs], **cfg)
