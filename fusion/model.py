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

    `anchor_temp` (2026-10-08, implementation plan P1.1): base = (logit(p_R) - logit(radar_tau)) / T. A float fixes
    T; "learn" makes log T one learnable scalar (T = 1 at initialisation, so the untrained model is unchanged).
    BCE's operating point is not the Chamfer one, so the head learned to pull radar down (R mode 1.27 vs radar
    alone 0.45 m on validation at logit 0, 10/06); a calibrated anchor lets the fallback keep its scale (it did
    not: P1.1 failed, 10/08).

    `pooling="attenuation"` (2026-10-09, Phase 1b direction A; residual only): the experts' corrections are
    attenuated independently instead of competing in a softmax,
        fused = base + sum_m a_m * delta_m,   a_m in [0, 1]
    so "keep radar" is the state a = 0 of every sensor and no expert can veto another. `exponent` sets where a_m
    comes from: "gate" = sigmoid of the gate's output (learned, free); "monotone" = sigmoid(k_m (u_m - c_m)) with
    k_m >= 0, c_m learned scalars per sensor, u_m the measured availability channel (inputs `physics`: u_L = x[17],
    u_C = x[18], u_R = x[14]); "physics" = a_m = u_m, no learned parameter; "physics_dz" (10/10, after runs 2-3:
    a linear a = u leaks 10-20 % of a harmful correction from a sensor at 10-20 % of clean and withholds 10 % of a
    near-perfect one) = a_m = clip((u_m - dz_lo) / (dz_hi - dz_lo), 0, 1): off below dz_lo, fully on above dz_hi, no
    learned parameter either. The 3 returned weights are a_m (they do not sum to 1); `last_w4[:, 3]` =
    prod_m (1 - a_m) = how much of the cell is pure radar.
    """

    def __init__(self, in_channels: int = 7, base_channels: int = 16, depth: int = 4,
                 expert_channels: int = 12, expert_depth: int = 3,
                 expert_inputs: list[list[int]] | None = None, residual: bool = False,
                 radar_tau: float = 0.01, anchor_temp: float | str | None = None,
                 pooling: str = "softmax", exponent: str = "gate", dz_lo: float = 0.25, dz_hi: float = 0.5) -> None:
        super().__init__()
        assert pooling in ("softmax", "attenuation") and exponent in ("gate", "monotone", "physics", "physics_dz")
        self.dz_lo, self.dz_hi = dz_lo, dz_hi
        assert pooling == "softmax" or residual, "attenuation pooling needs the radar anchor"
        self.pooling, self.exponent = pooling, exponent
        if pooling == "attenuation" and exponent == "monotone":
            self.att_slope = nn.Parameter(torch.full((3,), 2.0))    # softplus -> k_m, ~2.1 at init
            self.att_centre = nn.Parameter(torch.full((3,), 0.5))   # c_m: a_m = 0.5 at u_m = 0.5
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
            if anchor_temp == "learn":
                self.log_anchor_temp = nn.Parameter(torch.zeros(()))
            elif anchor_temp is not None:
                self.register_buffer("log_anchor_temp", torch.log(torch.tensor(float(anchor_temp))))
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
            anchor = torch.logit(p) - self.radar_offset
            if hasattr(self, "log_anchor_temp"):
                anchor = anchor * torch.exp(-self.log_anchor_temp.float())
            base = torch.where(radar_on[:, 0], anchor, self.base_absent.float())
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
        if self.pooling == "attenuation":
            if self.exponent == "gate":
                att = torch.sigmoid(a[:, :3])
            else:
                u = torch.stack([x[:, 14], x[:, 17], x[:, 18]], 1).float()      # u_R, u_L, u_C (inputs `physics`)
                if self.exponent == "monotone":
                    k = torch.nn.functional.softplus(self.att_slope).view(1, 3, 1, 1)
                    att = torch.sigmoid(k * (u - self.att_centre.view(1, 3, 1, 1)))
                elif self.exponent == "physics_dz":
                    att = ((u - self.dz_lo) / (self.dz_hi - self.dz_lo)).clamp(0, 1)
                else:
                    att = u
            att = att * present.float()                                        # absent sensor: no correction
            fused = base + (att * (z - base[:, None])).sum(1)                   # z_m = base + delta_m
            self.last_w4 = torch.cat([att, (1 - att).prod(1, keepdim=True)], 1)
            return fused, att, z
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


def radar_entropy(p: torch.Tensor, block: int = 16) -> torch.Tensor:
    """GRT probability map [B, 1024, 256] in [0, 1] -> local Shannon entropy (bits) of its 8-bit values in
    block x block windows, repeated back to [B, 1024, 256] (bev/entropy.py does the same for camera / LiDAR images)."""
    b, h, w = p.shape
    q = (p.float() * 255).round().clamp(0, 255).long()
    blocks = q.view(b, h // block, block, w // block, block).permute(0, 1, 3, 2, 4).reshape(b, -1, block * block)
    counts = torch.zeros(b, blocks.shape[1], 256, device=p.device).scatter_add_(2, blocks, torch.ones_like(blocks, dtype=torch.float))
    pr = counts / (block * block)
    ent = -(pr * torch.log2(pr.clamp_min(1e-12))).sum(-1)
    return ent.view(b, h // block, w // block).repeat_interleave(block, 1).repeat_interleave(block, 2)


class EntropyFusion(nn.Module):
    """Baseline B1 (2026-10-08): entropy-steered fusion of Seeing Through Fog (Bijelic et al., CVPR 2020) on the BEV grid.

    One U-Net over the stacked sensor maps (channels 0-6, as `inputs: base`); no gate, no radar anchor. Each sensor's
    measurement entropy (radar: `radar_entropy` of GRT's 8-bit map; LiDAR / camera: per azimuth from their images,
    input channels 7-8, uint8 bits x 32) is divided by a clean reference (running mean of the non-zero entropy where
    the sensor is present in training, frozen at eval; the paper normalises against clear-weather recordings), and at
    the input and every encoder level it is convolved, passed through a sigmoid, multiplied with the features and
    concatenated to them, as in the paper's feature exchange blocks. Absent / dropped sensors have entropy 0.
    """

    def __init__(self, in_channels: int = 9, base_channels: int = 16, depth: int = 4, ref_momentum: float = 0.01) -> None:
        super().__init__()
        chans = [base_channels * 2**i for i in range(depth + 1)]
        c_in = [in_channels - 2] + chans[:-1]  # features entering each encoder block
        self.steer = nn.ModuleList(nn.Conv2d(3, c, 3, padding=1) for c in c_in)
        self.down = nn.ModuleList(_block(c + 3, chans[i]) for i, c in enumerate(c_in))
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(chans[i + 1], chans[i], 2, stride=2) for i in reversed(range(depth)))
        self.dec = nn.ModuleList(_block(2 * chans[i], chans[i]) for i in reversed(range(depth)))
        self.head = nn.Conv2d(chans[0], 1, 1)
        self.ref_momentum = ref_momentum
        self.register_buffer("ref", torch.ones(3))
        self.register_buffer("ref_seen", torch.zeros(3))

    def entropy(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 3, H, W] measurement entropy (bits) of radar / LiDAR / camera, 0 where the sensor is absent."""
        radar = radar_entropy(x[:, 0]) * (x[:, 3:4, 0, :1] > 0.5)
        return torch.stack([radar, x[:, 7].float() * 255 / 32, x[:, 8].float() * 255 / 32], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.entropy(x)
        if self.training:
            with torch.no_grad():
                for m in range(3):
                    v = e[:, m][e[:, m] > 0]
                    if v.numel():
                        mu = v.mean()
                        self.ref[m] = mu if self.ref_seen[m] == 0 else (1 - self.ref_momentum) * self.ref[m] + self.ref_momentum * mu
                        self.ref_seen[m] = 1
        e = e / self.ref.clamp_min(1e-3).view(1, 3, 1, 1)
        h, skips = x[:, :7], []
        for i, (steer, block) in enumerate(zip(self.steer, self.down)):
            if i:
                h = self.pool(h)
            ei = e if i == 0 else nn.functional.avg_pool2d(e, 2**i)
            h = block(torch.cat([h * torch.sigmoid(steer(ei.to(h.dtype))), ei.to(h.dtype)], 1))
            skips.append(h)
        skips.pop()
        for up, dec in zip(self.up, self.dec):
            h = dec(torch.cat([up(h), skips.pop()], dim=1))
        return self.head(h)[:, 0]


class RafFusion(nn.Module):
    """Baseline B2 (2026-10-09, Phase 1b S0.5): RAF, Reliability-Aware Fusion (Park, Jeong, Yoon, ECCV 2026;
    docs/b2-raf-note.md) ported to the BEV grid. A small CNN on the camera's BEV map predicts a per-cell reliability
    R in [0, 1]; the camera channel is gated, x_C * (alpha + (1 - alpha) R), alpha = 0.2 (theirs), before one U-Net
    over the 7 base channels (no gate, no radar anchor, like B1). R is supervised directly (their point) with a
    pseudo label = agreement of the camera map with the non-camera reference (GRT radar above its validation
    threshold, or LiDAR occupied) in the FOV cells where that reference is present: L = L_occ + rel_weight * BCE(R,
    agree), rel_weight 0.25 (their gamma). Not ported: image-space features, the frozen detector backbones and the
    voxel-pixel similarity projectors trained with sequence-level weather labels (no voxel features here).
    """

    def __init__(self, in_channels: int = 7, base_channels: int = 16, depth: int = 4, alpha: float = 0.2,
                 rel_weight: float = 0.25, radar_tau: float = 0.0137) -> None:
        super().__init__()
        self.rel = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(True),
                                 nn.Conv2d(16, 1, 1))
        self.unet = FusionUNet(in_channels, base_channels, depth)
        self.alpha, self.rel_weight, self.radar_tau = alpha, rel_weight, radar_tau

    def reliability_logit(self, x: torch.Tensor) -> torch.Tensor:
        return self.rel(x[:, [2, 6]].float())[:, 0]                                      # camera map + FOV

    def reliability(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.reliability_logit(x)).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.reliability(x)
        x = torch.cat([x[:, :2], (x[:, 2] * (self.alpha + (1 - self.alpha) * r))[:, None], x[:, 3:]], 1)
        return self.unet(x)

    def rel_loss(self, x: torch.Tensor) -> torch.Tensor:
        """BCE(R, camera agrees with the radar / LiDAR reference) over FOV cells with a present reference and camera."""
        r = self.reliability_logit(x).float()                 # logits: BCE-with-logits is autocast-safe (10/10 fix)
        with torch.no_grad():
            radar_on, lidar_on, cam_on = (x[:, 3] > 0.5), (x[:, 4] > 0.5), (x[:, 5] > 0.5)
            ref = (radar_on & (x[:, 0] > self.radar_tau)) | (lidar_on & (x[:, 1] > 0.5))
            agree = (ref == (x[:, 2] > 0.5)).float()
            cells = ((x[:, 6] > 0.5) & cam_on & (radar_on | lidar_on)).float()
        bce = nn.functional.binary_cross_entropy_with_logits(r, agree, reduction="none")
        return self.rel_weight * (bce * cells).sum() / cells.sum().clamp_min(1.0)


# radar / lidar / camera expert input channels per input layout (fusion/dataset.py)
EXPERT_INPUTS = {"base": [[0, 6], [1, 6], [2, 6]],
                 "availability": [[0, 6, 14, 15, 16], [1, 6, 7, 8, 9, 10, 16], [2, 6, 11, 12, 13, 16]]}
EXPERT_INPUTS["physics"] = EXPERT_INPUTS["physics_p10"] = EXPERT_INPUTS["physics_v2"] = EXPERT_INPUTS["physics_v3"] = EXPERT_INPUTS["availability"]  # u_m steer the attenuation only
N_INPUTS = {"base": 7, "availability": 17, "entropy": 9, "physics": 19, "physics_p10": 19, "physics_v2": 19, "physics_v3": 19}


def build(cfg: dict, inputs: str = "base") -> nn.Module:
    cfg = dict(cfg)
    kind = cfg.pop("type", "unet")
    for k in ("aux_weight", "gate_weight", "gate_tau", "gate_pos"):  # training-time options (fusion/train.py)
        cfg.pop(k, None)
    if kind == "gated":
        return GatedFusion(N_INPUTS[inputs], expert_inputs=EXPERT_INPUTS[inputs], **cfg)
    if kind == "entropy":
        assert inputs == "entropy", "the B1 baseline needs `inputs: entropy` (fusion/dataset.py)"
        return EntropyFusion(N_INPUTS[inputs], **cfg)
    if kind == "raf":
        assert inputs == "base", "the B2 baseline learns its own reliability from the 7 base channels"
        return RafFusion(N_INPUTS[inputs], **cfg)
    if kind == "evidential":  # D* (10/12): no training, fusion/evidential.py
        from fusion.evidential import EvidentialFusion
        return EvidentialFusion(N_INPUTS[inputs], layout=inputs, **cfg)
    return FusionUNet(N_INPUTS[inputs], **cfg)
