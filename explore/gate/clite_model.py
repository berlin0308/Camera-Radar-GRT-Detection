"""EXPLORATORY C-lite model (design section 10): Simple-BEV with BOTH radars, C+R-GRT+CFAR, and a learned per-cell reliability gate.

New code in this worktree only; the vendored Segnet and the hashed sbev files are imported unchanged. The network is Track A's C+R-CFAR network (Segnet's metaradar path,
16 radar feature channels per height bin, `bev_compressor` re-initialised) with the CFAR meta input in channels 0-3 and GRT's probability map in channel 4, both at the
sensor-plane height bin as Track A places them. In front of the radar branch sits a per-cell gate: a small convolutional net on the two radar maps (GRT map, CFAR meta) and two
global summaries of them, giving per BEV cell two weights in (0, 1), one per stream, that multiply that stream's channels. The gate sees only radar inputs (not the camera,
not a degradation label, not a score) and is trained end to end with the task loss and per-stream dropout; its last-layer bias starts at +3 (weights about 0.95), so training starts
as the plain two-radar network.
"""
import numpy as np
import torch
import torch.nn.functional as F

from sbev import model as M
from sbev.model import META_CH, META_Y, SimpleBEVOcc, X, Y, Z

GRT_CH = 4          # channel of GRT's map in Segnet's 16-channel radar input (CFAR meta: 0-3)


class CellGate(torch.nn.Module):
    """[B, 1 + 4, Z, X] radar maps -> [B, 2, Z, X] weights in (0, 1): (GRT stream, CFAR stream)."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.c1 = torch.nn.Conv2d(5 + 2, hidden, 3, padding=1)
        self.c2 = torch.nn.Conv2d(hidden, hidden, 3, padding=1)
        self.c3 = torch.nn.Conv2d(hidden, 2, 1)
        torch.nn.init.normal_(self.c3.weight, std=0.01)
        torch.nn.init.constant_(self.c3.bias, 3.0)

    def forward(self, grt: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        x = torch.cat([grt, meta], 1)
        g = torch.stack([grt.mean((1, 2, 3)), meta[:, :1].mean((1, 2, 3))], 1)[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])     # how much each stream reports at all
        h = F.gelu(self.c1(torch.cat([x, g * 10.0], 1)))
        h = F.gelu(self.c2(h))
        return torch.sigmoid(self.c3(h))


class CLite(SimpleBEVOcc):
    """uint8 cylinder images [B, 3, 240, 448], GRT map [B, 1024, 256] in [0, 1], CFAR meta [B, 4, Z, X] -> logits on the polar FOV columns [B, 638, 256]."""

    def __init__(self, gate: bool = True) -> None:
        super().__init__("cfar")
        self.kind = "clite"
        self.grt = M.RadarToCart()
        self.gate = CellGate() if gate else None
        self.last_gate = None

    def forward(self, img, grt, meta, flip_rng=None, keep_cam=None, keep_grt=None, keep_cfar=None):
        B = img.shape[0]
        self.net.rand_flip = self.training
        if self.training:
            assert flip_rng is not None
            M.FLIPS.arm(flip_rng)
        rgb = F.interpolate(img.float() / 255.0 - 0.5, size=self.img_hw, mode="bilinear", align_corners=False)
        eye = torch.eye(4, device=img.device).expand(B, 1, 4, 4)
        self.vox.keep = keep_cam
        g_cart = self.grt(grt)                                                      # [B, 1, Z, X]
        m = meta.float()
        if keep_grt is not None:
            g_cart = g_cart * keep_grt.to(g_cart.device, g_cart.dtype).reshape(B, 1, 1, 1)
        if keep_cfar is not None:
            m = m * keep_cfar.to(m.device, m.dtype).reshape(B, 1, 1, 1)
        w = self.gate(g_cart, m) if self.gate is not None else None
        self.last_gate = w
        if w is not None:
            g_cart, m = g_cart * w[:, 0:1], m * w[:, 1:2]
        rad = torch.zeros(B, META_CH, Z, Y, X, device=img.device)
        rad[:, :4, :, META_Y] = m
        rad[:, GRT_CH, :, META_Y] = g_cart[:, 0]
        _, _, seg, _, _ = self.net(rgb[:, None], eye, eye, self.vox, rad)
        out = F.grid_sample(seg.float(), self.out_grid.expand(B, -1, -1, -1), align_corners=True, padding_mode="border")
        return out[:, 0]


# ----- per-stream dropout (design section 10) -----

DROPOUT_MODES = ("all", "no_camera", "no_grt", "no_cfar", "no_radar")
DROPOUT_P = (0.50, 0.15, 0.15, 0.15, 0.05)


def dropout_keeps(rng: np.random.Generator, n: int) -> tuple:
    """Per-sample (keep_cam, keep_grt, keep_cfar) float32 [n] drawn from the mode probabilities."""
    mode = rng.choice(len(DROPOUT_MODES), size=n, p=DROPOUT_P)
    name = np.array(DROPOUT_MODES)[mode]
    kc = (name != "no_camera").astype(np.float32)
    kg = ((name != "no_grt") & (name != "no_radar")).astype(np.float32)
    kf = ((name != "no_cfar") & (name != "no_radar")).astype(np.float32)
    return kc, kg, kf
