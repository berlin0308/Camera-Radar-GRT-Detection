"""EXPLORATORY D-lite (design section 11): an anchored residual on the frozen C+R-CFAR output, scaled by experiment A's frozen reliability gate. CPU only.

logit = z_c + g * Delta(z_c, z_g, coordinates); z_c = the stored C+R-CFAR logit (uint8 level mid-point), z_g = GRT's stored map as a pseudo-logit, g = the frame's gate in [0, 1].
Inputs are read from the formal stores (read only): `$V4/logits/{val_clean,test}/fifth/s0/sbev_cfar_CR`, the radar probability caches, the GT. No forward of any network.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from iq1m_paths import DATA  # noqa: E402
from scoreboard.defs import FOV_COLS, ROOT, dequantise, gt_frame  # noqa: E402
from scoreboard.store import LogitReader  # noqa: E402

FOLD, THR = "fifth", -3.5          # fold fifth; C+R-CFAR's cd_min (opoints.json), kept as D-lite's operating point
POS_WEIGHT = 2.13
N_FOV, N_RNG = len(FOV_COLS), 256
VAL_TRACES = {"train": ["outdoor/shadyside.central", "bike/ptbreeze.back"], "select": ["bike/ptbreeze.out"]}


def coords() -> np.ndarray:
    """[2, 638, 256] fixed range / 256 and azimuth in [-1, 1]."""
    r = np.broadcast_to((np.arange(N_RNG) / N_RNG)[None], (N_FOV, N_RNG))
    a = np.broadcast_to(np.linspace(-1, 1, N_FOV)[:, None], (N_FOV, N_RNG))
    return np.stack([r, a]).astype(np.float32)


def grt_logit(prob_u8: np.ndarray) -> np.ndarray:
    """uint8 [n, 1024, 256] GRT map -> pseudo-logit [n, 638, 256] (sbev.forward.prob_levels, unquantised)."""
    p = (prob_u8[:, FOV_COLS].astype(np.float64) + 0.5) / 256.0
    return np.log(p / (1 - p)).astype(np.float32)


class Head(torch.nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.c1 = torch.nn.Conv2d(4, hidden, 3, padding=1)
        self.c2 = torch.nn.Conv2d(hidden, hidden, 3, padding=1)
        self.c3 = torch.nn.Conv2d(hidden, 1, 1)
        torch.nn.init.zeros_(self.c3.weight)
        torch.nn.init.zeros_(self.c3.bias)
        self.register_buffer("xy", torch.from_numpy(coords()), persistent=False)

    def delta(self, zc: torch.Tensor, zg: torch.Tensor) -> torch.Tensor:
        """[B, 638, 256] x 2 -> Delta [B, 638, 256]. Inputs are scaled by 1/5 (logits are about -10..3)."""
        x = torch.cat([zc[:, None] / 5.0, zg[:, None] / 5.0, self.xy[None].expand(zc.shape[0], -1, -1, -1)], 1)
        return self.c3(torch.nn.functional.gelu(self.c2(torch.nn.functional.gelu(self.c1(x)))))[:, 0]

    def forward(self, zc, zg, g=None):
        d = self.delta(zc, zg)
        return zc + (d if g is None else g.reshape(-1, 1, 1) * d)


def val_frames(trace: str) -> tuple:
    """(rows, zc [n, 638, 256], zg [n, 638, 256], gt bool [n, 638, 256]) of one validation trace's clean frames (C+R-CFAR stored logits)."""
    r = LogitReader(ROOT / "logits/val_clean" / FOLD / "s0/sbev_cfar_CR/clean" / trace.replace("/", "_"))
    zc = np.stack([dequantise(r.frame(i)) for i in range(len(r))]).astype(np.float32)
    rows = np.asarray(r.rows)
    r.close()
    prob = np.load(DATA / "cache/radar_bev/clean" / trace / "prob.npy", mmap_mode="r")
    zg = grt_logit(np.stack([np.asarray(prob[int(x)]) for x in rows]))
    gt = np.stack([gt_frame(trace, int(x))[FOV_COLS] for x in rows])
    return rows, zc, zg, gt
