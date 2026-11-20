"""Densified-CFAR probe (EXPLORATORY, docs/explore/densified-cfar-prereg.md): paths, items, CFAR rasters. No torch here.

Reads the formal stride-4 root (data_s4) read-only; writes only under data_s4/explore/densified-cfar.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from iq1m_paths import SWEEP_DATA  # noqa: E402
from scoreboard.defs import FOV_COLS, N_AZ, N_FOV, N_RNG, RES  # noqa: E402

SRC = SWEEP_DATA                                  # formal stride-4 root, read only
V4 = SRC / "scoreboard_v4"                         # protocol v4 store, read only
OUT = SRC / "explore" / "densified-cfar"            # this probe's own root
PTS_COLS = ("x", "y", "power_db", "doppler", "snr", "dt")   # x forward, y left (m), dt = reference time - sweep time (s)
VARIANTS = {   # name -> (sweeps, cap N by SNR or None)
    "d1_all": (1, None), "d5_all": (5, None), "d1_n200": (1, 200), "d1_n100": (1, 100), "d1_n300": (1, 300)}
DEGRADED = [f"{c}_s{s}" for c in ("rain", "snow", "smoke", "mud") for s in (1, 2, 3, 4)]
N_IN = 7
FOLD_TRACES = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}
FOLD_LONG = {"fifth": "fifth", "central": "shadyside.central", "ptbreeze": "ptbreeze"}


def run_root(variant: str, fold: str = "fifth") -> Path:
    """Fold fifth keeps runs/<variant>; other folds runs/<fold>/<variant>."""
    return OUT / "runs" / variant if fold == "fifth" else OUT / "runs" / fold / variant
PAD_AZ = 640                                       # 638 FOV columns + 2 zero columns, divisible by 16


def select(pts: np.ndarray, sweeps: int, cap) -> np.ndarray:
    """[n, 6] accumulated 5-sweep points -> the variant's input: single frame = dt == 0; cap = the `cap` highest-SNR points."""
    if sweeps == 1:
        pts = pts[pts[:, 5] == 0]
    if cap is not None and len(pts) > cap:
        pts = pts[np.argsort(-pts[:, 4], kind="stable")[:cap]]
    return pts


def cells(pts: np.ndarray, az_sign: float = -1.0) -> tuple:
    """Points -> (FOV column index 0..637, range bin) of the cells inside the FOV grid, as bev/cfar_to_bev.py:to_bev."""
    r = np.hypot(pts[:, 0], pts[:, 1])
    az = az_sign * np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    ir = np.floor(r / RES).astype(np.int64)
    ia = np.rint((az + 90.0) / 180.0 * (N_AZ - 1)).astype(np.int64)
    ok = (ir > 0) & (ir < N_RNG) & (ia >= 0) & (ia < N_AZ)
    pos = np.full(N_AZ, -1, np.int64)
    pos[FOV_COLS] = np.arange(N_FOV)
    fa = pos[ia[ok]]
    keep = fa >= 0
    return fa[keep], ir[ok][keep], np.flatnonzero(ok)[keep]


def occupancy(pts: np.ndarray) -> np.ndarray:
    """Raw CFAR row: bool [N_FOV, N_RNG], occupied where a point falls."""
    out = np.zeros((N_FOV, N_RNG), bool)
    a, r, _ = cells(pts)
    out[a, r] = True
    return out


_RC = np.broadcast_to((np.arange(N_RNG, dtype=np.float32) / N_RNG)[None], (PAD_AZ, N_RNG))
_AC = np.broadcast_to(np.concatenate([np.linspace(-1, 1, N_FOV, dtype=np.float32), np.zeros(PAD_AZ - N_FOV, np.float32)])[:, None], (PAD_AZ, N_RNG))


def raster(pts: np.ndarray, sweeps: int) -> np.ndarray:
    """Densifier input float32 [7, 640, 256]: log1p count, max power, max log10 SNR / 2, mean Doppler, recency, range and azimuth coordinates."""
    x = np.zeros((N_IN, PAD_AZ, N_RNG), np.float32)
    x[5], x[6] = _RC, _AC
    if not len(pts):
        return x
    a, r, k = cells(pts)
    p = pts[k]
    flat = a * N_RNG + r
    n = PAD_AZ * N_RNG
    cnt = np.bincount(flat, minlength=n)
    x[0].flat[:] = np.log1p(cnt)
    pw = np.full(n, -np.inf, np.float32)
    np.maximum.at(pw, flat, (p[:, 2] - 90.0) / 10.0)
    sn = np.full(n, -np.inf, np.float32)
    np.maximum.at(sn, flat, np.log10(np.maximum(p[:, 4], 1.0)) / 2.0)
    occ = cnt > 0
    x[1].flat[occ] = pw[occ]
    x[2].flat[occ] = sn[occ]
    x[3].flat[occ] = (np.bincount(flat, p[:, 3], minlength=n)[occ] / cnt[occ]).astype(np.float32)
    if sweeps == 1:
        x[4].flat[occ] = 1.0
    else:
        mdt = np.full(n, np.inf, np.float32)
        np.minimum.at(mdt, flat, p[:, 5])
        x[4].flat[occ] = np.clip(1.0 - mdt[occ] / 0.25, 0.0, 1.0)
    return x


class Points:
    """A prepared point store: OUT/points/<name>/{pts.npy, offs.npy, items.json}; .get(i) -> [n, 6] (PTS_COLS)."""

    def __init__(self, name: str) -> None:
        d = OUT / "points" / name
        self.pts = np.load(d / "pts.npy", mmap_mode="r")
        self.offs = np.load(d / "offs.npy")
        self.items = [tuple(x) for x in json.load(open(d / "items.json"))]

    def __len__(self) -> int:
        return len(self.items)

    def get(self, i: int) -> np.ndarray:
        return np.asarray(self.pts[self.offs[i]:self.offs[i + 1]])


def gt_fov(name: str) -> np.ndarray:
    """Packed FOV GT [n, 638, 32] of a prepared item set."""
    return np.load(OUT / "points" / name / "gt.npy", mmap_mode="r")


def unpack_gt(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.asarray(packed), axis=-1, count=N_RNG).astype(bool)
