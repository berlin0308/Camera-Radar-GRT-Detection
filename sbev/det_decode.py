"""Protocol v5 decoding of the Simple-BEV object heads into the det-v1 scorer's detections (docs/designs/v5-detection-first.md section 3.1).

Inputs per frame (Cartesian grid of sbev/model.py: rows Z forward 0 ... 22.4 m, columns X right -19.2 ... 19.2 m, 0.1 m cells, 224 x 384):
  centre  [224, 384]     the centre head after its sigmoid (official Simple-BEV)
  masks   [2, 224, 384]  VRU and vehicle mask probabilities (sigmoid of segmentation channels 1 and 2; channel 0 is occupancy)
Peaks: 3 x 3 max-pool equality (FIERY / CenterNet style). Adjacent peaks are equal by construction, so each 8-connected group of peak cells is one plateau and
keeps only its first cell in row-major order. Peaks with centre >= 0.01 (floor), at most 60 per frame by centre value (row-major order among equal values):
the constants of the legacy head decode (detect/bev_box_head.decode). score = centre x the class mask probability at the peak; class = the larger mask (VRU on
a tie). The offset head is not decoded.
Frame: eval/det_score.py takes (group, score, x, y) with x forward and y left (az = -atan2(y, x)): x = Z of the peak cell centre, y = -X of it.
NMS: eval/det_score.nms (greedy, per class, radius in metres; 0 = as decoded); the radius is chosen on validation (configs/v5_detection.yaml nms_radius_grid_m).
Store: `save_det` writes pre-NMS detections of one (column, row, trace) as det.npz under $V5_ROOT/det/<column>/<row>/<trace>/ with
  rows int64 [N], ts float64 [N] (the frames' radar timestamps), det_row int64 [n], group int8 [n] (0 VRU, 1 vehicle), score / x / y float32 [n]
(one entry per detection; det_row indexes rows), and `load_det` reads it back as {row: [(group, score, x, y)]}.
"""
import os
from pathlib import Path

import numpy as np
from scipy import ndimage

GROUPS = ("vru", "vehicle")
CELL = 0.1
XB, ZB = (-19.2, 19.2), (0.0, 22.4)
NZ, NX = 224, 384
FLOOR, TOP_K = 0.01, 60
_EIGHT = np.ones((3, 3), bool)


def peak_cells(centre: np.ndarray, floor: float = FLOOR) -> np.ndarray:
    """centre [Z, X] -> (iz, ix) [n, 2] of the 3 x 3 max-pool peaks at or above the floor, one per plateau (its first cell row-major), in row-major order."""
    c = np.asarray(centre, np.float32)
    mx = ndimage.maximum_filter(c, size=3, mode="constant", cval=-np.inf)
    peak = (c == mx) & (c >= floor)
    lab, n = ndimage.label(peak, structure=_EIGHT)
    if n == 0:
        return np.zeros((0, 2), np.int64)
    flat = np.flatnonzero(lab.ravel())
    first = np.full(n + 1, np.iinfo(np.int64).max)
    np.minimum.at(first, lab.ravel()[flat], flat)
    keep = np.sort(first[1:])
    return np.stack(np.unravel_index(keep, c.shape), 1)


def cell_to_lidar(iz: np.ndarray, ix: np.ndarray) -> tuple:
    """Cell (row Z, column X) -> LiDAR (x forward, y left) of the cell centre: x = Z, y = -X."""
    Z = ZB[0] + (np.asarray(iz, np.float64) + 0.5) * CELL
    X = XB[0] + (np.asarray(ix, np.float64) + 0.5) * CELL
    return Z, -X


def decode(centre: np.ndarray, masks: np.ndarray, floor: float = FLOOR, top_k: int = TOP_K) -> list:
    """One frame -> [(group, score, x, y)] before NMS, in decreasing centre value."""
    c = np.asarray(centre, np.float32)
    m = np.asarray(masks, np.float32)
    assert c.shape == (NZ, NX) and m.shape == (2, NZ, NX), (c.shape, m.shape)
    pk = peak_cells(c, floor)
    if not len(pk):
        return []
    v = c[pk[:, 0], pk[:, 1]]
    order = np.argsort(-v, kind="stable")[:top_k]       # stable: equal values keep row-major order
    pk, v = pk[order], v[order]
    pm = m[:, pk[:, 0], pk[:, 1]]                        # [2, n]
    g = (pm[1] > pm[0]).astype(int)                      # larger mask; VRU on a tie
    score = v * pm[g, np.arange(len(g))]
    x, y = cell_to_lidar(pk[:, 0], pk[:, 1])
    return [(GROUPS[gi], float(s), float(xx), float(yy)) for gi, s, xx, yy in zip(g, score, x, y)]


def decode_batch(centre: np.ndarray, masks: np.ndarray) -> list:
    """centre [B, Z, X] (or [B, 1, Z, X]), masks [B, 2, Z, X] -> list per frame."""
    c = np.asarray(centre)
    if c.ndim == 4:
        c = c[:, 0]
    return [decode(c[b], masks[b]) for b in range(len(c))]


def nms(dets: list, radius: dict) -> list:
    """eval/det_score.nms (greedy per class, metres; 0 = keep as decoded)."""
    from eval.det_score import nms as _nms
    return _nms(dets, radius)


def save_det(path: Path, rows, ts, dets: list) -> Path:
    """Pre-NMS detections of one (column, row, trace) -> det.npz (atomic). dets: list per frame of (group, score, x, y)."""
    from sbev.common_v5 import writable
    path = writable(Path(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    k = [i for i, ds in enumerate(dets) for _ in ds]
    flat = [d for ds in dets for d in ds]
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, rows=np.asarray(rows, np.int64), ts=np.asarray(ts, np.float64), det_row=np.asarray(k, np.int64),
             group=np.array([GROUPS.index(d[0]) for d in flat], np.int8), score=np.array([d[1] for d in flat], np.float32),
             x=np.array([d[2] for d in flat], np.float32), y=np.array([d[3] for d in flat], np.float32))
    os.replace(tmp, path)
    return path


def load_det(path: Path) -> dict:
    z = np.load(path)
    out = {int(r): [] for r in z["rows"]}
    for k, g, s, x, y in zip(z["det_row"], z["group"], z["score"], z["x"], z["y"]):
        out[int(z["rows"][k])].append((GROUPS[int(g)], float(s), float(x), float(y)))
    return out
