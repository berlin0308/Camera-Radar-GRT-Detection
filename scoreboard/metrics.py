"""Per-frame occupancy metrics. Chamfer is the pinned nrdk definition (GRT/nrdk/src/nrdk/metrics/pointcloud.py, PolarChamfer2D);
the minima come from a KD-tree as in eval.fscore_eval.ChamferF. Everything else is additive. Definitions: docs/experiments.md "Scoreboard".
"""
import numpy as np
from scipy.spatial import cKDTree

from scoreboard.defs import BUCKETS, GRID, N_AZ, N_FOV, N_RNG, ON_EMPTY, RES, FOV_COLS, TAUS_M

_ANG = np.linspace(-np.pi / 2, np.pi / 2, N_AZ, dtype=np.float32)
_COS, _SIN = np.cos(_ANG), np.sin(_ANG)
_TAU_NAMES = [str(t).replace(".", "") for t in TAUS_M]
_TAU_BINS = [t / RES for t in TAUS_M]


def points(mask: np.ndarray) -> tuple:
    az, r = np.nonzero(mask)
    return np.stack([_COS[az] * r, _SIN[az] * r], 1), r


def _scope_cols(prefix: str) -> list:
    cols = [f"{prefix}chamfer_m", f"{prefix}d_gt_m", f"{prefix}d_pred_m", f"{prefix}cells_pred", f"{prefix}cells_gt", f"{prefix}on_empty"]
    for n in _TAU_NAMES:
        cols += [f"{prefix}p{n}", f"{prefix}r{n}", f"{prefix}f{n}"]
    return cols


COLUMNS = _scope_cols("") + [c for b in BUCKETS for c in _scope_cols(b + "_")] + ["fh_mae_m", "fh_cov", "fh_false", "fh_r05"]
COL = {c: i for i, c in enumerate(COLUMNS)}


def _scope(dp, dg, n_pred, n_gt, out, prefix):
    """dp: pred -> GT distances (bins) of the points in this scope, dg: GT -> pred distances; n_* = points in this scope."""
    empty = n_pred == 0 or n_gt == 0
    out[COL[f"{prefix}cells_pred"]], out[COL[f"{prefix}cells_gt"]] = n_pred, n_gt
    out[COL[f"{prefix}on_empty"]] = float(empty)
    out[COL[f"{prefix}d_gt_m"]] = dg.mean() * RES if n_gt and dg is not None and dg.size else np.nan
    out[COL[f"{prefix}d_pred_m"]] = dp.mean() * RES if n_pred and dp is not None and dp.size else np.nan
    out[COL[f"{prefix}chamfer_m"]] = ON_EMPTY * RES if empty else (dg.mean() + dp.mean()) / 2 * RES
    for n, tb in zip(_TAU_NAMES, _TAU_BINS):
        p = float((dp < tb).mean()) if n_pred and dp is not None and dp.size else 0.0
        r = float((dg < tb).mean()) if n_gt and dg is not None and dg.size else 0.0
        out[COL[f"{prefix}p{n}"]], out[COL[f"{prefix}r{n}"]] = p, r
        out[COL[f"{prefix}f{n}"]] = 2 * p * r / (p + r) if p + r > 0 else 0.0


def first_hit(pred: np.ndarray, gt: np.ndarray) -> tuple:
    """Per FOV column, first occupied range bin. -> (mean |error| m over both-hit columns, GT columns with a predicted hit,
    predicted columns with no GT hit, GT columns with a predicted hit within 0.5 m)."""
    p, g = pred[FOV_COLS], gt[FOV_COLS]
    hp, hg = p.any(1), g.any(1)
    both = hp & hg
    err = np.abs(p.argmax(1) - g.argmax(1))[both] * RES
    return (float(err.mean()) if both.any() else np.nan, float(both.sum() / hg.sum()) if hg.any() else np.nan,
            float((hp & ~hg).sum() / hp.sum()) if hp.any() else np.nan, float((err <= 0.5).sum() / hg.sum()) if hg.any() else np.nan)


def frame_record(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """bool [1024, 256] pred and GT, already masked to the FOV -> float32 [len(COLUMNS)]."""
    out = np.full(len(COLUMNS), np.nan, np.float32)
    px, pr = points(pred)
    gx, gr = points(gt)
    if len(px) and len(gx):
        dp, dg = cKDTree(gx).query(px, k=1)[0], cKDTree(px).query(gx, k=1)[0]
    else:
        dp, dg = np.full(len(px), np.inf), np.full(len(gx), np.inf)
    _scope(dp, dg, len(px), len(gx), out, "")
    if not len(px) or not len(gx):
        out[COL["d_gt_m"]] = out[COL["d_pred_m"]] = np.nan
    for b, (lo, hi) in BUCKETS.items():
        mp = (pr * RES >= lo) & (pr * RES < hi)
        mg = (gr * RES >= lo) & (gr * RES < hi)
        _scope(dp[mp], dg[mg], int(mp.sum()), int(mg.sum()), out, b + "_")
        if not len(px) or not len(gx):
            out[COL[f"{b}_d_gt_m"]] = out[COL[f"{b}_d_pred_m"]] = np.nan
    out[COL["fh_mae_m"]], out[COL["fh_cov"]], out[COL["fh_false"]], out[COL["fh_r05"]] = first_hit(pred, gt)
    return out


# ---- threshold curves: all grid thresholds of one quantised map, one KD-tree per level increment ----

_CELLS = np.stack([(_COS[FOV_COLS[:, None]] * np.arange(N_RNG)[None]).ravel(), (_SIN[FOV_COLS[:, None]] * np.arange(N_RNG)[None]).ravel()], 1)
CURVE_VARS = ["chamfer_m", "d_gt_m", "d_pred_m", "cells_pred"] + [f"{k}{n}" for n in _TAU_NAMES for k in ("p", "r", "f")]


def cell_distance(gt: np.ndarray) -> np.ndarray:
    """Every FOV cell -> distance to the nearest GT cell, bins (inf if GT is empty), flat [N_FOV * N_RNG]. Shared by all maps of a frame."""
    gx, _ = points(gt)
    return cKDTree(gx).query(_CELLS, k=1)[0] if len(gx) else np.full(len(_CELLS), np.inf)


def threshold_curve(levels: np.ndarray, gt: np.ndarray, dcell: np.ndarray | None = None, grid_levels: np.ndarray | None = None) -> np.ndarray:
    """levels: uint8 [N_FOV, N_RNG]. -> float32 [len(grid), len(CURVE_VARS)] for "logit > grid[k]" (ascending grid, as GRID).

    Same numbers as frame_record of each thresholded map. Levels are added from the top; each increment gets its own tree, and a GT
    point stops being queried once an exact hit (distance 0) is found, since no later cell can beat it."""
    grid_levels = grid_levels if grid_levels is not None else np.round((GRID + 10.0) * 10).astype(int)
    if dcell is None:
        dcell = cell_distance(gt)
    lv = levels.ravel()
    gx, _ = points(gt)
    n_gt = len(gx)
    nvar = len(CURVE_VARS)
    out = np.full((len(grid_levels), nvar), np.nan, np.float32)
    order = np.argsort(grid_levels)[::-1]                            # highest threshold first
    cnt = np.bincount(lv, minlength=256)[::-1].cumsum()[::-1]         # cells with level >= L
    finite = np.where(np.isfinite(dcell), dcell, 0.0)
    sum_d = np.bincount(lv, weights=finite, minlength=256)[::-1].cumsum()[::-1]
    within = [np.bincount(lv, weights=dcell < tb, minlength=256)[::-1].cumsum()[::-1] for tb in _TAU_BINS]
    rmin = np.full(n_gt, np.inf)
    prev = 256
    for k in order:
        L = int(grid_levels[k])
        new = np.flatnonzero((lv >= L) & (lv < prev))
        prev = L
        if n_gt and len(new):
            active = np.flatnonzero(rmin > 0)
            if len(active):
                d = cKDTree(_CELLS[new]).query(gx[active], k=1)[0]
                rmin[active] = np.minimum(rmin[active], d)
        n_pred = int(cnt[L]) if L < 256 else 0
        row = out[k]
        row[3] = n_pred
        if n_pred == 0 or n_gt == 0:
            row[0] = ON_EMPTY * RES
            row[4:] = 0.0
            continue
        dp, dg = sum_d[L] / n_pred, rmin.mean()
        row[0], row[1], row[2] = (dp + dg) / 2 * RES, dg * RES, dp * RES
        for j, tb in enumerate(_TAU_BINS):
            p, r = within[j][L] / n_pred, float((rmin < tb).mean())
            row[4 + 3 * j], row[5 + 3 * j], row[6 + 3 * j] = p, r, (2 * p * r / (p + r) if p + r > 0 else 0.0)
    return out


def ap_with_prediction(curve: np.ndarray, tau: str = "05") -> float:
    """AP from per-frame curves [frames, thresholds, vars], ascending thresholds, where frame-mean precision skips frames with no predicted cell at that
    threshold, so an empty frame does not read as precision 0. Recall still averages over all frames."""
    has = curve[:, :, CURVE_VARS.index("cells_pred")] > 0
    p = curve[:, :, CURVE_VARS.index(f"p{tau}")]
    pm = (p * has).sum(0) / np.maximum(has.sum(0), 1)
    return tolerance_ap(pm, np.nanmean(curve[:, :, CURVE_VARS.index(f"r{tau}")], 0))


def tolerance_ap(p: np.ndarray, r: np.ndarray) -> float:
    """p, r frame-mean over an ascending threshold grid: sum over thresholds, high to low, of (R_k - R_{k-1}) P_k, with R_0 = 0."""
    p, r = p[::-1], r[::-1]
    return float(np.sum(np.diff(np.concatenate([[0.0], r])) * p))
