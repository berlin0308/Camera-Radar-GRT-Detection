"""Outlier filter for weather returns in an Ouster range image (before the BEV projection).

Idea of DROR (Charron et al. 2018, "De-noising of Lidar Point Clouds Corrupted by Snowfall"): a
return is kept only if enough other returns lie within a search radius that grows with range, because
the point spacing of a spinning LiDAR grows with range. Here the neighbourhood is taken in the
destaggered range image instead of a KD-tree: the `rows` x `cols` pixels around a return are its
angular neighbours (0.18 deg apart along a row, 0.7 deg between beams), and a neighbour counts if its
range differs by at most `tol_abs_m + tol_rel * r`. Isolated returns from rain drops, snow flakes or
thin smoke have no such neighbours; surfaces do. A dense medium that returns on almost every beam at
about the same range (thick smoke a metre away) passes the filter, as it should: it is a surface to
the sensor. Parameters: configs/degradation.yaml `lidar.filter` (ASSUMED, checked on training traces).
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from ouster.sdk import client

CONFIG = Path(os.environ.get("IQ1M_DEGRADATION_CONFIG", Path(__file__).resolve().parents[1] / "configs/degradation.yaml"))


@lru_cache(maxsize=None)
def sensor_info(intrinsics: str):
    return client.SensorInfo(open(intrinsics).read())


@lru_cache(maxsize=None)
def filter_config() -> dict:
    return yaml.safe_load(open(CONFIG))["lidar"]["filter"]


def neighbours_needed(r: np.ndarray, k_min) -> np.ndarray:
    """k_min = int, or [[range limit in m, k], ...] (first limit above r wins): the weather returns of
    the model, and of real rain / snow, sit within a few metres, where surfaces are densely sampled."""
    if np.isscalar(k_min):
        return np.full(r.shape, k_min, dtype=np.int16)
    k = np.zeros(r.shape, dtype=np.int16)
    lo = 0.0
    for hi, need in k_min:
        k[(r >= lo) & (r < float(hi))] = need
        lo = float(hi)
    return k


def neighbour_counts(r: np.ndarray, cols: int, rows: int, tol_abs_m: float, tol_rel: float) -> tuple[np.ndarray, np.ndarray]:
    """-> (neighbours within the range tolerance, neighbours with any return) per pixel."""
    tol = tol_abs_m + tol_rel * r
    agree = np.zeros(r.shape, dtype=np.int16)
    valid = np.zeros(r.shape, dtype=np.int16)
    for dr in range(-rows, rows + 1):
        for dc in range(-cols, cols + 1):
            if dr == 0 and dc == 0:
                continue
            nb = np.roll(r, -dc, axis=1)  # columns wrap around (360 deg scan)
            if dr:  # rows do not wrap
                shifted = np.zeros_like(nb)
                if dr > 0:
                    shifted[:-dr] = nb[dr:]
                else:
                    shifted[-dr:] = nb[:dr]
                nb = shifted
            agree += (nb > 0) & (np.abs(nb - r) <= tol)
            valid += nb > 0
    return agree, valid


def keep_mask(r: np.ndarray, cols: int, rows: int, k_min, tol_abs_m: float, tol_rel: float,
              near: dict | None = None) -> np.ndarray:
    """Destaggered range [beams, columns] in metres (0 = no return) -> bool mask of returns to keep.

    `near` (optional, 2026-10-05): a stricter test below near["r_m"] for a dense medium close to the sensor
    (smoke): its returns are about as many as a surface's but their ranges are incoherent, so a return must
    have at least near["k"] agreeing neighbours in a near["cols"] x near["rows"] window, and at least
    near["frac"] of its neighbours *with a return* must agree (an object edge keeps ~half)."""
    hit = r > 0
    agree, _ = neighbour_counts(r, cols, rows, tol_abs_m, tol_rel)
    keep = hit & (agree >= neighbours_needed(r, k_min))
    if near:
        a, v = neighbour_counts(r, near.get("cols", cols), near.get("rows", rows), tol_abs_m, tol_rel)
        ok = (a >= near.get("k", 0)) & (a >= near.get("frac", 0.0) * v)
        keep &= (r >= near["r_m"]) | ok
    return keep


def filter_range_image(rng_mm: np.ndarray, intrinsics: str, cfg: dict | None = None) -> np.ndarray:
    """Staggered uint16 [beams, columns] in mm -> staggered copy without isolated returns."""
    cfg = cfg or filter_config()
    info = sensor_info(intrinsics)
    d = client.destagger(info, rng_mm)
    keep = keep_mask(d.astype(np.float32) / 1000.0, cfg["cols"], cfg["rows"], cfg["k_min"],
                     cfg["tol_abs_m"], cfg["tol_rel"], cfg.get("near"))
    return client.destagger(info, np.where(keep, d, 0).astype(rng_mm.dtype), inverse=True)
