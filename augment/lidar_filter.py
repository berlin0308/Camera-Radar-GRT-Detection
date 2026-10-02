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


def keep_mask(r: np.ndarray, cols: int, rows: int, k_min, tol_abs_m: float, tol_rel: float) -> np.ndarray:
    """Destaggered range [beams, columns] in metres (0 = no return) -> bool mask of returns to keep."""
    hit = r > 0
    tol = tol_abs_m + tol_rel * r
    count = np.zeros(r.shape, dtype=np.int16)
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
            count += (nb > 0) & (np.abs(nb - r) <= tol)
    return hit & (count >= neighbours_needed(r, k_min))


def filter_range_image(rng_mm: np.ndarray, intrinsics: str, cfg: dict | None = None) -> np.ndarray:
    """Staggered uint16 [beams, columns] in mm -> staggered copy without isolated returns."""
    cfg = cfg or filter_config()
    info = sensor_info(intrinsics)
    d = client.destagger(info, rng_mm)
    keep = keep_mask(d.astype(np.float32) / 1000.0, cfg["cols"], cfg["rows"], cfg["k_min"],
                     cfg["tol_abs_m"], cfg["tol_rel"])
    return client.destagger(info, np.where(keep, d, 0).astype(rng_mm.dtype), inverse=True)
