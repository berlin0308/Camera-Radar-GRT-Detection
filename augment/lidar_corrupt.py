"""LiDAR sensor-failure corruptions (Table 3 rows), applied to raw Ouster range images.

Operates on `roverd.types.OSDepth` (staggered range image, `rng: [batch, t, beam, column]`,
0 = no return) *before* GRT's `Occupancy2D` BEV transform, so corrupted L and clean GT go
through the identical projection.

- `beam_dropout`: keep every `keep_every`-th beam (e.g. 2 → emulate a 64-beam sensor from
  the 128-beam OS0, 4 → 32-beam). Dropped beams return nothing.
- `full_dropout`: no returns at all (LiDAR offline).
- `weather`: rain / snow / smoke at a severity level: lost returns + false returns from the
  medium (augment/lidar_weather.py).
- `sector_occlusion`: no returns inside one azimuth sector (mud / dust on the sensor
  window). Applied after BEV projection via `sector_mask`: every LiDAR point lands in its
  own azimuth column, so clearing columns == removing those returns. The sector stays put
  for 10 s, then moves (random but reproducible; see `sector_mask`).
"""

import dataclasses
from typing import Literal

import numpy as np
from roverd import types

Corruption = Literal["none", "beam_dropout", "full_dropout", "sector_occlusion", "weather"]


def corrupt_lidar(
    lidar: types.OSDepth[np.ndarray], corruption: Corruption = "none",
    keep_every: int = 2, weather=None,
) -> types.OSDepth[np.ndarray]:
    """Return a corrupted copy of an Ouster depth sample (input is not modified)."""
    if corruption in ("none", "sector_occlusion"):  # sector: see `sector_mask`
        return lidar
    rng = np.array(lidar.rng, copy=True)
    if corruption == "beam_dropout":
        if keep_every < 2:
            raise ValueError("beam_dropout needs keep_every >= 2")
        keep = np.zeros(rng.shape[-2], dtype=bool)
        keep[::keep_every] = True
        rng[..., ~keep, :] = 0
    elif corruption == "full_dropout":
        rng[...] = 0
    elif corruption == "weather":  # weather: augment.lidar_weather.LidarWeather
        for b in range(rng.shape[0]):
            for t in range(rng.shape[1]):
                rng[b, t] = weather(rng[b, t], float(lidar.timestamps[b, t]))
    else:
        raise ValueError(f"unknown corruption {corruption!r}")
    return dataclasses.replace(lidar, rng=rng)


def sector_mask(
    timestamp: float, width_deg: float, center_min_deg: float = -42.0,
    center_max_deg: float = 42.0, n_az: int = 1024, period_s: float = 10.0,
) -> np.ndarray:
    """Boolean [n_az] mask of occluded BEV azimuth columns (grid: -90..90 deg, as nrdk).

    The occlusion persists: one centre per `period_s`-second segment of absolute time (mud or
    dust stays on the window for a while), drawn uniform in [center_min_deg, center_max_deg]
    (default: the provisional camera FOV, so the occlusion hits the region that is scored).
    Changed 2026-09-25 from a new random centre every frame (v1, "perframe"), which was
    physically implausible and flickered in videos.
    """
    seed = int(np.floor(timestamp / period_s)) % (2**32)
    center = np.random.default_rng(seed).uniform(center_min_deg, center_max_deg)
    az = np.linspace(-90.0, 90.0, n_az)
    return np.abs(az - center) <= width_deg / 2
