"""LiDAR sensor-failure corruptions (Table 3 rows), applied to raw Ouster range images.

Operates on `roverd.types.OSDepth` (staggered range image, `rng: [batch, t, beam, column]`,
0 = no return) *before* GRT's `Occupancy2D` BEV transform, so corrupted L and clean GT go
through the identical projection.

- `beam_dropout`: keep every `keep_every`-th beam (e.g. 2 → emulate a 64-beam sensor from
  the 128-beam OS0, 4 → 32-beam). Dropped beams return nothing.
- `full_dropout`: no returns at all (LiDAR offline).
"""

import dataclasses
from typing import Literal

import numpy as np
from roverd import types

Corruption = Literal["none", "beam_dropout", "full_dropout"]


def corrupt_lidar(
    lidar: types.OSDepth[np.ndarray], corruption: Corruption = "none",
    keep_every: int = 2,
) -> types.OSDepth[np.ndarray]:
    """Return a corrupted copy of an Ouster depth sample (input is not modified)."""
    if corruption == "none":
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
    else:
        raise ValueError(f"unknown corruption {corruption!r}")
    return dataclasses.replace(lidar, rng=rng)
