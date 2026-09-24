"""LiDAR → GRT polar BEV occupancy (1024 azimuth × 256 range bins).

`CorruptedOccupancy2D` is GRT's own `nrdk.roverd.Occupancy2D` (the transform that makes the
`occ2d` ground truth) with an optional corruption applied to the raw range image first.
With `corruption="none"` it *is* the GT transform, so clean L == GT by construction
(LiDAR oracle rule). Swap it into a GRT hydra config in place of `nrdk.roverd.Occupancy2D`;
see `bev/export_lidar_bev.py`. Needs the repo root on `sys.path` (entry points add it).
"""

from typing import Any, Mapping

from nrdk.roverd import Occupancy2D

from augment.lidar_corrupt import Corruption, corrupt_lidar


class CorruptedOccupancy2D(Occupancy2D):
    """GRT `Occupancy2D` with a LiDAR corruption applied before projection."""

    def __init__(
        self, corruption: Corruption = "none", keep_every: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.corruption = corruption
        self.keep_every = keep_every

    def __call__(self, lidar, radar, aug: Mapping[str, Any] = {}):
        lidar = corrupt_lidar(lidar, self.corruption, self.keep_every)
        return super().__call__(lidar, radar, aug)
