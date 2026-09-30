"""LiDAR → GRT polar BEV occupancy (1024 azimuth × 256 range bins).

`CorruptedOccupancy2D` is GRT's own `nrdk.roverd.Occupancy2D` (the transform that makes the
`occ2d` ground truth) with an optional corruption applied to the raw range image first.
With `corruption="none"` it *is* the GT transform, so clean L == GT by construction
(LiDAR oracle rule). Swap it into a GRT hydra config in place of `nrdk.roverd.Occupancy2D`;
see `bev/export_lidar_bev.py`. Needs the repo root on `sys.path` (entry points add it).
"""

from typing import Any, Mapping

from nrdk.roverd import Occupancy2D

from augment.lidar_corrupt import Corruption, corrupt_lidar, sector_mask


class CorruptedOccupancy2D(Occupancy2D):
    """GRT `Occupancy2D` with a LiDAR corruption applied before projection."""

    def __init__(
        self, corruption: Corruption = "none", keep_every: int = 2,
        sector_deg: float = 45.0, sector_center: tuple[float, float] = (-42.0, 42.0),
        condition: str | None = None, level: int = 0, **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.weather = None
        if corruption == "weather":
            from augment.lidar_weather import LidarWeather
            self.weather = LidarWeather(condition, level)
        self.corruption = corruption
        self.keep_every = keep_every
        self.sector_deg = sector_deg
        self.sector_center = tuple(sector_center)

    def __call__(self, lidar, radar, aug: Mapping[str, Any] = {}):
        lidar = corrupt_lidar(lidar, self.corruption, self.keep_every, self.weather)
        out = super().__call__(lidar, radar, aug)
        if self.corruption == "sector_occlusion":
            occ = out.occupancy.copy()  # [batch, t, az, rng]
            for b in range(occ.shape[0]):
                for t in range(occ.shape[1]):
                    mask = sector_mask(float(out.timestamps[b, t]), self.sector_deg,
                                       *self.sector_center, n_az=occ.shape[2])
                    occ[b, t, mask] = False
            out = type(out)(occupancy=occ, timestamps=out.timestamps)
        return out
