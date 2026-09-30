"""I/Q-1M LiDAR frames as (x, y, z, reflectivity) point clouds in the Ouster *sensor* frame.

Same XYZ lookup as `roverd.transforms.ouster.PointCloud` (client.XYZLut on the staggered range
image), plus the `lidar/rfl` channel as a per-point intensity (raw 0-255, like nuScenes' .bin).
Sensor frame (verified 9/29 against the BEV grid): +x forward, +y left, +z up, origin at the LiDAR.
"""
import sys
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from ouster.sdk import client
from roverd.sensors import OSLidarDepth

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from iq1m_paths import DATA  # noqa: E402  (IQ1M_DATA selects the data root)


class LidarFrames:
    def __init__(self, trace: str, with_rfl: bool = True):
        self.path = DATA / "iq1m" / trace / "lidar"
        self.lid = OSLidarDepth(str(self.path))
        self.ts = np.asarray(self.lid.metadata.timestamps)
        self.rfl = self.lid["rfl"] if with_rfl and (self.path / "rfl").exists() else None
        self.meta = client.SensorInfo(open(self.path / "lidar.json").read())
        self.lut = client.XYZLut(self.meta)
        self.alt = np.radians(json.load(open(self.path / "lidar.json"))["beam_intrinsics"]["beam_altitude_angles"])

    def __len__(self) -> int:
        return len(self.ts) - 1  # roverd cannot read the last frame of some traces (CLAUDE.md)

    def range_image(self, i: int) -> np.ndarray:
        """Staggered range in mm, uint16 [128, 2048]."""
        return np.asarray(self.lid[int(i)].rng)[0, 0]

    def points(self, i: int, min_range: float = 1.0) -> np.ndarray:
        """float32 [N, 4] = x, y, z (m), reflectivity (0-255; 0 if the channel is missing)."""
        rng = self.range_image(i)
        xyz = self.lut(rng).astype(np.float32).reshape(-1, 3)
        valid = np.any(xyz != 0, axis=-1) & np.all(~np.isnan(xyz), axis=-1)
        valid &= np.linalg.norm(xyz, axis=-1) >= min_range  # nuScenes-style ego removal
        rfl = (np.asarray(self.rfl.read(int(i), samples=1))[0].reshape(-1).astype(np.float32)
               if self.rfl is not None else np.zeros(len(xyz), np.float32))
        return np.c_[xyz[valid], rfl[valid]]

    def ground_height(self, n_frames: int = 60) -> float:
        """LiDAR height above ground (m): mode of z of forward points 1.5-6 m away, > 12 deg below
        the horizon, median over frames spread across the trace (same rule as bev/lidar_ground_height.py)."""
        bins = np.arange(-3.0, 0.0, 0.02)
        hs = []
        for i in np.linspace(0, len(self) - 1, n_frames).astype(int):
            r = client.destagger(self.meta, self.range_image(i)).astype(np.float32) / 1000.0
            w = r.shape[1]
            r = r[:, w // 4: 3 * w // 4]
            z = r * np.sin(self.alt)[:, None]
            rh = r * np.cos(self.alt)[:, None]
            m = (r > 0) & (rh > 1.5) & (rh < 6) & (self.alt[:, None] < np.radians(-12))
            if m.sum() < 200:
                continue
            h, e = np.histogram(z[m], bins)
            hs.append(-(e[h.argmax()] + 0.01))
        return float(np.median(hs))


@lru_cache(maxsize=None)
def frames(trace: str) -> LidarFrames:
    return LidarFrames(trace)
