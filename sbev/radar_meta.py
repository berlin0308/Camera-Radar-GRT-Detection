"""CFAR meta input of protocol v4's C+R-CFAR: accumulated detections (bev/cfar_sweeps.py) -> [4, Z, X] float32 on the model's Cartesian grid.

Simple-BEV's metaradar path voxelises xyz and a feature vector per point (utils/vox.py `voxelize_xyz_and_feats`: the point goes to its rounded voxel, a later
write overwrites an earlier one). Here, per point: channel 0 = 1 (detection present; the official features include a quality flag that is 1 for valid points),
1 = power ((10 log10 spectrum - 90) / 10, about 0 to 3), 2 = Doppler radial velocity (m/s, about -2 to 2), 3 = time lag (s) x 5 (0 for the newest sweep, 1 for the oldest).
Points are written oldest sweep first, so the newest detection owns a shared voxel. The 12 other metaradar channels stay zero (no RCS, no velocity compensation, no
quality flags), and the compressor is re-initialised, so this width is free. Points are at the sensor plane height (the radar's elevation estimate is not used).
Points x forward, y left (bev/cfar_sweeps.py) -> grid X right (= -y), Z forward (= x), 0.1 m cells (sbev/model.py).
"""
from pathlib import Path

import numpy as np

from bev.cfar_sweeps import COLS, MetaStore, Pose, accumulate

XB, ZB, CELL = (-19.2, 19.2), (0.0, 22.4), 0.1
X, Z = 384, 224
POWER_OFF, POWER_SCALE, DT_SCALE = 90.0, 10.0, 5.0
I = {c: k for k, c in enumerate(COLS)}


def voxelise(pts: np.ndarray) -> np.ndarray:
    """[n, 7] accumulated points (bev.cfar_sweeps.COLS) -> float32 [4, Z, X]."""
    out = np.zeros((4, Z, X), np.float32)
    if not len(pts):
        return out
    pts = pts[np.argsort(-pts[:, I["dt"]], kind="stable")]       # oldest first: a later write wins
    ix = np.floor((-pts[:, I["y"]] - XB[0]) / CELL).astype(np.int64)
    iz = np.floor((pts[:, I["x"]] - ZB[0]) / CELL).astype(np.int64)
    ok = (ix >= 0) & (ix < X) & (iz >= 0) & (iz < Z)
    pts, ix, iz = pts[ok], ix[ok], iz[ok]
    out[0, iz, ix] = 1.0
    out[1, iz, ix] = (pts[:, I["power_db"]] - POWER_OFF) / POWER_SCALE
    out[2, iz, ix] = pts[:, I["doppler"]]
    out[3, iz, ix] = pts[:, I["dt"]] * DT_SCALE
    return out


class MetaSource:
    """Per-process reader: (variant, trace) -> MetaStore + Pose, then GT row -> voxelised meta input."""

    def __init__(self, cache: Path, data: Path, sweeps: int = 5) -> None:
        self.cache, self.data, self.sweeps = Path(cache), Path(data), sweeps
        self._store, self._pose, self._idx = {}, {}, {}

    def _trace(self, trace: str):
        if trace not in self._pose:
            ts = np.fromfile(self.data / "iq1m" / trace / "radar/ts", dtype="f8")
            self._pose[trace] = Pose(self.data / "iq1m" / trace / "_radar/pose.npz", ts)
            gt = np.load(self.data / "cache/lidar_bev/clean" / trace / "ts.npy")
            self._idx[trace] = np.searchsorted(ts, gt)
        return self._pose[trace], self._idx[trace]

    def points(self, variant: str, trace: str, row: int) -> np.ndarray:
        if (variant, trace) not in self._store:
            self._store[(variant, trace)] = MetaStore(self.cache / variant / trace)
        pose, idx = self._trace(trace)
        return accumulate(self._store[(variant, trace)], pose, idx[row], self.sweeps)

    def meta(self, variant: str, trace: str, row: int) -> np.ndarray:
        return voxelise(self.points(variant, trace, row))
