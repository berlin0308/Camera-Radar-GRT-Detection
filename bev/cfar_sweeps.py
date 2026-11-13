"""Ego-motion-compensated accumulation of CFAR detections over radar sweeps (protocol v4, docs/experiments.md).

Simple-BEV's official radar input aggregates `nsweeps=5` consecutive radar sweeps into the reference sweep's ego frame with the nuScenes ego poses
(nuscenesdataset.get_radar_data). Here the sweeps are the reference radar frame and the 4 before it (20 Hz, 0.2 s), the poses come from the trace's
`_radar/pose.npz` (SLAM, valid for every radar frame but the last few), and the detections are bev/cfar_to_bev.py's `--meta` records.

ASSUMED: the radar frame is the LiDAR / SLAM sensor frame (as GRT treats them), the pose is that frame's position `pos` and rotation `rot` (sensor -> world),
and the compensation is planar (x, y, yaw): the sensor is held by a person or on a bike, pitch and roll are small, and a detection's height is not measured.
Doppler is the radial velocity in the sweep's own sensor frame and is not compensated (the official path carries both).

No torch import: the CFAR environment uses this too.
"""
from pathlib import Path

import numpy as np

COLS = ("x", "y", "z", "power_db", "doppler", "snr", "dt")   # x forward, y left, metres; dt = reference time - sweep time, seconds; points in the reference frame


class Pose:
    """Planar pose of every radar frame of a trace, interpolated from pose.npz at the radar timestamps. `valid[i]` is False past the end of the pose track."""

    def __init__(self, pose_file: Path, radar_ts: np.ndarray, tol_s: float = 0.1) -> None:
        z = np.load(pose_file)
        t, pos, rot = z["t"], z["pos"], z["rot"]
        yaw = np.unwrap(np.arctan2(rot[:, 1, 0], rot[:, 0, 0]))
        self.ts = np.asarray(radar_ts, np.float64)
        self.x, self.y = np.interp(self.ts, t, pos[:, 0]), np.interp(self.ts, t, pos[:, 1])
        self.yaw = np.interp(self.ts, t, yaw)
        self.valid = (self.ts >= t[0] - tol_s) & (self.ts <= t[-1] + tol_s)


def to_reference(pts_xy: np.ndarray, src: tuple, ref: tuple) -> np.ndarray:
    """Points [n, 2] in the sensor frame at pose `src` = (x, y, yaw) -> the sensor frame at pose `ref`: world = p_src + R(yaw_src) p; ref = R(yaw_ref)^T (world - p_ref)."""
    cs, ss, cr, sr = np.cos(src[2]), np.sin(src[2]), np.cos(ref[2]), np.sin(ref[2])
    wx = src[0] + cs * pts_xy[:, 0] - ss * pts_xy[:, 1]
    wy = src[1] + ss * pts_xy[:, 0] + cs * pts_xy[:, 1]
    dx, dy = wx - ref[0], wy - ref[1]
    return np.stack([cr * dx + sr * dy, -sr * dx + cr * dy], axis=1)


class MetaStore:
    """bev/cfar_to_bev.py --meta output of one (variant, trace): per radar frame, its detections [n, 6] (x, y, z, power_db, doppler, snr)."""

    def __init__(self, folder: Path) -> None:
        if not (folder / "rows.npy").exists():
            raise FileNotFoundError(f"{folder}: not finished (rows.npy missing)")
        self.frames = np.load(folder / "frames.npy")
        self.rts = np.load(folder / "rts.npy")
        self.offs = np.load(folder / "offs.npy")
        self.dets = np.load(folder / "dets.npy", mmap_mode="r")
        self.pos = {int(f): i for i, f in enumerate(self.frames)}

    def frame(self, radar_idx: int) -> np.ndarray:
        i = self.pos[int(radar_idx)]
        return np.asarray(self.dets[self.offs[i]:self.offs[i + 1]])

    def time(self, radar_idx: int) -> float:
        return float(self.rts[self.pos[int(radar_idx)]])


def accumulate(store: MetaStore, pose: Pose, ref_idx: int, sweeps: int = 5, compensate: bool = True) -> np.ndarray:
    """The reference frame's detections and those of the previous sweeps - 1 frames, in the reference frame: [n, 7] (COLS), oldest sweep first.
    A previous frame without a valid pose is left out; a reference frame without one gives its own detections only (no compensation is possible)."""
    ref_idx = int(ref_idx)
    out = []
    for k in range(sweeps - 1, -1, -1):
        j = ref_idx - k
        if j < 0 or (k and (not pose.valid[j] or not pose.valid[ref_idx])):
            continue
        d = store.frame(j)
        if not len(d):
            continue
        xy = d[:, :2].astype(np.float64)
        if k and compensate:
            xy = to_reference(xy, (pose.x[j], pose.y[j], pose.yaw[j]), (pose.x[ref_idx], pose.y[ref_idx], pose.yaw[ref_idx]))
        dt = store.time(ref_idx) - store.time(j)
        out.append(np.concatenate([xy, d[:, 2:6], np.full((len(d), 1), dt)], axis=1).astype(np.float32))
    return np.concatenate(out) if out else np.zeros((0, len(COLS)), np.float32)
