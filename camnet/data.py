"""Frames for the trained camera model: from camnet/extract_frames.py arrays when they exist
(fast), else decoded from the trace video (slow random access, ~0.4 s per frame).

A sample is (trace, GT row): the camera frame nearest to the row's timestamp, undistorted to the
same 640 x 360 pinhole image the zero-shot model uses, optionally degraded there
(augment/camera_physics.py, identical to the zero-shot path), then warped to a cylindrical image
(448 x 240, 0.25 deg / pixel, the camera FOV of configs/fov.yaml). Target: the LiDAR BEV ground
truth of that row, cropped to the FOV columns.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from bev.camera_geometry import cylinder_maps, nearest_camera, pinhole, undistort_maps  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

N_AZ, N_RNG = 1024, 256
PINHOLE = (640, 360)
CYL = (448, 240)
EL = (-30.0, 30.0)
_FOV = yaml.safe_load(open(REPO / "configs/fov.yaml"))
FOV = (float(_FOV["az_min"]), float(_FOV["az_max"]))
FOV_COLS = np.flatnonzero((np.linspace(-90, 90, N_AZ) >= FOV[0]) & (np.linspace(-90, 90, N_AZ) <= FOV[1]))


class TraceFrames:
    """GT rows of one trace + the camera frame index of each row."""

    def __init__(self, trace: str, need_gt: bool = True) -> None:
        self.trace = trace
        gt = DATA / "cache/lidar_bev/clean" / trace
        self.ts = np.load(gt / "ts.npy")
        self.gt = np.load(gt / "occ.npy", mmap_mode="r") if need_gt else None
        cam_ts = np.fromfile(DATA / "iq1m" / trace / "camera/ts", dtype="f8")
        self.cam_idx = nearest_camera(cam_ts, self.ts)
        self.video = str(DATA / "iq1m" / trace / "camera/video.avi")
        self.frames = {}  # kind -> (row -> position lookup, memmap)
        for kind in ("cyl", "pinhole"):
            d = DATA / "cache/camera_frames" / kind / trace
            if (d / "rows.npy").exists():
                rows = np.load(d / "rows.npy")
                lookup = np.full(len(self.ts), -1, dtype=np.int64)
                lookup[rows] = np.arange(len(rows))
                self.frames[kind] = (lookup, np.load(d / "rgb.npy", mmap_mode="r"))

    def rows(self, kind: str | None = None) -> np.ndarray:
        """GT rows that have an extracted frame of `kind` (all rows if nothing was extracted)."""
        if kind in self.frames:
            return np.flatnonzero(self.frames[kind][0] >= 0)
        return np.arange(len(self.ts))

    def cached(self, kind: str, row: int):
        if kind in self.frames and self.frames[kind][0][row] >= 0:
            return np.asarray(self.frames[kind][1][self.frames[kind][0][row]])
        return None


class CamBevSet(Dataset):
    def __init__(self, traces: dict[str, TraceFrames], items: list[tuple[str, int]], flip: bool = False,
                 degrade: str | None = None, clean: str = "clean", frames_from: str | None = None) -> None:
        self.traces, self.items, self.flip, self.degrade, self.clean = traces, items, flip, degrade, clean
        self.frames_from = Path(frames_from) if frames_from else None  # <dir>/<row:06d>.png pinhole frames
        k = pinhole(*PINHOLE, 113.0)
        calib = json.load(open(REPO / "configs/calibration/iq1m_camera.json"))
        self.undistort = undistort_maps(calib, k, PINHOLE)
        self.cyl = cylinder_maps(k, FOV, EL, CYL)
        self.k = k
        self._caps: dict[str, cv2.VideoCapture] = {}  # per worker process
        self._deg: dict[str, object] = {}

    def __len__(self) -> int:
        return len(self.items)

    def pinhole_rgb(self, trace: str, row: int) -> np.ndarray:
        tf = self.traces[trace]
        if self.frames_from is not None:  # pre-rendered pinhole frames (augment/cosmos_frames.py)
            img = cv2.imread(str(self.frames_from / f"{row:06d}.png"))
            if img is None or img.shape[:2] != (PINHOLE[1], PINHOLE[0]):
                raise IOError(f"{self.frames_from}: no {PINHOLE[0]}x{PINHOLE[1]} frame for row {row}")
            return self._degrade(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), trace, row)
        img = tf.cached("pinhole", row)
        if img is not None:
            return self._degrade(img, trace, row)
        cap = self._caps.get(trace)
        if cap is None:
            cap = self._caps[trace] = cv2.VideoCapture(tf.video)
        i = int(tf.cam_idx[row])
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != i:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)  # MJPEG: every frame is a key frame
        ok, frame = cap.read()
        if not ok:
            raise IOError(f"{trace}: could not read camera frame {i}")
        img = cv2.cvtColor(cv2.remap(frame, *self.undistort, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        return self._degrade(img, trace, row)

    def _degrade(self, img: np.ndarray, trace: str, row: int) -> np.ndarray:
        if self.degrade:
            if trace not in self._deg:
                from augment.camera_physics import Degrader
                cond, level = self.degrade.split(":")
                self._deg[trace] = Degrader(cond, int(level), trace, self.clean, self.k)
            img = self._deg[trace](img, row)
        return img

    def __getitem__(self, k: int):
        trace, row = self.items[k]
        tf = self.traces[trace]
        img = None if (self.degrade or self.frames_from is not None) else tf.cached("cyl", row)
        if img is None:
            img = cv2.remap(self.pinhole_rgb(trace, row), *self.cyl, cv2.INTER_LINEAR)
        if tf.gt is not None:
            y = np.unpackbits(np.asarray(tf.gt[row]), axis=-1, count=N_RNG).astype(bool)[FOV_COLS]
        else:
            y = np.zeros((len(FOV_COLS), N_RNG), dtype=bool)
        if self.flip and torch.rand(()) < 0.5:  # mirror the scene: image columns and BEV azimuth
            img, y = img[:, ::-1], y[::-1]
        return (torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1),
                torch.from_numpy(np.ascontiguousarray(y)))
