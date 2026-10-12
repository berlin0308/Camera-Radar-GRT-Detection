"""Camera geometry shared by the zero-shot (bev/camera_depth.py) and trained (camnet/) camera models.

Fisheye frame (official intrinsics, configs/calibration/iq1m_camera.json) -> pinhole image that
keeps the full horizontal FOV -> (for the trained model) cylindrical image whose columns are
uniform in azimuth, like the polar BEV grid. No torch / transformers imports here.
"""
import cv2
import numpy as np


def pinhole(width: int, height: int, hfov_deg: float) -> np.ndarray:
    """Pinhole K whose image width spans +-hfov_deg/2 around the optical axis."""
    f = width / 2 / np.tan(np.radians(hfov_deg / 2))
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])


def undistort_maps(calib: dict, k_new: np.ndarray, size: tuple[int, int]):
    k = np.array([[calib["fx"], 0, calib["cx"]], [0, calib["fy"], calib["cy"]], [0, 0, 1]])
    d = np.array(calib["k"], dtype=np.float64).reshape(4, 1)
    return cv2.fisheye.initUndistortRectifyMap(k, d, np.eye(3), k_new, size, cv2.CV_16SC2)


def nearest_camera(cam_ts: np.ndarray, ts: np.ndarray) -> np.ndarray:
    i = np.clip(np.searchsorted(cam_ts, ts), 1, len(cam_ts) - 1)
    return np.where(ts - cam_ts[i - 1] < cam_ts[i] - ts, i - 1, i)


class Frames:
    """Sequential MJPEG reader that skips forward (camera indices must be non-decreasing).

    The I/Q-1M AVI header claims 10 fps while the frames are 30 Hz: always address frames by index
    (CAP_PROP_POS_FRAMES), never by time."""

    def __init__(self, path) -> None:
        self.cap = cv2.VideoCapture(str(path))
        self.pos, self.frame = -1, None

    def get(self, i: int) -> np.ndarray:
        if i < self.pos:
            raise ValueError("camera indices must be non-decreasing")
        if i > self.pos + 30:  # far jump: seek (every MJPEG frame is a keyframe)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            self.pos = i - 1
        while self.pos < i:
            ok, self.frame = self.cap.read()
            if not ok:
                raise IOError(f"could not read camera frame {self.pos + 1}")
            self.pos += 1
        return self.frame


def cylinder_maps(k: np.ndarray, az_deg: tuple[float, float], el_deg: tuple[float, float],
                  size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """cv2.remap maps: cylindrical image (columns uniform in azimuth, left = az_deg[0]; rows uniform
    in elevation, top = el_deg[1]) <- pinhole image with intrinsics k."""
    w, h = size
    az = np.radians(np.linspace(az_deg[0], az_deg[1], w))
    el = np.radians(np.linspace(el_deg[1], el_deg[0], h))
    az, el = np.meshgrid(az, el)
    x, y, z = np.sin(az) * np.cos(el), -np.sin(el), np.cos(az) * np.cos(el)
    return ((k[0, 0] * x / z + k[0, 2]).astype(np.float32),
            (k[1, 1] * y / z + k[1, 2]).astype(np.float32))
