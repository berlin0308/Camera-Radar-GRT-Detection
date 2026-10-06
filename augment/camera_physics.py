"""First-order camera degradations on the undistorted (pinhole) RGB image, before monocular depth.

  night   less light: linear image * exposure, heteroscedastic Gaussian noise (shot + read,
          Brooks et al. 2019), then sensor gain (limited) -> 8 bit. Only the amount of light
          changes; the light sources of a real night (headlights, street lamps) are not simulated.
  smoke   Koschmieder: I = J t + A (1 - t), t = exp(-beta d), beta = 3.912 / visibility, with the
          per-pixel distance d from the *clean* depth of the same frame (ground-plane scaled) and a
          slowly drifting +-40% density field. Same model for fog (brighter airlight).
  rain    the same veil with beta from the rain rate, motion-blurred streaks, and (level >= 2)
          drops on the lens (locally defocused patches that stay for a few seconds).
  snow    veil + bright flakes (near flakes are larger and blurred).
  mud     opaque dirt on the lens covering a fraction of the image, fixed for 10 s at a time.

Distances: clean depth cache (bev/camera_depth.py, variant `clean`) times the per-frame
ground-plane scale (bev/camera_to_bev.py::Projector.ground_height). Parameters and sources:
configs/degradation.yaml. Everything is seeded by (trace row, condition, level): reproducible.
"""
import json
import zlib
import os
from pathlib import Path

import cv2
import numpy as np
import yaml

from iq1m_paths import DATA

REPO = Path(__file__).resolve().parents[1]
CONFIG = Path(os.environ.get("IQ1M_DEGRADATION_CONFIG", REPO / "configs/degradation.yaml"))
CONDITIONS = ("night", "smoke", "rain", "snow", "mud")


def _smooth_field(rng: np.random.Generator, shape: tuple[int, int], cells: int) -> np.ndarray:
    """Low-frequency random field in [0, 1], `cells` blobs across the image width."""
    h, w = shape
    low = rng.random((max(2, round(cells * h / w)), cells)).astype(np.float32)
    f = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip((f - f.min()) / max(f.max() - f.min(), 1e-6), 0, 1)


class Degrader:
    def __init__(self, condition: str, level: int, trace: str, clean: str = "clean",
                 k: np.ndarray | None = None, config: dict | None = None) -> None:
        if condition not in CONDITIONS:
            raise ValueError(f"unknown camera condition {condition!r}")
        self.cond, self.level, self.i = condition, level, level - 1
        self.cfg = (config or yaml.safe_load(open(CONFIG)))["camera"]
        self.c = self.cfg[condition]
        self.key = zlib.crc32(f"{trace}:{condition}".encode())
        self.ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
        self.depth = None
        if condition in ("smoke", "rain", "snow"):
            from bev.camera_to_bev import projector_for  # noqa: PLC0415 (needs the depth meta)
            src = DATA / "cache/camera_depth" / clean / trace
            meta = json.load(open(src / "meta.json"))
            self.depth = np.load(src / "depth.npy", mmap_mode="r")
            self.valid = np.load(src / "valid.npy") if (src / "valid.npy").exists() else None
            ext = {"roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 0.0, "t": [0.0, 0.0, 0.0]}
            self.proj = projector_for(trace, meta, ext)  # only the ground fit is used
            heights = yaml.safe_load(open(REPO / "configs/calibration/camera_height.yaml"))
            self.h_cam = heights["lidar_height_m"][heights["split_platform"][trace.split("/")[0]]]
            w, h = meta["size"]
            self.ray_norm = np.linalg.norm(self.proj.rays, axis=1).reshape(h, w).astype(np.float32)
            rows = np.linspace(0, len(self.depth) - 1, 60).astype(int)
            g = np.array([self.proj.ground_height(np.asarray(self.depth[r])) for r in rows])
            self.scale_med = float(np.nanmedian(self.h_cam / g)) if np.isfinite(g).any() else 1.0

    # ------------------------------------------------------------------ helpers
    def _rng(self, row: int, salt: int = 0) -> np.random.Generator:
        return np.random.default_rng((self.key, self.level, int(row), salt))

    def _slow_rng(self, row: int, period_s: float, salt: int) -> np.random.Generator:
        return np.random.default_rng((self.key, self.level, int(self.ts[row] // period_s), salt))

    def distance(self, row: int) -> np.ndarray:
        d = np.asarray(self.depth[row], dtype=np.float32)
        g = self.proj.ground_height(d)
        s = self.h_cam / g if np.isfinite(g) else self.scale_med
        s = float(np.clip(s, 0.5 * self.scale_med, 2.0 * self.scale_med))
        return d * s * self.ray_norm

    def _veil(self, lin: np.ndarray, row: int, beta: float, airlight, patchy: float) -> np.ndarray:
        d = self.distance(row)
        if patchy > 0:  # drifting density: new field every 2 s, blended with the next one
            a = _smooth_field(self._slow_rng(row, 2.0, 1), d.shape, 6)
            beta = beta * (1 - patchy + 2 * patchy * a)
        t = np.exp(-beta * d)[..., None]
        return lin * t + np.asarray(airlight, np.float32) * (1 - t)

    # ------------------------------------------------------------------ conditions
    def _night(self, lin: np.ndarray, row: int) -> np.ndarray:
        c, rng = self.c, self._rng(row)
        x = lin * c["exposure"][self.i]
        sigma = np.sqrt(c["read_noise_var"] + c["shot_noise"] * x)  # Brooks et al. 2019
        gain = min(1.0 / c["exposure"][self.i], c["max_gain"])
        return (x + rng.standard_normal(x.shape, dtype=np.float32) * sigma) * gain

    def _smoke(self, lin: np.ndarray, row: int) -> np.ndarray:
        c = self.c
        return self._veil(lin, row, 3.912 / c["visibility_m"][self.i], c["airlight"], c["patchy"])

    def _rain(self, lin: np.ndarray, row: int) -> np.ndarray:
        c, rng = self.c, self._rng(row)
        rate = c["rate_mm_h"][self.i]
        out = self._veil(lin, row, c["beta_a"] * rate ** c["beta_b"] / 1000.0, c["airlight"], 0.0)
        h, w = out.shape[:2]
        layer = np.zeros((h, w), np.float32)
        n = int(c["streaks_per_mm_h"] * rate)
        slant = np.radians(rng.normal(0, 8))
        # particles are uniform in the viewing volume: distance ~ zmax * u^(1/3) (most are far)
        for x, y, z in zip(rng.uniform(0, w, n), rng.uniform(0, h, n),
                           np.maximum(0.5, 8.0 * rng.random(n) ** (1 / 3))):
            length = c["streak_px_at_1m"] / z  # near drops draw long streaks
            dx, dy = length * np.sin(slant), length * np.cos(slant)
            cv2.line(layer, (int(x), int(y)), (int(x + dx), int(y + dy)),
                     float(min(1.0, 0.6 / z + 0.15)), 1, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (3, 3), 0)
        out = out + layer[..., None] * c["streak_brightness"]
        drops = c["lens_drops"][self.i]
        if drops:  # drops on the lens: defocused patches, fixed for 3 s
            srng = self._slow_rng(row, 3.0, 2)
            blur = cv2.GaussianBlur(out, (0, 0), 9)
            mask = np.zeros((h, w), np.float32)
            for x, y, r in zip(srng.uniform(0, w, drops), srng.uniform(0, h, drops),
                               srng.uniform(0.02, 0.07, drops) * w):
                cv2.circle(mask, (int(x), int(y)), int(r), 1.0, -1, cv2.LINE_AA)
            mask = cv2.GaussianBlur(mask, (0, 0), 3)[..., None]
            out = out * (1 - mask) + blur * mask
        return out

    def _snow(self, lin: np.ndarray, row: int) -> np.ndarray:
        c, rng = self.c, self._rng(row)
        rate = c["rate_mm_h"][self.i]
        out = self._veil(lin, row, c["beta_per_km"][self.i] / 1000.0, c["airlight"], 0.0)
        h, w = out.shape[:2]
        layer = np.zeros((h, w), np.float32)
        n = int(c["flakes_per_mm_h"] * rate)
        for x, y, z in zip(rng.uniform(0, w, n), rng.uniform(0, h, n),
                           np.maximum(0.5, 10.0 * rng.random(n) ** (1 / 3))):
            cv2.circle(layer, (int(x), int(y)), max(1, int(c["flake_px_at_1m"] / z)),
                       float(min(1.0, 0.5 + 0.5 / z)), -1, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), 1.2)
        return out * (1 - 0.9 * layer[..., None]) + 0.95 * layer[..., None]

    def _mud(self, lin: np.ndarray, row: int) -> np.ndarray:
        c = self.c
        srng = self._slow_rng(row, c["period_s"], 3)
        f = _smooth_field(srng, lin.shape[:2], 9)
        cover = c["coverage"][self.i]
        thr = np.quantile(f, 1 - cover)
        mask = cv2.GaussianBlur((f >= thr).astype(np.float32), (0, 0), 4)[..., None]
        tex = 0.7 + 0.6 * _smooth_field(srng, lin.shape[:2], 40)[..., None]
        return lin * (1 - mask) + np.asarray(c["color"], np.float32) * tex * mask

    def __call__(self, img: np.ndarray, row: int) -> np.ndarray:
        """RGB uint8 [H, W, 3] of GT row `row` -> degraded RGB uint8."""
        lin = (img.astype(np.float32) / 255.0) ** 2.2
        out = getattr(self, f"_{self.cond}")(lin, row)
        return np.rint(np.clip(out, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
