"""First-order weather model for the LiDAR, applied to raw Ouster range images.

Per beam (pixel of the range image), with extinction coefficient alpha [1/m] of the medium:

  1. Lost returns. The received power of a hard target is  P ~ rho exp(-2 alpha r) / r^2.  The
     sensor detects a rho0 target out to r0 in clear air, so a return survives if
         rho exp(-2 alpha r) / r^2  >=  rho0 / r0^2 .
     The target reflectivity rho is not known per pixel, so it is drawn from a log-normal
     (median rho_median); the draw is fixed per (beam, column, 1 s) so dropouts do not flicker
     from frame to frame more than the scene does.
  2. False returns from particles. With probability  1 - exp(-scatter_gain * alpha * r_free)
     the strongest echo comes from the medium instead of the target (r_free = range to the target,
     or r_scatter_max when the beam has no target). Its range is drawn from the soft-target
     response  ~ exp(-2 alpha r) / r^2  on [r_min, min(r_free, r_scatter_max)], which puts the
     false points within a few metres of the sensor (Hahner et al. 2021, LISA 2021).

`alpha` comes from rain rate (alpha = a R^b), snowfall rate, or visibility (alpha = 3.912 / V).
Mud / dirt on the window is the existing persistent sector occlusion (augment/lidar_corrupt.py).
Parameters and sources: configs/degradation.yaml.
"""
import os
from pathlib import Path

import numpy as np
import yaml

CONFIG = Path(os.environ.get("IQ1M_DEGRADATION_CONFIG", Path(__file__).resolve().parents[1] / "configs/degradation.yaml"))


class LidarWeather:
    """condition in {rain, snow, smoke}; level 1..4. Call with a range image in millimetres."""

    def __init__(self, condition: str, level: int, config: dict | None = None) -> None:
        cfg = (config or yaml.safe_load(open(CONFIG)))["lidar"]
        c = cfg[condition]
        i = level - 1
        if "visibility_m" in c:
            self.alpha = 3.912 / c["visibility_m"][i] * c.get("wavelength_factor", 1.0)
        elif "alpha_db_km" in c:
            self.alpha = c["alpha_db_km"][i] / 4.343 / 1000.0  # dB/km -> 1/m
        else:
            self.alpha = c["alpha_a"] * c["rate_mm_h"][i] ** c["alpha_b"]  # 1/m
        self.scatter_gain = c["scatter_gain"]
        # sensitivity test only (2026-10-06, augment/filter_check.py --corr-block): draw the false-return range
        # once per block of [columns, beams] of the staggered image (+-5 cm jitter), i.e. "clumpy" smoke whose
        # neighbouring beams agree; the caches never set it
        self.corr_block = c.get("corr_block")
        s = cfg["sensor"]
        self.r0, self.rho0 = s["r0_m"], s["rho0"]
        self.rho_median, self.rho_sigma = s["rho_median"], s["rho_sigma"]
        self.r_min, self.r_scatter_max = s["r_min_m"], s["r_scatter_max_m"]
        self.condition, self.level = condition, level

    def summary(self) -> dict:
        r = np.array([2.0, 5.0, 10.0, 20.0])
        need = self.rho0 / self.r0**2 * r**2 * np.exp(2 * self.alpha * r)  # min rho to survive
        z = (np.log(need) - np.log(self.rho_median)) / self.rho_sigma
        from math import erf
        survive = [0.5 * (1 - erf(v / np.sqrt(2))) for v in z]
        return {"alpha_per_m": float(self.alpha), "two_way_transmission_at_10m": float(
                    np.exp(-2 * self.alpha * 10)),
                "p_return_survives_at_2_5_10_20m": np.round(survive, 3).tolist(),
                "p_false_return_at_2_5_10_20m": np.round(
                    1 - np.exp(-self.scatter_gain * self.alpha * r), 3).tolist()}

    def __call__(self, rng_mm: np.ndarray, timestamp: float) -> np.ndarray:
        """uint16 [beams, columns] (0 = no return) -> degraded copy."""
        r = rng_mm.astype(np.float32) / 1000.0
        hit = r > 0
        # 1. lost returns
        slow = np.random.default_rng((int(np.floor(timestamp)) % (2**31), 11))
        rho = np.exp(slow.normal(np.log(self.rho_median), self.rho_sigma, r.shape)).astype(np.float32)
        rho = np.minimum(rho, 1.0)
        rr = np.maximum(r, self.r_min)
        survive = hit & (rho * np.exp(-2 * self.alpha * rr) / rr**2 >= self.rho0 / self.r0**2)
        out = np.where(survive, r, 0.0)
        # 2. false returns from the medium
        fast = np.random.default_rng((int(timestamp * 1000) % (2**31), 13))
        r_free = np.where(hit, np.minimum(r, self.r_scatter_max), self.r_scatter_max)
        p_false = 1 - np.exp(-self.scatter_gain * self.alpha * r_free)
        false = (fast.random(r.shape) < p_false) & (r_free > self.r_min)
        if false.any():
            # inverse-CDF sampling of exp(-2 alpha r) / r^2 on [r_min, r_free] on a fixed grid
            grid = np.linspace(self.r_min, self.r_scatter_max, 256, dtype=np.float32)
            pdf = np.exp(-2 * self.alpha * grid) / grid**2
            cdf = np.cumsum(pdf)
            cdf /= cdf[-1]
            top = np.interp(r_free[false], grid, cdf)  # CDF value at the free range
            if self.corr_block:
                bc, bb = self.corr_block
                field = fast.random((-(-r.shape[0] // bb), -(-r.shape[1] // bc)))
                field = np.repeat(np.repeat(field, bb, 0), bc, 1)[:r.shape[0], :r.shape[1]]
                u = field[false] * top
            else:
                u = fast.random(int(false.sum())) * top
            out[false] = np.interp(u, cdf, grid)
            if self.corr_block:
                out[false] += fast.uniform(-0.05, 0.05, int(false.sum())).astype(np.float32)
        return np.rint(out * 1000.0).astype(rng_mm.dtype)
