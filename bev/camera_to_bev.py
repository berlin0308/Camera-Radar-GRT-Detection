"""Camera baseline, part 2: cached depth (camera frame) + ground-plane scale + extrinsics -> polar BEV.

Scale: monocular metric depth has the wrong scale on this camera (docs/experiments.md 2026-09-27).
Per frame, a plane is fitted (RANSAC) to pixels 12-35 deg below the optical axis within +-25 deg
azimuth (mostly road / sidewalk); depth is multiplied by H / (fitted camera height), where H is
the platform's camera height (`configs/calibration/camera_height.yaml`, from training traces
only). Frames without a usable ground fit take the rolling median of nearby valid scales.

Mimics the GT transform (`nrdk.roverd.Occupancy2D` with GRT's lidar2d config) on the camera's
3D points: keep points whose height relative to the LiDAR is in [z_min, z_max] and whose
elevation angle is inside the GT beam band (the middle 26 Ouster beams), then bin by horizontal
range (floor(r / range_res)) and azimuth (index 0 = left, -90 deg). Range bin 0 is cleared, as in GT.
Everything outside the camera FOV stays empty; score it with the FOV mask.

Extrinsics come from `configs/calibration/camera_lidar.yaml` (status "assumed" until measured).
  python bev/camera_to_bev.py --traces outdoor/fifth
Output: data/cache/camera_bev/<model>/<trace>/{occ.npy (packbits [N, 1024, 32]), ts.npy,
        scale.npy (per-frame depth scale), ground_h.npy (raw fitted height, NaN = no fit), meta.json}
"""

import sys
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from iq1m_paths import DATA  # noqa: E402  (IQ1M_DATA selects the data root)
N_AZ, N_RNG = 1024, 256
Z_MIN, Z_MAX = -0.3, 0.6  # GRT lidar2d.yaml
GT_BEAMS = slice(51, 77)  # crop_el 0.4 of 128 beams -> the middle 26
GROUND_EL, GROUND_AZ = (12.0, 35.0), 25.0  # ground candidates: deg below the axis, |azimuth|
SCALE_WINDOW = 21  # rolling-median window over frames (~1 s at 20 Hz)


def rotation(ext: dict) -> np.ndarray:
    """Camera (OpenCV) -> LiDAR (FLU) rotation: axis swap, then roll / pitch / yaw in FLU."""
    base = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
    r, p, y = np.radians([ext["roll_deg"], ext["pitch_deg"], ext["yaw_deg"]])
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx @ base


class Projector:
    def __init__(self, meta: dict, ext: dict, range_res: float, el_band: tuple[float, float]):
        w, h = meta["size"]
        k = np.array(meta["K"])
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        self.rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1],
                              np.ones_like(u)], -1).reshape(-1, 3)  # z-depth 1
        self.rot, self.t = rotation(ext), np.array(ext["t"], dtype=np.float64)
        self.res, self.el_lo, self.el_hi = range_res, *np.radians(el_band)
        el = np.degrees(np.arctan2(self.rays[:, 1], np.hypot(self.rays[:, 0], self.rays[:, 2])))
        az = np.degrees(np.arctan2(self.rays[:, 0], self.rays[:, 2]))
        self.ground = np.flatnonzero((el > GROUND_EL[0]) & (el < GROUND_EL[1])
                                     & (np.abs(az) < GROUND_AZ))
        self.rng = np.random.default_rng(0)
        # A pixel's elevation seen from the LiDAR barely depends on its depth (camera ~ at the
        # LiDAR), so only rays near the GT elevation band can ever land in the BEV. Keep a 3 deg
        # margin; `bin` still applies the exact band.
        dirs = self.rays @ self.rot.T
        el_ray = np.arctan2(dirs[:, 2], np.hypot(dirs[:, 0], dirs[:, 1]))
        margin = np.radians(3.0)
        self.band = np.flatnonzero((el_ray >= self.el_lo - margin) & (el_ray <= self.el_hi + margin))
        if np.abs(self.t).max() > 0.3:  # far-off camera: no shortcut
            self.band = np.arange(len(self.rays))

    def points(self, depth: np.ndarray, scale: float = 1.0, idx: np.ndarray | None = None):
        """[H, W] z-depth -> [M, 3] points in the LiDAR frame (x fwd, y left, z up)."""
        idx = np.arange(len(self.rays)) if idx is None else idx
        d = depth.reshape(-1)[idx].astype(np.float64) * scale
        ok = d > 0
        return (self.rays[idx[ok]] * d[ok, None]) @ self.rot.T + self.t

    def bev(self, depth: np.ndarray, scale: float = 1.0) -> np.ndarray:
        return self.bin(self.points(depth, scale, self.band))

    def ground_height(self, depth: np.ndarray, iters: int = 100, n: int = 3000) -> float:
        """Camera height above a RANSAC ground plane, in the depth's own (unscaled) units.

        NaN if no plane is roughly level (normal within 25 deg of camera "down", i.e. the rig
        tilt range) with >= 40% inliers. Inlier threshold is 2% of the median point distance,
        so it does not depend on the unknown scale.
        """
        d = depth.reshape(-1)[self.ground].astype(np.float64)
        pts = self.rays[self.ground][d > 0] * d[d > 0, None]
        if len(pts) < 100:
            return float("nan")
        pts = pts[self.rng.integers(0, len(pts), min(n, len(pts)))]
        tol = 0.02 * np.median(np.linalg.norm(pts, axis=1))
        a, b, c = pts[self.rng.integers(0, len(pts), (3, iters))]  # all hypotheses at once
        nrm = np.cross(b - a, c - a)
        length = np.linalg.norm(nrm, axis=1)
        nrm = nrm / np.maximum(length, 1e-12)[:, None]
        # degenerate triples and planes tilted > 25 deg from camera "down" (y) are rejected
        valid = (length > 1e-9) & (np.abs(nrm[:, 1]) >= np.cos(np.radians(25)))
        if not valid.any():
            return float("nan")
        a, nrm = a[valid], nrm[valid]
        inl = np.abs(pts @ nrm.T - np.sum(a * nrm, axis=1)) < tol  # [n, hypotheses]
        counts = inl.sum(0)
        if counts.max() < 0.4 * len(pts):
            return float("nan")
        q = pts[inl[:, counts.argmax()]]  # least-squares refit on the inliers
        c = q.mean(0)
        nrm = np.linalg.eigh((q - c).T @ (q - c))[1][:, 0]  # smallest-variance direction
        return float(abs(c @ nrm))

    def bin(self, pts: np.ndarray) -> np.ndarray:
        """[M, 3] LiDAR-frame points -> bool [N_AZ, N_RNG] occupancy, GT height/elevation band."""
        x, y, z = pts.T
        r = np.hypot(x, y)
        el = np.arctan2(z, r)
        ir = np.floor(r / self.res).astype(np.int64)
        ia = np.floor((90.0 - np.degrees(np.arctan2(y, x))) / 180.0 * N_AZ).astype(np.int64)
        ok = ((z >= Z_MIN) & (z <= Z_MAX) & (el >= self.el_lo) & (el <= self.el_hi)
              & (x > 0) & (ir > 0) & (ir < N_RNG) & (ia >= 0) & (ia < N_AZ))
        occ = np.zeros((N_AZ, N_RNG), dtype=bool)
        occ[ia[ok], ir[ok]] = True
        return occ


def projector_for(trace: str, meta: dict, ext: dict) -> Projector:
    radar = json.load(open(DATA / "iq1m" / trace / "radar/radar.json"))
    beams = json.load(open(DATA / "iq1m" / trace / "lidar/lidar.json"))
    alt = np.array(beams["beam_intrinsics"]["beam_altitude_angles"])[GT_BEAMS]
    return Projector(meta, ext, radar["range_resolution"], (alt.min(), alt.max()))


def fill_scales(raw: np.ndarray, window: int = SCALE_WINDOW) -> np.ndarray:
    """Rolling median over valid per-frame scales; gaps take the nearest valid value."""
    ok = np.isfinite(raw)
    if not ok.any():
        raise ValueError("no frame with a usable ground plane")
    half = window // 2
    idx = np.flatnonzero(ok)
    out = np.empty_like(raw)
    for i in range(len(raw)):
        lo, hi = np.searchsorted(idx, [i - half, i + half + 1])
        if hi > lo:
            out[i] = np.median(raw[idx[lo:hi]])
        else:  # no valid frame within the window: nearest one
            j = np.clip(np.searchsorted(idx, i), 1, len(idx) - 1)
            out[i] = raw[idx[j - 1] if i - idx[j - 1] <= idx[j] - i else idx[j]]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--model", default="depth_pro")
    p.add_argument("--extrinsics", default=str(REPO / "configs/calibration/camera_lidar.yaml"))
    p.add_argument("--heights", default=str(REPO / "configs/calibration/camera_height.yaml"))
    p.add_argument("--lidar-height", type=float, help="override the platform's LiDAR height (m)")
    p.add_argument("--no-scale", action="store_true", help="use the model's raw depth scale")
    p.add_argument("--depth", default=str(DATA / "cache/camera_depth"))
    p.add_argument("--out", default=str(DATA / "cache/camera_bev"))
    p.add_argument("--name", help="output variant name (default: --model)")
    p.add_argument("--fallback-scale-from", default="clean",
                   help="depth variant whose BEV cache gives the scale when no frame of this "
                        "variant has a usable ground plane (e.g. dense smoke)")
    args = p.parse_args()
    ext = yaml.safe_load(open(args.extrinsics))
    heights = yaml.safe_load(open(args.heights))
    for t in args.traces:
        src = Path(args.depth) / args.model / t
        out = Path(args.out) / (args.name or args.model) / t
        if (out / "ts.npy").exists():
            print(f"{t}: {out} is finished, skipping", flush=True)
            continue
        meta = json.load(open(src / "meta.json"))
        valid = np.load(src / "valid.npy") if (src / "valid.npy").exists() else np.ones(
            len(np.load(src / "ts.npy")), dtype=bool)
        depth = np.load(src / "depth.npy", mmap_mode="r")
        proj = projector_for(t, meta, ext)
        platform = heights["split_platform"][t.split("/")[0]]
        h_lidar = args.lidar_height or heights["lidar_height_m"][platform]
        h_cam = h_lidar + float(ext["t"][2])  # camera and LiDAR both upright on the rig
        ground = np.array([proj.ground_height(np.asarray(depth[i])) if valid[i] else np.nan
                           for i in range(len(depth))])
        # frames that were not computed (valid-stride) take no part in the rolling median
        rows = np.flatnonzero(valid)
        scale = np.ones(len(depth))
        if not args.no_scale:
            if np.isfinite(ground[rows]).mean() >= 0.02:
                scale[rows] = fill_scales(h_cam / ground[rows])
            else:  # no ground anywhere: keep the last scale a working camera had (clean median)
                ref = Path(args.out) / args.fallback_scale_from / t / "scale.npy"
                scale[:] = float(np.median(np.load(ref)))
        out.mkdir(parents=True, exist_ok=True)
        (out / "ts.npy").unlink(missing_ok=True)
        occ = np.lib.format.open_memmap(out / "occ.npy", "w+", np.uint8, (len(depth), N_AZ, 32))
        for i in rows:
            occ[i] = np.packbits(proj.bev(np.asarray(depth[i]), scale[i]), axis=-1)
        occ.flush()
        np.save(out / "valid.npy", valid)
        np.save(out / "scale.npy", scale)
        np.save(out / "ground_h.npy", ground)
        json.dump({"trace": t, "depth_meta": meta, "extrinsics": ext, "platform": platform,
                   "camera_height_m": None if args.no_scale else h_cam,
                   "ground_fit_rate": float(np.isfinite(ground[rows]).mean()),
                   "valid_frames": int(valid.sum()),
                   "z_band": [Z_MIN, Z_MAX], "elevation_band_deg": np.degrees(
                       [proj.el_lo, proj.el_hi]).tolist()}, open(out / "meta.json", "w"), indent=2)
        np.save(out / "ts.npy", np.load(src / "ts.npy"))
        print(f"{t}: {len(depth)} frames -> {out} (extrinsics {ext['status']}, {platform} "
              f"H_cam {h_cam:.2f} m, ground fit on {np.isfinite(ground[rows]).mean():.0%} of frames, "
              f"median scale {np.median(scale):.2f})", flush=True)


if __name__ == "__main__":
    main()
