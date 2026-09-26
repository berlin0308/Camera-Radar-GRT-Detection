"""Camera baseline, part 2: cached metric depth (camera frame) + extrinsics -> GRT polar BEV.

Mimics the GT transform (`nrdk.roverd.Occupancy2D` with GRT's lidar2d config) on the camera's
3D points: keep points whose height relative to the LiDAR is in [z_min, z_max] and whose
elevation angle is inside the GT beam band (the middle 26 Ouster beams), then bin by horizontal
range (floor(r / range_res)) and azimuth (index 0 = left, -90 deg). Range bin 0 is cleared, as in GT.
Everything outside the camera FOV stays empty; score it with the FOV mask.

Extrinsics come from `configs/calibration/camera_lidar.yaml` (status "assumed" until measured).
  python bev/camera_to_bev.py --traces outdoor/fifth
Output: data/cache/camera_bev/<model>/<trace>/{occ.npy (packbits [N, 1024, 32]), ts.npy, meta.json}
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
DATA = Path("/home/nas/Personal/Berlin/data")
N_AZ, N_RNG = 1024, 256
Z_MIN, Z_MAX = -0.3, 0.6  # GRT lidar2d.yaml
GT_BEAMS = slice(51, 77)  # crop_el 0.4 of 128 beams -> the middle 26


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

    def points(self, depth: np.ndarray) -> np.ndarray:
        """[H, W] z-depth -> [M, 3] points in the LiDAR frame (x fwd, y left, z up)."""
        d = depth.reshape(-1).astype(np.float64)
        ok = d > 0
        return (self.rays[ok] * d[ok, None]) @ self.rot.T + self.t

    def bev(self, depth: np.ndarray) -> np.ndarray:
        return self.bin(self.points(depth))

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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--model", default="da2_metric_outdoor_large")
    p.add_argument("--extrinsics", default=str(REPO / "configs/calibration/camera_lidar.yaml"))
    p.add_argument("--depth", default=str(DATA / "cache/camera_depth"))
    p.add_argument("--out", default=str(DATA / "cache/camera_bev"))
    args = p.parse_args()
    ext = yaml.safe_load(open(args.extrinsics))
    for t in args.traces:
        src = Path(args.depth) / args.model / t
        meta = json.load(open(src / "meta.json"))
        depth = np.load(src / "depth.npy", mmap_mode="r")
        proj = projector_for(t, meta, ext)
        out = Path(args.out) / args.model / t
        out.mkdir(parents=True, exist_ok=True)
        (out / "ts.npy").unlink(missing_ok=True)
        occ = np.lib.format.open_memmap(out / "occ.npy", "w+", np.uint8, (len(depth), N_AZ, 32))
        for i in range(len(depth)):
            occ[i] = np.packbits(proj.bev(np.asarray(depth[i])), axis=-1)
        occ.flush()
        json.dump({"trace": t, "depth_meta": meta, "extrinsics": ext,
                   "z_band": [Z_MIN, Z_MAX], "elevation_band_deg": np.degrees(
                       [proj.el_lo, proj.el_hi]).tolist()}, open(out / "meta.json", "w"), indent=2)
        np.save(out / "ts.npy", np.load(src / "ts.npy"))
        print(f"{t}: {len(depth)} frames -> {out} (extrinsics {ext['status']})")


if __name__ == "__main__":
    main()
