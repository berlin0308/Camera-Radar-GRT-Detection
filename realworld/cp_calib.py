"""The secondary "CP calibration" radar input (docs/designs/v4-realworld.md section 3b): GRT's probability map moved into the LiDAR frame with Po-Lin's
radar -> LiDAR calibration from his CP project (github.com/berlin0308/radar-camera-3d, calib/extrinsics_joint.json, 2026-11-03 board shots, the rig
"OS-0-128, from 2026-10-29 on"), instead of the identity every v4 model assumes. Added because that calibration differs from ours by more than the
tolerance fixed in configs/realworld_v4.yaml before it was read; never chosen or tuned by a score. The values are copied into
configs/realworld_v4.yaml (`calibration.cp_radar_lidar`); the CP repository is not vendored or imported.

Transform (our LiDAR frame FLU: x forward, y left; BEV azimuth = -angle, negative = left): a radar return at raw range r_raw and BEV azimuth a sits,
in the radar's own FLU frame, at range r_raw - range_offset; the radar frame is yawed by `yaw_deg` (+ = boresight to the left) and its origin is at
`t_xy_m` in the LiDAR frame. For every output cell (LiDAR frame) the source cell is found by the inverse transform and the uint8 level is sampled
bilinearly; cells whose source falls outside the map get level 0.

  python realworld/cp_calib.py --traces realworld/<capture> ...      # $IQ1M_DATA/cache/radar_bev/clean/<t> -> $V4_ROOT/cache/radar_bev/cpcal/<t>
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

N_AZ, N_RNG = 1024, 256
RES = 0.08737720774357578


def source_coords(cp: dict, n_az: int = N_AZ, n_rng: int = N_RNG, res: float = RES) -> tuple:
    """Fractional (azimuth index, range bin) of the radar map to read for every LiDAR-frame output cell, [n_az, n_rng] each."""
    az = np.radians(np.linspace(-90.0, 90.0, n_az))[:, None]
    r = (np.arange(n_rng) * res)[None, :]
    x, y = r * np.cos(-az), r * np.sin(-az)                        # LiDAR FLU (BEV azimuth negative = left = +y)
    yaw = np.radians(cp["yaw_deg"])
    dx, dy = x - cp["t_xy_m"][0], y - cp["t_xy_m"][1]
    xr, yr = np.cos(yaw) * dx + np.sin(yaw) * dy, -np.sin(yaw) * dx + np.cos(yaw) * dy     # radar FLU
    r_raw = np.hypot(xr, yr) + cp["range_offset_m"]
    a_src = -np.degrees(np.arctan2(yr, xr))
    return (a_src + 90.0) / 180.0 * (n_az - 1), r_raw / res


def resample(prob: np.ndarray, coords: tuple) -> np.ndarray:
    """uint8 [..., n_az, n_rng] -> uint8 [..., n_az, n_rng], bilinear; outside the source map -> 0."""
    ia, ir = coords
    n_az, n_rng = prob.shape[-2:]
    eps = 1e-6
    ok = (ia >= -eps) & (ia <= n_az - 1 + eps) & (ir >= -eps) & (ir <= n_rng - 1 + eps)
    a0, r0 = np.clip(np.floor(ia).astype(int), 0, n_az - 2), np.clip(np.floor(ir).astype(int), 0, n_rng - 2)
    wa, wr = np.clip(ia - a0, 0, 1), np.clip(ir - r0, 0, 1)
    p = prob.astype(np.float32)
    v = ((1 - wa) * (1 - wr) * p[..., a0, r0] + wa * (1 - wr) * p[..., a0 + 1, r0] + (1 - wa) * wr * p[..., a0, r0 + 1] + wa * wr * p[..., a0 + 1, r0 + 1])
    return np.where(ok, np.rint(v), 0).astype(np.uint8)


def main() -> None:
    from fusion.dev_split import refuse_final
    from iq1m_paths import DATA
    from sbev.common import sb_root_v4
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--variant", choices=["cpcal", "yawfix"], default="cpcal", help="yawfix: the 10/29 mount sensitivity (configs/realworld_v4.yaml mount_check)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / "configs/realworld_v4.yaml"))
    if a.variant == "cpcal":
        tf = cfg["calibration"]["cp_radar_lidar"]
    else:
        tf = {"yaw_deg": cfg["mount_check"]["yawfix_deg"], "t_xy_m": [0.0, 0.0], "range_offset_m": 0.0}
    coords = source_coords(tf)
    for t in refuse_final(a.traces):
        if not t.startswith("realworld/"):
            raise SystemExit(f"{t}: these radar variants are for the captures only")
        if a.variant == "yawfix" and t.split("/")[-1] not in cfg["mount_check"]["yawfix_captures"]:
            raise SystemExit(f"{t}: not a yawfix capture")
        src, out = DATA / "cache/radar_bev/clean" / t, sb_root_v4() / "cache/radar_bev" / a.variant / t
        if (out / "prob.npy").exists():
            print(f"{out}: finished, skipping")
            continue
        out.mkdir(parents=True, exist_ok=True)
        prob = np.load(src / "prob.npy", mmap_mode="r")
        tmp = out / f".prob.{os.getpid()}.npy"
        arr = np.lib.format.open_memmap(tmp, "w+", np.uint8, prob.shape)
        for s in range(0, len(prob), 256):
            arr[s:s + 256] = resample(np.asarray(prob[s:s + 256]), coords)
        arr.flush()
        del arr
        if (src / "valid.npy").exists():
            np.save(out / "valid.npy", np.load(src / "valid.npy"))
        os.replace(tmp, out / "prob.npy")
        print(f"{t}: {len(prob)} maps -> {out}", flush=True)


if __name__ == "__main__":
    main()
