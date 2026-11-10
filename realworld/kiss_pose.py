"""LiDAR-odometry poses for a red-rover capture (KISS-ICP), in the layout of I/Q-1M's `_radar/pose.npz` (t, pos, rot; sensor -> world).

Why: C+R-CFAR accumulates 5 radar sweeps ego-compensated with `_radar/pose.npz` (bev/cfar_sweeps.py). I/Q-1M ships that file from its own SLAM
(`_slam/trajectory.csv`, processed by red-rover); a self-recorded capture has no SLAM output. KISS-ICP (Vizzo et al., RA-L 2023; `kiss_icp` 1.2.2 in
envs/grt) on the Ouster scans is the stand-in. The pose is the LiDAR frame's; bev/cfar_sweeps.py already ASSUMES radar frame = LiDAR frame.
Only relative planar motion over 0.2 s (5 sweeps at 20 Hz) is used, so drift does not matter; `--validate` measures exactly that against the
official pose of a development trace (radar frames j-4 -> j: translation and yaw error).

Scans: staggered range image -> XYZLut points 1-50 m (the person holding the rig is nearer), per-point time = column / 2048 of the sweep (deskew).
The raw odometry is smoothed (SMOOTH_S, chosen on fifth): KISS-ICP's per-scan poses jitter by ~0.15 m against the official (itself smoothed) SLAM pose.

  python realworld/kiss_pose.py --trace realworld/<capture> --out <root>/iq1m/realworld/<capture>/_radar/pose.npz
  python realworld/kiss_pose.py --trace outdoor/fifth --validate --out <results>/kiss_fifth.npz      # also writes <out>.json with the errors
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from iq1m_paths import FULL_DATA  # noqa: E402

MIN_R, MAX_R = 1.0, 50.0
LAG = 4                                  # radar frames between the oldest and the newest of 5 sweeps
THREADS = 8                              # CPU rule: <= 8 threads
SMOOTH_S = (3.0, 1.0)                    # Savitzky-Golay windows (s) on (x, y) and on yaw. Chosen 2026-11-11 on outdoor/fifth only (never on a capture) by the
                                         # median point displacement at 10 m against the official compensation (translation + 10 m x yaw error) over a
                                         # grid of 1-4 s x 0.5-1.2 s: 0.148 m (p90 0.357) at (3.0, 1.0), unsmoothed 0.37; docs/realworld-v4-checks.md section 4


def planar(pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """[n, 3] positions and [n, 3, 3] sensor -> world rotations -> [n, 3] (x, y, yaw), yaw unwrapped."""
    return np.stack([pos[:, 0], pos[:, 1], np.unwrap(np.arctan2(rot[:, 1, 0], rot[:, 0, 0]))], 1)


def relative(p: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Planar pose of frame i in the sensor frame of frame j, [n, 3] (dx, dy, dyaw): what bev/cfar_sweeps.to_reference applies."""
    dx, dy = p[i, 0] - p[j, 0], p[i, 1] - p[j, 1]
    c, s = np.cos(p[j, 2]), np.sin(p[j, 2])
    return np.stack([c * dx + s * dy, -s * dx + c * dy, np.angle(np.exp(1j * (p[i, 2] - p[j, 2])))], 1)


def interp_planar(t: np.ndarray, p: np.ndarray, tq: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(tq, t, p[:, k]) for k in range(3)], 1)


def odometry(trace: str, limit: int | None = None) -> dict:
    from kiss_icp.config import KISSConfig
    from kiss_icp.kiss_icp import KissICP
    from ouster.sdk import client
    from detect.iq1m_lidar import LidarFrames
    lf = LidarFrames(trace, with_rfl=False)
    cfg = KISSConfig()
    cfg.data.min_range, cfg.data.max_range, cfg.data.deskew = MIN_R, MAX_R, True
    cfg.mapping.voxel_size = MAX_R / 100.0
    cfg.registration.max_num_threads = THREADS
    kiss = KissICP(cfg)
    n = len(lf) if limit is None else min(limit, len(lf))
    w = lf.meta.format.columns_per_frame
    col_t = np.tile(np.arange(w, dtype=np.float64) / w, (lf.meta.format.pixels_per_column, 1)).reshape(-1)
    poses, t0 = np.zeros((n, 4, 4)), time.time()
    for i in range(n):
        xyz = lf.lut(lf.range_image(i)).reshape(-1, 3).astype(np.float64)
        r = np.linalg.norm(xyz, axis=1)
        ok = (r > MIN_R) & (r < MAX_R)
        kiss.register_frame(xyz[ok], col_t[ok])
        poses[i] = kiss.last_pose
        if i % 2000 == 0:
            print(f"{trace}: {i}/{n} scans ({time.time() - t0:.0f} s)", flush=True)
    return {"t": np.asarray(lf.ts[:n], np.float64), "pos": poses[:, :3, 3].copy(), "rot": poses[:, :3, :3].copy(), "seconds": time.time() - t0}


def validate(trace: str, est: dict) -> dict:
    """Errors of the 0.2 s relative planar motion (radar frame j-4 in frame j) against the trace's official _radar/pose.npz."""
    off = np.load(FULL_DATA / "iq1m" / trace / "_radar/pose.npz")
    rts = np.fromfile(FULL_DATA / "iq1m" / trace / "radar/ts", dtype="f8")
    lo, hi = max(off["t"][0], est["t"][0]), min(off["t"][-1], est["t"][-1])
    j = np.flatnonzero((rts >= lo + 1.0) & (rts <= hi - 1.0))
    j = j[j >= LAG]
    a = relative(interp_planar(off["t"], planar(off["pos"], off["rot"]), rts), j - LAG, j)
    b = relative(interp_planar(est["t"], planar(est["pos"], est["rot"]), rts), j - LAG, j)
    et = np.hypot(a[:, 0] - b[:, 0], a[:, 1] - b[:, 1])
    ey = np.degrees(np.abs(np.angle(np.exp(1j * (a[:, 2] - b[:, 2])))))
    move = np.hypot(a[:, 0], a[:, 1])
    q = lambda x: {p: round(float(np.percentile(x, p)), 4) for p in (50, 90, 99)}
    return {"trace": trace, "frames": int(len(j)), "official_motion_m": q(move), "translation_error_m": q(et), "yaw_error_deg": q(ey),
            "point_error_at_10m_m": q(et + 10 * np.radians(ey)), "no_compensation_point_error_at_10m_m": q(move + 10 * np.abs(a[:, 2])),
            "share_translation_error_over_0.05m": round(float((et > 0.05).mean()), 4), "share_over_0.1m_cell": round(float((et > 0.1).mean()), 4)}


def smooth(t: np.ndarray, pos: np.ndarray, rot: np.ndarray, window_s) -> tuple:
    """Planar Savitzky-Golay smoothing (order 2) of (x, y) and of the unwrapped yaw, `window_s` = (position s, yaw s) or None
    -> (pos [n, 3], rot [n, 3, 3] = Rz(yaw)). z is kept, pitch and roll are dropped: every consumer (bev/cfar_sweeps.Pose,
    detect/motion_labels.py) reads x, y and yaw only."""
    from scipy.signal import savgol_filter
    p = planar(pos, rot)
    if window_s:
        dt = np.median(np.diff(t))
        for cols, w in ((slice(0, 2), window_s[0]), (slice(2, 3), window_s[1])):
            p[:, cols] = savgol_filter(p[:, cols], max(5, int(round(w / dt)) | 1), 2, axis=0, mode="interp")
    c, s = np.cos(p[:, 2]), np.sin(p[:, 2])
    r = np.zeros((len(t), 3, 3))
    r[:, 0, 0], r[:, 0, 1], r[:, 1, 0], r[:, 1, 1], r[:, 2, 2] = c, -s, s, c, 1.0
    return np.stack([p[:, 0], p[:, 1], pos[:, 2]], 1), r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True, help="pose.npz to write (the raw odometry goes next to it as <stem>_raw.npz and is reused)")
    ap.add_argument("--validate", action="store_true", help="compare with the trace's official _radar/pose.npz (development traces only)")
    ap.add_argument("--windows", type=float, nargs="*", default=[], help="--validate: also report these windows (s, same for position and yaw)")
    ap.add_argument("--limit", type=int, help="first N scans (smoke)")
    a = ap.parse_args()
    from fusion.dev_split import refuse_final
    refuse_final(a.trace)
    out = Path(a.out)
    if out.exists() and not a.validate and a.limit is None:
        z = np.load(out)
        if "smoothing_s" in z.files and np.array_equal(z["smoothing_s"], np.array(SMOOTH_S, np.float64)):
            print(f"{out}: exists with smoothing {SMOOTH_S}, skipping")
            return
        print(f"{out}: written with other smoothing, rewriting from the raw odometry", flush=True)
    raw = out.with_name(out.stem + "_raw.npz")
    if raw.exists() and a.limit is None:          # a smoke run (--limit) never writes or reuses the raw file
        est = dict(np.load(raw))
    else:
        est = odometry(a.trace, a.limit)
        if a.limit is None:
            raw.parent.mkdir(parents=True, exist_ok=True)
            np.savez(raw.with_name(".tmp_" + raw.name), **{k: est[k] for k in ("t", "pos", "rot")})
            raw.with_name(".tmp_" + raw.name).replace(raw)
        print(f"{a.trace}: {len(est['t'])} scans registered in {est['seconds']:.0f} s -> {raw}", flush=True)
    pos, rot = smooth(est["t"], est["pos"], est["rot"], SMOOTH_S)
    tmp = out.with_name(".tmp_" + out.name)
    np.savez(tmp, t=est["t"], pos=pos, rot=rot, mask=np.ones(len(est["t"]), bool), smoothing_s=np.array(SMOOTH_S, np.float64),
             source=np.array(f"kiss_icp {MIN_R}-{MAX_R} m deskewed LiDAR odometry, planar Savitzky-Golay {SMOOTH_S} s (realworld/kiss_pose.py)"))
    tmp.replace(out)
    print(f"-> {out}", flush=True)
    if a.validate:
        rep = {}
        for w in [None, SMOOTH_S] + [(x, x) for x in a.windows]:
            p, r = smooth(est["t"], est["pos"], est["rot"], w)
            name = "unsmoothed" if w is None else f"window_{w[0]:g}s_{w[1]:g}s"
            rep[name] = validate(a.trace, {"t": est["t"], "pos": p, "rot": r})
            print(name, json.dumps(rep[name]), flush=True)
        json.dump(rep, open(out.with_suffix(".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
