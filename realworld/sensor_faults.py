"""Sensor faults of red-rover captures, per capture: radar zero fill, LiDAR / camera / IMU gaps, camera exposure (real capture batch B on).

Reads the raw capture only (data/iq1m/realworld/<capture>) and writes one JSON per capture plus a CSV for all of them to --out
(default data/results/realworld/faults). Nothing here drops a window; realworld/curate.py decides keep / drop.

  radar   a frame is zero-filled when its I/Q holds a run of >= ZERO_RUN exact zeros (728 int16 samples = one lost 1456-byte UDP packet;
          a complete frame's longest zero run is a few samples). Reported: frames with any zero fill, the share of the capture's samples
          that are zero fill, and whether `radar/valid` flags those frames (it is meant to: "True if this frame is complete").
  gaps    a timestamp step longer than GAP_FACTOR x the sensor's nominal period counts round(step / period) - 1 missing frames.
  camera  one frame per CAM_EVERY_S: central-crop mean luma (the crop of realworld/curate.py), the share of clipped pixels
          (>= 250, headlights and street lamps) and of black pixels (<= 5), and the variance of the Laplacian (low = blur).

  envs/grt/bin/python realworld/sensor_faults.py <capture> [<capture> ...] [--out DIR]
CPU only, nice 19, <= 8 threads (the CPU rule).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = str(min(int(os.environ.get(_v, "8")), 8))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from iq1m_paths import FULL_DATA  # noqa: E402

RAW = FULL_DATA / "iq1m/realworld"
OUT = FULL_DATA / "results/realworld/faults"
PERIOD = {"radar": 0.05, "lidar": 0.1, "camera": 1 / 30, "imu": 0.01}   # nominal periods (config.yaml: radar 50 ms, Ouster 2048x10, camera 30 fps)
GAP_FACTOR = 1.5
ZERO_RUN = 728
CAM_EVERY_S = 1.0
CROP = (slice(200, 880), slice(300, 1620))                                # realworld/curate.py's central crop


# ----- pure (tests/test_curate.py) -----

def longest_zero_run(x: np.ndarray) -> int:
    z = np.r_[0, (np.asarray(x).ravel() == 0).astype(np.int8), 0]
    d = np.diff(z)
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return int((e - s).max()) if len(s) else 0


def zero_fill(x: np.ndarray, run: int = ZERO_RUN) -> int:
    """Samples of a frame inside zero runs of at least `run` (0 for a complete frame)."""
    z = np.r_[0, (np.asarray(x).ravel() == 0).astype(np.int8), 0]
    d = np.diff(z)
    L = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
    return int(L[L >= run].sum())


def gaps(ts: np.ndarray, period: float, factor: float = GAP_FACTOR) -> dict:
    d = np.diff(np.asarray(ts, float))
    big = d > factor * period
    missing = int(np.maximum(np.rint(d[big] / period) - 1, 1).sum()) if big.any() else 0
    return {"frames": int(len(ts)), "span_s": round(float(ts[-1] - ts[0]), 2) if len(ts) > 1 else 0.0,
            "rate_hz": round(float((len(ts) - 1) / (ts[-1] - ts[0])), 2) if len(ts) > 1 else 0.0,
            "gaps": int(big.sum()), "missing": missing, "missing_share": round(missing / (len(ts) + missing), 4) if len(ts) else 0.0,
            "max_step_s": round(float(d.max()), 3) if len(d) else 0.0, "monotonic": bool(np.all(d > 0))}


def exposure(gray: np.ndarray) -> dict:
    import cv2
    c = gray[CROP]
    return {"luma": round(float(c.mean()), 1), "clipped": round(float((gray >= 250).mean()), 4), "black": round(float((gray <= 5).mean()), 4),
            "sharpness": round(float(cv2.Laplacian(c, cv2.CV_64F).var()), 1)}


# ----- per capture -----

def radar_faults(d: Path) -> dict:
    meta = json.load(open(d / "radar/meta.json"))
    shape = meta["iq"]["shape"]
    n = int(np.prod(shape))
    iq = np.memmap(d / "radar/iq", "<i2", mode="r").reshape(-1, n)
    fill = np.array([zero_fill(iq[i]) for i in range(len(iq))])
    bad = np.flatnonzero(fill > 0)
    valid = np.fromfile(d / "radar/valid", "u1").astype(bool) if (d / "radar/valid").exists() else None
    return {"frames": int(len(iq)), "zero_filled_frames": int(len(bad)), "zero_filled_share": round(len(bad) / len(iq), 4),
            "zero_filled_samples_share": round(float(fill.sum()) / (len(iq) * n), 5), "zero_filled_index": bad.tolist(),
            "full_zero_frames": int((fill == n).sum()),
            "valid_flags_zero_filled": None if valid is None else int((~valid[bad]).sum()),
            "valid_false": None if valid is None else int((~valid).sum())}


def camera_faults(d: Path) -> dict:
    import cv2
    cv2.setNumThreads(4)
    cts = np.fromfile(d / "camera/ts", "f8")
    cap = cv2.VideoCapture(str(d / "camera/video.avi"))
    nvid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    picks = np.unique(np.searchsorted(cts, np.arange(cts[0], cts[-1], CAM_EVERY_S)).clip(0, len(cts) - 1))
    rows, unreadable = [], 0
    for i in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, img = cap.read()
        if not ok:
            unreadable += 1
            continue
        rows.append({"t": round(float(cts[i] - cts[0]), 2), **exposure(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))})
    col = {k: np.array([r[k] for r in rows]) for k in ("luma", "clipped", "black", "sharpness")} if rows else {}
    summ = {k: {"median": round(float(np.median(v)), 4), "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)} for k, v in col.items()}
    return {"video_frames": nvid, "ts_frames": int(len(cts)), "sampled": int(len(picks)), "unreadable": unreadable, "summary": summ, "samples": rows}


def faults(capture: str) -> dict:
    d = RAW / capture
    if not d.is_dir():
        raise SystemExit(f"{d}: no such capture")
    ts = {s: np.fromfile(d / s / "ts", "f8") for s in PERIOD}
    lo, hi = max(t[0] for t in ts.values()), min(t[-1] for t in ts.values())
    return {"capture": capture, "start_unix": float(ts["radar"][0]), "overlap_s": round(float(hi - lo), 2),
            "start_offset_s": {s: round(float(t[0] - ts["radar"][0]), 3) for s, t in ts.items()},
            "gaps": {s: gaps(t, PERIOD[s]) for s, t in ts.items()}, "radar": radar_faults(d), "camera": camera_faults(d)}


FLAT = ["capture", "overlap_s", "radar_frames", "radar_zero_filled", "radar_zero_filled_share", "radar_full_zero", "radar_valid_false",
        "radar_gaps_missing", "lidar_scans", "lidar_missing", "lidar_missing_share", "lidar_max_step_s", "camera_missing", "camera_max_step_s",
        "imu_missing", "camera_unreadable", "luma_median", "luma_min", "clipped_median", "clipped_max", "sharpness_median", "sharpness_min"]


def flat(f: dict) -> dict:
    g, r, cs = f["gaps"], f["radar"], f["camera"]["summary"]
    return {"capture": f["capture"], "overlap_s": f["overlap_s"], "radar_frames": r["frames"], "radar_zero_filled": r["zero_filled_frames"],
            "radar_zero_filled_share": r["zero_filled_share"], "radar_full_zero": r["full_zero_frames"], "radar_valid_false": r["valid_false"],
            "radar_gaps_missing": g["radar"]["missing"], "lidar_scans": g["lidar"]["frames"], "lidar_missing": g["lidar"]["missing"],
            "lidar_missing_share": g["lidar"]["missing_share"], "lidar_max_step_s": g["lidar"]["max_step_s"], "camera_missing": g["camera"]["missing"],
            "camera_max_step_s": g["camera"]["max_step_s"], "imu_missing": g["imu"]["missing"], "camera_unreadable": f["camera"]["unreadable"],
            "luma_median": cs["luma"]["median"], "luma_min": cs["luma"]["min"], "clipped_median": cs["clipped"]["median"], "clipped_max": cs["clipped"]["max"],
            "sharpness_median": cs["sharpness"]["median"], "sharpness_min": cs["sharpness"]["min"]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("captures", nargs="+")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--csv", default="faults.csv", help="summary file name under --out")
    a = p.parse_args()
    os.nice(19)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cap in a.captures:
        cap = Path(cap).name
        f = faults(cap)
        json.dump(f, open(a.out / f"{cap}.json", "w"), indent=1)
        rows.append(flat(f))
        print(json.dumps(rows[-1]), flush=True)
    with open(a.out / a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, FLAT)
        w.writeheader()
        w.writerows(rows)
    print(f"-> {a.out / a.csv}")


if __name__ == "__main__":
    main()
