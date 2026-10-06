"""Decode the camera frames the trained camera model needs, once, into arrays.

Random access into the 1080p MJPEG videos on the NAS costs ~0.4 s per frame; reading a video front
to back is ~50x faster. For each trace the frames of the GT rows (every `--every`-th row of the
data root) are written as
  <root>/cache/camera_frames/<kind>/<trace>/rgb.npy   uint8 [n, H, W, 3]
  <root>/cache/camera_frames/<kind>/<trace>/rows.npy  GT row of each frame (written last = finished)
kind = cyl      448 x 240 cylindrical image (training: clean images only)
kind = pinhole  640 x 360 pinhole image (held-out traces: degradations are applied to it first)

  python camnet/extract_frames.py --kind cyl --every 2 --traces outdoor/baum outdoor/centre --jobs 4
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from bev.camera_geometry import cylinder_maps, nearest_camera, pinhole, undistort_maps  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

PINHOLE, CYL, EL = (640, 360), (448, 240), (-30.0, 30.0)


def work(job) -> int:
    trace, kind, fov, lo, hi, rows, cam_idx, out = job
    cv2.setNumThreads(1)
    k = pinhole(*PINHOLE, 113.0)
    und = undistort_maps(json.load(open(REPO / "configs/calibration/iq1m_camera.json")), k, PINHOLE)
    cyl = cylinder_maps(k, fov, EL, CYL)
    arr = np.load(out / "rgb.npy", mmap_mode="r+")
    cap = cv2.VideoCapture(str(DATA / "iq1m" / trace / "camera/video.avi"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cam_idx[rows[lo]]))
    pos = int(cam_idx[rows[lo]]) - 1
    frame = None
    for n in range(lo, hi):
        target = int(cam_idx[rows[n]])
        while pos < target:
            ok = cap.grab() if pos < target - 1 else None
            if pos == target - 1:
                ok, frame = cap.read()
            if not ok:
                raise IOError(f"{trace}: could not read camera frame {pos + 1}")
            pos += 1
        img = cv2.cvtColor(cv2.remap(frame, *und, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        arr[n] = cv2.remap(img, *cyl, cv2.INTER_LINEAR) if kind == "cyl" else img
    arr.flush()
    return hi - lo


def main() -> None:
    import yaml
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--kind", choices=["cyl", "pinhole"], required=True)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    fov = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    fov = (float(fov["az_min"]), float(fov["az_max"]))
    w, h = CYL if args.kind == "cyl" else PINHOLE
    for t in args.traces:
        out = DATA / "cache/camera_frames" / args.kind / t
        if (out / "rows.npy").exists():
            print(f"{t}: finished, skipping", flush=True)
            continue
        ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
        cam_ts = np.fromfile(DATA / "iq1m" / t / "camera/ts", dtype="f8")
        cam_idx = nearest_camera(cam_ts, ts)
        rows = np.arange(0, len(ts), args.every)
        out.mkdir(parents=True, exist_ok=True)
        np.lib.format.open_memmap(out / "rgb.npy", "w+", np.uint8, (len(rows), h, w, 3)).flush()
        bounds = np.linspace(0, len(rows), args.jobs + 1).astype(int)
        jobs = [(t, args.kind, fov, int(a), int(b), rows, cam_idx, out) for a, b in zip(bounds[:-1], bounds[1:])]
        with Pool(args.jobs) as pool:
            done = sum(pool.map(work, jobs))
        np.save(out / "rows.npy", rows)
        print(f"{t}: {done} frames -> {out}", flush=True)


if __name__ == "__main__":
    main()
