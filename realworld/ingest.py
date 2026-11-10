"""Check a self-recorded red-rover capture against I/Q-1M and build its caches (P0.8, 10/07; rig day = week of 10/19).

Protocol v4 (Simple-BEV columns) does not use the exports below: its captures go through realworld/v4_prepare.py, v4_forward.py and v4_score.py
(docs/designs/v4-realworld.md). The checks here are still the first step for any capture.

  python realworld/ingest.py --name rigday1 [--intrinsics cam.json] [--device cuda:0] [--check-only]
Raw capture: $CAPSTONE_ROOT/data/iq1m/realworld/<name> (I/Q-1M / roverd layout; data_s4/iq1m links to it).
Caches and results: the sweep root data_s4 (where every fusion run and threshold lives), at stride 1.

Checks (any failure stops before exporting; --force overrides): radar/ lidar/ camera/ files present; the radar chirp
config (config.yaml) and radar/radar.json equal the I/Q-1M outdoor reference (the occ2d checkpoint and every fusion
head assume them); LiDAR = Ouster 128 x 2048; camera 1920 x 1080 and, with --intrinsics, within 2% (focal) / 10 px
(centre) of configs/calibration/iq1m_camera.json (camnet hard-codes it; without --intrinsics this is a warning);
timestamps monotonic and the three sensors overlap. Creates camera/video.avi -> ../_camera/video.avi when only the
I/Q-1M-style path exists (the loaders read camera/video.avi).
Exports, as scenario `clean` (the capture's own sensors), each skipped when its cache is finished: LiDAR GT
(bev/export_lidar_bev.py), camera frames (camnet/extract_frames.py), GRT radar (bev/grt_to_bev.py), radar at its
validation threshold (eval/radar_threshold.py export -> t_clean), trained camera (camnet/predict.py), filtered LiDAR +
observability (bev/lidar_observability.py --prefix g_), camera quality (bev/camera_quality.py). Then fusion is
prediction-only through configs/fusion/folds_realworld.yaml (see that file).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from iq1m_paths import FULL_DATA, SWEEP_DATA, env_python  # noqa: E402

RAW = FULL_DATA / "iq1m"
ROOT = str(SWEEP_DATA)
PY = str(env_python("grt"))
NEED = ["radar/iq", "radar/ts", "radar/meta.json", "radar/radar.json", "lidar/rng", "lidar/rng_i", "lidar/ts",
        "lidar/meta.json", "lidar/lidar.json", "camera/ts"]


def checks(trace: Path, ref: Path, intrinsics: str | None) -> tuple[list[str], list[str]]:
    err, warn = [], []
    err += [f"missing {f}" for f in NEED if not (trace / f).exists()]
    if not (trace / "camera/video.avi").exists() and not (trace / "_camera/video.avi").exists():
        err.append("missing camera/video.avi (or _camera/video.avi)")
    if err:
        return err, warn
    a, b = json.load(open(trace / "radar/radar.json")), json.load(open(ref / "radar/radar.json"))
    if a["shape"] != b["shape"] or not np.allclose([a["range_resolution"], a["doppler_resolution"]],
                                                   [b["range_resolution"], b["doppler_resolution"]], rtol=1e-6):
        err.append(f"radar.json {a} != I/Q-1M outdoor {b}")
    if (trace / "config.yaml").exists():
        ca, cb = yaml.safe_load(open(trace / "config.yaml")), yaml.safe_load(open(ref / "config.yaml"))
        ra, rb = ca["radar"]["args"]["radar"], cb["radar"]["args"]["radar"]
        diff = {k: (ra.get(k), v) for k, v in rb.items() if k != "port" and ra.get(k) != v}
        if diff:
            err.append(f"radar chirp config differs from I/Q-1M outdoor (capture, I/Q-1M): {diff}")
        if ca.get("lidar", {}).get("args", {}).get("mode") != cb["lidar"]["args"]["mode"]:
            err.append(f"lidar mode {ca.get('lidar', {}).get('args', {}).get('mode')} != {cb['lidar']['args']['mode']}")
        wa, wb = ca["camera"]["args"], cb["camera"]["args"]
        if (wa["width"], wa["height"]) != (wb["width"], wb["height"]):
            err.append(f"camera {wa['width']}x{wa['height']} != {wb['width']}x{wb['height']}")
    else:
        warn.append("no config.yaml: radar chirp / LiDAR mode / camera size not verified")
    la, lb = (json.load(open(t / "lidar/lidar.json"))["lidar_data_format"] for t in (trace, ref))
    if (la["pixels_per_column"], la["columns_per_frame"]) != (lb["pixels_per_column"], lb["columns_per_frame"]):
        err.append(f"lidar {la['pixels_per_column']}x{la['columns_per_frame']} != 128x2048")
    k_ref = json.load(open(REPO / "configs/calibration/iq1m_camera.json"))
    if intrinsics:
        k = json.load(open(intrinsics))
        bad = [n for n in ("fx", "fy") if abs(k[n] / k_ref[n] - 1) > 0.02] + \
              [n for n in ("cx", "cy") if abs(k[n] - k_ref[n]) > 10]
        if bad:
            err.append(f"camera intrinsics {[(n, k[n], k_ref[n]) for n in bad]} differ from iq1m_camera.json")
    else:
        warn.append("camera intrinsics not verified (--intrinsics): camnet assumes configs/calibration/iq1m_camera.json")
    spans = {}
    for s in ("radar", "lidar", "camera"):
        ts = np.fromfile(trace / s / "ts", "<f8")
        if len(ts) < 2 or not np.all(np.diff(ts) > 0):
            err.append(f"{s}/ts empty or not increasing")
            continue
        spans[s] = (ts[0], ts[-1], len(ts) / (ts[-1] - ts[0]))
    if len(spans) == 3:
        lo, hi = max(v[0] for v in spans.values()), min(v[1] for v in spans.values())
        if hi - lo < 5:
            err.append(f"sensors overlap for {hi - lo:.1f} s only")
        print("overlap {:.1f} s; rates ".format(hi - lo) + ", ".join(f"{s} {v[2]:.1f} Hz" for s, v in spans.items()))
    if (trace / "radar/valid").exists():
        v = np.fromfile(trace / "radar/valid", "u1")
        print(f"radar frames complete: {v.mean():.1%} of {len(v)}")
    return err, warn


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", required=True, help="capture folder under data/iq1m/realworld/")
    p.add_argument("--ref", default="outdoor/fifth", help="I/Q-1M trace whose radar / LiDAR / camera setup must match")
    p.add_argument("--intrinsics", help="json with fx, fy, cx, cy of the capture's camera")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--force", action="store_true", help="export even if a check fails")
    args = p.parse_args()
    trace_name = f"realworld/{args.name}"
    trace = RAW / trace_name
    err, warn = checks(trace, RAW / args.ref, args.intrinsics)
    for w in warn:
        print("WARNING", w)
    for e in err:
        print("ERROR", e)
    if err and not args.force:
        sys.exit(1)
    if not (trace / "camera/video.avi").exists():
        os.symlink("../_camera/video.avi", trace / "camera/video.avi")
        print("linked camera/video.avi -> ../_camera/video.avi")
    if args.check_only:
        return
    env = dict(os.environ, IQ1M_DATA=ROOT, IQ1M_STRIDE="1", JAXTYPING_DISABLE="1")
    steps = [
        ["bev/export_lidar_bev.py", "--variant", "clean", "--traces", trace_name, "--workers", str(args.jobs)],
        ["camnet/extract_frames.py", "--kind", "cyl", "--traces", trace_name],
        ["bev/grt_to_bev.py", "--variant", "clean", "--traces", trace_name, "--device", args.device],
        ["eval/radar_threshold.py", "export", "--trace", trace_name],
        ["camnet/predict.py", "--traces", trace_name, "--variants", "clean", "--device", args.device],
        ["bev/lidar_observability.py", "--trace", trace_name, "--variants", "clean", "--prefix", "g_",
         "--jobs", str(args.jobs)],
        ["bev/camera_quality.py", "--traces", trace_name, "--variants", "clean"],
    ]
    for s in steps:
        print("+", " ".join(s), flush=True)
        subprocess.run([PY, *s], cwd=REPO, env=env, check=True)
    print(f"done: caches for {trace_name} under {ROOT}/cache; next: fusion/train.py --folds "
          "configs/fusion/folds_realworld.yaml --fold <capture> --predict-only --resume (see that file)")


if __name__ == "__main__":
    main()
