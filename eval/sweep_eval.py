"""Score every BEV cache variant of one trace (degradation sweep).

  python eval/sweep_eval.py single --trace outdoor/fifth      Chamfer of R / L / C, every variant
  python eval/sweep_eval.py boxes  --trace outdoor/fifth      object recall vs the LiDAR-detector
                                                               pseudo-GT, single sensors + fusion
Chamfer: eval/chamfer_eval.py (same FOV mask, configs/fov.yaml). Results are merged into
<data root>/results/sweep/{single,boxes}_<trace>.json; variants already in the file are skipped.
"""
import argparse
import fcntl
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

SENSORS = {"R": "radar_bev", "L": "lidar_bev", "C": "camera_bev"}


def cmd_single(args) -> None:
    from eval.chamfer_eval import Source, chamfer, fov_mask, summary
    fov = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    mask = fov_mask(fov["az_min"], fov["az_max"])
    out = DATA / "results/sweep" / f"single_{args.trace.replace('/', '_')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.load(open(out)) if out.exists() else {}
    rr = json.load(open(DATA / "iq1m" / args.trace / "radar/radar.json"))["range_resolution"]
    gt = Source(f"bev:{DATA / 'cache/lidar_bev/clean'}", args.trace)
    for s, folder in SENSORS.items():
        for d in sorted((DATA / "cache" / folder).iterdir()):
            key = f"{s}/{d.name}"
            if key in res or not (d / args.trace / "ts.npy").exists():
                continue
            pred = Source(f"bev:{d}", args.trace)
            if not np.array_equal(pred.ts, gt.ts):
                print("skip (not aligned):", key)
                continue
            bins = chamfer(pred, gt, mask, args.device, 64)
            sdir = DATA / "results/chamfer" / f"{s}_{d.name}_fov56" / args.trace
            sdir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(sdir / "metrics.npz", chamfer_bins=bins, chamfer_m=bins * rr, ts=gt.ts)
            res[key] = summary(bins, rr) | {"p90_m": float(np.percentile(bins, 90) * rr)}
            json.dump(res, open(out, "w"), indent=2)
            print(f"{key:24s} mean {res[key]['mean_m']:.3f} m  median {res[key]['median_m']:.3f} m", flush=True)


def cmd_boxes(args) -> None:
    # class-aware students (detect/camera_labels.py) go to their own file, keyed <student>@<classifier>
    by_size = args.classifier == ["size"]
    out = DATA / "results/sweep" / f"boxes_{args.trace.replace('/', '_')}{'' if by_size else '_class'}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.load(open(out)) if out.exists() else {}
    students = {}
    for s, folder in SENSORS.items():
        for d in sorted((DATA / "cache" / folder).iterdir()):
            if (d / args.trace / "ts.npy").exists():
                students[f"{s}/{d.name}"] = f"{folder}/{d.name}"
    fdir = DATA / "cache/fusion_bev" / args.run
    if fdir.exists():
        for scen in sorted(fdir.iterdir()):
            for mode in sorted(scen.iterdir()):
                if (mode / args.trace / "ts.npy").exists():
                    students[f"F:{args.run}/{scen.name}/{mode.name}"] = f"fusion_bev/{args.run}/{scen.name}/{mode.name}"
    salvage = out.with_suffix(".salvage.json")  # results rescued by hand on 2026-10-02, if any
    if salvage.exists() and by_size:
        res = json.load(open(salvage)) | res
    if args.only:
        students = {k: v for k, v in students.items() if re.search(args.only, k)}
    done = (lambda k: k in res) if by_size else (lambda k: all(f"{k}@{c}" in res for c in args.classifier))
    todo = {k: v for k, v in students.items() if not done(k)}
    names = list(todo)
    n = args.chunk

    def score_chunk(c0: int) -> Path:  # a dozen students per process (teacher is loaded once each)
        chunk = names[c0:c0 + n]
        # run and pid in the name: two `boxes` jobs for different runs share `out` and once
        # overwrote each other's part files (2026-10-02)
        tmp = out.with_suffix(f".part{c0}.{args.run}.{os.getpid()}.json")
        cmd = [sys.executable, str(REPO / "detect/occ_to_boxes.py"), "--trace", args.trace, "--det", args.det,
               "--out", str(tmp), "--classifier", *args.classifier,
               "--student", *[f"{k.replace('/', '|')}={todo[k]}" for k in chunk]]
        subprocess.run(cmd, check=True)
        return tmp

    def merge(new: dict) -> None:  # `out` is shared by every run: re-read it under a lock, then write
        with open(out.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            cur = json.load(open(out)) if out.exists() else {}
            json.dump(cur | new, open(out.with_suffix(".tmp"), "w"), indent=2)
            os.replace(out.with_suffix(".tmp"), out)

    merge({k: v for k, v in res.items() if k.split("@")[0] in students or k == "_teacher"})
    # occ_to_boxes.py is single-threaded and 1-3 h per chunk: run `--jobs` chunks at once
    # (~1.2 GB RSS each) and merge each one as soon as it is finished.
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for fut in as_completed([pool.submit(score_chunk, c0) for c0 in range(0, len(names), n)]):
            tmp = fut.result()
            part = json.load(open(tmp))
            new = {k.replace("|", "/"): v for k, v in part["students"].items()}
            new["_teacher"] = part["teacher"] | {"frames": part["frames"], "det": args.det}
            merge(new)
            tmp.unlink()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=["single", "boxes"])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--run", default="sweep_v1")
    p.add_argument("--det", default="voxelnext_nusc_full")
    p.add_argument("--jobs", type=int, default=6, help="boxes: chunks scored in parallel")
    p.add_argument("--chunk", type=int, default=12, help="boxes: students per process")
    p.add_argument("--only", help="boxes: regex, score only the students whose key matches")
    p.add_argument("--classifier", nargs="+", default=["size"],
                   help="boxes: cluster classes by footprint size (default) and / or the camera's 2D labels")
    args = p.parse_args()
    {"single": cmd_single, "boxes": cmd_boxes}[args.what](args)


if __name__ == "__main__":
    main()
