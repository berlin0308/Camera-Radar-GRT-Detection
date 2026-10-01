"""Score every BEV cache variant of one trace (degradation sweep).

  python eval/sweep_eval.py single --trace outdoor/fifth      Chamfer of R / L / C, every variant
  python eval/sweep_eval.py boxes  --trace outdoor/fifth      object recall vs the LiDAR-detector
                                                               pseudo-GT, single sensors + fusion
Chamfer: eval/chamfer_eval.py (same FOV mask, configs/fov.yaml). Results are merged into
<data root>/results/sweep/{single,boxes}_<trace>.json; variants already in the file are skipped.
"""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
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
    out = DATA / "results/sweep" / f"boxes_{args.trace.replace('/', '_')}.json"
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
    todo = {k: v for k, v in students.items() if k not in res}
    names = list(todo)

    def score_chunk(c0: int) -> Path:  # a dozen students per process (teacher is loaded once each)
        chunk = names[c0:c0 + 12]
        tmp = out.with_suffix(f".part{c0}.json")
        cmd = [sys.executable, str(REPO / "detect/occ_to_boxes.py"), "--trace", args.trace, "--det", args.det,
               "--out", str(tmp), "--student", *[f"{k.replace('/', '|')}={todo[k]}" for k in chunk]]
        subprocess.run(cmd, check=True)
        return tmp

    # occ_to_boxes.py is single-threaded and ~1 h per chunk: run `--jobs` chunks at once
    # (~1.2 GB RSS each); only this thread merges and writes `out`, after every finished chunk.
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for tmp in pool.map(score_chunk, range(0, len(names), 12)):
            part = json.load(open(tmp))
            for k, v in part["students"].items():
                res[k.replace("|", "/")] = v
            res["_teacher"] = part["teacher"] | {"frames": part["frames"], "det": args.det}
            json.dump(res, open(out, "w"), indent=2)
            tmp.unlink()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=["single", "boxes"])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--run", default="sweep_v1")
    p.add_argument("--det", default="voxelnext_nusc_full")
    p.add_argument("--jobs", type=int, default=6, help="boxes: chunks scored in parallel")
    args = p.parse_args()
    {"single": cmd_single, "boxes": cmd_boxes}[args.what](args)


if __name__ == "__main__":
    main()
