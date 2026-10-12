"""Score the static-scene passes of a capture against ONE GT built from its clean tripod pass (P0.8, 10/07).

  python realworld/score_static.py --clean rigday1_clean --traces rigday1_fog1 rigday1_fog2 rigday1_radome
In a fog / smoke / radome pass the capture's own LiDAR is degraded, so it cannot be the GT. The scene is static, so
GT = cells occupied in >= --majority of the clean pass's LiDAR frames (GRT's BEV export, lidar_bev/clean). For every
pass this script
  1. keeps the measured LiDAR BEV as lidar_bev/measured/<trace> (moved once) and writes the static GT, broadcast to
     the pass's own rows (same ts / lidar_ts), as lidar_bev/clean/<trace>: the GT cache every tool reads, so
     fusion/train.py --predict-only (configs/fusion/folds_realworld.yaml) scores the heads against the static GT
     with no code change, while their LiDAR input stays the measured, degraded scan (lidar_bev/g_clean);
  2. scores the single-sensor caches (--sources) with eval.chamfer_eval.chamfer (nrdk PolarChamfer2D, FOV of
     configs/fov.yaml) and writes results/chamfer/static_<source>/<trace>/metrics.npz (chamfer_bins, chamfer_m, ts),
     the layout eval/bootstrap_ci.py and the reports read.
Caches / results under IQ1M_DATA (default data_s4). Night / moving routes are scored normally (own LiDAR = GT).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from eval.chamfer_eval import Source, chamfer, fov_mask, summary  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

SOURCES = ["lidar_bev/measured", "lidar_bev/g_clean", "radar_bev/clean", "radar_bev/t_clean", "camera_bev/tc_clean"]


class StaticGT:
    """Source-like reader: the same GT map for every row."""

    def __init__(self, occ: np.ndarray, ts: np.ndarray) -> None:
        self.occ, self.ts = occ, ts

    def read(self, start: int, n: int) -> np.ndarray:
        return np.repeat(self.occ[None], min(n, len(self.ts) - start), axis=0)


def static_gt(cache: Path, clean: str, majority: float) -> np.ndarray:
    d = cache / "lidar_bev/measured" / clean
    d = d if d.exists() else cache / "lidar_bev/clean" / clean
    occ = np.load(d / "occ.npy", mmap_mode="r")
    frac = np.zeros((occ.shape[1], 256))
    for i in range(0, len(occ), 256):
        frac += np.unpackbits(np.asarray(occ[i:i + 256]), axis=-1, count=256).sum(0)
    return frac / len(occ) >= majority


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clean", required=True, help="capture name of the clean tripod pass (realworld/<name>)")
    p.add_argument("--traces", nargs="+", required=True, help="capture names of the passes to score")
    p.add_argument("--sources", nargs="+", default=SOURCES)
    p.add_argument("--majority", type=float, default=0.5)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    cache = DATA / "cache"
    fov = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    mask = fov_mask(fov["az_min"], fov["az_max"])
    gt = static_gt(cache, f"realworld/{args.clean}", args.majority)
    print(f"static GT from realworld/{args.clean}: {int(gt.sum())} cells, {int(gt[mask].sum())} in the FOV")
    if gt[mask].sum() < 50:  # every score would be the empty-map value (64 bins)
        print("WARNING: static GT nearly empty: was the clean pass static (tripod)? lower --majority?")
    rows = []
    for name in args.traces:
        t = f"realworld/{name}"
        clean_dir, meas = cache / "lidar_bev/clean" / t, cache / "lidar_bev/measured" / t
        if not meas.exists():
            meas.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(clean_dir, meas)
        ts = np.load(meas / "ts.npy")
        clean_dir.mkdir(parents=True, exist_ok=True)
        np.save(clean_dir / "occ.npy", np.repeat(np.packbits(gt, axis=-1)[None], len(ts), axis=0))
        shutil.copy(meas / "ts.npy", clean_dir / "ts.npy")
        if (meas / "lidar_ts.npy").exists():
            shutil.copy(meas / "lidar_ts.npy", clean_dir / "lidar_ts.npy")
        json.dump({"variant": "clean", "static_gt_from": f"realworld/{args.clean}", "majority": args.majority,
                   "measured_lidar": str(meas), "frames": len(ts)}, open(clean_dir / "meta.json", "w"), indent=2)
        res = json.load(open(DATA / "iq1m" / t / "radar/radar.json"))["range_resolution"]
        for s in args.sources:
            if not (cache / s / t / "occ.npy").exists():
                rows.append(f"| {name} | `{s}` | missing | | |")
                continue
            pred = Source(f"bev:{cache / s}", t)
            assert np.array_equal(pred.ts, ts), f"{s}/{t}: rows not aligned with the LiDAR GT rows"
            bins = chamfer(pred, StaticGT(gt, ts), mask, args.device, 64)
            out = DATA / "results/chamfer" / f"static_{s.replace('/', '_')}" / t
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / "metrics.npz", chamfer_bins=bins, chamfer_m=bins * res, ts=ts)
            r = summary(bins, res)
            rows.append(f"| {name} | `{s}` | {r['frames']} | {r['mean_m']:.3f} | {r['median_m']:.3f} |")
    table = ["| pass | source | frames | Chamfer mean (m) | median (m) |", "|---|---|---|---|---|", *rows]
    path = DATA / "results/sweep" / f"static_{args.clean}.md"
    path.write_text(f"# Static scene vs the clean pass `{args.clean}` (majority {args.majority})\n\n" + "\n".join(table) + "\n")
    print("\n".join(table))
    print("->", path)


if __name__ == "__main__":
    main()
