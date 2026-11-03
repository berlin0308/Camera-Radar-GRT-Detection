"""BEV Chamfer eval for any modality on GRT's polar grid, with an optional azimuth FOV mask.

Metric = nrdk `PolarChamfer2D` (pinned @682b4fb; mean of the two directed means, grid units,
`on_empty=64`), exactly as GRT's `occ2d` objective computes it. Columns outside the FOV are
cleared in both prediction and GT before the metric. Reported in range bins and metres
(bin = the trace's radar range resolution), mean and median.

Prediction sources:
  grt:<dir>  GRT `evaluate.py` output (`<dir>/<trace>/bev`, uint8 sigmoid*255; occupied = >= 128,
             i.e. logit > 0 as in GRT's metric)
  bev:<dir>  packed BEV cache from `bev/export_lidar_bev.py` (`<dir>/<trace>/occ.npy`)

Usage:
  python eval/chamfer_eval.py --name R_clean_fullfov --pred grt:data/results/grt_eval/occ2d \
      --traces outdoor/fifth outdoor/shadyside.central outdoor/shadyside.west
  python eval/chamfer_eval.py --name R_clean_fov --pred grt:... --az-min -42 --az-max 42 --traces ...
"""

import sys
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from roverd.sensors import DynamicSensor

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.polar_chamfer import PolarChamfer2D  # noqa: E402  (nrdk's metric, chunked: same values, no OOM)
from iq1m_paths import DATA  # noqa: E402  (IQ1M_DATA selects the data root)
N_AZ, N_RNG = 1024, 256


class Source:
    """Chunked reader over one trace: `.ts` [N] and `.read(start, n)` -> bool [n, 1024, 256]."""

    def __init__(self, spec: str, trace: str) -> None:
        kind, root = spec.split(":", 1) if ":" in spec else ("bev", spec)
        d = Path(root) / trace
        self.kind = kind
        if kind == "grt":
            s = DynamicSensor(str(d))
            self.channel = s.channels["bev"]
            self.ts = np.asarray(s.channels["ts"].read(), dtype=np.float64).reshape(-1)
        elif kind == "bev":
            self.packed = np.load(d / "occ.npy", mmap_mode="r")
            self.ts = np.load(d / "ts.npy")
        else:
            raise ValueError(f"unknown source {spec!r}")

    def read(self, start: int, n: int) -> np.ndarray:
        if self.kind == "grt":
            return self.channel.read(start, samples=n)[:, 0] >= 128
        chunk = np.asarray(self.packed[start:start + n])
        return np.unpackbits(chunk, axis=-1, count=N_RNG).astype(bool)


def fov_mask(az_min: float, az_max: float) -> np.ndarray:
    az = np.linspace(-90.0, 90.0, N_AZ)
    return (az >= az_min) & (az <= az_max)


def chamfer(pred: Source, gt: Source, mask: np.ndarray, device: str,
            batch: int) -> np.ndarray:
    metric = PolarChamfer2D(mode="chamfer")
    out = []
    for i in range(0, len(gt.ts), batch):
        n = min(batch, len(gt.ts) - i)
        p, g = pred.read(i, n), gt.read(i, n)
        p[:, ~mask] = False
        g[:, ~mask] = False
        out.append(metric(torch.from_numpy(p).to(device),
                          torch.from_numpy(g).to(device)).cpu().numpy())
    return np.concatenate(out)


def summary(bins: np.ndarray, res: float) -> dict:
    return {
        "frames": int(len(bins)),
        "mean_bins": float(bins.mean()), "median_bins": float(np.median(bins)),
        "mean_m": float(bins.mean() * res), "median_m": float(np.median(bins) * res),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", required=True, help="output folder, e.g. R_clean_fov")
    p.add_argument("--pred", required=True, help="grt:<dir> or bev:<dir>")
    p.add_argument("--gt", default="bev:" + str(DATA / "cache/lidar_bev/clean"))
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--az-min", type=float, default=-90.0, help="FOV, degrees")
    p.add_argument("--az-max", type=float, default=90.0)
    p.add_argument("--data-root", default=str(DATA / "iq1m"))
    p.add_argument("--out", default=str(DATA / "results/chamfer"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--rows", help="summarise GT rows A:B only (half-open; metrics.npz stays full length). "
                   "Rows outside a partial cache are scored as empty (on_empty), so slice them off here")
    args = p.parse_args()
    sel = slice(*map(int, args.rows.split(":"))) if args.rows else slice(None)

    mask = fov_mask(args.az_min, args.az_max)
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    per_trace, pooled_m = {}, []
    for trace in args.traces:
        pred, gt = Source(args.pred, trace), Source(args.gt, trace)
        if not np.array_equal(pred.ts, gt.ts):
            raise ValueError(f"{trace}: prediction / GT frames are not aligned")
        bins = chamfer(pred, gt, mask, args.device, args.batch)
        res = json.load(open(Path(args.data_root) / trace / "radar/radar.json"))["range_resolution"]
        out = Path(args.out) / args.name / trace
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "metrics.npz", chamfer_bins=bins, chamfer_m=bins * res, ts=gt.ts)
        per_trace[trace] = summary(bins[sel], res) | {"range_resolution": res}
        pooled_m.append((bins * res)[sel])
        print(trace, json.dumps(per_trace[trace]))

    pooled = np.concatenate(pooled_m)
    result = {
        "name": args.name, "pred": args.pred, "gt": args.gt,
        "fov_deg": [args.az_min, args.az_max], "fov_columns": int(mask.sum()),
        "rows": args.rows, "commit": commit, "traces": per_trace,
        "pooled": {"frames": int(len(pooled)), "mean_m": float(pooled.mean()),
                   "median_m": float(np.median(pooled))},
    }
    (Path(args.out) / args.name).mkdir(parents=True, exist_ok=True)
    json.dump(result, open(Path(args.out) / args.name / "summary.json", "w"), indent=2)
    print("POOLED", json.dumps(result["pooled"]))


if __name__ == "__main__":
    main()
