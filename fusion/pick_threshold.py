"""Validation sweep of the fusion head's decision threshold, per prediction mode.

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 python fusion/pick_threshold.py \
      --run sweep_tc_v1 --fold fifth --config configs/fusion/sweep_tc.yaml --folds configs/fusion/folds_s4.yaml

Why: the heads are trained with GRT's occ2d objective (positive weight 1) and predicted at logit > 0,
which under-predicts when LiDAR is absent (the same objective made the camera model collapse; camnet's
threshold is chosen by validation Chamfer). This scores the *validation* frames of the training traces
(never the held-out location) at several thresholds for every mode (CLR, CR, LR, CL, R) and scenario,
and writes <run dir>/threshold_val.json. Choosing a threshold here is a hyper-parameter decision on
validation data; the held-out location is only predicted afterwards (fusion/train.py --threshold).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval.polar_chamfer import PolarChamfer2D  # noqa: E402  (nrdk's metric, chunked: same values, no OOM)

from fusion.dataset import (  # noqa: E402
    FusionEvalSet, Item, TraceCache, available_scenarios, fov_columns, split_train_val)
from fusion.model import GatedFusion, build  # noqa: E402
from fusion.train import gpu_input, mode_name  # noqa: E402
from fusion.dev_split import dev_train_traces  # noqa: E402
from iq1m_paths import CACHE, DATA  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--fold", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--folds", default=str(REPO / "configs/fusion/folds_s4.yaml"))
    p.add_argument("--fov", default=str(REPO / "configs/fov.yaml"))
    p.add_argument("--scenarios", nargs="+", help="default: every training scenario of the config")
    p.add_argument("--thresholds", type=float, nargs="+", default=[0, -1, -2, -3, -4, -5, -6])
    p.add_argument("--val-frames", type=int, default=1000)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--write", action="store_true", help="write <run dir>/thresholds.json (used by predict)")
    p.add_argument("--dead-m", type=float, default=3.0, help="ignore scenario rows whose best Chamfer is above this")
    p.add_argument("--shared", action="store_true", help="one threshold for every mode (D*-v2: a decision on belief must not depend on which sensors happen to be present)")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    folds = yaml.safe_load(open(args.folds))
    fov_cfg = yaml.safe_load(open(args.fov))
    fov = fov_columns(fov_cfg["az_min"], fov_cfg["az_max"])
    device = torch.device(args.device)
    cache_root = Path(cfg["cache"]) if cfg.get("cache") else CACHE

    train_traces = dev_train_traces(folds["locations"], args.fold)   # protocol v3.1: no final-fold trace
    caches = {t: TraceCache(cache_root, t) for t in train_traces}
    inputs = cfg.get("inputs", "base")
    scenarios = available_scenarios(caches, cfg["scenarios"], inputs)
    if args.scenarios:
        scenarios = {k: v for k, v in scenarios.items() if k in args.scenarios}
    drops = [frozenset(d) for d in cfg.get("predict_drops", [[], ["lidar"]])]
    res = {t: json.load(open(DATA / "iq1m" / t / "radar/radar.json"))["range_resolution"] for t in train_traces}

    val_items = []
    for t in train_traces:  # same split as fusion/train.py
        _, va = split_train_val(caches[t], folds["train_stride"], folds["val_fraction"], folds["val_gap_s"])
        val_items += [Item(t, i) for i in va]
    val_items = val_items[::max(1, len(val_items) // args.val_frames)][:args.val_frames]
    res_per_item = torch.tensor([res[it.trace] for it in val_items])

    run_dir = DATA / "results/fusion" / args.run / f"fold_{args.fold}"
    model = build(cfg["model"], inputs).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.eval()
    if (run_dir / "mask.json").exists() and isinstance(model, GatedFusion):
        model.mask = json.load(open(run_dir / "mask.json"))  # thresholds are chosen with the mask active
        print("availability mask:", model.mask)
    gated = isinstance(model, GatedFusion)
    metric = PolarChamfer2D(mode="chamfer")
    fov_t = torch.from_numpy(fov).to(device)

    out = {"thresholds": args.thresholds, "val_frames": len(val_items), "scenarios": {}}
    print(f"{args.run}: {len(val_items)} validation frames from {len(train_traces)} training traces")
    for scen, spec in scenarios.items():
        modes = {}
        for drop in drops:
            modes.setdefault(mode_name(spec, drop), drop)
        out["scenarios"][scen] = {}
        for mode, drop in modes.items():
            if not mode:
                continue
            dl = DataLoader(FusionEvalSet(caches, val_items, spec, fov, drop, inputs), batch_size=32, num_workers=4)
            bins = {thr: [] for thr in args.thresholds}
            with torch.no_grad():
                for x, y, _ in dl:
                    xg = gpu_input(x, device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model.parts(xg)[0] if gated else model(xg)
                    logits = logits.float()
                    g = y.to(device) & fov_t[None, :, None]
                    for thr in args.thresholds:
                        pr = (logits > thr) & fov_t[None, :, None]
                        bins[thr].append(metric(pr, g).cpu())
            row = {}
            for thr in args.thresholds:
                b = torch.cat(bins[thr]) * res_per_item[:len(torch.cat(bins[thr]))]
                row[str(thr)] = {"mean_m": float(b.mean()), "median_m": float(b.median())}
            out["scenarios"][scen][mode] = row
            best = min(row, key=lambda k: row[k]["mean_m"])
            print(f"VAL {scen:12s} {mode:4s} " + "  ".join(f"{thr:>4g}: {row[str(thr)]['mean_m']:.3f}"
                                                     for thr in args.thresholds) + f"   best {best}", flush=True)
    # one threshold per mode for every condition (the weather is unknown at inference): the argmin
    # of the mean validation Chamfer over the scanned scenarios, leaving out rows where the input
    # is dead (best Chamfer > `dead_m`, e.g. radar-only under mud S3): their value is noise and
    # would pick the threshold for the sensors that still work. Same rule in eval/radar_threshold.py.
    chosen = {}
    for mode in {m for s in out["scenarios"].values() for m in s}:
        rows = [s[mode] for s in out["scenarios"].values() if mode in s]
        rows = [r for r in rows if min(v["mean_m"] for v in r.values()) <= args.dead_m] or rows
        means = {thr: float(np.mean([r[str(thr)]["mean_m"] for r in rows])) for thr in args.thresholds}
        chosen[mode] = min(means, key=means.get)
        print(f"{mode:4s} mean over {len(rows)} scenarios: " + "  ".join(f"{t:>4g}: {v:.3f}" for t, v in means.items())
              + f"  -> {chosen[mode]}")
    if args.shared:
        rows = [s[m] for s in out["scenarios"].values() for m in s]
        rows = [r for r in rows if min(v["mean_m"] for v in r.values()) <= args.dead_m] or rows
        means = {thr: float(np.mean([r[str(thr)]["mean_m"] for r in rows])) for thr in args.thresholds}
        shared = min(means, key=means.get)
        print(f"shared over {len(rows)} (scenario, mode) rows: " + "  ".join(f"{t:>4g}: {v:.3f}" for t, v in means.items())
              + f"  -> {shared}")
        chosen = {m: shared for m in chosen}
    out["chosen"] = chosen
    json.dump(out, open(run_dir / "threshold_val.json", "w"), indent=1)
    if args.write:
        json.dump(chosen, open(run_dir / "thresholds.json", "w"), indent=1)
        print("wrote", run_dir / "thresholds.json")
    print("->", run_dir / "threshold_val.json")


if __name__ == "__main__":
    main()
