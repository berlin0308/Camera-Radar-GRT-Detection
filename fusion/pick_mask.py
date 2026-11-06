"""Validation sweep of the hard availability mask of the gated head (2026-10-04).

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 python fusion/pick_mask.py \
      --run avail_gated_v1m --fold fifth --config configs/fusion/avail_gated.yaml --write

The learned gate lowers a failed sensor's weight but does not reach 0 beyond the trained severities
(docs/experiments.md 10/04), and a confidently empty expert with 0.3 of the weight cancels the others.
The mask sets the weight to exactly 0 where the measurement says the sensor cannot see:
  LiDAR  : cells beyond the column's `reach` (+ margin) while its ground beams are gone (ground_ok < floor)
  camera : columns darker than a brightness floor
Soft variant (2026-10-05, `--gate-below`): mark the expert absent only where the gate's own weight for it
is already below a level, so cells the gate trusts (mild failures) keep the expert.
Thresholds are chosen on the validation frames of the training traces (never the held-out location):
LiDAR floor / margin by the mean C+L+R Chamfer over `--lidar-scenarios`, the camera floor by the mean
C+R Chamfer over `--camera-scenarios`, at the run's current decision thresholds. Writes mask.json (used by
fusion/train.py predict and fusion/pick_threshold.py).
"""
import argparse
import itertools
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

from fusion.dataset import FusionEvalSet, Item, TraceCache, available_scenarios, fov_columns, split_train_val  # noqa: E402
from fusion.model import GatedFusion, build  # noqa: E402
from fusion.train import gpu_input  # noqa: E402
from fusion.dev_split import dev_train_traces  # noqa: E402
from iq1m_paths import DATA  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--fold", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--folds", default=str(REPO / "configs/fusion/folds_s4.yaml"))
    p.add_argument("--fov", default=str(REPO / "configs/fov.yaml"))
    p.add_argument("--lidar-scenarios", nargs="+", default=["clean", "smoke_s3", "lsector_s3", "mud_s2"])
    p.add_argument("--camera-scenarios", nargs="+", default=["clean", "night_s2", "night_s3"])
    p.add_argument("--ground-floors", type=float, nargs="+", default=[0.0, 0.3, 0.5, 0.7])
    p.add_argument("--reach-margins", type=float, nargs="+", default=[0.0, 1.0, 3.0])
    p.add_argument("--brightness-floors", type=float, nargs="+", default=[0.0, 0.15, 0.2, 0.25])
    p.add_argument("--gate-below", type=float, nargs="+", default=[1.0],
                   help="soft mask: only where the gate's own weight is below this (1.0 = hard mask)")
    p.add_argument("--val-frames", type=int, default=500)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    folds = yaml.safe_load(open(args.folds))
    fov_cfg = yaml.safe_load(open(args.fov))
    fov = fov_columns(fov_cfg["az_min"], fov_cfg["az_max"])
    device = torch.device(args.device)
    inputs = cfg.get("inputs", "base")
    assert inputs == "availability"
    train_traces = dev_train_traces(folds["locations"], args.fold)   # protocol v3.1: no final-fold trace
    caches = {t: TraceCache(DATA / "cache", t) for t in train_traces}
    scenarios = available_scenarios(caches, cfg["scenarios"], inputs)
    res = {t: json.load(open(DATA / "iq1m" / t / "radar/radar.json"))["range_resolution"] for t in train_traces}
    val_items = []
    for t in train_traces:
        _, va = split_train_val(caches[t], folds["train_stride"], folds["val_fraction"], folds["val_gap_s"])
        val_items += [Item(t, i) for i in va]
    val_items = val_items[::max(1, len(val_items) // args.val_frames)][:args.val_frames]
    rr = torch.tensor([res[it.trace] for it in val_items])

    run_dir = DATA / "results/fusion" / args.run / f"fold_{args.fold}"
    model = build(cfg["model"], inputs).to(device)
    assert isinstance(model, GatedFusion)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.eval()
    thr = json.load(open(run_dir / "thresholds.json")) if (run_dir / "thresholds.json").exists() else {}
    metric = PolarChamfer2D(mode="chamfer")
    fov_t = torch.from_numpy(fov).to(device)

    def score(scen: str, drop: frozenset, mode: str, masks: list[dict]) -> list[float]:
        dl = DataLoader(FusionEvalSet(caches, val_items, scenarios[scen], fov, drop, inputs), batch_size=32, num_workers=4)
        bins = [[] for _ in masks]
        with torch.no_grad():
            for x, y, _ in dl:
                xg = gpu_input(x, device)
                g = y.to(device) & fov_t[None, :, None]
                for k, m in enumerate(masks):
                    model.mask = m
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(xg).float()
                    pr = (logits > float(thr.get(mode, 0.0))) & fov_t[None, :, None]
                    bins[k].append(metric(pr, g).cpu())
        return [float((torch.cat(b) * rr[:len(torch.cat(b))]).mean()) for b in bins]

    out = {"val_frames": len(val_items), "thresholds": thr, "lidar": {}, "camera": {}}
    base = {"lidar_ground_floor": 0.0, "lidar_reach_margin_m": 0.0, "camera_brightness_floor": 0.0}
    lidar_masks = [dict(base, lidar_ground_floor=g, lidar_reach_margin_m=m, gate_below=t)
                   for g, m, t in itertools.product(args.ground_floors, args.reach_margins, args.gate_below)]
    label = lambda m: f"g{m['lidar_ground_floor']:.1f}/r{m['lidar_reach_margin_m']:.0f}/t{m['gate_below']:.2f}"  # noqa: E731
    table = {}
    for scen in args.lidar_scenarios:
        if scen not in scenarios:
            continue
        table[scen] = score(scen, frozenset(), "CLR", lidar_masks)
        print(f"VAL {scen:12s} CLR " + "  ".join(f"{label(m)}: {v:.3f}" for m, v in zip(lidar_masks, table[scen])), flush=True)
    mean = np.mean([table[s] for s in table], axis=0)
    best = int(np.argmin(mean))
    out["lidar"] = {"grid": [(m["lidar_ground_floor"], m["lidar_reach_margin_m"], m["gate_below"]) for m in lidar_masks],
                    "per_scenario": table, "mean": mean.tolist(), "chosen": lidar_masks[best]}
    print("LiDAR mask, mean over scenarios: " + "  ".join(f"{label(m)}: {v:.3f}" for m, v in zip(lidar_masks, mean))
          + f"  -> {lidar_masks[best]}")
    cam_masks = [dict(lidar_masks[best], camera_brightness_floor=b) for b in args.brightness_floors]
    table = {}
    for scen in args.camera_scenarios:
        if scen not in scenarios:
            continue
        table[scen] = score(scen, frozenset(["lidar"]), "CR", cam_masks)
        print(f"VAL {scen:12s} CR  " + "  ".join(f"b{m['camera_brightness_floor']:.2f}: {v:.3f}" for m, v in zip(cam_masks, table[scen])), flush=True)
    mean = np.mean([table[s] for s in table], axis=0)
    bestc = int(np.argmin(mean))
    out["camera"] = {"grid": args.brightness_floors, "per_scenario": table, "mean": mean.tolist(), "chosen": cam_masks[bestc]}
    print("camera floor, mean over scenarios: " + "  ".join(f"b{m['camera_brightness_floor']:.2f}: {v:.3f}" for m, v in zip(cam_masks, mean))
          + f"  -> {cam_masks[bestc]['camera_brightness_floor']}")
    json.dump(out, open(run_dir / "mask_val.json", "w"), indent=1)
    if args.write:
        json.dump(cam_masks[bestc], open(run_dir / "mask.json", "w"), indent=1)
        print("wrote", run_dir / "mask.json")


if __name__ == "__main__":
    main()
