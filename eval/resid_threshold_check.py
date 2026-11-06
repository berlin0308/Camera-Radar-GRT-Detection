"""Validation-only diagnosis for a residual gated run (10/06): global threshold vs a weight-aware threshold that keeps the
"keep radar" fallback at radar's own threshold:  occupied <=> fused > t * (1 - w_keep).

  python eval/resid_threshold_check.py --run avail_resid_g1 --config configs/fusion/avail_resid_g.yaml
Defaults = the 10/06 call (run avail_resid_v1, config avail_resid.yaml = f_ caches); the config must match the run's
LiDAR caches (g1 -> avail_resid_g.yaml), otherwise the check silently scores the wrong inputs."""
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

from fusion.dataset import FusionEvalSet, Item, TraceCache, available_scenarios, fov_columns, split_train_val  # noqa: E402
from fusion.model import build  # noqa: E402
from fusion.train import gpu_input  # noqa: E402
from fusion.dev_split import dev_train_traces  # noqa: E402
from iq1m_paths import CACHE, DATA  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--run", default="avail_resid_v1")
ap.add_argument("--config", default=str(REPO / "configs/fusion/avail_resid.yaml"))
ap.add_argument("--fold", default="fifth")
ap.add_argument("--device", default="cuda:0")
args = ap.parse_args()
run = args.run
cfg = yaml.safe_load(open(args.config))
folds = yaml.safe_load(open(REPO / "configs/fusion/folds_s4.yaml"))
fov_cfg = yaml.safe_load(open(REPO / "configs/fov.yaml"))
fov = fov_columns(fov_cfg["az_min"], fov_cfg["az_max"])
train_traces = dev_train_traces(folds["locations"], args.fold)   # protocol v3.1: no final-fold trace
caches = {t: TraceCache(CACHE, t) for t in train_traces}
scenarios = available_scenarios(caches, cfg["scenarios"], cfg.get("inputs", "availability"))
res = {t: json.load(open(DATA / "iq1m" / t / "radar/radar.json"))["range_resolution"] for t in train_traces}
val = []
for t in train_traces:
    _, va = split_train_val(caches[t], folds["train_stride"], folds["val_fraction"], folds["val_gap_s"])
    val += [Item(t, i) for i in va]
val = val[::max(1, len(val) // 500)][:500]
rr = torch.tensor([res[it.trace] for it in val])
dev = torch.device(args.device)
model = build(cfg["model"], cfg.get("inputs", "availability")).to(dev)
model.load_state_dict(torch.load(DATA / "results/fusion" / run / f"fold_{args.fold}/best.pt", map_location=dev))
model.eval()
metric = PolarChamfer2D(mode="chamfer")
fov_t = torch.from_numpy(fov).to(dev)
T = [0, -1, -2, -3, -4, -5]
modes = {"CR": frozenset(["lidar"]), "CLR": frozenset(), "R": frozenset(["lidar", "camera"])}
scens = ["clean", "night_s3", "rain_s3", "snow_s3", "smoke_s2", "smoke_s3", "mud_s2", "lsector_s3"]
out = {}
for scen in scens:
    for mode, drop in modes.items():
        g_bins = {t: [] for t in T}
        w_bins = {t: [] for t in T}
        keep = []
        with torch.no_grad():
            for x, y, _ in DataLoader(FusionEvalSet(caches, val, scenarios[scen], fov, drop, cfg.get("inputs", "availability")), batch_size=32, num_workers=4):
                xg = gpu_input(x, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    fused = model(xg).float()
                wk = model.last_w4[:, 3].float()
                g = y.to(dev) & fov_t[None, :, None]
                keep.append(float(wk[:, fov_t].mean()))
                for t in T:
                    g_bins[t].append(metric((fused > t) & fov_t[None, :, None], g).cpu())
                    w_bins[t].append(metric((fused > t * (1 - wk)) & fov_t[None, :, None], g).cpu())
        f = lambda b: float((torch.cat(b) * rr[:len(torch.cat(b))]).mean())  # noqa: E731
        out[(scen, mode)] = ({t: f(g_bins[t]) for t in T}, {t: f(w_bins[t]) for t in T}, float(np.mean(keep)))
        G, W, k = out[(scen, mode)]
        print(f"{scen:11s} {mode:3s} keep {k:.2f} | global " + " ".join(f"{t}:{G[t]:.3f}" for t in T)
              + " | weight-aware " + " ".join(f"{t}:{W[t]:.3f}" for t in T), flush=True)
for mode in modes:
    G = {t: np.mean([out[(s, mode)][0][t] for s in scens]) for t in T}
    W = {t: np.mean([out[(s, mode)][1][t] for s in scens]) for t in T}
    tg, tw = min(G, key=G.get), min(W, key=W.get)
    print(f"{mode}: global best t={tg} mean {G[tg]:.3f} | weight-aware best t={tw} mean {W[tw]:.3f}")
    for s in scens:
        print(f"   {s:11s} global {out[(s, mode)][0][tg]:.3f}  weight-aware {out[(s, mode)][1][tw]:.3f}")
