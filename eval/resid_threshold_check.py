"""Validation-only diagnosis for a residual gated run (10/06): global threshold vs a weight-aware threshold that keeps the
"keep radar" fallback at radar's own threshold:  occupied <=> fused > t * (1 - w_keep)."""
import json
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

REPO = "/home/nas/Personal/Berlin/MSCV-Capstone"
sys.path.insert(0, REPO)
from nrdk.metrics import PolarChamfer2D  # noqa: E402

from fusion.dataset import FusionEvalSet, Item, TraceCache, available_scenarios, fov_columns, split_train_val  # noqa: E402
from fusion.model import build  # noqa: E402
from fusion.train import gpu_input  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

run = sys.argv[1] if len(sys.argv) > 1 else "avail_resid_v1"
cfg = yaml.safe_load(open(f"{REPO}/configs/fusion/avail_resid.yaml"))
folds = yaml.safe_load(open(f"{REPO}/configs/fusion/folds_s4.yaml"))
fov_cfg = yaml.safe_load(open(f"{REPO}/configs/fov.yaml"))
fov = fov_columns(fov_cfg["az_min"], fov_cfg["az_max"])
train_traces = [t for loc, ts in folds["locations"].items() if loc != "fifth" for t in ts]
caches = {t: TraceCache(DATA / "cache", t) for t in train_traces}
scenarios = available_scenarios(caches, cfg["scenarios"], "availability")
res = {t: json.load(open(DATA / "iq1m" / t / "radar/radar.json"))["range_resolution"] for t in train_traces}
val = []
for t in train_traces:
    _, va = split_train_val(caches[t], folds["train_stride"], folds["val_fraction"], folds["val_gap_s"])
    val += [Item(t, i) for i in va]
val = val[::max(1, len(val) // 500)][:500]
rr = torch.tensor([res[it.trace] for it in val])
dev = torch.device("cuda:0")
model = build(cfg["model"], "availability").to(dev)
model.load_state_dict(torch.load(DATA / "results/fusion" / run / "fold_fifth/best.pt", map_location=dev))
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
            for x, y, _ in DataLoader(FusionEvalSet(caches, val, scenarios[scen], fov, drop, "availability"), batch_size=32, num_workers=4):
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
