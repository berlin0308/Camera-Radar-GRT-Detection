"""GRT radar with a decision threshold chosen on validation data (fair baseline for the fusion heads).

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 python eval/radar_threshold.py pick --fold fifth --device cuda:0
  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 python eval/radar_threshold.py export --trace outdoor/fifth

pick    scores GRT's probability map on the validation frames of the training traces (same split as
        fusion/train.py) at several probability thresholds, for the clean and the trained-on degraded
        radar variants, and writes <root>/results/sweep/radar_threshold.json (argmin of the mean).
export  writes <root>/cache/radar_bev/t_<variant>/<trace>/{occ,ts}.npy for every radar variant of the
        test trace from its prob.npy, so eval/sweep_eval.py single scores them as R/t_<variant>
        (eval/make_tables.py --radar t_). GRT's own choice is prob > 0.5 (logit > 0) = variant <variant>.
Why: the fusion heads' threshold is chosen on validation Chamfer (fusion/pick_threshold.py); the camera
model's too. Comparing them against radar at GRT's fixed logit > 0 would credit the threshold, not the
fusion, to the head.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval.polar_chamfer import PolarChamfer2D  # noqa: E402  (nrdk's metric, chunked: same values, no OOM)

from fusion.dataset import N_RNG, Item, TraceCache, fov_columns, split_train_val  # noqa: E402
from fusion.dev_split import dev_train_traces  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

OUT = DATA / "results/sweep/radar_threshold.json"


def cmd_pick(args) -> None:
    folds = yaml.safe_load(open(args.folds))
    fov_cfg = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    fov = torch.from_numpy(fov_columns(fov_cfg["az_min"], fov_cfg["az_max"])).to(args.device)
    train_traces = dev_train_traces(folds["locations"], args.fold)   # protocol v3.1: no final-fold trace
    caches = {t: TraceCache(DATA / "cache", t) for t in train_traces}
    items = []
    for t in train_traces:
        _, va = split_train_val(caches[t], folds["train_stride"], folds["val_fraction"], folds["val_gap_s"])
        items += [Item(t, i) for i in va]
    items = items[::max(1, len(items) // args.val_frames)][:args.val_frames]
    res = {t: json.load(open(DATA / "iq1m" / t / "radar/radar.json"))["range_resolution"] for t in train_traces}
    metric = PolarChamfer2D(mode="chamfer")
    out = {"thresholds": args.thresholds, "val_frames": len(items), "variants": {}}
    for v in args.variants:
        if not all(caches[t].has("radar", v) for t in train_traces):
            print("skip", v, "(not on every training trace)")
            continue
        bins = {thr: [] for thr in args.thresholds}
        for k in range(0, len(items), 32):
            batch = items[k:k + 32]
            prob = torch.from_numpy(np.stack([caches[it.trace].read("radar", v, it.index) for it in batch])).to(args.device)
            gt = torch.from_numpy(np.stack([caches[it.trace].target(it.index) for it in batch])).to(args.device)
            gt = gt & fov[None, :, None]
            rr = torch.tensor([res[it.trace] for it in batch])
            for thr in args.thresholds:
                bins[thr].append(metric((prob > thr) & fov[None, :, None], gt).cpu() * rr)
        row = {str(thr): {"mean_m": float(torch.cat(b).mean()), "median_m": float(torch.cat(b).median())}
               for thr, b in bins.items()}
        out["variants"][v] = row
        print(f"VAL R {v:10s} " + "  ".join(f"{thr:g}: {row[str(thr)]['mean_m']:.3f}" for thr in args.thresholds), flush=True)
    # argmin of the mean over the variants where the radar still works (best Chamfer <= dead_m; mud S3
    # at 30 dB radome loss is noise at every threshold and would otherwise decide), as in
    # fusion/pick_threshold.py
    alive = {v: r for v, r in out["variants"].items() if min(x["mean_m"] for x in r.values()) <= args.dead_m}
    means = {thr: float(np.mean([r[str(thr)]["mean_m"] for r in alive.values()])) for thr in args.thresholds}
    out["chosen"], out["chosen_over"] = min(means, key=means.get), sorted(alive)
    print(f"mean over {sorted(alive)}: " + "  ".join(f"{t:g}: {m:.3f}" for t, m in means.items())
          + f"  -> prob > {out['chosen']}")
    out_path = Path(args.out) if args.out else OUT
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=1)
    print("->", out_path)


def cmd_export(args) -> None:
    thr = args.threshold if args.threshold is not None else json.load(open(args.json or OUT))["chosen"]
    q = int(round(thr * 255))  # prob.npy is uint8 = round(prob * 255)
    root = DATA / "cache/radar_bev"
    for d in sorted(root.iterdir()):
        src = d / args.trace
        if d.name.startswith("t_") or not (src / "prob.npy").exists():
            continue
        dst = root / f"t_{d.name}" / args.trace
        if (dst / "ts.npy").exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        prob = np.load(src / "prob.npy", mmap_mode="r")
        occ = np.lib.format.open_memmap(dst / "occ.npy", "w+", np.uint8, (len(prob), prob.shape[1], N_RNG // 8))
        for i in range(0, len(prob), 256):
            occ[i:i + 256] = np.packbits(np.asarray(prob[i:i + 256]) > q, axis=-1)
        occ.flush()
        del occ
        np.save(dst / "ts.npy", np.load(src / "ts.npy"))
        json.dump({"source": d.name, "prob_threshold": thr, "uint8_threshold": q}, open(dst / "meta.json", "w"))
        print("wrote", dst, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="what", required=True)
    a = sub.add_parser("pick")
    a.add_argument("--fold", default="fifth")
    a.add_argument("--folds", default=str(REPO / "configs/fusion/folds_s4.yaml"))
    a.add_argument("--variants", nargs="+", default=["clean", "rain_s2", "rain_s3", "snow_s2", "snow_s3",
                                                     "smoke_s2", "smoke_s3", "mud_s2", "mud_s3"])
    a.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01])
    a.add_argument("--val-frames", type=int, default=1000)
    a.add_argument("--device", default="cuda:0")
    a.add_argument("--dead-m", type=float, default=3.0, help="ignore variants whose best Chamfer is above this")
    a.add_argument("--out", help="output json (default results/sweep/radar_threshold.json; other folds: _<fold>.json)")
    a.set_defaults(fn=cmd_pick)
    e = sub.add_parser("export")
    e.add_argument("--trace", default="outdoor/fifth")
    e.add_argument("--threshold", type=float, help="override the chosen probability threshold")
    e.add_argument("--json", help="threshold json to read `chosen` from (default results/sweep/radar_threshold.json)")
    e.set_defaults(fn=cmd_export)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
