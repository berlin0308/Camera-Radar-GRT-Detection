"""Train one fold of the BEV fusion head, then predict + score the held-out location.

Loss and metric are GRT's own `nrdk.objectives.Occupancy2D` (range-weighted BCE 0.9 + Dice 0.1;
PolarChamfer2D), so fusion numbers are directly comparable with R / L from eval/chamfer_eval.py.

For every available scenario the held-out location is predicted with the same model in each
mode of `predict_drops` (default: nothing removed = CLR, LiDAR removed = CR, camera removed = LR,
both removed = R) — Tables 1 and 3. `scenarios` in the config are trained on (their caches must
exist on the training traces); `eval_scenarios` are only predicted (caches on the test traces).
Predictions: data/cache/fusion_bev/<run>/<scenario>/<mode>/<trace>/{occ,ts}.npy
Scores:      data/results/chamfer/fusion_<run>_<scenario>_<mode>/<trace>/metrics.npz (+ summary)
Run dir:     data/results/fusion/<run>/fold_<location>/{best.pt,log.jsonl,test_summary.json}

Usage (long runs go in tmux; > 1 GPU-hour needs Po-Lin's OK):
  python fusion/train.py --run v1 --fold fifth
  python fusion/train.py --run smoke --fold fifth --steps 200 --val-frames 64 --test-limit 256
  python fusion/train.py --run pilot_rl --fold fifth --predict-only --scenarios sector30 sector60
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from nrdk.objectives import Occupancy2D  # noqa: E402
from nrdk.roverd.lidar import Occupancy2DData  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from eval.chamfer_eval import Source, chamfer, summary  # noqa: E402
from eval.polar_chamfer import PolarChamfer2D  # noqa: E402
from fusion.dataset import (  # noqa: E402
    MODALITIES, FusionEvalSet, FusionTrainSet, Item, MemoryCache, TraceCache, available_scenarios,
    fov_columns, split_train_val)
from fusion.dev_split import dev_train_traces  # noqa: E402
from fusion.model import GatedFusion, build  # noqa: E402

from iq1m_paths import CACHE, DATA  # noqa: E402  (IQ1M_DATA selects the data root)


def objective_loss(objective, logits, target, weight=None):
    y_true = Occupancy2DData(
        occupancy=target[:, None],
        timestamps=torch.zeros(target.shape[0], 1, dtype=torch.float64, device=target.device))
    loss, _ = objective(y_true, logits[:, None].float(), train=True)
    if weight is not None:  # per-sample weights (e.g. 0 where a sensor is absent)
        return (loss * weight).sum() / weight.sum().clamp(min=1.0)
    return loss.mean()


def model_loss(model, objective, x, y):
    """Fused loss; for the gated head also each expert's own loss on the samples where its
    sensor is present, so every expert stays usable on its own."""
    if not isinstance(model, GatedFusion):
        loss = objective_loss(objective, model(x), y)
        return loss + model.rel_loss(x) if hasattr(model, "rel_loss") else loss  # B2: direct reliability supervision
    fused, w, z = model.parts(x)
    loss = objective_loss(objective, fused, y)
    for m in range(3):
        present = x[:, 3 + m].amax((1, 2))  # present anywhere (flags can differ per azimuth when mixed)
        if present.sum() > 0:
            loss = loss + model.aux_weight * objective_loss(objective, z[:, m], y, present)
    if getattr(model, "gate_weight", 0.0) > 0:
        loss = loss + model.gate_weight * gate_loss(model, x, y, w, z)
    return loss


def gate_loss(model, x, y, w, z) -> torch.Tensor:
    """Gate supervision (2026-10-04, Tier 1 of the availability plan): in every FOV cell the weights
    should favour the expert that is *right there*. Target = softmax over the present sensors of
    -(expert's own BCE) / tau, detached; loss = cross-entropy to the gate's weights, occupied cells
    weighted (1 + gate_pos) x so that the few cells where an absent-looking LiDAR is wrong count."""
    with torch.no_grad():
        yy = y[:, None].float().expand_as(z)
        err = torch.nn.functional.binary_cross_entropy_with_logits(z.float(), yy, reduction="none")
        present = x[:, 3:6] > 0.5
        target = torch.softmax(torch.where(present, -err / model.gate_tau, torch.full_like(err, -1e4)), 1)
        cells = (x[:, 6] > 0.5) & present.any(1)
        cell_w = (1.0 + model.gate_pos * y.float()) * cells
    ce = -(target * torch.log(w.float().clamp_min(1e-6))).sum(1)
    return (ce * cell_w).sum() / cell_w.sum().clamp_min(1.0)


def gpu_input(x: torch.Tensor, device) -> torch.Tensor:
    return x.to(device, non_blocking=True).float().div_(255.0)


def mode_name(spec: dict, drop: frozenset) -> str:
    return "".join(m[0].upper() for m in ("camera", "lidar", "radar")
                   if spec[m] is not None and m not in drop)


@torch.no_grad()
def validate(model, objective, loader, device) -> float:
    model.eval()
    losses = []
    for x, y, _ in loader:
        x, y = gpu_input(x, device), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        losses.append(objective_loss(objective, logits, y).item())  # fused output only
    model.train()
    return float(np.mean(losses))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--fold", required=True, help="held-out location, e.g. fifth")
    p.add_argument("--config", default=str(REPO / "configs/fusion/default.yaml"))
    p.add_argument("--folds", default=str(REPO / "configs/fusion/folds.yaml"))
    p.add_argument("--fov", default=str(REPO / "configs/fov.yaml"))
    p.add_argument("--steps", type=int, help="override train.steps")
    p.add_argument("--val-frames", type=int, help="override train.val_frames")
    p.add_argument("--test-limit", type=int, help="only score the first N test frames (smoke)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--predict-only", action="store_true",
                   help="skip training; load <run dir>/best.pt and re-score the held-out location")
    p.add_argument("--scenarios", nargs="+", help="only predict / score these scenarios")
    p.add_argument("--train-only", action="store_true",
                   help="stop after training (thresholds are chosen next, fusion/pick_threshold.py)")
    p.add_argument("--resume", action="store_true",
                   help="skip training if best.pt exists and skip scenario / modes already scored")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    folds = yaml.safe_load(open(args.folds))
    fov_cfg = yaml.safe_load(open(args.fov))
    tcfg = cfg["train"]
    inputs = cfg.get("inputs", "base")  # base (7 channels) | availability (17), fusion/dataset.py
    steps = args.steps or tcfg["steps"]
    val_frames = args.val_frames or tcfg["val_frames"]
    torch.manual_seed(tcfg["seed"])
    device = torch.device(args.device)
    cache_root = Path(cfg["cache"]) if cfg.get("cache") else CACHE
    fov = fov_columns(fov_cfg["az_min"], fov_cfg["az_max"])

    locations = folds["locations"]
    if args.fold not in locations:
        raise ValueError(f"unknown fold {args.fold!r}; choose from {list(locations)}")
    test_traces = locations[args.fold]
    train_traces = dev_train_traces(locations, args.fold)   # protocol v3.1: no final-fold trace
    caches = {t: TraceCache(cache_root, t) for t in train_traces + test_traces}
    train_caches = {t: caches[t] for t in train_traces}
    test_caches = {t: caches[t] for t in test_traces}
    scenarios = available_scenarios(train_caches, cfg["scenarios"], inputs)
    if not scenarios:
        raise RuntimeError("no scenario has all its caches yet")
    wanted = cfg["scenarios"] | cfg.get("eval_scenarios", {})
    eval_scenarios = available_scenarios(test_caches, wanted, inputs)
    missing = sorted(set(wanted) - set(eval_scenarios))
    print(f"train scenarios {list(scenarios)}; eval scenarios {len(eval_scenarios)}; "
          f"not available on the test traces: {missing}")
    drops = [frozenset(d) for d in cfg.get("predict_drops", [[], ["lidar"]])]

    train_items, val_items = [], []
    for t in train_traces:
        tr, va = split_train_val(caches[t], folds["train_stride"], folds["val_fraction"],
                                 folds["val_gap_s"])
        train_items += [Item(t, i) for i in tr]
        val_items += [Item(t, i) for i in va]
    val_items = val_items[::max(1, len(val_items) // val_frames)][:val_frames]

    run_dir = DATA / "results/fusion" / args.run / f"fold_{args.fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    header = {"run": args.run, "fold": args.fold, "train_traces": train_traces,
              "test_traces": test_traces, "scenarios": scenarios, "train_frames": len(train_items),
              "val_frames": len(val_items), "steps": steps, "fov": fov_cfg, "config": cfg,
              "commit": commit}
    print(json.dumps({k: header[k] for k in
                      ("fold", "train_frames", "val_frames", "steps")}), list(scenarios))
    model = build(cfg["model"], inputs).to(device)
    model.aux_weight = float(cfg["model"].get("aux_weight", 0.3))
    model.gate_weight = float(cfg["model"].get("gate_weight", 0.0))  # gate supervision, train.py::gate_loss
    model.gate_tau = float(cfg["model"].get("gate_tau", 0.5))
    model.gate_pos = float(cfg["model"].get("gate_pos", 9.0))
    # positive_weight (Phase 1b, 10/09): `loss.positive_weight` moves BCE's operating point; 1 / sigmoid(t_R) - 1
    # makes logit 0 the radar's validation-chosen threshold t_R (configs written by scripts/paper_jobs.py)
    objective = Occupancy2D(range_weighted=True, positive_weight=float(cfg.get("loss", {}).get("positive_weight", 1.0)),
                            bce_weight=0.9)
    objective.chamfer = PolarChamfer2D(mode="chamfer", az_min=objective.az_min, az_max=objective.az_max)  # chunked
    best = train(args, cfg, tcfg, caches, train_items, val_items, scenarios, fov, steps, model,
                 objective, device, run_dir, header) if not (
        args.predict_only or (args.resume and (run_dir / "best.pt").exists()
                              and (run_dir / "trained.ok").exists())) else None
    (run_dir / "trained.ok").touch()
    if args.train_only:
        return
    predict(args, tcfg, caches, test_traces, eval_scenarios, fov, model, device, run_dir, header,
            best, drops)


def train(args, cfg, tcfg, caches, train_items, val_items, scenarios, fov, steps, model,
          objective, device, run_dir, header) -> float:
    log = open(run_dir / "log.jsonl", "w")
    log.write(json.dumps({"header": header}) + "\n")

    t0 = time.perf_counter()
    inputs = cfg.get("inputs", "base")
    memory = MemoryCache(caches, train_items, scenarios, inputs)
    print(f"loaded {len(train_items)} training frames into RAM: {memory.nbytes / 2**30:.1f} GiB "
          f"in {time.perf_counter() - t0:.0f}s (freed on exit)")
    train_set = FusionTrainSet(caches, train_items, scenarios, fov, cfg["modality_dropout"],
                               tcfg["seed"], memory=memory, inputs=inputs, augment=cfg.get("augment"))
    loader = DataLoader(train_set, batch_size=tcfg["batch"], shuffle=True, drop_last=True,
                        num_workers=tcfg["workers"], pin_memory=True, persistent_workers=True)
    # validation: every scenario, all modalities present (early stopping only)
    val_loaders = [DataLoader(FusionEvalSet(caches, val_items, spec, fov, inputs=inputs), batch_size=32,
                              num_workers=tcfg["workers"]) for spec in scenarios.values()]

    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tcfg["lr"], total_steps=steps)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

    best, bad, step, start = float("inf"), 0, 0, time.perf_counter()
    model.train()
    while step < steps:
        for x, y in loader:
            x, y = gpu_input(x, device), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model_loss(model, objective, x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                log.write(json.dumps({"step": step, "loss": loss.item()}) + "\n")
            if step % tcfg["val_every"] == 0 or step == steps:
                val = float(np.mean([validate(model, objective, vl, device) for vl in val_loaders]))
                rate = step / (time.perf_counter() - start)
                print(f"step {step}/{steps} loss {loss.item():.4f} val {val:.4f} ({rate:.1f} it/s)")
                log.write(json.dumps({"step": step, "val_loss": val}) + "\n")
                log.flush()
                if val < best:
                    best, bad = val, 0
                    torch.save(model.state_dict(), run_dir / "best.pt")
                else:
                    bad += 1
                if bad >= tcfg["patience"]:
                    step = steps
            if step >= steps:
                break
    return best


def predict(args, tcfg, caches, test_traces, scenarios, fov, model, device, run_dir, header,
            best, drops) -> None:
    """Predict + score the held-out location for every (selected) scenario."""
    if args.scenarios:
        scenarios = {k: v for k, v in scenarios.items() if k in args.scenarios}
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.eval()
    # Decision threshold per mode, chosen on the validation frames of the training traces by
    # fusion/pick_threshold.py (logit > 0 under-predicts without LiDAR: CR 1.04 -> 0.38 m on
    # validation at -3, 2026-10-02). Absent file = logit > 0 (runs before 10/02).
    mask_file = run_dir / "mask.json"  # hard availability mask (fusion/pick_mask.py), gated head only
    if mask_file.exists() and isinstance(model, GatedFusion):
        model.mask = json.load(open(mask_file))
        print(f"availability mask: {model.mask}")
    thr_file = run_dir / "thresholds.json"
    thresholds = json.load(open(thr_file)) if thr_file.exists() else {}
    print(f"decision thresholds (logit): {thresholds or 'all 0'}")
    results = {}
    summary_path = run_dir / "test_summary.json"
    done = json.load(open(summary_path)).get("test", {}) if summary_path.exists() else {}
    for scen, spec in scenarios.items():
        modes = {}
        for drop in drops:  # modes that differ only by removing an absent modality are the same
            modes.setdefault(mode_name(spec, drop), drop)
        for mode, drop in modes.items():
            if not mode or (args.resume and f"{scen}/{mode}" in done):
                continue
            name = f"fusion_{args.run}_{scen}_{mode}"
            thr = float(thresholds.get(mode, 0.0))
            per_trace, pooled = {}, []
            for t in test_traces:
                n = len(caches[t].ts) if args.test_limit is None else min(args.test_limit,
                                                                         len(caches[t].ts))
                items = [Item(t, i) for i in range(n)]
                dl = DataLoader(FusionEvalSet(caches, items, spec, fov, drop, header["config"].get("inputs", "base")),
                                batch_size=32,
                                num_workers=tcfg["workers"])
                out = DATA / "cache/fusion_bev" / args.run / scen / mode / t
                out.mkdir(parents=True, exist_ok=True)
                occ = np.lib.format.open_memmap(out / "occ.npy", "w+", np.uint8, (n, 1024, 32))
                i = 0
                gated = isinstance(model, GatedFusion)
                wsum = {k: np.zeros(3) for k in ("fov", "gt", "pred")}
                wcnt = {k: 0.0 for k in wsum}
                # trust-map statistics over FOV cells: by range bin, and inside / outside the scenario's
                # local LiDAR failure (blocked sector, smoke plume; fusion/dataset.py::region_of)
                by_range = {k: np.zeros((3, 256)) for k in ("all", "inside")}
                n_range = {k: np.zeros(256) for k in by_range}
                keep_rows = set(np.linspace(0, n - 1, 8).astype(int).tolist())
                kept = {"rows": [], "w": [], "z": []}
                with torch.no_grad():
                    for x, y, region in dl:
                        xg = gpu_input(x, device)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits, w, z = model.parts(xg) if gated else (model(xg), None, None)
                        b = logits.shape[0]
                        occ[i:i + b] = np.packbits((logits > thr).cpu().numpy(), axis=-1)
                        if gated:  # mean sensor weight over: FOV cells, GT-occupied cells, predicted cells
                            fovm = xg[:, 6] > 0.5
                            for k, msk in (("fov", fovm), ("gt", fovm & y.to(device)), ("pred", fovm & (logits > thr))):
                                wsum[k] += (w * msk[:, None]).sum((0, 2, 3)).double().cpu().numpy()
                                wcnt[k] += float(msk.sum())
                            inside = fovm & region.to(device)[:, :, None]
                            for k, msk in (("all", fovm), ("inside", inside)):
                                by_range[k] += (w * msk[:, None]).sum((0, 2)).double().cpu().numpy()
                                n_range[k] += msk.sum((0, 1)).double().cpu().numpy()
                            for r in range(b):
                                if i + r in keep_rows:
                                    kept["rows"].append(i + r)
                                    kept["w"].append((w[r] * 255).to(torch.uint8).cpu().numpy())
                                    kept["z"].append((torch.sigmoid(z[r].float()) * 255).to(torch.uint8).cpu().numpy())
                        i += b
                occ.flush()
                if gated:
                    (run_dir / "weights").mkdir(exist_ok=True)
                    np.savez_compressed(run_dir / "weights" / f"{scen}_{mode}_{t.replace('/', '_')}.npz",
                                        rows=np.array(kept["rows"]), w=np.array(kept["w"]), z=np.array(kept["z"]))
                    weights_of_trace = {k: (wsum[k] / max(wcnt[k], 1.0)).round(4).tolist() for k in wsum}
                    weights_of_trace["by_range"] = (by_range["all"] / np.maximum(n_range["all"], 1)).round(3).tolist()
                    if n_range["inside"].sum() > 0:
                        out_sum, out_n = by_range["all"] - by_range["inside"], n_range["all"] - n_range["inside"]
                        weights_of_trace["region"] = {
                            "inside": (by_range["inside"].sum(1) / n_range["inside"].sum()).round(4).tolist(),
                            "outside": (out_sum.sum(1) / max(out_n.sum(), 1)).round(4).tolist(),
                            "inside_by_range": (by_range["inside"] / np.maximum(n_range["inside"], 1)).round(3).tolist()}
                np.save(out / "ts.npy", caches[t].ts[:n])
                # score with the shared eval code (same FOV mask as R / L)
                pred = Source(f"bev:{DATA / 'cache/fusion_bev' / args.run / scen / mode}", t)
                gt = Source(f"bev:{CACHE / 'lidar_bev/clean'}", t)
                gt.ts = gt.ts[:n]
                bins = chamfer(pred, gt, fov, str(device), 64)
                res = json.load(open(DATA / "iq1m" / t / "radar/radar.json"))["range_resolution"]
                sdir = DATA / "results/chamfer" / name / t
                sdir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(sdir / "metrics.npz", chamfer_bins=bins,
                                    chamfer_m=bins * res, ts=caches[t].ts[:n])
                per_trace[t] = summary(bins, res)
                if gated:
                    per_trace[t]["weights_R_L_C"] = weights_of_trace
                pooled.append(bins * res)
            pooled = np.concatenate(pooled)
            results[f"{scen}/{mode}"] = {"traces": per_trace, "threshold": thr, "mean_m": float(pooled.mean()),
                                         "median_m": float(np.median(pooled))}
            print(f"TEST {args.fold} {scen:14s} {mode:4s} mean {pooled.mean():.3f} m "
                  f"median {np.median(pooled):.3f} m")
            old = json.load(open(summary_path)) if summary_path.exists() else {}
            merged = old.get("test", {}) | results  # re-runs update, never drop, entries
            json.dump({"header": old.get("header", header),
                       "best_val_loss": best if best is not None else old.get("best_val_loss"),
                       "test": merged}, open(summary_path, "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
