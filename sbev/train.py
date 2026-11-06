"""Train Simple-BEV (R+C) on protocol v3.1's frames of a fold (docs/designs/simple-bev-baseline.md, "Target, loss, data, budget").

Frames and sampler as every v3.1 head (fold_items, scenario_sampler); loss = the v3.1 heads' Occupancy2D on the polar FOV columns;
optimisation as Simple-BEV's train_nuscenes.py (AdamW, OneCycle linear, clip 5.0, batch 8 x accumulation 5) with bf16 autocast (ours).
320,000 draws = CAPRA (R+C)'s. Final weights; validation loss is logged only. Resumes from last.pt (every 500 steps); the batch order is
fixed by the draw list and each batch's flips by (seed, batch index), so a resumed run sees the same batches.

  python -m sbev.train --column sbev_grt --fold fifth --seed 0 --run-root $SB/runs
  python -m sbev.train --column sbev_grt --fold fifth --seed 0 --run-root $SB/smoke/runs --smoke   # 10 steps, speed only
Writes <run-root>/<column>_<fold>_s<seed>/{final.pt, threshold.json (chosen null: no R1), run_config.json, log.jsonl, trained.ok}.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fusion.dev_split import atomic_json, write_run_config
from sbev.common import COLUMNS, NC_DERIVED, RADAR, sb_root
from sbev.data import ItemSet, items_of, needs, val_views
from sbev.model import FOV_COLS, SimpleBEVOcc

STEPS, MICRO, ACCUM = 8000, 8, 5
LR, WD, EPS, CLIP = 5e-4, 1e-7, 1e-8, 5.0
VAL_EVERY, VAL_FRAMES, CKPT_EVERY = 1000, 256, 500
CHECKPOINT = "checkpoints/simple_bev/rad25_model-000025000.pth"   # under $IQ1M_DATA


def check_inputs(items: list, radar: str, root: Path) -> None:
    """Every item's image and radar map exists before a GPU is held (a missing row would otherwise fail hours in)."""
    from camnet.data import TraceFrames
    cam, rad = needs(items)
    missing = []
    for (c, t), rows in cam.items():
        have = set()
        if c == "clean":
            tf = TraceFrames(t, need_gt=False)
            have = set(tf.rows("cyl").tolist()) if "cyl" in tf.frames else set()
        rest = [r for r in rows if r not in have]
        if rest:
            d = root / "cache/frames" / c / t
            got = set(np.load(d / "rows.npy").tolist()) if (d / "rows.npy").exists() else set()
            missing += [f"frames {c} {t} {len(set(rest) - got)}"] if set(rest) - got else []
    if radar == "cfar":
        for (v, t), rows in rad.items():
            d = root / "cache/cfar" / v / t
            got = set(np.load(d / "rows.npy").tolist()) if (d / "rows.npy").exists() else set()
            if set(rows.tolist()) - got:
                missing.append(f"cfar {v} {t} {len(set(rows.tolist()) - got)}")
    if missing:
        raise SystemExit("inputs not precomputed: " + "; ".join(missing[:20]))


def objective():
    from nrdk.objectives import Occupancy2D
    return Occupancy2D(range_weighted=True, positive_weight=1.0, bce_weight=0.9)


def loss_of(obj, model, img, rad, gt, dev, flip_rng=None):
    from fusion.train import objective_loss
    img, rad, gt = img.to(dev, non_blocking=True), rad.to(dev, non_blocking=True), gt.to(dev, non_blocking=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = model(img, rad.float() / 255.0 if model.radar.kind == "prob" else rad.float(), flip_rng)
    return objective_loss(obj, lg.float(), gt[:, FOV_COLS])


@torch.no_grad()
def validate(model, obj, loader, dev) -> float:
    model.eval()
    out = [loss_of(obj, model, *b, dev).item() for b in loader]
    model.train()
    return float(np.mean(out))


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--column", required=True, choices=sorted(COLUMNS))
    ap.add_argument("--fold", default="fifth", choices=["fifth"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true", help="10 steps: crash test and speed; numbers not read")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    from iq1m_paths import DATA
    root, dev = sb_root(), a.device
    radar = RADAR[a.column]
    steps = 10 if a.smoke else STEPS
    run_dir = Path(a.run_root) / f"{a.column}_{a.fold}_s{a.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "trained.ok").exists():
        print(f"{run_dir.name}: trained before", flush=True)
        return
    train, val, test = items_of(a.fold)
    vv = val_views(val)
    check_inputs(train + vv["assigned"] + vv["clean"], radar, root)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    model = SimpleBEVOcc(radar).to(dev)
    init = {"init": "imagenet", "note": "Segnet's own start: torchvision resnet101(pretrained=True), the rest at PyTorch's init"}
    if a.column in NC_DERIVED:
        from sbev.released_init import load_released
        init = {"init": "nuscenes_rad25", **load_released(model, DATA / CHECKPOINT)}
    model.train()
    from fusion.token_adapter_scale import scenario_sampler
    draws = np.fromiter(scenario_sampler(train, steps * MICRO * ACCUM, a.seed), np.int64)
    cfg = write_run_config(run_dir, train, val, test, fold=a.fold, seed=a.seed, steps=steps, column=a.column, label=COLUMNS[a.column], radar=radar,
                           draws=int(len(draws)), micro=MICRO, accum=ACCUM, lr=LR, weight_decay=WD, clip=CLIP, precision="bf16 autocast", nc_derived=a.column in NC_DERIVED,
                           gpu=torch.cuda.get_device_name(dev), vendored="third_party/simple_bev @ be46f0e", **init)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, eps=EPS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, steps + 100, pct_start=0.05, cycle_momentum=False, anneal_strategy="linear")
    step = 0
    if (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step = int(ck["step"])
        print(f"resumed at step {step}", flush=True)
    obj = objective()
    vsel = [vv["assigned"][k] for k in np.random.default_rng(0).permutation(len(val))[:VAL_FRAMES]]
    val_loader = DataLoader(ItemSet(vsel, radar, root), batch_size=16, num_workers=4)
    start_micro = step * ACCUM
    loader = DataLoader(ItemSet(train, radar, root, order=draws[start_micro * MICRO:]), batch_size=MICRO, shuffle=False, drop_last=True,
                        num_workers=a.workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    log = open(run_dir / "log.jsonl", "a")
    print(f"{run_dir.name}: {COLUMNS[a.column]}, {len(train)} training frames, {len(draws)} draws, step {step}/{steps}, init {init['init']}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters", flush=True)
    t0, s0, acc = time.perf_counter(), step, 0.0
    for k, (img, rad, gt) in enumerate(loader):
        mi = start_micro + k
        loss = loss_of(obj, model, img, rad, gt, dev, np.random.default_rng((a.seed, mi))) / ACCUM
        loss.backward()
        acc += loss.item()
        if (mi + 1) % ACCUM:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 50 == 0 or a.smoke:
            rate = (step - s0) / (time.perf_counter() - t0)
            print(f"step {step}/{steps} loss {acc:.4f} lr {sched.get_last_lr()[0]:.2e} ({rate:.3f} steps/s, {(steps - step) / max(rate, 1e-9) / 3600:.2f} h left)", flush=True)
            log.write(json.dumps({"step": step, "loss": acc, "lr": sched.get_last_lr()[0], "steps_per_s": rate}) + "\n")
            log.flush()
        acc = 0.0
        if step % VAL_EVERY == 0 or step == steps:
            v = validate(model, obj, val_loader, dev)
            print(f"step {step} val loss {v:.4f} (logged, selects nothing)", flush=True)
            log.write(json.dumps({"step": step, "val_loss": v}) + "\n")
            log.flush()
        if step % CKPT_EVERY == 0 and step < steps:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, run_dir / "last.pt")
        if step >= steps:
            break
    assert step == steps, f"loader ended at step {step} of {steps}"
    atomic_save(model.state_dict(), run_dir / "final.pt")
    atomic_json(run_dir / "threshold.json", {"chosen": None, "rule": "R1 anchor (camera and LiDAR absent)", "protocol": "v3.1",
                                             "reason": "no R1: Simple-BEV has no camera-absent training (docs/designs/simple-bev-baseline.md)"})
    (run_dir / "trained.ok").write_text(json.dumps({"steps": step, "draws": int(len(draws)), "run_config_commit": cfg["commit"]}))
    (run_dir / "last.pt").unlink(missing_ok=True)
    print("DONE", run_dir.name, flush=True)


if __name__ == "__main__":
    main()
