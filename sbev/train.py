"""Train one Simple-BEV column of protocol v4 (docs/experiments.md "Protocol v4").

Clean frames only: every training frame of v3.1's clean-split guard (fold_items) under its clean camera and clean radar, drawn uniformly. Loss = Simple-BEV's own
(train_nuscenes.py): BCE with pos_weight 2.13 on every cell, times 10, with the learned weight of that term; the centre and offset losses are off. The loss is on the polar
FOV grid after the output is resampled (cells equal-weighted). Optimisation as official: AdamW lr 5e-4, weight decay 1e-7, OneCycle (linear, 5 % warm-up, total steps +
100), grad-norm clip 5, batch 8 x accumulation 5 = 40, 25,000 steps, final weights; bf16 autocast is ours. Resumes from last.pt (every 500 steps); batches and flips depend
on (seed, batch index) only. --column sbev_grt_md: MetaBEV switched-modality training (camera only, radar only or both, 1/3 each, per sample).

  python -m sbev.train --column sbev_cfar --fold fifth --seed 0 --run-root $V4/runs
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
from sbev.common import COLUMNS, NC_DERIVED, code_hashes, model_kind, sb_root_v4
from sbev.data import RowSet, clean_items, items_of
from sbev.model import FOV_COLS, SimpleBEVOcc

STEPS, MICRO, ACCUM = 25000, 8, 5
LR, WD, EPS, CLIP = 5e-4, 1e-7, 1e-8, 5.0
POS_WEIGHT, CE_FACTOR = 2.13, 10.0
VAL_EVERY, VAL_FRAMES, CKPT_EVERY = 1000, 256, 500


def official_ce(logits: torch.Tensor, gt: torch.Tensor, ce_weight: torch.Tensor) -> torch.Tensor:
    """train_nuscenes.py: SimpleLoss(2.13) (BCE with pos_weight, mean over valid cells; all cells valid here), x10, with the learned weight of the term."""
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, gt.float(), pos_weight=torch.tensor(POS_WEIGHT, device=logits.device), reduction="none").mean()
    return CE_FACTOR * loss / torch.exp(ce_weight) + 0.5 * ce_weight


def batch_inputs(batch, kind: str, dev, md_rng=None):
    img, rad, gt, kc, kr = batch
    kc, kr = kc.float().to(dev), kr.float().to(dev)
    if md_rng is not None:                      # MetaBEV: camera only / radar only / both, 1/3 each
        m = md_rng.integers(0, 3, len(kc))
        kc = torch.from_numpy((m != 1).astype(np.float32)).to(dev)
        kr = torch.from_numpy((m != 0).astype(np.float32)).to(dev)
    radar = None if kind == "none" else (rad.to(dev).float() / 255.0 if kind == "grt" else rad.to(dev).float())
    return img.to(dev, non_blocking=True), radar, gt.to(dev, non_blocking=True), kc, kr


def loss_of(model, batch, dev, flip_rng=None, md_rng=None):
    img, radar, gt, kc, kr = batch_inputs(batch, model.kind, dev, md_rng)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = model(img, radar, flip_rng, kc, kr)
    return official_ce(lg.float(), gt[:, FOV_COLS], model.net.ce_weight)


@torch.no_grad()
def validate(model, loader, dev) -> float:
    model.eval()
    out = [loss_of(model, b, dev).item() for b in loader]
    model.train()
    return float(np.mean(out))


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--column", required=True, choices=[c for c in COLUMNS if c != "rgrt"])
    ap.add_argument("--fold", required=True, choices=["fifth", "central", "ptbreeze"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--steps", type=int, help="override (smoke only)")
    ap.add_argument("--smoke", action="store_true", help="10 steps: crash test and speed; numbers not read")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    from iq1m_paths import DATA
    from sbev.released_init import CHECKPOINT, load_checkpoint
    dev, kind = a.device, COLUMNS[a.column][1]
    steps = a.steps or (10 if a.smoke else STEPS)
    run_dir = Path(a.run_root) / f"{a.column}_{a.fold}_s{a.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "trained.ok").exists():
        print(f"{run_dir.name}: trained before", flush=True)
        return
    train, val, test = items_of(a.fold)
    items, vitems = clean_items(train), clean_items(val)
    torch.manual_seed(a.seed)
    model = SimpleBEVOcc(model_kind(kind)).to(dev)
    init = load_checkpoint(model, DATA / CHECKPOINT)
    model.train()
    draws = np.random.default_rng(a.seed).integers(0, len(items), steps * MICRO * ACCUM)
    cfg = write_run_config(run_dir, train, val, test, fold=a.fold, seed=a.seed, steps=steps, column=a.column, label=COLUMNS[a.column][0], radar=kind, protocol="v4",
                           draws=int(len(draws)), micro=MICRO, accum=ACCUM, lr=LR, weight_decay=WD, clip=CLIP, pos_weight=POS_WEIGHT, precision="bf16 autocast",
                           training="clean frames only, uniform draws", metabev_dropout=a.column == "sbev_grt_md", nc_derived=a.column in NC_DERIVED,
                           gpu=torch.cuda.get_device_name(dev), code=code_hashes(), vendored="third_party/simple_bev @ be46f0e", **init)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, eps=EPS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, steps + 100, pct_start=0.05, cycle_momentum=False, anneal_strategy="linear")
    step = 0
    if (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location=dev, weights_only=False)
        assert ck["code"] == cfg["code"], "code changed since this run started"
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step = int(ck["step"])
        print(f"resumed at step {step}", flush=True)
    vsel = [vitems[k] for k in np.random.default_rng(0).permutation(len(vitems))[:VAL_FRAMES]]
    val_loader = DataLoader(RowSet(vsel, kind), batch_size=16, num_workers=4)
    start_micro = step * ACCUM
    loader = DataLoader(RowSet(items, kind, order=draws[start_micro * MICRO:]), batch_size=MICRO, shuffle=False, drop_last=True,
                        num_workers=a.workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    log = open(run_dir / "log.jsonl", "a")
    print(f"{run_dir.name}: {COLUMNS[a.column][0]}, {len(items)} clean training frames, {len(draws)} draws, step {step}/{steps}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, {len(init['reinitialised'])} tensors re-initialised", flush=True)
    t0, s0, acc = time.perf_counter(), step, 0.0
    for k, batch in enumerate(loader):
        mi = start_micro + k
        md = np.random.default_rng((a.seed, mi, 1)) if a.column == "sbev_grt_md" else None
        loss = loss_of(model, batch, dev, np.random.default_rng((a.seed, mi)), md) / ACCUM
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
            v = validate(model, val_loader, dev)
            print(f"step {step} val loss {v:.4f} (logged, selects nothing)", flush=True)
            log.write(json.dumps({"step": step, "val_loss": v}) + "\n")
            log.flush()
        if step % CKPT_EVERY == 0 and step < steps:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "code": cfg["code"]}, run_dir / "last.pt")
        if step >= steps:
            break
    assert step == steps, f"loader ended at step {step} of {steps}"
    atomic_save(model.state_dict(), run_dir / "final.pt")
    (run_dir / "trained.ok").write_text(json.dumps({"steps": step, "draws": int(len(draws)), "commit": cfg["commit"], "gpu_h_wall": (time.perf_counter() - t0) / 3600}))
    (run_dir / "last.pt").unlink(missing_ok=True)
    print("DONE", run_dir.name, flush=True)


if __name__ == "__main__":
    main()
