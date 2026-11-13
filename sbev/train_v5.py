"""Train one Protocol v5 column (docs/designs/v5-detection-first.md section 3.1; configs/v5_detection.yaml): Simple-BEV with its object heads, end to end.

The Track A recipe, unchanged in every number (sbev/train.py's constants, imported): clean frames only, uniform draws from the seed, AdamW 5e-4 / 1e-7 / eps 1e-8,
OneCycle (linear, 5 % warm-up, total steps + 100), grad-norm clip 5, micro-batch 8 x accumulation 5 = 40, 25,000 steps, final weights, bf16 autocast, flips
seeded by (seed, micro-batch index). It runs with no speed-up (no sbev.fast_lift, no torch.compile, no DDP; Po-Lin, 2026-11-13); the run config records that.
What is new: the 3-channel segmentation head and the centre / offset heads (sbev/model_v5.py), the init (sbev/released_init_v5.py), the loss (sbev/loss_v5.py),
the VoxelNeXt targets (sbev/data_v5.py, sbev/targets_v5.py), the v5 store and code hashes (sbev/common_v5.py).
Refuses: a configs/v5_detection.yaml whose sha256 is not the registered one, a final-fold trace, GRT-5 outside fold fifth (its maps exist for fifth only), and
a resume whose recorded weight hashes (sbev.common_v5.weight_hashes_v5) differ; every v5 hash is recorded too (`code_all`). Resumes from last.pt (every 500 steps). Runs go to $V5_ROOT/runs/<column>_<fold>_s<seed> (smoke: $V5_ROOT/smoke_runs) unless --run-root says otherwise.

  python -m sbev.train_v5 --column cr_grt --fold fifth --seed 0
  python -m sbev.train_v5 --column cr_cfar --fold fifth --smoke --run-root /tmp/v5_smoke     # 3 steps: crash test and speed; numbers not read
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sbev.common_v5 import COLUMNS_V5, NC_DERIVED_V5, code_hashes_v5, config_sha256, fingerprint, sb_root_v5, weight_hashes_v5, writable
from sbev.train import ACCUM, CKPT_EVERY, CLIP, EPS, LR, MICRO, POS_WEIGHT, STEPS, VAL_EVERY, VAL_FRAMES, WD, atomic_save

REGISTERED_CONFIG_SHA256 = "ceca7e99397a1c5dfd16e515785b3b29dfec270a9cdb0938148442cc13a92cbb"   # docs/experiments.md, v5 adoption entry (2026-11-12)
SPEEDUPS = {"fast_lift": False, "torch_compile": False, "ddp": False}                          # all off (Po-Lin, 2026-11-13)
SMOKE_STEPS = 3


def grt5_sets(kind: str, fold: str) -> tuple:
    """(train set, val set) of sbev.grt5 for a GRT-5 column, (None, None) otherwise."""
    if kind != "grt5":
        return None, None
    if fold != "fifth":
        raise SystemExit("C+R-GRT-5's maps exist for fold fifth only (sbev/grt5.py sets)")
    return "fifth_train", "fifth_val"


def to_device(batch, kind: str, dev):
    """A RowSetV5 batch -> model inputs and targets on the device (radar as sbev.train.batch_inputs: the GRT path reads uint8 / 255)."""
    img, rad, gt, kc, kr, mask, centre, offset, has_obj = batch
    radar = None if kind == "none" else (rad.to(dev).float() / 255.0 if kind == "grt" else rad.to(dev).float())
    return (img.to(dev, non_blocking=True), radar, kc.float().to(dev), kr.float().to(dev)), \
        (gt.to(dev, non_blocking=True), mask.to(dev, non_blocking=True), centre.to(dev, non_blocking=True), offset.to(dev, non_blocking=True), has_obj.float().to(dev))


def step_loss(model, batch, dev, flip_rng=None):
    from sbev.loss_v5 import loss_v5
    (img, radar, kc, kr), (gt, mask, centre, offset, has_obj) = to_device(batch, model.kind, dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(img, radar, flip_rng, kc, kr)
    return loss_v5(model, out, gt, mask, centre, offset, has_obj)


@torch.no_grad()
def validate(model, loader, dev) -> dict:
    model.eval()
    acc = {}
    for b in loader:
        tot, comp = step_loss(model, b, dev)
        for k, v in {"loss": tot, **comp}.items():
            acc.setdefault(k, []).append(float(v))
    model.train()
    return {k: float(np.mean(v)) for k, v in acc.items()}


def coverage(items) -> dict:
    """Share of a list of (trace, row, spec) items with VoxelNeXt targets (CPU; printed and recorded before training)."""
    from sbev.targets_v5 import VxnTrace
    vt, n = {}, 0
    for t, r, _ in items:
        if t not in vt:
            vt[t] = VxnTrace(t)
        n += int(r) in vt[t].rows
    return {"items": len(items), "with_targets": n, "share": n / max(len(items), 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--column", required=True, choices=sorted(COLUMNS_V5))
    ap.add_argument("--fold", required=True, choices=["fifth", "central", "ptbreeze"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-root", help="default $V5_ROOT/runs")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_STEPS} steps: crash test and speed; numbers not read")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    from iq1m_paths import DATA
    from fusion.dev_split import write_run_config
    from sbev.data import clean_items, items_of
    from sbev.data_v5 import RowSetV5, model_kind_v5
    from sbev.model_v5 import SimpleBEVDet
    from sbev.released_init_v5 import CHECKPOINT, load_checkpoint_v5
    if config_sha256() != REGISTERED_CONFIG_SHA256:
        raise SystemExit(f"configs/v5_detection.yaml sha256 {config_sha256()} is not the registered {REGISTERED_CONFIG_SHA256}")
    dev, kind = a.device, COLUMNS_V5[a.column][1]
    tset, vset = grt5_sets(kind, a.fold)
    steps = SMOKE_STEPS if a.smoke else STEPS
    # a smoke run never lands in the formal runs folder, where its trained.ok would make the formal run skip
    run_dir = writable(Path(a.run_root or sb_root_v5() / ("smoke_runs" if a.smoke else "runs")) / f"{a.column}_{a.fold}_s{a.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "trained.ok").exists():
        if json.loads((run_dir / "trained.ok").read_text()).get("smoke", False) != a.smoke:
            raise SystemExit(f"{run_dir}: trained.ok is from a {'smoke' if not a.smoke else 'formal'} run, not this one")
        print(f"{run_dir.name}: trained before", flush=True)
        return
    train, val, test = items_of(a.fold)
    items, vitems = clean_items(train), clean_items(val)
    cov = coverage(items)
    torch.manual_seed(a.seed)
    mkind = model_kind_v5(kind)
    model = SimpleBEVDet(mkind).to(dev)
    init = load_checkpoint_v5(model, DATA / CHECKPOINT)
    model.train()
    draws = np.random.default_rng(a.seed).integers(0, len(items), steps * MICRO * ACCUM)
    code, code_all = weight_hashes_v5(), code_hashes_v5()
    cfg = write_run_config(run_dir, train, val, test, fold=a.fold, seed=a.seed, steps=steps, column=a.column, label=COLUMNS_V5[a.column][0], radar=kind, model_radar=mkind,
                           protocol="v5", config_sha256=config_sha256(), draws=int(len(draws)), micro=MICRO, accum=ACCUM, lr=LR, weight_decay=WD, clip=CLIP,
                           pos_weight=POS_WEIGHT, precision="bf16 autocast", training="clean frames only, uniform draws", speedups=SPEEDUPS, smoke=a.smoke,
                           grt5_sets=[tset, vset], target_coverage=cov, nc_derived=a.column in NC_DERIVED_V5, gpu=torch.cuda.get_device_name(dev),
                           code=code, code_all=code_all, fingerprint_v5=fingerprint(code_all), vendored="third_party/simple_bev @ be46f0e", **init)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, eps=EPS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, steps + 100, pct_start=0.05, cycle_momentum=False, anneal_strategy="linear")
    step = 0
    if (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location=dev, weights_only=False)
        assert ck["code"] == cfg["code"], "v5 code changed since this run started"
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step = int(ck["step"])
        print(f"resumed at step {step}", flush=True)
    vsel = [vitems[k] for k in np.random.default_rng(0).permutation(len(vitems))[:VAL_FRAMES]]
    val_loader = DataLoader(RowSetV5(vsel, kind, grt5_set=vset), batch_size=16, num_workers=4)
    start_micro = step * ACCUM
    loader = DataLoader(RowSetV5(items, kind, order=draws[start_micro * MICRO:], grt5_set=tset), batch_size=MICRO, shuffle=False, drop_last=True,
                        num_workers=a.workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    log = open(run_dir / "log.jsonl", "a")
    print(f"{run_dir.name}: {COLUMNS_V5[a.column][0]}, {len(items)} clean training frames ({cov['share']:.3f} with VoxelNeXt targets), {len(draws)} draws, "
          f"step {step}/{steps}, {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, {len(init['reinitialised'])} tensors re-initialised, "
          f"speed-ups {SPEEDUPS}", flush=True)
    t0, s0, acc, cnt = time.perf_counter(), step, {}, {}
    for k, batch in enumerate(loader):
        mi = start_micro + k
        loss, comp = step_loss(model, batch, dev, np.random.default_rng((a.seed, mi)))
        (loss / ACCUM).backward()
        for name, v in {"loss": loss.detach(), **comp}.items():      # mean over the micro-batches that have the term (object terms need targets)
            acc[name], cnt[name] = acc.get(name, 0.0) + v, cnt.get(name, 0) + 1
        if (mi + 1) % ACCUM:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 50 == 0 or a.smoke:
            rate = (step - s0) / (time.perf_counter() - t0)
            row = {"step": step, **{n: float(v) / cnt[n] for n, v in acc.items()}, "lr": sched.get_last_lr()[0], "steps_per_s": rate}
            print(f"step {step}/{steps} loss {row['loss']:.4f} (occ {row['occ']:.4f}, mask {row.get('mask', float('nan')):.4f}, centre {row.get('centre', float('nan')):.4f}, "
                  f"offset {row.get('offset', float('nan')):.4f}; log-vars ce {row['ce_weight']:.3f} mask {row['mask_weight']:.3f} centre {row['center_weight']:.3f} "
                  f"offset {row['offset_weight']:.3f}) lr {row['lr']:.2e} ({rate:.3f} steps/s, {(steps - step) / max(rate, 1e-9) / 3600:.2f} h left)", flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
        acc, cnt = {}, {}
        if step % VAL_EVERY == 0 or step == steps:
            v = validate(model, val_loader if not a.smoke else [next(iter(val_loader))], dev)
            print(f"step {step} val {json.dumps({n: round(x, 4) for n, x in v.items()})} (logged, selects nothing)", flush=True)
            log.write(json.dumps({"step": step, "val": v}) + "\n")
            log.flush()
        if step % CKPT_EVERY == 0 and step < steps:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "code": cfg["code"]}, run_dir / "last.pt")
        if step >= steps:
            break
    assert step == steps, f"loader ended at step {step} of {steps}"
    atomic_save(model.state_dict(), run_dir / "final.pt")
    (run_dir / "trained.ok").write_text(json.dumps({"steps": step, "draws": int(len(draws)), "commit": cfg["commit"], "smoke": a.smoke,
                                                    "gpu_h_wall": (time.perf_counter() - t0) / 3600}))
    (run_dir / "last.pt").unlink(missing_ok=True)
    print("DONE", run_dir.name, flush=True)


if __name__ == "__main__":
    os.environ.setdefault("JAXTYPING_DISABLE", "1")
    main()
