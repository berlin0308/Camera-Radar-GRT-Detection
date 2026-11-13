"""EXPLORATORY: train C-lite (explore/gate/clite_model.py) on one development fold, Simple-BEV v4 recipe (sbev/train.py) with per-stream dropout. Design section 10.

Clean training frames of the fold's split only (fold_items via sbev.data.items_of), uniform draws, seed 0, 25,000 steps of batch 8 x accumulation 5, AdamW 5e-4, OneCycle,
clip 5, bf16 autocast, init from the released camera-only nuScenes checkpoint (sbev.released_init: nc_derived), final weights. Per sample, one of five stream modes (all, no camera,
no GRT, no CFAR, no radar; probabilities explore.gate.clite_model.DROPOUT_P) drawn from (seed, micro-batch). Resumes from last.pt. Run folder: <run-root>/clite_<fold>_s<seed>.

  GPU 1: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python -m explore.gate.clite_train --fold fifth --run-root <OUT>/clite/v4/runs [--smoke]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from explore.gate.clite_data import BothRadarSet  # noqa: E402
from explore.gate.clite_model import DROPOUT_MODES, DROPOUT_P, CLite, dropout_keeps  # noqa: E402
from fusion.dev_split import write_run_config  # noqa: E402
from sbev.common import code_hashes  # noqa: E402
from sbev.data import clean_items, items_of  # noqa: E402
from sbev.model import FOV_COLS  # noqa: E402
from sbev.train import ACCUM, CKPT_EVERY, CLIP, EPS, LR, MICRO, STEPS, VAL_EVERY, VAL_FRAMES, WD, atomic_save, official_ce  # noqa: E402


def loss_of(model, batch, dev, flip_rng=None, drop_rng=None):
    img, grt, meta, gt, kc, kr = batch
    B = len(img)
    kc, kr = kc.float().numpy(), kr.float().numpy()
    kg, kf = kr.copy(), kr.copy()
    if drop_rng is not None:
        dc, dg, df = dropout_keeps(drop_rng, B)
        kc, kg, kf = kc * dc, kg * dg, kf * df
    t = lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(dev)  # noqa: E731
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = model(img.to(dev, non_blocking=True), grt.to(dev).float() / 255.0, meta.to(dev).float(), flip_rng, t(kc), t(kg), t(kf)).float()
    return official_ce(lg, gt.to(dev, non_blocking=True)[:, FOV_COLS], model.net.ce_weight)


@torch.no_grad()
def validate(model, loader, dev) -> float:
    model.eval()
    out = [loss_of(model, b, dev).item() for b in loader]
    model.train()
    return float(np.mean(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", default="fifth", choices=["fifth", "central", "ptbreeze"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--steps", type=int, help="override (smoke only)")
    ap.add_argument("--smoke", action="store_true", help="10 steps: crash test and speed; numbers not read")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    from iq1m_paths import DATA
    from sbev.released_init import CHECKPOINT, load_checkpoint
    dev = a.device
    steps = a.steps or (10 if a.smoke else STEPS)
    run_dir = Path(a.run_root) / f"clite_{a.fold}_s{a.seed}{'_smoke' if a.smoke else ''}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "trained.ok").exists():
        print(f"{run_dir.name}: trained before", flush=True)
        return
    train, val, test = items_of(a.fold)
    items, vitems = clean_items(train), clean_items(val)
    torch.manual_seed(a.seed)
    model = CLite().to(dev)
    init = load_checkpoint(model, DATA / CHECKPOINT)
    model.train()
    draws = np.random.default_rng(a.seed).integers(0, len(items), steps * MICRO * ACCUM)
    cfg = write_run_config(run_dir, train, val, test, fold=a.fold, seed=a.seed, steps=steps, column="clite", label="C-lite (explore): C+R-GRT+CFAR, per-cell gate, per-stream dropout", radar="grt+cfar",
                           protocol="explore-clite", draws=int(len(draws)), micro=MICRO, accum=ACCUM, lr=LR, weight_decay=WD, clip=CLIP, precision="bf16 autocast",
                           training="clean frames only, uniform draws, per-stream dropout", dropout=dict(zip(DROPOUT_MODES, DROPOUT_P)), nc_derived=True, exploratory=True,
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
    val_loader = DataLoader(BothRadarSet(vsel), batch_size=16, num_workers=4)
    start_micro = step * ACCUM
    loader = DataLoader(BothRadarSet(items, order=draws[start_micro * MICRO:]), batch_size=MICRO, shuffle=False, drop_last=True, num_workers=a.workers, pin_memory=True,
                        persistent_workers=True, prefetch_factor=4)
    log = open(run_dir / "log.jsonl", "a")
    print(f"{run_dir.name}: C-lite, {len(items)} clean training frames, {len(draws)} draws, step {step}/{steps}, {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters "
          f"({sum(p.numel() for p in model.gate.parameters())} in the gate), {len(init['reinitialised'])} tensors re-initialised", flush=True)
    t0, s0, acc = time.perf_counter(), step, 0.0
    for k, batch in enumerate(loader):
        mi = start_micro + k
        loss = loss_of(model, batch, dev, np.random.default_rng((a.seed, mi)), np.random.default_rng((a.seed, mi, 1))) / ACCUM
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
            gm = [float(x) for x in model.last_gate.float().mean((0, 2, 3))] if model.last_gate is not None else None
            print(f"step {step}/{steps} loss {acc:.4f} lr {sched.get_last_lr()[0]:.2e} gate {gm} ({rate:.3f} steps/s, {(steps - step) / max(rate, 1e-9) / 3600:.2f} h left)", flush=True)
            log.write(json.dumps({"step": step, "loss": acc, "lr": sched.get_last_lr()[0], "steps_per_s": rate, "gate_mean": gm}) + "\n")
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
