"""Where a Track A training step spends its time (infra item 2, 2026-11-12). Read-only: imports sbev.train / sbev.data / sbev.model unchanged, writes one JSON.

  loader  single-process __getitem__ split into image / radar / GT reads, then the DataLoader (the run's workers / prefetch) alone, no GPU
  gpu     real batches held on the GPU: forward, backward, clip + AdamW per optimiser step (5 micro-batches of 8), timed with synchronisation; variants that change
          only how the same arithmetic is scheduled (cudnn.benchmark, channels_last) and ones that change the arithmetic (TF32 matmul, torch.compile, sbev.fast_lift) are timed alike
  --ops   torch.profiler table of one optimiser step;  --equiv N   old path twice and sbev.fast_lift once, N steps from one init on the same batches
  full    the run's own loop (loader + step) for a few optimiser steps: steps/s and the share of wall time spent waiting for a batch

  python scripts/profile_train_step.py --column sbev_grt --fold fifth --device cuda:1 --out /tmp/prof.json
"""
import argparse
import json
import time
from contextlib import contextmanager

import numpy as np
import torch
from torch.utils.data import DataLoader

from sbev import train as T
from sbev.common import COLUMNS, model_kind
from sbev.data import RowSet, Sources, clean_items, items_of
from sbev import fast_lift
from sbev.model import SimpleBEVOcc


def sync(dev):
    torch.cuda.synchronize(dev)


@contextmanager
def clock(acc: dict, key: str, dev=None):
    if dev is not None:
        sync(dev)
    t = time.perf_counter()
    yield
    if dev is not None:
        sync(dev)
    acc[key] = acc.get(key, 0.0) + time.perf_counter() - t


def loader_profile(items, kind, draws, n_single: int, n_batches: int, workers: int) -> dict:
    src, acc = Sources(kind), {}
    for j in draws[:n_single]:
        t, row, spec = items[int(j)]
        with clock(acc, "image"):
            src.image(t, row, spec["camera"])
        with clock(acc, "radar"):
            src.radar_input(t, row, spec["radar"])
        with clock(acc, "gt"):
            src.gt(t, row)
    single = {k: 1e3 * v / n_single for k, v in acc.items()}
    dl = DataLoader(RowSet(items, kind, order=draws[n_single:]), batch_size=T.MICRO, shuffle=False, drop_last=True, num_workers=workers, pin_memory=True,
                    persistent_workers=True, prefetch_factor=4)
    it = iter(dl)
    next(it)                                    # worker start-up excluded
    t0 = time.perf_counter()
    for _ in range(n_batches):
        next(it)
    dt = time.perf_counter() - t0
    del it, dl                                  # shuts the persistent workers down before the GPU phase
    return {"single_process_ms_per_sample": single, "dataloader_samples_per_s": n_batches * T.MICRO / dt, "workers": workers,
            "dataloader_optimiser_steps_per_s_max": n_batches / T.ACCUM / dt}


def make_model(kind, dev, seed=0):
    from iq1m_paths import DATA
    from sbev.released_init import CHECKPOINT, load_checkpoint
    torch.manual_seed(seed)
    m = SimpleBEVOcc(model_kind(kind)).to(dev)
    load_checkpoint(m, DATA / CHECKPOINT)
    m.train()
    return m


def gpu_profile(model, batches, dev, steps: int, seed=0, warm=2) -> dict:
    opt = torch.optim.AdamW(model.parameters(), lr=T.LR, weight_decay=T.WD, eps=T.EPS)
    acc, mi = {}, 0
    for s in range(warm + steps):
        if s == warm:
            acc = {}
        for b in batches:
            with clock(acc, "forward", dev):
                loss = T.loss_of(model, b, dev, np.random.default_rng((seed, mi))) / T.ACCUM
            with clock(acc, "backward", dev):
                loss.backward()
            loss.item()
            mi += 1
        with clock(acc, "clip_opt", dev):
            torch.nn.utils.clip_grad_norm_(model.parameters(), T.CLIP)
            opt.step()
            opt.zero_grad(set_to_none=True)
    per = {k: v / steps for k, v in acc.items()}
    tot = sum(per.values())
    return {"s_per_step": per, "total_s_per_step": tot, "steps_per_s": 1 / tot, "peak_mem_gb": torch.cuda.max_memory_allocated(dev) / 2**30}


def full_profile(model, items, kind, draws, dev, steps: int, workers: int, seed=0) -> dict:
    opt = torch.optim.AdamW(model.parameters(), lr=T.LR, weight_decay=T.WD, eps=T.EPS)
    dl = DataLoader(RowSet(items, kind, order=draws), batch_size=T.MICRO, shuffle=False, drop_last=True, num_workers=workers, pin_memory=True,
                    persistent_workers=True, prefetch_factor=4)
    it, wait, n = iter(dl), 0.0, (steps + 1) * T.ACCUM
    for k in range(n):
        if k == T.ACCUM:                        # first optimiser step (start-up) excluded
            sync(dev)
            t0, wait = time.perf_counter(), 0.0
        t = time.perf_counter()
        b = next(it)
        wait += time.perf_counter() - t
        loss = T.loss_of(model, b, dev, np.random.default_rng((seed, k))) / T.ACCUM
        loss.backward()
        loss.item()
        if (k + 1) % T.ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), T.CLIP)
            opt.step()
            opt.zero_grad(set_to_none=True)
    sync(dev)
    dt = time.perf_counter() - t0
    del it, dl
    return {"steps_per_s": steps / dt, "loader_wait_share": wait / dt}


def ops_profile(items, kind, draws, dev, out) -> None:
    from torch.profiler import ProfilerActivity, profile
    batches = list(DataLoader(RowSet(items, kind, order=draws[:T.MICRO * T.ACCUM]), batch_size=T.MICRO, num_workers=4))
    model = make_model(kind, dev)
    gpu_profile(model, batches, dev, 1)                     # warm-up
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        gpu_profile(model, batches, dev, 1, warm=0)
    table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30, max_name_column_width=70)
    print(table, flush=True)
    open(out, "w").write(table)


def train_steps(model, batches, dev, seed=0) -> list:
    """The recipe's optimiser steps (sbev.train: AdamW, OneCycle over 25,100 steps, clip 5, 5 micro-batches of 8) on fixed batches; losses per step."""
    opt = torch.optim.AdamW(model.parameters(), lr=T.LR, weight_decay=T.WD, eps=T.EPS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, T.LR, T.STEPS + 100, pct_start=0.05, cycle_momentum=False, anneal_strategy="linear")
    losses, acc = [], 0.0
    for mi, b in enumerate(batches):
        loss = T.loss_of(model, b, dev, np.random.default_rng((seed, mi))) / T.ACCUM
        loss.backward()
        acc += loss.item()
        if (mi + 1) % T.ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), T.CLIP)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(acc)
            acc = 0.0
    return losses


def equivalence(items, kind, draws, dev, steps, out, names=("old_a", "old_b", "fast_lift")) -> None:
    batches = list(DataLoader(RowSet(items, kind, order=draws[:steps * T.MICRO * T.ACCUM]), batch_size=T.MICRO, num_workers=8))
    runs = {}
    for name in names:
        model = make_model(kind, dev)
        if "fast_lift" in name:
            fast_lift.enable(model)
        if "compile_net" in name:
            model.net = torch.compile(model.net)
        sync(dev)
        t = time.perf_counter()
        losses = train_steps(model, batches, dev)
        sync(dev)
        runs[name] = {"losses": losses, "wall_s_per_step_incl_warmup_and_compile": (time.perf_counter() - t) / steps,
                      "w": torch.cat([p.detach().float().flatten().cpu() for p in model.parameters()])}
        print(name, runs[name]["wall_s_per_step_incl_warmup_and_compile"], losses[-3:], flush=True)
        del model
        torch.cuda.empty_cache()
    w0 = torch.cat([p.detach().float().flatten().cpu() for p in make_model(kind, dev).parameters()])
    res = {"steps": steps, "wall_s_per_step_incl_warmup_and_compile": {k: r["wall_s_per_step_incl_warmup_and_compile"] for k, r in runs.items()}, "losses": {k: r["losses"] for k, r in runs.items()}}
    for a_, b_ in [("old_a", "old_b")] + [(o, n) for n in names if not n.startswith("old") for o in ("old_a", "old_b")]:
        dw = runs[a_]["w"] - runs[b_]["w"]
        res[f"{a_}_vs_{b_}"] = {"weight_diff_rel_to_update": (dw.norm() / (runs[a_]["w"] - w0).norm()).item(),
                                "max_abs_loss_diff": float(np.max(np.abs(np.subtract(runs[a_]["losses"], runs[b_]["losses"]))))}
        print(a_, b_, res[f"{a_}_vs_{b_}"], flush=True)
    json.dump(res, open(out, "w"), indent=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--column", default="sbev_grt", choices=[c for c in COLUMNS if c != "rgrt"])
    ap.add_argument("--fold", default="fifth")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=6, help="timed optimiser steps per GPU variant")
    ap.add_argument("--full-steps", type=int, default=20)
    ap.add_argument("--variants", default="base,benchmark,channels_last,tf32,compile")
    ap.add_argument("--skip-loader", action="store_true")
    ap.add_argument("--equiv", type=int, default=0, help="N optimiser steps from one init on the same batches: old path twice, fast_lift once; loss and weight differences")
    ap.add_argument("--equiv-runs", default="old_a,old_b,fast_lift", help="runs of --equiv (names: old_*, fast_lift, compile_net, fast_lift_compile_net)")
    ap.add_argument("--ops", action="store_true", help="torch.profiler table of one optimiser step (top CUDA ops) instead of the timings")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, kind = a.device, COLUMNS[a.column][1]
    train, _, _ = items_of(a.fold)
    items = clean_items(train)
    draws = np.random.default_rng(1234).integers(0, len(items), 100000)    # not a run's draws: profiling only
    if a.ops:
        return ops_profile(items, kind, draws, dev, a.out)
    if a.equiv:
        return equivalence(items, kind, draws, dev, a.equiv, a.out, tuple(a.equiv_runs.split(",")))
    res = {"column": a.column, "fold": a.fold, "gpu": torch.cuda.get_device_name(dev), "torch": torch.__version__, "train_items": len(items)}
    if not a.skip_loader:
        res["loader"] = loader_profile(items, kind, draws, 200, 100, a.workers)
        print(json.dumps(res["loader"]), flush=True)
    batches = list(DataLoader(RowSet(items, kind, order=draws[:T.MICRO * T.ACCUM]), batch_size=T.MICRO, num_workers=4))
    res["gpu"] = {}
    for v in a.variants.split(","):
        torch.backends.cudnn.benchmark = v == "benchmark"
        torch.backends.cuda.matmul.allow_tf32 = v == "tf32"
        torch.cuda.reset_peak_memory_stats(dev)
        model = make_model(kind, dev)
        if v == "channels_last":
            model = model.to(memory_format=torch.channels_last)
        if v == "compile":
            model.net.encoder = torch.compile(model.net.encoder)
        if "fast_lift" in v:
            fast_lift.enable(model)
        if "compile_net" in v:
            model.net = torch.compile(model.net)
        try:
            res["gpu"][v] = gpu_profile(model, batches, dev, a.steps)
        except Exception as e:  # noqa: BLE001  (a variant that does not run is a result)
            res["gpu"][v] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        print(v, json.dumps(res["gpu"][v]), flush=True)
        del model
        torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.full_steps:
        res["full"] = full_profile(make_model(kind, dev), items, kind, draws[5000:], dev, a.full_steps, a.workers)
        print("full", json.dumps(res["full"]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
