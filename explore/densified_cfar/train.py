"""Densifier: a small U-Net from rasterised CFAR points to clean single-frame LiDAR occupancy (EXPLORATORY, docs/explore/densified-cfar-prereg.md).

  python -m explore.densified_cfar.train train --variant d1_all --gpu 0            # 8,000 steps, then the validation forward (levels)
  python -m explore.densified_cfar.train forward --variant d1_all --sets test_fifth [--thr -1.5] [--levels]
Forward output: OUT/runs/<variant>/<set>.levels.npy (uint8 store quantiser, [n, 638, 256]) and/or <set>.thr<t>.npy (packed bool at logit > t).
GPU seconds are booked on the explore ledger line by the caller (scripts in OUT/logs).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from explore.densified_cfar.common import N_IN, OUT, PAD_AZ, VARIANTS, Points, gt_fov, raster, run_root, select, unpack_gt
from scoreboard.defs import N_FOV, N_RNG, quantise

RECIPE = dict(steps=8000, batch=16, lr=1e-3, wd=1e-4, warmup=0.03, pos_weight=2.0, flip=0.5, seed=0, workers=6)


class Set(Dataset):
    def __init__(self, name: str, variant: str, train: bool) -> None:
        self.p, self.gt = Points(name), gt_fov(name)
        self.sweeps, self.cap = VARIANTS[variant]
        self.train = train

    def __len__(self) -> int:
        return len(self.p)

    def __getitem__(self, i):
        x = raster(select(self.p.get(i), self.sweeps, self.cap), self.sweeps)
        y = np.zeros((PAD_AZ, N_RNG), np.float32)
        y[:N_FOV] = unpack_gt(self.gt[i])
        if self.train and np.random.rand() < RECIPE["flip"]:      # left-right mirror of the FOV block (azimuth channel sign flips with it)
            x[:, :N_FOV] = x[:, N_FOV - 1::-1].copy()
            x[6, :N_FOV] *= -1
            y[:N_FOV] = y[N_FOV - 1::-1].copy()
        return torch.from_numpy(x), torch.from_numpy(y), i


def block(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                         nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, ci=N_IN, ch=(32, 64, 128, 256)):
        super().__init__()
        self.down = nn.ModuleList()
        c = ci
        for co in ch:
            self.down.append(block(c, co))
            c = co
        self.mid = block(ch[-1], ch[-1])
        self.up = nn.ModuleList(block(ch[k] + (ch[k + 1] if k + 1 < len(ch) else ch[-1]), ch[k]) for k in range(len(ch) - 1, -1, -1))
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for d in self.down:
            x = d(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for u, s in zip(self.up, reversed(skips)):
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = u(torch.cat([x, s], 1))
        return self.head(x)[:, 0]


FOLD = "fifth"


def run_dir(variant: str):
    d = run_root(variant, FOLD)
    d.mkdir(parents=True, exist_ok=True)
    return d


def train(a) -> None:
    d = run_dir(a.variant)
    if (d / "model.pt").exists():
        print(f"{d}/model.pt exists, skipping training", flush=True)
        return
    torch.manual_seed(RECIPE["seed"])
    np.random.seed(RECIPE["seed"])
    dev = torch.device("cuda")
    ds = Set(f"train_{FOLD}", a.variant, True)
    g = torch.Generator().manual_seed(RECIPE["seed"])
    sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=RECIPE["steps"] * RECIPE["batch"], generator=g)
    dl = DataLoader(ds, batch_size=RECIPE["batch"], sampler=sampler, num_workers=RECIPE["workers"], pin_memory=False, drop_last=True,
                    persistent_workers=False, worker_init_fn=lambda k: np.random.seed(RECIPE["seed"] * 100 + k))
    model = UNet().to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=RECIPE["lr"], weight_decay=RECIPE["wd"])
    warm = int(RECIPE["warmup"] * RECIPE["steps"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (RECIPE["steps"] - warm))))
    scaler = torch.amp.GradScaler()
    pw = torch.tensor(RECIPE["pos_weight"], device=dev)
    t0, log = time.time(), []
    model.train()
    for step, (x, y, _) in enumerate(dl):
        x, y = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(x)
        loss = F.binary_cross_entropy_with_logits(lg[:, :N_FOV].float(), y[:, :N_FOV], pos_weight=pw)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 200 == 0 or (a.max_steps and step % 50 == 0) or step == RECIPE["steps"] - 1:
            log.append({"step": step, "loss": float(loss.detach()), "s": time.time() - t0})
            print(json.dumps(log[-1]), flush=True)
        if a.max_steps and step + 1 >= a.max_steps:
            break
    if a.max_steps:
        print(f"smoke: {a.max_steps} steps in {time.time() - t0:.1f}s", flush=True)
        return
    torch.save(model.state_dict(), d / "model.pt")
    json.dump({"variant": a.variant, "recipe": RECIPE, "train_s": time.time() - t0, "log": log, "gpu": torch.cuda.get_device_name()}, open(d / "train.json", "w"), indent=1)
    forward_set(model, a.variant, f"val_{FOLD}", None, True, dev)


@torch.no_grad()
def forward_set(model, variant: str, name: str, thr, levels: bool, dev) -> None:
    d = run_dir(variant)
    ds = Set(name, variant, False)
    n = len(ds)
    lv = np.lib.format.open_memmap(d / f"{name}.levels.npy", "w+", np.uint8, (n, N_FOV, N_RNG)) if levels else None
    bn = np.lib.format.open_memmap(d / f"{name}.thr{thr:+.1f}.npy", "w+", np.uint8, (n, N_FOV, 32)) if thr is not None else None
    model.eval()
    t0 = time.time()
    for x, _, idx in DataLoader(ds, batch_size=16, num_workers=RECIPE["workers"], pin_memory=False):
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(x.to(dev)).float()[:, :N_FOV].cpu().numpy()
        idx = idx.numpy()
        if lv is not None:
            lv[idx] = quantise(lg)
        if bn is not None:
            bn[idx] = np.packbits(lg > thr, axis=-1)
    for m in (lv, bn):
        if m is not None:
            m.flush()
    print(f"forward {variant} {name}: {n} frames in {time.time() - t0:.0f}s", flush=True)


def forward(a) -> None:
    dev = torch.device("cuda")
    model = UNet().to(dev)
    model.load_state_dict(torch.load(run_dir(a.variant) / "model.pt", map_location=dev))
    for name in a.sets:
        forward_set(model, a.variant, name, a.thr, a.levels, dev)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["train", "forward"])
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--sets", nargs="+")
    ap.add_argument("--thr", type=float)
    ap.add_argument("--levels", action="store_true")
    ap.add_argument("--fold", default="fifth")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke: stop after this many steps, save nothing")
    a = ap.parse_args()
    global FOLD
    FOLD = a.fold
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    torch.cuda.set_per_process_memory_fraction(0.5)   # cap: at most half the card
    train(a) if a.what == "train" else forward(a)


if __name__ == "__main__":
    main()
