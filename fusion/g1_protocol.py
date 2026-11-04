"""g1r under protocol v1 (10/17, Po-Lin; pre-registered in docs/experiments.md the same day).

g1 (configs/fusion/g1r_v1.yaml = avail_resid_g's head, optimisation, modality dropout and sector mix; LiDAR u_*) trained
on T2 scale-up's assigned frames: every frame of cache/t2_scale/assign with its own scenario (fold_items), resampled to
clean 25 % / each weather x S2, S3 7.5 % (token_adapter_scale.scenario_sampler). Sector mix: the second scenario is one
whose LiDAR is cached at that row (all 11 types on held-out traces; clean / night / mud S2-S3 on GRT's traces); its
camera is mixed in too where that camera variant is cached at the row. Threshold: R1 anchor (camera and LiDAR absent,
FOV cell count = GRT radar's prob >= 3 on the fold's 1,500 validation frames), one threshold for every mode.
Scoring: the fold's test traces, every GT row, 31 scenarios x CLR / CR / R; per-frame Chamfer (m) and F@0.5 m
(precision, recall) to results/chamfer/fusion_<run>_<scen>_<mode>/<trace>/metrics.npz, run = g1r_<fold>_s<seed>;
table results/sweep/<run>.md. Training holds the fold's frames in RAM (~17 GiB): one training at a time.

  python fusion/g1_protocol.py --fold fifth --seed 0
  python fusion/g1_protocol.py --fold fifth --seed 0 --smoke   # 200 steps, 64 test frames, run g1r_smoke (scratch)
"""
import argparse
import json
import os
import sys
import time
import multiprocessing as mp
from collections import deque
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from nrdk.objectives import Occupancy2D  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from eval.fscore_eval import ChamferF  # noqa: E402
from eval.polar_chamfer import PolarChamfer2D  # noqa: E402  (training objective)
from fusion.dataset import (AUX_BY_INPUTS, ENTROPY_CHANNELS, MODALITIES, N_INPUTS, SENSOR_CHANNELS, FusionEvalSet, Item, TraceCache,  # noqa: E402
                            build_input, fov_columns, mix_azimuth, to_uint8)
from fusion.dev_split import atomic_json, write_run_config  # noqa: E402
from fusion.model import build  # noqa: E402
from fusion.token_adapter import FOVM, RES  # noqa: E402
from fusion.token_adapter_scale import FOLDS, MIX, fold_items, scenario_sampler  # noqa: E402
from fusion.train import gpu_input, model_loss, validate  # noqa: E402
from iq1m_paths import CACHE, DATA  # noqa: E402

CFG = yaml.safe_load(open(REPO / "configs/fusion/g1r_v1.yaml"))
INPUTS = CFG["inputs"]
MODES = {"CLR": (), "CR": ("lidar",), "R": ("camera", "lidar")}  # C / L dropped (Po-Lin 10/17): radar-absent modes of the radar-anchored head are empty under R1
GRID = np.arange(-8.0, 3.01, 0.5)
FOLDS_TEST = FOLDS["locations"]
TAU_M = 0.5
GRT_LIDAR = ("clean", "night_s2", "night_s3", "mud_s2", "mud_s3")  # scenarios whose u_ LiDAR GRT's traces have
WIDE_GRID = np.arange(-9.5, 6.01, 0.5)   # protocol v3.1: R1 of a head with no radar anchor, if the count falls off GRID
MAX_COUNT_OFF = 0.5                      # protocol v3.1: such a head's matched count may be off the target by this share, else R1 is not available


class AnchorEdge(AssertionError):
    """R1's cell count falls on the edge of the threshold grid."""


def use_recipe(path) -> None:
    """Another recipe in place of g1r_v1.yaml (protocol v3.1 baselines). Once, before anything reads CFG or INPUTS."""
    global CFG, INPUTS
    CFG = yaml.safe_load(open(path))
    INPUTS = CFG["inputs"]


def spec_of(scen: str) -> dict:
    base = "clean" if scen == "clean" or scen.startswith("night") else scen
    return {"radar": None if CFG.get("no_radar") else base, "lidar": "u_" + base, "camera": "tc_" + scen}


class FrameMemory:
    """Each training frame under its own scenario, copied into RAM once (TraceCache interface, index = item)."""

    def __init__(self, caches: dict[str, TraceCache], items: list[tuple[str, int, str]]) -> None:
        n = len(items)
        self.spec = [spec_of(s) for _, _, s in items]
        self.gt = np.empty((n, 1024, 32), np.uint8)
        self.times = np.empty(n)
        self.main, self.auxs, self.kind = {}, {}, {}
        self.valids = {m: np.ones(n, bool) for m in MODALITIES}
        groups: dict[tuple[str, str], list[int]] = {}
        for k, (t, r, s) in enumerate(items):
            groups.setdefault((t, s), []).append(k)
        for (t, s), ks in sorted(groups.items()):
            ks = np.asarray(ks)
            rows = np.asarray([items[k][1] for k in ks])
            o = np.argsort(rows)
            ks, rows = ks[o], rows[o]
            c = caches[t]
            self.gt[ks], self.times[ks] = c.gt[rows], c.lidar_ts[rows]
            for m in MODALITIES:
                v = spec_of(s)[m]
                if v is None:      # a head with no radar: never read
                    continue
                kind, arr = c._array(m, v)
                if m not in self.main:
                    self.kind[m] = kind
                    self.main[m] = np.empty((n,) + arr.shape[1:], np.uint8)
                assert self.kind[m] == kind, (m, v, kind)
                self.main[m][ks] = arr[rows]
                self.valids[m][ks] = [c.valid(m, v, int(r)) for r in rows]
                if m != "radar" and INPUTS in AUX_BY_INPUTS:
                    src = c._aux_arrays(m, v, INPUTS)
                    if m not in self.auxs:
                        self.auxs[m] = [np.empty((n,) + a.shape[1:], np.uint8) for a in src]
                    for dst, a in zip(self.auxs[m], src):
                        dst[ks] = a[rows]
        self.nbytes = self.gt.nbytes + sum(a.nbytes for a in self.main.values()) + sum(a.nbytes for v in self.auxs.values() for a in v)

    def valid(self, m, v, k):
        assert v == self.spec[k][m]
        return bool(self.valids[m][k])

    def read(self, m, v, k):
        assert v == self.spec[k][m]
        a = self.main[m][k]
        return a.astype(np.float32) / 255.0 if self.kind[m] == "prob" else np.unpackbits(a, axis=-1, count=256).astype(np.float32)

    def aux(self, m, v, k, inputs=None):
        assert v == self.spec[k][m]
        return tuple(a[k] for a in self.auxs[m])

    def target(self, k):
        return np.unpackbits(self.gt[k], axis=-1, count=256).astype(bool)

    def time(self, k):
        return float(self.times[k])


class TrainSet(Dataset):
    """Draw j of the resampled sequence -> frame draws[j] under its own scenario, modality dropout, sector mix."""

    def __init__(self, mem, caches, items, draws, fov, seed, grt):
        self.mem, self.caches, self.items, self.draws, self.fov, self.seed, self.grt = mem, caches, items, draws, fov, seed, grt
        self.has = {}

    def __len__(self):
        return len(self.draws)

    def cached(self, t, m, v, row):
        if (t, m, v) not in self.has:
            self.has[(t, m, v)] = self.caches[t].has(m, v)
        return self.has[(t, m, v)] and self.caches[t].valid(m, v, row)

    def __getitem__(self, j):
        k = int(self.draws[j])
        t, row, scen = self.items[k]
        spec = self.mem.spec[k]
        rng = np.random.default_rng((self.seed, j))
        drop = {m for m, p in CFG["modality_dropout"].items() if rng.random() < p}
        if all(m in drop for m in MODALITIES):
            drop.discard("radar")  # never remove every sensor
        if spec["radar"] is None and {"camera", "lidar"} <= drop:
            drop.discard(str(rng.choice(["camera", "lidar"])))  # the same rule for a head with no radar: one comes back at random
        drop = frozenset(drop)
        x = build_input(self.mem, k, spec, self.fov, drop, INPUTS)
        if rng.random() < CFG["augment"]["mix_p"]:
            other = spec_of(str(rng.choice(GRT_LIDAR if t in self.grt else list(MIX))))
            sensors = ["lidar"] + (["camera"] if self.cached(t, "camera", other["camera"], row) else [])
            ospec = {"radar": None, "lidar": other["lidar"], "camera": other["camera"] if "camera" in sensors else None}
            lo, hi = CFG["augment"]["sector_deg"]
            az = np.linspace(-90.0, 90.0, 1024)
            cols = np.abs(az - rng.uniform(-56.0, 56.0)) <= rng.uniform(lo, hi) / 2
            x = mix_azimuth(x, build_input(self.caches[t], row, ospec, self.fov, drop, INPUTS), cols, sensors)
        return to_uint8(x), torch.from_numpy(self.mem.target(k))


class ValSet(Dataset):
    """Validation frames under their own scenario (or a fixed spec), from the NAS caches."""

    def __init__(self, caches, items, fov, spec=None):
        self.caches, self.items, self.fov, self.spec = caches, items, fov, spec

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        t, row, scen = self.items[k]
        spec = self.spec or spec_of(scen)
        x = build_input(self.caches[t], row, spec, self.fov, frozenset(), INPUTS)
        return to_uint8(x), torch.from_numpy(self.caches[t].target(row)), torch.zeros(1)


def drop_channels(x: torch.Tensor, drop) -> torch.Tensor:
    """= build_input(..., drop): a dropped sensor's map, availability channels and present flag are 0."""
    x = x.clone()
    channels = ENTROPY_CHANNELS if x.shape[1] == N_INPUTS["entropy"] else SENSOR_CHANNELS
    for m in drop:
        x[:, [c for c in channels[m] if c < x.shape[1]] + [3 + MODALITIES.index(m)]] = 0
    return x


def fscore(args) -> np.ndarray:
    p, g = args
    return ChamferF(TAU_M / RES).frame(p, g)


def objective_of():
    obj = Occupancy2D(range_weighted=True, positive_weight=float(CFG.get("loss", {}).get("positive_weight", 1.0)), bce_weight=0.9)
    obj.chamfer = PolarChamfer2D(mode="chamfer", az_min=obj.az_min, az_max=obj.az_max)
    return obj


def train(model, caches, train_items, val_items, fov, seed, steps, run_dir, dev, grt):
    tc = CFG["train"]
    t0 = time.perf_counter()
    mem = FrameMemory(caches, train_items)
    print(f"loaded {len(train_items)} training frames into RAM: {mem.nbytes / 2**30:.1f} GiB in {time.perf_counter() - t0:.0f}s", flush=True)
    draws = np.fromiter(scenario_sampler(train_items, steps * tc["batch"], seed), np.int64)
    loader = DataLoader(TrainSet(mem, caches, train_items, draws, fov, seed, grt), batch_size=tc["batch"], shuffle=False,
                        drop_last=True, num_workers=tc["workers"], pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(ValSet(caches, val_items[:tc["val_frames"]], fov), batch_size=32, num_workers=tc["workers"])
    obj = objective_of()
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=steps)
    log = open(run_dir / "log.jsonl", "w")
    best, bad, step, start = float("inf"), 0, 0, time.perf_counter()
    model.train()
    for x, y in loader:
        x, y = gpu_input(x, dev), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model_loss(model, obj, x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        step += 1
        if step % 50 == 0:
            log.write(json.dumps({"step": step, "loss": loss.item()}) + "\n")
        if step % tc["val_every"] == 0 or step == steps:
            val = validate(model, obj, val_loader, dev)
            print(f"step {step}/{steps} loss {loss.item():.4f} val {val:.4f} ({step / (time.perf_counter() - start):.2f} it/s)", flush=True)
            log.write(json.dumps({"step": step, "val_loss": val}) + "\n")
            log.flush()
            if val < best:
                best, bad = val, 0
                tmp = run_dir / f".best.{os.getpid()}.tmp"
                torch.save(model.state_dict(), tmp)
                os.replace(tmp, run_dir / "best.pt")
            else:
                bad += 1
            if bad >= tc["patience"]:
                break
        if step >= steps:
            break
    (run_dir / "trained.ok").write_text(json.dumps({"best_val": best, "steps": step}))


@torch.no_grad()
def anchor(model, caches, val, fov, dev, grid=None) -> float:
    """R1: camera and LiDAR absent, the FOV cell count over the validation frames = GRT radar's (prob >= 3)."""
    grid = GRID if grid is None else grid
    fovt = torch.from_numpy(FOVM).to(dev)[None, :, None]
    cnt = np.zeros(len(grid))
    spec = {"radar": "clean", "lidar": None, "camera": None}
    for x, _, _ in DataLoader(ValSet(caches, val, fov, spec), batch_size=32, num_workers=CFG["train"]["workers"]):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(gpu_input(x, dev)).float().masked_fill(~fovt, -1e9)
        cnt += np.array([(lg > th).sum().item() for th in grid])
    target = 0
    for t in sorted({v[0] for v in val}):
        p = np.load(CACHE / "radar_bev/clean" / t / "prob.npy", mmap_mode="r")
        target += sum(int((np.asarray(p[r])[FOVM] >= 3).sum()) for tt, r, _ in val if tt == t)
    i = int(np.argmin(np.abs(cnt - target)))
    if not 0 < i < len(grid) - 1:
        raise AnchorEdge(f"anchor at the grid edge: {grid[i]}")
    return float(grid[i]), {"radar_cells": int(target), "cells": dict(zip(grid.round(1).tolist(), cnt.astype(int).tolist())), "count_ratio": float(cnt[i] / max(target, 1))}


def fit_threshold(model, caches, val, fov, dev) -> dict:
    """R1 of protocol v3.1. The gated head (radar-anchored) asserts as protocol v3. A head with no radar anchor may use WIDE_GRID; if the count still falls off,
    or misses by more than MAX_COUNT_OFF, R1 is not available for that run and its other operating points stand (docs/designs/baselines-clean-split.md)."""
    rule = "R1 anchor (camera and LiDAR absent)"
    if CFG["model"].get("type") == "gated":
        thr, info = anchor(model, caches, val, fov, dev)
        return {"chosen": thr, "rule": rule, "protocol": "v3.1", **info}
    try:
        thr, info = anchor(model, caches, val, fov, dev)
    except AnchorEdge:
        try:
            thr, info = anchor(model, caches, val, fov, dev, WIDE_GRID)
            rule += ", wide grid"
        except AnchorEdge as e:
            return {"chosen": None, "rule": rule, "protocol": "v3.1", "reason": str(e)}
    if abs(info["count_ratio"] - 1) > MAX_COUNT_OFF:
        return {"chosen": None, "rule": rule, "protocol": "v3.1", "reason": f"count ratio {info['count_ratio']:.2f} at {thr}", **info}
    return {"chosen": thr, "rule": rule, "protocol": "v3.1", **info}


def mode_key(spec: dict, drop) -> tuple:
    """What a mode's input depends on: the kept sensors' variants (and the kept part of a mix)."""
    kept = [m for m in MODALITIES if m not in drop]
    mix = spec.get("mix") or {}
    return tuple((m, spec[m]) for m in kept) + tuple(sorted((k, str(v)) for k, v in mix.items() if k in kept or k == "sector_deg"
                                                          and any(m in mix for m in kept)))


@torch.no_grad()
def score(model, caches, test, fov, thr, run, dev, limit=None) -> dict:
    """Every scenario x mode; a mode whose input repeats an earlier scenario's (e.g. R under night = R under clean) is
    copied, not recomputed. Chamfer and F@0.5 m both from eval/fscore_eval.ChamferF (KD-tree, CPU; equals the GPU
    PolarChamfer2D to < 1e-6 m, checked 10/17)."""
    fovt = torch.from_numpy(FOVM).to(dev)[None, :, None]
    scen = CFG["scenarios"] | CFG["eval_scenarios"]
    res, seen = {}, {}
    out_dir = lambda name, m, t: DATA / "results/chamfer" / f"fusion_{run}_{name}_{m}" / t  # noqa: E731
    with mp.get_context("spawn").Pool(8) as pool:
        pending = deque()  # bounds the frames queued for the CPU scorer (~16 MB per entry)
        for name, spec in scen.items():
            for t in test:
                c = caches[t]
                n = len(c.ts) if limit is None else min(limit, len(c.ts))
                todo = {m: d for m, d in MODES.items() if not (limit is None and (out_dir(name, m, t) / "metrics.npz").exists())}
                new = {m: d for m, d in todo.items() if (t, mode_key(spec, d)) not in seen}
                if new:
                    ds = FusionEvalSet(caches, [Item(t, i) for i in range(n)], spec, fov, frozenset(), INPUTS)
                    acc, first = {m: [] for m in new}, True
                    for x, y, _ in DataLoader(ds, batch_size=32, num_workers=CFG["train"]["workers"]):
                        g = (y.to(dev) & fovt).cpu().numpy()
                        for m, drop in new.items():
                            xm = drop_channels(x, drop)
                            if first:  # the channel-zeroing shortcut must equal building the input without those sensors
                                ref = to_uint8(build_input(c, 0, spec, fov, frozenset(drop), INPUTS, c.time(0)))
                                assert torch.equal(xm[0], ref), (name, m)
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                p = ((model(gpu_input(xm, dev)).float() > thr) & fovt).cpu().numpy()
                            acc[m].append(pool.map_async(fscore, list(zip(p, g))))
                            pending.append(acc[m][-1])
                            while len(pending) > 40:
                                pending.popleft().wait()
                        first = False
                    for m in new:
                        f = np.concatenate([np.stack(a.get()) for a in acc[m]])
                        seen[(t, mode_key(spec, new[m]))] = f
                for m in todo:
                    f = seen[(t, mode_key(spec, todo[m]))]
                    prec, rec = f[:, 1], f[:, 2]
                    d = out_dir(name, m, t)
                    d.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(d / "metrics.npz", chamfer_m=f[:, 0] * RES, chamfer_bins=f[:, 0], p05=prec, r05=rec,
                                        f05=np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-9), 0.0), ts=c.ts[:n])
            for m in MODES:
                z = [np.load(out_dir(name, m, t) / "metrics.npz") for t in test]
                res[f"{name}/{m}"] = {"chamfer_m": float(np.concatenate([a["chamfer_m"] for a in z]).mean()),
                                      "f05": float(np.concatenate([a["f05"] for a in z]).mean())}
            print(f"TEST {name:16s} " + " ".join(f"{m} {res[f'{name}/{m}']['chamfer_m']:.3f}/{res[f'{name}/{m}']['f05']:.2f}" for m in MODES), flush=True)
    return res


def ci(fold: str, short: str, seed: int, run: str) -> None:
    """Paired block bootstrap (eval/bootstrap_ci.py, 10 s blocks) per test trace: g1r C+R vs T2 C+R of the same seed on
    the 21 rows + camera absent, and g1r C+L+R vs T2+L of the same seed on the claim-2 rows."""
    import subprocess
    t2 = {0: {"central": "t2s_central_r1"}.get(short, f"t2s_{short}"), 1: f"t2s2_{short}"}[seed]
    t2l = f"t2lu_{short}" if seed == 0 else f"t2lu2_{short}"
    rows = ["clean"] + [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (1, 2, 3, 4)]
    pairs = [(f"fusion_{run}_{r}_CR", f"{t2}_{r}_CR") for r in rows]
    pairs += [(f"fusion_{run}_clean_R", f"{t2}_cam_absent_CR")]
    from fusion.token_adapter_lidar_scale import ROWS as L_ROWS
    for k in L_ROWS:
        g = {"clean_CLR": "clean_CLR", "clean_noL": "clean_CR"}.get(k, f"{k}_CLR")
        pairs.append((f"fusion_{run}_{g}", f"{t2l}_{k}"))
    for t in FOLDS_TEST[fold]:
        args = [a for p in pairs for a in ("--pair", *p)]
        subprocess.run([sys.executable, str(REPO / "eval/bootstrap_ci.py"), *args, "--trace", t,
                        "--name", f"ci_{run}_{t.replace('/', '_')}"], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", required=True, choices=["fifth", "shadyside.central", "ptbreeze"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", choices=["all", "train", "eval", "ci", "fit"], default="all",
                    help="train holds ~17 GiB RAM; eval does not; ci = paired block bootstrap vs T2 of the same seed; fit = train and R1, then stop (protocol v3.1)")
    ap.add_argument("--run-root", required=True, help="where runs live")
    ap.add_argument("--name", help="run name under --run-root; default g1r_<fold>_s<seed>")
    ap.add_argument("--recipe", help="config in place of configs/fusion/g1r_v1.yaml")
    ap.add_argument("--workers", type=int, help="training loader workers (at least 1). Batches do not depend on it: samples are seeded by (seed, position)")
    args = ap.parse_args()
    if args.recipe:
        use_recipe(args.recipe)
    if args.workers:
        CFG["train"]["workers"] = args.workers
    short = {"fifth": "fifth", "shadyside.central": "central", "ptbreeze": "ptbreeze"}[args.fold]
    run = (args.name or f"g1r_{short}_s{args.seed}") + ("_smoke" if args.smoke else "")
    if args.stage == "ci":
        return ci(args.fold, short, args.seed, run)
    run_dir = Path(args.run_root) / run
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = args.device
    fov_cfg = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    fov = fov_columns(fov_cfg["az_min"], fov_cfg["az_max"])
    assert np.array_equal(fov, FOVM)
    train_items, val, test = fold_items(args.fold)
    val = [val[k] for k in np.random.default_rng(0).permutation(len(val))[:1500]]  # = T2's validation frames
    steps = 200 if args.smoke else CFG["train"]["steps"]
    if args.smoke:
        from scripts.t2_scale_assign import HELD  # smoke: held-out frames only (needs no new radar cache)
        train_items = [x for x in train_items if x[0] in HELD][:3000]
        val = val[:200]
    from scripts.t2_scale_assign import grt_train
    grt = set(grt_train())
    caches = {t: TraceCache(CACHE, t) for t in {x[0] for x in train_items + val} | set(test)}
    model = build(CFG["model"], INPUTS).to(dev)
    model.aux_weight = float(CFG["model"].get("aux_weight", 0.3))
    model.gate_weight = float(CFG["model"].get("gate_weight", 0.0))
    model.gate_tau = float(CFG["model"].get("gate_tau", 0.5))
    model.gate_pos = float(CFG["model"].get("gate_pos", 9.0))
    print(f"{run}: train {len(train_items)}, val {len(val)}, test {test}, steps {steps}, recipe {args.recipe or 'g1r_v1'}", flush=True)
    recipe = args.recipe or REPO / "configs/fusion/g1r_v1.yaml"
    write_run_config(run_dir, train_items, val, test, recipe=recipe, fold=args.fold, seed=args.seed, steps=steps)
    if not (run_dir / "trained.ok").exists():
        if args.stage == "eval":
            sys.exit(f"{run}: not trained yet")
        train(model, caches, train_items, val, fov, args.seed, steps, run_dir, dev, grt)
    if args.stage == "train":
        return
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=dev))
    model.eval()
    if args.stage == "fit":
        extra = {"entropy_ref": model.ref.tolist()} if hasattr(model, "ref") else {}
        write_run_config(run_dir, train_items, val, test, recipe=recipe, fold=args.fold, seed=args.seed, steps=steps, **extra)
        if not CFG.get("no_radar"):      # a head with no radar has no R1
            atomic_json(run_dir / "threshold.json", fit_threshold(model, caches, val, fov, dev))
        print("DONE", run, flush=True)
        return
    thr_f = run_dir / "threshold.json"
    if not thr_f.exists():
        thr, info = anchor(model, caches, val, fov, dev)
        atomic_json(thr_f, {"chosen": thr, "rule": "R1 anchor (camera and LiDAR absent)", **info})
    thr = json.load(open(thr_f))["chosen"]
    print(f"threshold (R1 anchor) {thr}", flush=True)
    res = score(model, caches, test, fov, thr, run, dev, 64 if args.smoke else None)
    json.dump({"fold": args.fold, "seed": args.seed, "threshold": thr, "train_frames": len(train_items), "test": res},
              open(run_dir / "test_summary.json", "w"), indent=2)
    lines = [f"# {run}: g1 under protocol v1 (fold {args.fold}, seed {args.seed}, threshold {thr}, R1 anchor)\n",
             "Mean Chamfer (m) / F@0.5 m, frames pooled over the fold's test traces, every GT row.\n",
             "| scenario | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)]
    for name in CFG["scenarios"] | CFG["eval_scenarios"]:
        lines.append(f"| {name} | " + " | ".join(f"{res[f'{name}/{m}']['chamfer_m']:.3f} / {res[f'{name}/{m}']['f05']:.2f}" for m in MODES) + " |")
    (DATA / "results/sweep" / f"{run}.md").write_text("\n".join(lines) + "\n")
    print("DONE", run, flush=True)


if __name__ == "__main__":
    assert spec_of("night_s3") == {"radar": "clean", "lidar": "u_clean", "camera": "tc_night_s3"}
    assert spec_of("mud_s2") == {"radar": "mud_s2", "lidar": "u_mud_s2", "camera": "tc_mud_s2"}
    main()
