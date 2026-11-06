"""RAA (Radar-Anchored Adapter) under protocol v3 (10/18, Po-Lin; docs/experiments.md "Protocol v3 (10/18)"; v2 settings).

RAA (R+C) = the decoder-token adapter of fusion/token_adapter_scale.py (t2s recipe unchanged: 20,000 steps, lr 3e-4,
camera dropout 0.35, same architecture), the only change being the data sampling: the assigned frames drawn by
token_adapter_scale.scenario_sampler (clean 25 %, each weather x S2 / S3 7.5 %, with replacement, seeded with the run).
RAA (R+C+L) = fusion/token_adapter_lidar.py's LiDAR branch, fine-tuned 8,000 steps from the v2 RAA (R+C) of the same
fold and seed with the L2u augmentation unchanged (fog ring r0 ~ U(0.6, 10) m, LiDAR-only sector p 0.3, LiDAR dropout
0.3, camera dropout 0.35, u_* inputs), same sampler.
Threshold: R1 anchor (camera and LiDAR absent, FOV cell count = GRT radar's prob >= 3 on the fold's 1,500 validation
frames), one value per run. Scoring: every GT row of the fold's test traces, GRT run live per radar variant, the 31
scenarios of configs/fusion/g1r_v1.yaml (the same list as RALF); modes RAA (R+C): CR, R (camera absent); RAA (R+C+L):
CLR, CR (LiDAR absent), R. Chamfer and F@0.5 m from eval/fscore_eval.ChamferF (as RALF), per frame to
results/chamfer/<run>_<scenario>_<mode>/<trace>/metrics.npz; run = raa_rc_<fold>_s<seed> / raa_rcl_<fold>_s<seed>.

  python fusion/raa_protocol.py --kind rc --fold fifth --seed 0
  python fusion/raa_protocol.py --kind rcl --fold fifth --seed 0
  python fusion/raa_protocol.py --kind rc --fold fifth --seed 0 --smoke   # 200 steps, 64 frames, 2 radar variants
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from collections import deque
from contextlib import nullcontext
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "bev"))

import numpy as np  # noqa: E402
import optree  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import fusion.token_adapter_lidar as TL  # noqa: E402
from fusion.dev_split import atomic_json, write_run_config  # noqa: E402
import fusion.token_adapter_scale as TS  # noqa: E402
from augment.lidar_corrupt import sector_mask  # noqa: E402
from bev.grt_tokens_rows import load_grt, rows_loader  # noqa: E402
from eval.fscore_eval import ChamferF  # noqa: E402
from fusion.token_adapter import FOVM, N_RNG, RES, TokenAdapter, cam_cols, load_unpatch, patches  # noqa: E402
from iq1m_paths import DATA  # noqa: E402
import detect.head_v3 as HV  # noqa: E402

TL.PREFIX, TL.RING_MIN = "u_", 0.6
CFG = yaml.safe_load(open(REPO / "configs/fusion/g1r_v1.yaml"))
SCEN = CFG["scenarios"] | CFG["eval_scenarios"]                       # the 31 scored scenarios (same as RALF)
SHORT = {"fifth": "fifth", "shadyside.central": "central", "ptbreeze": "ptbreeze"}
MODES = {"rc": {"CR": ("lidar",), "R": ("camera", "lidar")},                # RAA (R+C) has no LiDAR input
         "rcl": {"CLR": (), "CR": ("lidar",), "R": ("camera", "lidar")}}
GRID = np.arange(-8.0, 3.01, 0.5)                                     # = RALF's
TAU_M = 0.5
C = DATA / "results/chamfer"


def run_name(kind: str, fold: str, seed: int) -> str:
    return f"raa_{kind}_{SHORT[fold]}_s{seed}"


def fscore(args) -> np.ndarray:
    p, g = args
    return ChamferF(TAU_M / RES).frame(p, g)


def mode_key(spec: dict, drop) -> tuple:
    """What a mode's input depends on (radar always kept): kept sensors' variants and the kept part of a mix."""
    mix = spec.get("mix") or {}
    kept = [m for m in ("camera", "lidar") if m not in drop]
    return (spec["radar"],) + tuple((m, spec[m], mix.get(m)) for m in kept) + ((mix.get("sector_deg"),) if any(m in mix for m in kept) else ())


class V2Src(TL.LSrc):
    """LSrc + per-azimuth sector mixing (smoke-plume scenario) and LiDAR 'full_dropout' = absent, at test time."""

    def _cam_raw(self, cv: str, row: int):
        self.camera(cv, row)  # opens the arrays
        occ, ent, qual, valid = self.cam[cv]
        if valid is not None and not valid[row]:
            return None
        return (np.unpackbits(np.asarray(occ[row]), axis=-1, count=N_RNG).astype(np.float32), np.asarray(ent[row]).copy(),
                np.asarray(qual[row]).copy())

    def cam_feat(self, spec: dict, row: int, t: float) -> np.ndarray:
        cv, mix = spec["camera"], spec.get("mix") or {}
        if "camera" not in mix:
            return self.camera(cv, row)
        a, b = self._cam_raw(cv, row), self._cam_raw(mix["camera"], row)
        if a is None or b is None:
            return self.camera(cv, row)
        cols = sector_mask(t, float(mix["sector_deg"]))
        coarse = cols.reshape(256, 4).any(1)
        bits, ent, qual = a
        bits[cols], ent[coarse], qual[:, coarse] = b[0][cols], b[1][coarse], b[2][:, coarse]
        bits[~FOVM] = 0.0
        return np.concatenate([patches(bits), cam_cols(ent, qual), np.ones((1024, 1), np.float32)], 1)

    def _lid_raw(self, v: str, row: int):
        self.lidar(v, row)  # opens the arrays
        occ, obs = self.cam["L:" + v]
        return np.unpackbits(np.asarray(occ[row]), axis=-1, count=N_RNG).astype(np.float32), np.asarray(obs[row]).astype(np.float32) / 255.0

    def lid_feat(self, spec: dict, row: int, t: float) -> np.ndarray:
        v, mix = spec["lidar"], spec.get("mix") or {}
        if v == "full_dropout":
            return TL.NO_LID
        if "lidar" not in mix:
            return self.lidar(v, row)
        (bits, ob), (b2, o2) = self._lid_raw(v, row), self._lid_raw(mix["lidar"], row)
        cols = sector_mask(t, float(mix["sector_deg"]))
        coarse = cols.reshape(256, 4).any(1)
        bits[cols], ob[coarse] = b2[cols], o2[coarse]
        bits[~FOVM] = 0.0
        o = ob.reshape(64, 4, 16, 4).transpose(0, 2, 1, 3).reshape(1024, 16)
        return np.concatenate([patches(bits), o, np.ones((1024, 1), np.float32)], 1)


def train(kind, model, srcs, train_items, steps, seed, out, dev):
    if kind == "rc":
        ds, lr, pct = TS.Items(srcs, train_items, 0.35), 3e-4, 0.3       # t2s: OneCycleLR default pct_start
    else:
        ds, lr, pct = TL.Items(srcs, train_items, 0.35, 0.3, True, True), 1e-4, 0.05
    loader = DataLoader(ds, batch_size=16, sampler=TS.scenario_sampler(train_items, steps * 16, seed), drop_last=True,
                        num_workers=10, persistent_workers=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=pct)
    bce, step, log = nn.BCEWithLogitsLoss(), 0, open(out / "log.jsonl", "w")
    for batch in loader:
        *x, g = batch
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x[0].to(dev).float(), *[a.to(dev) for a in x[1:]])
        loss = bce(lg.float(), g.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 500 == 0:
            log.write(json.dumps({"step": step, "loss": float(loss)}) + "\n"); log.flush()
            print({"step": step, "loss": round(float(loss), 4)}, flush=True)
        if step >= steps:
            break
    tmp = out / f".adapter.{os.getpid()}.tmp"
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("unpatch.")}, tmp)
    os.replace(tmp, out / "adapter.pt")


@torch.no_grad()
def anchor(kind, model, srcs, val, dev):
    """R1: clean radar tokens, camera and LiDAR absent; FOV cell count = GRT radar's (prob >= 3) on the same frames."""
    fov = torch.from_numpy(FOVM).to(dev)[None, :, None]
    items = [(t, r, "clean") for t, r, _ in val]
    ds = TS.Items(srcs, items, 1.0) if kind == "rc" else TL.Items(srcs, items, 1.0, 1.0, False)
    cnt = np.zeros(len(GRID))
    for batch in DataLoader(ds, batch_size=16, num_workers=8):
        *x, _ = batch
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x[0].to(dev).float(), *[a.to(dev) for a in x[1:]]).float().masked_fill(~fov, -1e9)
        cnt += np.array([(lg > th).sum().item() for th in GRID])
    target = 0
    for t in sorted({v[0] for v in val}):
        p = np.load(DATA / "cache/radar_bev/clean" / t / "prob.npy", mmap_mode="r")
        target += sum(int((np.asarray(p[r])[FOVM] >= 3).sum()) for tt, r, _ in val if tt == t)
    i = int(np.argmin(np.abs(cnt - target)))
    assert 0 < i < len(GRID) - 1, f"anchor at the grid edge: {GRID[i]}"
    return float(GRID[i]), {"radar_cells": int(target), "cells": dict(zip(GRID.round(1).tolist(), cnt.astype(int).tolist()))}


@torch.no_grad()
def clean_maps(kind, model, srcs, items, dev, full=False):
    """RAA probability maps on clean inputs (radar, camera, LiDAR all clean): pooled uint8 [N, 256, 256] or full uint8."""
    it = [(t, r, "clean") for t, r, *_ in items]
    ds = TS.Items(srcs, it, 0.0) if kind == "rc" else TL.Items(srcs, it, 0.0, 0.0, False)
    out = []
    for batch in DataLoader(ds, batch_size=32, num_workers=10):
        *x, _ = batch
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(model(x[0].to(dev).float(), *[a.to(dev) for a in x[1:]]).float())
        out.append(((p * 255).round().to(torch.uint8) if full else HV.pool(p)).cpu().numpy())
    return np.concatenate(out)


def head_stage(kind, model, srcs, train_items, val_all, run, seed, thr, dev, pool_, smoke=False):
    """Item 11: this run's detection head (clean maps of the teacher traces' item-3 frames) and the student's settings."""
    hd = DATA / "results/fusion" / ("head_" + run)
    hd.mkdir(parents=True, exist_ok=True)
    if (hd / "head.pt").exists() and (hd / "selection.json").exists():
        head = HV.Head(1).to(dev)
        head.load_state_dict(torch.load(hd / "head.pt", map_location=dev))
        return head.eval(), json.load(open(hd / "selection.json"))
    if not smoke:
        HV.wait_teachers()
    tr, va = HV.frames(train_items), HV.frames(val_all)
    if smoke:
        tr, va = tr[::40], va[::4]
    for t in {x[0] for x in tr + va}:
        srcs.setdefault(t, V2Src(t))
    x = clean_maps(kind, model, srcs, tr, dev)
    head = HV.train_head(x, [HV.teacher(t)[r] for t, r, _ in tr], tr, seed, hd, dev)
    del x
    v_full = clean_maps(kind, model, srcs, va, dev, full=True)
    v_pool = torch.from_numpy(v_full).view(len(v_full), HV.NA, HV.POOL, HV.NR).amax(2)
    truth = [HV.teacher(t)[r] for t, r, _ in va]
    sel = {"head": HV.select_head(HV.head_boxes(head, v_pool), truth),
           "student": HV.select_student(pool_, v_full, truth, float(1 / (1 + np.exp(-thr)))),
           "protocol": "v3", "train_frames": len(tr), "val_frames": len(va)}
    json.dump(sel, open(hd / "selection.json", "w"), indent=1)
    return head, sel


@torch.no_grad()
def score(kind, model, srcs, test, thr, run, dev, smoke=False, head=None, rec=None, pool_=None, sel=None):
    fov = torch.from_numpy(FOVM).to(dev)[None, :, None]
    modes = MODES[kind]
    scen = {k: v for k, v in SCEN.items() if not smoke or v["radar"] in ("clean", "smoke_s4")}
    out_dir = lambda name, m, t: C / f"{run}_{name}_{m}" / t  # noqa: E731
    det_mode = "CR" if kind == "rc" else "CLR"
    with (nullcontext(pool_) if pool_ is not None else mp.get_context("spawn").Pool(6)) as pool:   # one pool per job: each worker imports torch (~0.6 GB)
        for rv in sorted({v["radar"] for v in scen.values()}):
            group = {k: v for k, v in scen.items() if v["radar"] == rv}
            for t in test:
                todo = {(k, m): d for k, v in group.items() for m, d in modes.items() if smoke or not (out_dir(k, m, t) / "metrics.npz").exists()
                        or (head is not None and k in HV.DET_ROWS and m == det_mode and not rec.done(k, t))}
                det = {}   # key -> detection rows it serves (item 11, the head's mode only)
                if head is not None:
                    for (k, m), d in todo.items():
                        if k in HV.DET_ROWS and m == det_mode and not rec.done(k, t):
                            det.setdefault(mode_key(group[k], d), []).append(k)
                if not todo:
                    continue
                keys = {}
                for (k, m), d in todo.items():
                    keys.setdefault(mode_key(group[k], d), (group[k], d))
                s = srcs.setdefault(t, V2Src(t))
                rows = np.arange(len(s.gt))[:64 if smoke else None]
                cfg, grt, grabbed = load_grt(rv, dev, 32, 8)
                loader, n2 = rows_loader(cfg, t, rows)
                assert n2 == len(s.gt), (t, n2)  # GRT's frames = the GT cache's (alignment)
                lts = np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy")
                acc, pending, i = {key: [] for key in keys}, deque(), 0
                dacc = {key: ([], [], []) for key in det}   # rows, head boxes, student async results
                for batch in loader:
                    batch = optree.tree_map(lambda x: x.to(dev), batch)
                    grt(grt.transform(batch))
                    q = grabbed["dec"].float()
                    rr = rows[i:i + q.shape[0]]
                    g = (torch.from_numpy(np.stack([s.target(r) for r in rr])).to(dev).bool() & fov).cpu().numpy()
                    for key, (spec, drop) in keys.items():
                        c = torch.from_numpy(np.stack([TS.NO_CAM if "camera" in drop else s.cam_feat(spec, r, lts[r]) for r in rr])).to(dev)
                        args = [q, c]
                        if kind == "rcl":
                            args.append(torch.from_numpy(np.stack([TL.NO_LID if "lidar" in drop else s.lid_feat(spec, r, lts[r]) for r in rr])).to(dev))
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg = model(*args).float()
                        p = ((lg > thr) & fov).cpu().numpy()
                        if key in det:
                            prob = torch.sigmoid(lg)
                            dacc[key][0].extend(rr.tolist())
                            dacc[key][1].extend(HV.head_boxes(head, HV.pool(prob)))
                            st = sel["student"]
                            dacc[key][2].append(pool_.map_async(HV._student, [(m_, st["p_u8"], st["eps"], st["min_cells"])
                                                                              for m_ in (prob * 255).round().to(torch.uint8).cpu().numpy()], chunksize=8))
                            pending.append(dacc[key][2][-1])   # same bound as the Chamfer queue: unbounded student maps reached 16 GiB (10/19 04:47)
                            while len(pending) > 40:
                                pending.popleft().wait()
                        acc[key].append(pool.map_async(fscore, list(zip(p, g))))
                        pending.append(acc[key][-1])
                        while len(pending) > 40:
                            pending.popleft().wait()
                    i += len(rr)
                del grt
                torch.cuda.empty_cache()
                f = {key: np.concatenate([np.stack(a.get()) for a in v]) for key, v in acc.items()}
                for key, ks in det.items():
                    rws, hb, sres = dacc[key]
                    sb = [b for a in sres for b in a.get()]
                    for k in ks:
                        rec.add(k, t, rws, hb, sb)
                ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
                for (k, m), d in todo.items():
                    x = f[mode_key(group[k], d)]
                    prec, recall = x[:, 1], x[:, 2]
                    o = out_dir(k, m, t)
                    o.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(o / "metrics.npz", chamfer_m=x[:, 0] * RES, chamfer_bins=x[:, 0], p05=prec, r05=recall,
                                        f05=np.where(prec + recall > 0, 2 * prec * recall / np.maximum(prec + recall, 1e-9), 0.0), ts=ts)
                print(f"TEST {t} radar {rv}: {len(todo)} rows from {len(keys)} passes", flush=True)
    res = {}
    for k in scen:
        for m in modes:
            z = [np.load(out_dir(k, m, t) / "metrics.npz") for t in test]
            res[f"{k}/{m}"] = {"chamfer_m": float(np.concatenate([a["chamfer_m"] for a in z]).mean()),
                               "f05": float(np.concatenate([a["f05"] for a in z]).mean())}
    return res


def parent_of(runs: Path, fold: str, seed: int, smoke: bool = False) -> Path:
    """The RAA (R+C) a RAA (R+C+L) fine-tunes from: under this run root only. A missing parent raises: never an older run's weights."""
    p = Path(runs) / (run_name("rc", fold, seed) + ("_smoke" if smoke else "")) / "adapter.pt"
    if not p.exists():
        raise FileNotFoundError(f"no parent {p}: train RAA (R+C) of this fold and seed under this run root first")
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", required=True, choices=["rc", "rcl"])
    ap.add_argument("--fold", required=True, choices=list(SHORT))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run-root", required=True, help="where runs live; RAA (R+C+L) fine-tunes from the RAA (R+C) under this root and nowhere else (protocol v3.1)")
    ap.add_argument("--train-only", action="store_true", help="train and anchor, then stop: no Table 5 head, no scoring pass")
    args = ap.parse_args()
    run = run_name(args.kind, args.fold, args.seed) + ("_smoke" if args.smoke else "")
    runs = Path(args.run_root)
    out = runs / run
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = args.device
    train_items, val, test = TS.fold_items(args.fold)
    val = [val[k] for k in np.random.default_rng(0).permutation(len(val))[:1500]]   # = RALF's and T2's
    steps = 200 if args.smoke else (20000 if args.kind == "rc" else 8000)
    if args.smoke:
        HV.STEPS = 50
        from scripts.t2_scale_assign import HELD
        train_items, val = [x for x in train_items if x[0] in HELD][:3000], val[:200]
    srcs = {t: V2Src(t) for t in {x[0] for x in train_items + val} | set(test)}
    src = None
    if args.kind == "rc":
        model = TokenAdapter(load_unpatch(dev)).to(dev)
    else:
        model = TL.TokenAdapterL(load_unpatch(dev)).to(dev)
        src = parent_of(runs, args.fold, args.seed, args.smoke)
        model.load_state_dict(torch.load(src, map_location=dev), strict=False)
    write_run_config(out, train_items, val, test, parent=src, kind=args.kind, fold=args.fold, seed=args.seed, steps=steps)
    print(f"{run}: protocol v3, train {len(train_items)}, val {len(val)}, test {test}, steps {steps}", flush=True)
    if (out / "adapter.pt").exists():
        model.load_state_dict(torch.load(out / "adapter.pt", map_location=dev), strict=False)
        print("adapter.pt found: skipping training", flush=True)
    else:
        train(args.kind, model, srcs, train_items, steps, args.seed, out, dev)
    model.eval()
    thr_f = out / "threshold.json"
    if not thr_f.exists():
        thr, info = anchor(args.kind, model, srcs, val, dev)
        atomic_json(thr_f, {"chosen": thr, "rule": "R1 anchor (camera and LiDAR absent)", "protocol": "v3", **info})
    thr = json.load(open(thr_f))["chosen"]
    print(f"threshold (R1 anchor) {thr}", flush=True)
    if args.train_only:
        print("DONE", run, flush=True)
        return
    with mp.get_context("spawn").Pool(6) as pool_:
        _, val_all, _ = TS.fold_items(args.fold)
        head, sel = head_stage(args.kind, model, srcs, train_items, val_all, run, args.seed, thr, dev, pool_, args.smoke)
        print(f"head selection {sel}", flush=True)
        rec = HV.Recorder("head_" + run)
        res = score(args.kind, model, srcs, test, thr, run, dev, args.smoke, head, rec, pool_, sel)
        det = rec.finish(sel, test, args.kind == "rcl")
    json.dump({"run": "head_" + run, "method": "raa_" + args.kind, "fold": args.fold, "seed": args.seed, "protocol": "v3",
               "selection": sel, "test": det}, open(DATA / "results/det3d" / f"head_{run}.json", "w"), indent=2)
    json.dump({"protocol": "v3", "kind": args.kind, "fold": args.fold, "seed": args.seed, "threshold": thr,
               "train_frames": len(train_items), "test": res}, open(out / "test_summary.json", "w"), indent=2)
    modes = list(MODES[args.kind])
    lines = [f"# {run}: RAA ({'R+C' if args.kind == 'rc' else 'R+C+L'}), protocol v3 (fold {args.fold}, seed {args.seed}, threshold {thr})\n",
             "Mean Chamfer (m) / F@0.5 m, frames pooled over the fold's test traces, every GT row.\n",
             "| scenario | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
    for k in sorted({x.split("/")[0] for x in res}, key=list(SCEN).index):
        lines.append(f"| {k} | " + " | ".join(f"{res[f'{k}/{m}']['chamfer_m']:.3f} / {res[f'{k}/{m}']['f05']:.2f}" for m in modes) + " |")
    (DATA / "results/sweep" / f"{run}.md").write_text("\n".join(lines) + "\n")
    print("DONE", run, flush=True)


if __name__ == "__main__":
    s = {"radar": "clean", "camera": "tc_clean", "lidar": "u_clean", "mix": {"camera": "tc_smoke_s4", "lidar": "u_smoke_s4", "sector_deg": 60}}
    assert mode_key(s, ("camera", "lidar")) == ("clean",) and mode_key(SCEN["lsector_s3"], ("lidar",)) == mode_key(SCEN["clean"], ("lidar",))
    assert run_name("rcl", "shadyside.central", 1) == "raa_rcl_central_s1"
    main()
