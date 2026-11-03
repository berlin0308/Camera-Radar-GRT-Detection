"""Protocol v3 item 11 (10/18; docs/experiments.md "Protocol v3 item 11 — implementation details"): one BEV box head per
method on that method's pre-threshold probability map, and the training-free student on the same map.

Head = detect/bev_box_head.py's architecture and loss; recipe fixed for every input: 8,000 steps, batch 32, AdamW 1e-3,
weight decay 1e-4, OneCycle 0.1, clip 5, bf16 autocast, no augmentation, seed = run seed. Input = probability map
max-pooled x4 over azimuth (256 x 256) + position channels. Training frames = the item-3 train frames of traces with an
OpenBox teacher, clean maps, drawn with token_adapter_scale.scenario_sampler; selection (per class score threshold, NMS
radius; student probability threshold / eps / min cells) on the fold's validation frames of teacher traces. Evaluation
counts every frame the teacher ran (frames without teacher boxes included). Teacher scores are not used.
Methods: r (GRT prob), ralf_rc / ralf_rcl (RALF's CR / CLR, g1r checkpoints, this file's CLI), raa_rc / raa_rcl
(RAA's CR / CLR, called from fusion/raa_protocol.py).

  python detect/head_v3.py --method r --fold fifth --seed 0
  python detect/head_v3.py --method ralf_rcl --fold ptbreeze --seed 1
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from detect.bev_box_head import GROUPS, NA, NR, POOL, RADIUS, Head, decode, focal, score, targets  # noqa: E402
from detect.occ_to_boxes import occ_to_boxes  # noqa: E402
from detect.run_lidar_detector import CLASSES  # noqa: E402
from eval.figures import FOV, RMAX  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

TEACHER = {"outdoor/fifth": "openbox_fifth", "outdoor/shadyside.central": "openbox_central",
           "bike/ptbreeze.back": "openbox_ptbreeze_back", "bike/ptbreeze.out": "openbox_ptbreeze_out"}
NEVER = ("outdoor/shadyside.west", "bike/edgewood.back", "bike/edgewood.out")   # final folds: no head training, no scoring
DET_ROWS = ["clean", "night_s3", "smoke_s3", "mud_s3", "rain_s3", "lsector_s3", "hsmoke_s3", "lidar_dropout"]
ORACLE_REF = {"clean", "night_s3"}                     # LiDAR not degraded: R+C+L rows are reference only
THR_GRID = np.round(np.arange(0.05, 0.601, 0.05), 2)
NMS_GRID = {"vru": [0.0, 0.5, 1.0], "vehicle": [0.0, 1.0, 2.0]}       # 0 = 3 x 3 peak only
STUDENT_GRID = {"p": [None, 0.3, 0.5, 0.7], "eps": [0.3, 0.5, 0.8], "min_cells": [2, 3, 5]}   # None = the method's R1 threshold
STEPS, BATCH, LR = 8000, 32, 1e-3
CFG = yaml.safe_load(open(REPO / "configs/det_teacher_openbox.yaml"))
_TCACHE: dict = {}


def teacher_path(trace: str) -> Path:
    return DATA / "cache/det" / TEACHER.get(trace, "openbox_assign") / trace / "det.npz"


def has_teacher(trace: str) -> bool:
    return trace not in NEVER and teacher_path(trace).exists()


def required_teachers() -> list:
    from scripts.t2_scale_assign import grt_train
    return grt_train() + list(TEACHER)


def wait_teachers(poll_s: int = 300) -> None:
    """Head training uses every teacher trace's frames: block until all of them exist (never train on a partial pool)."""
    while True:
        missing = [t for t in required_teachers() if not has_teacher(t)]
        if not missing:
            return
        print(f"waiting for {len(missing)} teachers, e.g. {missing[:3]}", flush=True)
        time.sleep(poll_s)


def teacher(trace: str) -> dict:
    """GT row -> [(group, x, y, l, w, yaw)] for EVERY row the teacher ran (empty lists kept)."""
    if trace in _TCACHE:
        return _TCACHE[trace]
    assert trace not in NEVER, trace
    th = np.array([CFG["classes"].get(c, {}).get("thresh", np.inf) for c in CLASSES])
    group = {c: g for g, cs in CFG["groups"].items() for c in cs}
    d = np.load(teacher_path(trace))
    b, s, lab, fr = d["boxes"], d["scores"], d["labels"], d["frame"]
    cls = np.array(CLASSES)[lab - 1]
    az, r = -np.degrees(np.arctan2(b[:, 1], b[:, 0])), np.hypot(b[:, 0], b[:, 1])
    keep = (s >= th[lab - 1]) & (az > FOV[0]) & (az < FOV[1]) & (r < RMAX) & np.isin(cls, list(group))
    gt_ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    f_ts = dict(zip(d["frames"].tolist(), d["frame_ts"].tolist()))
    row_of = {}
    for f, t in f_ts.items():
        rw = int(np.argmin(np.abs(gt_ts - t)))
        if abs(gt_ts[rw] - t) < 1e-3:
            row_of[int(f)] = rw
    out = {rw: [] for rw in row_of.values()}
    for k in np.flatnonzero(keep):
        rw = row_of.get(int(fr[k]))
        if rw is not None:
            out[rw].append((group[cls[k]], float(b[k, 0]), float(b[k, 1]), float(b[k, 3]), float(b[k, 4]), float(b[k, 6])))
    _TCACHE[trace] = out
    return out


def pool(prob: torch.Tensor) -> torch.Tensor:
    """[B, 1024, 256] probability -> uint8 [B, 256, 256] (max over 4 azimuth columns)."""
    return (prob.view(prob.shape[0], NA, POOL, NR).amax(2) * 255).round().to(torch.uint8)


class HeadSet(Dataset):
    def __init__(self, maps, boxes, draws):
        self.maps, self.boxes, self.draws = maps, boxes, draws

    def __len__(self):
        return len(self.draws)

    def __getitem__(self, j):
        k = int(self.draws[j])
        hm, reg, mask = targets(self.boxes[k], "cpu")
        return torch.from_numpy(self.maps[k]), hm, reg, mask


def train_head(maps: np.ndarray, boxes: list, items: list, seed: int, out: Path, dev: str) -> Head:
    from fusion.token_adapter_scale import scenario_sampler
    torch.manual_seed(seed)
    draws = np.fromiter(scenario_sampler(items, STEPS * BATCH, seed), np.int64)
    loader = DataLoader(HeadSet(maps, boxes, draws), batch_size=BATCH, shuffle=False, drop_last=True, num_workers=6, persistent_workers=True)
    model = Head(1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.1)
    t0, log = time.perf_counter(), open(out / "head_log.jsonl", "w")
    for step, (x, hm, reg, mask) in enumerate(loader, 1):
        x, hm, reg, mask = (x.to(dev).float()[:, None] / 255, hm.to(dev), reg.to(dev), mask.to(dev))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ph, pr = model(x)
        ph, pr = ph.float(), pr.float()
        loss = focal(ph, hm) + 0.5 * (F.l1_loss(pr, reg, reduction="none") * mask[:, None]).sum() / mask.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step()
        if step % 500 == 0 or step == 1:
            log.write(json.dumps({"step": step, "loss": float(loss), "s": round(time.perf_counter() - t0)}) + "\n"); log.flush()
            print(f"head step {step} loss {loss.item():.3f} {time.perf_counter() - t0:.0f} s", flush=True)
        if step >= STEPS:
            break
    torch.save(model.state_dict(), out / "head.pt")
    return model.eval()


def nms(ps: list, radius: dict) -> list:
    """Greedy distance NMS per class (radius 0 = keep the 3 x 3 peaks as decoded)."""
    out = []
    for g in GROUPS:
        cand = sorted((p for p in ps if p[0] == g), key=lambda p: -p[1])
        kept = []
        for p in cand:
            if radius[g] <= 0 or all(np.hypot(p[2] - q[2], p[3] - q[3]) >= radius[g] for q in kept):
                kept.append(p)
        out += kept
    return out


@torch.no_grad()
def head_boxes(model: Head, maps_u8: torch.Tensor, bs: int = 64) -> list:
    """uint8 [N, 256, 256] (any device) -> decoded boxes per frame (3 x 3 peak NMS, score >= 0.01)."""
    out = []
    dev = next(model.parameters()).device
    for k0 in range(0, len(maps_u8), bs):
        x = maps_u8[k0:k0 + bs].to(dev).float()[:, None] / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hm, reg = model(x)
        out += decode(hm.float(), reg.float())
    return out


def per_class(preds: dict, truth: dict, sel: dict) -> dict:
    """preds row -> boxes after NMS; sel g -> {thr}: recall / precision / AP per class at its own threshold."""
    return {g: score(preds, truth, sel[g]["thr"])[g] for g in GROUPS}


def select_head(raw: list, truth: list) -> dict:
    """Per class: (NMS radius, score threshold) maximising recall x precision at the class radius on validation."""
    t = dict(enumerate(truth))
    sel = {}
    for g in GROUPS:
        best = (-1.0, None, None)
        for rad in NMS_GRID[g]:
            p = {i: nms(b, {**{h: 0.0 for h in GROUPS}, g: rad}) for i, b in enumerate(raw)}
            for th in THR_GRID:
                r = score(p, t, float(th))[g]
                v = r[f"recall@{RADIUS[g]}"] * r[f"precision@{RADIUS[g]}"]
                if v > best[0]:
                    best = (v, rad, float(th))
        sel[g] = {"nms": best[1], "thr": best[2], "val_rp": best[0]}
    return sel


def _student(args):
    prob_u8, p_thr, eps, min_cells = args
    bx = occ_to_boxes(prob_u8 >= p_thr, eps, min_cells)
    return [(b["cls"], float(b["n"]), b["x"], b["y"], b["l"], b["w"], b["yaw"]) for b in bx if b["cls"] in GROUPS]


def student_boxes(pool_, maps_full_u8: np.ndarray, p_u8: int, eps: float, min_cells: int) -> list:
    return pool_.map(_student, [(m, p_u8, eps, min_cells) for m in maps_full_u8], chunksize=16)


def select_student(pool_, val_full_u8: np.ndarray, truth: list, r1_prob: float) -> dict:
    """Probability threshold x eps x min cells, maximising the mean over classes of recall x precision (all clusters)."""
    t = dict(enumerate(truth))
    best = (-1.0, None)
    for p in STUDENT_GRID["p"]:
        p_u8 = int(np.ceil((r1_prob if p is None else p) * 255))
        for eps in STUDENT_GRID["eps"]:
            for mc in STUDENT_GRID["min_cells"]:
                bx = dict(enumerate(student_boxes(pool_, val_full_u8, p_u8, eps, mc)))
                r = score(bx, t, 0.0)
                v = float(np.mean([r[g][f"recall@{RADIUS[g]}"] * r[g][f"precision@{RADIUS[g]}"] for g in GROUPS]))
                if v > best[0]:
                    best = (v, {"p": p, "p_u8": p_u8, "eps": eps, "min_cells": mc, "val_rp": v})
    return best[1]


def frames(items: list) -> list:
    """item-3 items on traces with a teacher, keeping only rows the teacher ran."""
    return [(t, r, s) for t, r, s in items if has_teacher(t) and r in teacher(t)]


def _flat(bs: list) -> np.ndarray:
    return np.array([[k, GROUPS.index(b[0]), *b[1:]] for k, b_ in enumerate(bs) for b in b_], np.float32).reshape(-1, 8)


def _unflat(a: np.ndarray, n: int) -> list:
    out = [[] for _ in range(n)]
    for k, g, *b in a.tolist():
        out[int(k)].append((GROUPS[int(g)], *b))
    return out


class Recorder:
    """Raw boxes per (detection row, test trace) saved as soon as they exist (results/det3d/<run>/raw/), so a restarted
    run resumes; finish() applies the validation-chosen NMS / thresholds and scores against the teacher."""

    def __init__(self, run: str):
        self.dir = DATA / "results/det3d" / run / "raw"
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, row: str, trace: str) -> Path:
        return self.dir / f"{row}__{trace.replace('/', '_')}.npz"

    def done(self, row: str, trace: str) -> bool:
        return self.path(row, trace).exists()

    def add(self, row: str, trace: str, gt_rows, head_b: list, stud_b: list):
        np.savez_compressed(self.path(row, trace), rows=np.asarray(gt_rows), head=_flat(head_b), student=_flat(stud_b))

    def finish(self, sel: dict, test: list, oracle_ref: bool) -> dict:
        res = {}
        for row in DET_ROWS:
            if not all(self.done(row, t) for t in test):
                continue
            H, S, T = {}, {}, {}
            for t in test:
                z, tt = np.load(self.path(row, t)), teacher(t)
                rows = z["rows"].tolist()
                hb, sb = _unflat(z["head"], len(rows)), _unflat(z["student"], len(rows))
                for r, h, s_ in zip(rows, hb, sb):
                    if r in tt:
                        H[(t, r)] = nms(h, {g: sel["head"][g]["nms"] for g in GROUPS})
                        S[(t, r)], T[(t, r)] = s_, tt[r]
            res[row] = {"head": per_class(H, T, sel["head"]), "student": per_class(S, T, {g: {"thr": 0.0} for g in GROUPS}),
                        "frames": len(T), "reference_only": bool(oracle_ref and row in ORACLE_REF)}
        return res


# ----- R and RALF heads (CLI); RAA heads are trained and scored inside fusion/raa_protocol.py -----

def _ralf(fold: str, seed: int, dev: str):
    import fusion.g1_protocol as G
    from fusion.model import build
    short = {"fifth": "fifth", "shadyside.central": "central", "ptbreeze": "ptbreeze"}[fold]
    run_dir = DATA / "results/fusion" / f"g1r_{short}_s{seed}"
    m = build(G.CFG["model"], G.INPUTS).to(dev)
    m.load_state_dict(torch.load(run_dir / "best.pt", map_location=dev))
    return m.eval(), json.load(open(run_dir / "threshold.json"))["chosen"]


@torch.no_grad()
def ralf_maps(model, caches, items, spec, drop, dev, fov, full=False):
    """RALF probability maps (pooled uint8, or full-resolution uint8) for (trace, row) items under one spec / drop."""
    import fusion.g1_protocol as G
    from fusion.dataset import FusionEvalSet, Item
    from fusion.train import gpu_input
    ds = FusionEvalSet(caches, [Item(t, r) for t, r, *_ in items], spec, fov, frozenset(), G.INPUTS)
    out = []
    for x, _, _ in DataLoader(ds, batch_size=32, num_workers=6):   # 12 workers next to RAA's jobs hit the pod limit (10/19 01:34)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(model(gpu_input(G.drop_channels(x, drop), dev)).float())
        out.append(((p * 255).round().to(torch.uint8) if full else pool(p)).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--method", required=True, choices=["r", "ralf_rc", "ralf_rcl", "l", "c"])   # l / c: single-sensor bounds (slide #161 A)
    ap.add_argument("--fold", required=True, choices=["fifth", "shadyside.central", "ptbreeze"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    from fusion.dataset import TraceCache, fov_columns
    from fusion.token_adapter_scale import fold_items
    from iq1m_paths import CACHE
    short = {"fifth": "fifth", "shadyside.central": "central", "ptbreeze": "ptbreeze"}[args.fold]
    run = f"head_{args.method}_{short}_s{args.seed}" + ("_smoke" if args.smoke else "")
    out = DATA / "results/fusion" / run
    out.mkdir(parents=True, exist_ok=True)
    dev = args.device
    tr, va, test = fold_items(args.fold)
    if not args.smoke:
        wait_teachers()
    tr, va = frames(tr), frames(va)
    if args.smoke:
        global STEPS
        tr, va, STEPS = tr[::40], va[::4], 50
    assert all(has_teacher(t) for t in test), test
    fc = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    fov = fov_columns(fc["az_min"], fc["az_max"])
    caches = {t: TraceCache(CACHE, t) for t in {x[0] for x in tr + va} | set(test)}
    clean = {"radar": "clean", "lidar": "u_clean", "camera": "tc_clean"}
    G_SCEN = yaml.safe_load(open(REPO / "configs/fusion/g1r_v1.yaml"))
    scen = G_SCEN["scenarios"] | G_SCEN["eval_scenarios"]
    if args.method == "r":
        mm = {}

        def maps(items, sp, full=False):
            res = []
            for t, r, *_ in items:
                key = (sp["radar"], t)
                if key not in mm:
                    mm[key] = np.load(CACHE / "radar_bev" / sp["radar"] / t / "prob.npy", mmap_mode="r")
                p = np.asarray(mm[key][r])
                res.append(p if full else p.reshape(NA, POOL, NR).max(1))
            return np.stack(res)
        r1_prob = 3 / 255   # GRT radar's own operating point (prob uint8 >= 3)
    elif args.method in ("l", "c"):
        mm, key, sub = {}, {"l": "lidar", "c": "camera"}[args.method], {"l": "lidar_bev", "c": "camera_bev"}[args.method]

        def maps(items, sp, full=False):
            res, v = [], sp[key]
            for t, r, *_ in items:
                if v == "full_dropout":
                    p = np.zeros((NA * POOL, NR), np.uint8)
                else:
                    if (v, t) not in mm:
                        d = CACHE / sub / v / t
                        mm[(v, t)] = (np.load(d / "occ.npy", mmap_mode="r"), np.load(d / "valid.npy") if (d / "valid.npy").exists() else None)
                    occ, valid = mm[(v, t)]
                    ok = valid is None or valid[r]
                    p = np.unpackbits(np.asarray(occ[r]), axis=-1, count=NR).astype(np.uint8) * 255 if ok else np.zeros((NA * POOL, NR), np.uint8)
                res.append(p if full else p.reshape(NA, POOL, NR).max(1))
            return np.stack(res)
        r1_prob = 0.5   # binary maps: any threshold in (0, 1) is the same
    else:
        model, thr = _ralf(args.fold, args.seed, dev)
        drop = ("lidar",) if args.method == "ralf_rc" else ()

        def maps(items, sp, full=False):
            return ralf_maps(model, caches, items, sp, drop, dev, fov, full)
        r1_prob = float(1 / (1 + np.exp(-thr)))
    with mp.get_context("spawn").Pool(6) as pool_:
        if (out / "head.pt").exists():
            head = Head(1).to(dev); head.load_state_dict(torch.load(out / "head.pt", map_location=dev)); head.eval()
            sel = json.load(open(out / "selection.json"))
        else:
            t0 = time.perf_counter()
            x_tr = maps(tr, clean)
            print(f"{run}: {len(tr)} training maps in {time.perf_counter() - t0:.0f} s", flush=True)
            head = train_head(x_tr, [teacher(t)[r] for t, r, _ in tr], tr, args.seed, out, dev)
            del x_tr
            v_full = maps(va, clean, full=True)
            v_pool = torch.from_numpy(v_full).view(len(v_full), NA, POOL, NR).amax(2)
            v_truth = [teacher(t)[r] for t, r, _ in va]
            sel = {"head": select_head(head_boxes(head, v_pool), v_truth), "student": select_student(pool_, v_full, v_truth, r1_prob),
                   "protocol": "v3", "train_frames": len(tr), "val_frames": len(va)}
            json.dump(sel, open(out / "selection.json", "w"), indent=1)
        print(f"selection {sel}", flush=True)
        rec = Recorder(run)
        for row in DET_ROWS:
            sp = scen[row]
            for t in test:
                if rec.done(row, t) and not args.smoke:
                    continue
                rows = sorted(teacher(t))[::50 if args.smoke else 1]
                hb, sb = [], []
                for k0 in range(0, len(rows), 1024):   # chunks: a whole trace of full maps is ~3 GB
                    full = maps([(t, r) for r in rows[k0:k0 + 1024]], sp, full=True)
                    hb += head_boxes(head, torch.from_numpy(full).view(len(full), NA, POOL, NR).amax(2))
                    sb += student_boxes(pool_, full, sel["student"]["p_u8"], sel["student"]["eps"], sel["student"]["min_cells"])
                rec.add(row, t, rows, hb, sb)
            print(f"TEST {row} done", flush=True)
        res = rec.finish(sel, test, args.method in ("ralf_rcl", "l"))
    json.dump({"run": run, "method": args.method, "fold": args.fold, "seed": args.seed, "protocol": "v3", "selection": sel, "test": res},
              open(DATA / "results/det3d" / f"{run}.json", "w"), indent=2)
    print("DONE", run, flush=True)


if __name__ == "__main__":
    a = [("vru", 0.9, 1.0, 1.0, 0.5, 0.5, 0.0), ("vru", 0.8, 1.2, 1.0, 0.5, 0.5, 0.0), ("vehicle", 0.7, 5.0, 0.0, 4, 2, 0.0)]
    assert len(nms(a, {"vru": 0.5, "vehicle": 1.0})) == 2 and len(nms(a, {"vru": 0.0, "vehicle": 0.0})) == 3
    main()
