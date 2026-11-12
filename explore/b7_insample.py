"""Explore B7 (EXPLORATORY): are GRT's clean maps better on the part of its training traces it took gradients on?

Pre-registration: docs/results/explore-b7-insample.md, section 1 (committed before any number). CPU only, read-only on every cache.
Sets: T80 = rows in the first 78 % (by time) of GRT's 35 training traces, T20 = rows in the last 18 % (GRT's validation split), D = the scored
test rows of the development traces. Final-fold traces are refused (fusion.dev_split.refuse_final).

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4 IQ1M_STRIDE=4 nice -n 19 python explore/b7_insample.py measure --jobs 8
  IQ1M_DATA=$CAPSTONE_ROOT/data_s4 IQ1M_STRIDE=4 nice -n 19 python explore/b7_insample.py report      # prints the markdown tables, writes report.json

Outputs go to $IQ1M_DATA/explore/b7-insample/ (one npz per trace). Nothing else is written.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")          # before numpy / torch; <= 8 worker processes, one thread each
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

MARGIN = 0.25                       # v5 section 4.4 / PR #29: footprint grown by 0.25 m
K_LEVELS = (5, 8, 128)              # stored uint8 level thresholds: pseudo-logit >= -4.0 (cd_min fifth, central), >= -3.5 (cd_min ptbreeze), >= 0 (10/15 check)
T80_END, T20_START = 0.78, 0.82     # guard band around GRT's 0.8 split
RANGE_EDGES = (0.0, 2.0, 5.0, 10.0, 22.4)
N_CTRL, CTRL_TRIES = 2, 20
TRAIN_CACHES = ("voxelnext_detv1_train", "voxelnext_v5_gap")
DEV_CACHES = ("voxelnext_nusc_full", "voxelnext_detv1")
BOX_COLS = ["row", "frac", "ts", "group", "range_m", "score", "max", "gt_cells", "ctrl0", "ctrl1"]
FRAME_COLS = ["row", "frac", "ts", "has_det", "n_vru", "n_veh"] + [f"cd_k{k}" for k in K_LEVELS]
N_BOOT, SEED, BLOCK_S = 2000, 0, 10.0


def out_dir() -> Path:
    from iq1m_paths import DATA
    return DATA / "explore/b7-insample"


def trace_sets() -> dict:
    """{'T': [GRT training traces], 'D': {fold: [dev traces]}} from the protocol v4 row lists; final folds refused."""
    from fusion.dev_split import refuse_final
    from sbev.common import sb_root_v4
    root = sb_root_v4() / "cache/rows"
    dev = sorted(str(p.relative_to(root / "test"))[:-4] for p in (root / "test").glob("*/*.npy"))
    train = sorted(str(p.relative_to(root / "train"))[:-4] for p in (root / "train").glob("*/*.npy"))
    refuse_final(dev + train)
    T = [t for t in train if t not in dev]
    D = {"fifth": [t for t in dev if t.endswith("/fifth")], "central": [t for t in dev if t.endswith("shadyside.central")],
         "ptbreeze": [t for t in dev if "ptbreeze" in t]}
    assert len(T) == 35 and sum(map(len, D.values())) == len(dev) == 4, (len(T), dev)
    return {"T": T, "D": D}


def boxes_of(trace: str, rows: np.ndarray, caches: tuple) -> dict:
    """GT row -> boxes [(group, score, x, y, l, w, yaw)] for the rows a VoxelNeXt run exists for (configs/det_teacher.yaml filter)."""
    from iq1m_paths import DATA
    from realworld.grt_vru import teacher_rows
    out = {}
    for c in caches:
        if (DATA / "cache/det" / c / trace / "det.npz").exists():
            for r, b in teacher_rows(trace, c, rows).items():
                out.setdefault(r, b)
    return out


def control_max(p: np.ndarray, full, box: tuple, union: np.ndarray, rng) -> float:
    """In-box max of the same footprint moved to a random azimuth at the same range, overlapping no grown box of the frame (nan if none found)."""
    from eval.figures import FOV
    cx, cy, l, w, yaw = box
    R, th0 = np.hypot(cx, cy), np.arctan2(cy, cx)
    for _ in range(CTRL_TRIES):
        th = -np.radians(rng.uniform(FOV[0] + 2, FOV[1] - 2))
        sa, sr, k = full.inside((R * np.cos(th), R * np.sin(th), l, w, yaw + th - th0), MARGIN)
        if k.any() and not union[sa, sr][k].any() and full.fov[sa, sr][k].all():
            return float(p[sa, sr][k].max())
    return float("nan")


def measure_trace(item: tuple) -> str:
    kind, trace = item
    import torch
    from eval.chamfer_eval import fov_mask
    from eval.figures import FOV, N_AZ, N_RNG, RES
    from eval.polar_chamfer import PolarChamfer2D
    from fusion.dev_split import refuse_final
    from iq1m_paths import DATA
    from realworld.grt_vru import Grid
    from sbev.common import sb_root_v4
    refuse_final(trace)
    torch.set_num_threads(1)
    dst = out_dir() / f"{trace.replace('/', '__')}.npz"
    if dst.exists():
        return f"skip {trace}"
    rows = np.load(sb_root_v4() / "cache/rows" / ("train" if kind == "T" else "test") / f"{trace}.npy")
    lb = DATA / "cache/lidar_bev/clean" / trace
    ts_all = np.load(lb / "ts.npy")
    frac = (ts_all[rows] - ts_all[0]) / (ts_all[-1] - ts_all[0])
    prob = np.load(DATA / "cache/radar_bev/clean" / trace / "prob.npy", mmap_mode="r")
    occ = np.load(lb / "occ.npy", mmap_mode="r")
    det = boxes_of(trace, rows, TRAIN_CACHES if kind == "T" else DEV_CACHES)
    full, mask, metric = Grid(N_AZ, N_RNG, RES), fov_mask(*FOV), PolarChamfer2D(mode="chamfer")
    rng = np.random.default_rng(SEED + sum(map(ord, trace)))        # per-trace seed, independent of process order
    box_rows, frame_rows = [], []
    for r, f in zip(rows, frac):
        pk = np.asarray(prob[r])
        gt = np.unpackbits(np.asarray(occ[r]), axis=-1, count=N_RNG).astype(bool)
        g = torch.from_numpy((gt & mask[:, None])[None])
        cds = [float(metric(torch.from_numpy(((pk >= k) & mask[:, None])[None]), g)[0]) * RES for k in K_LEVELS]
        boxes = det.get(int(r))
        nv = [0, 0]
        if boxes:
            p = pk.astype(np.float32) / 255
            inside = [full.inside(b[2:], MARGIN) for b in boxes]
            union = np.zeros(p.shape, bool)
            for sa, sr, k in inside:
                union[sa, sr] |= k
            for b, (sa, sr, k) in zip(boxes, inside):
                gi = {"vru": 0, "vehicle": 1}[b[0]]
                nv[gi] += 1
                vals = p[sa, sr][k]
                box_rows.append([r, f, ts_all[r], gi, float(np.hypot(b[2], b[3])), b[1], float(vals.max()) if len(vals) else np.nan,
                                 int(gt[sa, sr][k].sum())] + [control_max(p, full, b[2:], union, rng) for _ in range(N_CTRL)])
        frame_rows.append([r, f, ts_all[r], int(int(r) in det), nv[0], nv[1]] + cds)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, boxes=np.array(box_rows, np.float64).reshape(-1, len(BOX_COLS)), frames=np.array(frame_rows, np.float64).reshape(-1, len(FRAME_COLS)))
    os.replace(tmp, dst)
    return f"done {trace}: {len(rows)} rows, {len(box_rows)} boxes"


def cmd_measure(a) -> None:
    S = trace_sets()
    items = [("T", t) for t in S["T"]] + [("D", t) for ts_ in S["D"].values() for t in ts_]
    if a.limit:
        items = items[:a.limit]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(a.jobs, 8)) as pool:
        for msg in pool.imap_unordered(measure_trace, items):
            print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


# ----- statistics -----

def load(trace: str) -> dict:
    d = np.load(out_dir() / f"{trace.replace('/', '__')}.npz")
    return {"boxes": d["boxes"], "frames": d["frames"]}


def part(x: np.ndarray, which: str) -> np.ndarray:
    f = x[:, 1]
    return x[f < T80_END] if which == "T80" else x[f >= T20_START] if which == "T20" else x


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)       # average ranks for ties
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    ranks = (start + (cnt + 1) / 2)[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def box_stats(b: np.ndarray, group: int, near: bool, ref_hist: np.ndarray | None = None) -> dict:
    """b: box rows of one set. Share >= 0.5 raw and standardised to ref_hist over the range bins of this distance bucket."""
    lo, hi = (0.0, 10.0) if near else (10.0, 22.4)
    b = b[(b[:, 3] == group) & (b[:, 4] >= lo) & (b[:, 4] < hi)]
    if not len(b):
        return {"n": 0, "median_max": np.nan, "share": np.nan, "share_std": np.nan, "auc": np.nan, "hist": None, "gt_cells_med": np.nan}
    edges = [e for e in RANGE_EDGES if lo <= e <= hi]
    bins = np.digitize(b[:, 4], edges[1:-1])
    hist = np.bincount(bins, minlength=len(edges) - 1).astype(float)
    hit = b[:, 6] >= 0.5
    per = np.array([hit[bins == i].mean() if (bins == i).any() else np.nan for i in range(len(edges) - 1)])
    w = hist if ref_hist is None else ref_hist
    ok = ~np.isnan(per) & (w > 0)
    return {"n": int(len(b)), "median_max": float(np.median(b[:, 6])), "share": float(hit.mean()),
            "share_std": float((per[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan,
            "auc": auc(b[:, 6], b[:, 8:10].ravel()), "hist": hist, "gt_cells_med": float(np.median(b[:, 7]))}


def blocks_of(x: np.ndarray) -> np.ndarray:
    return np.floor(x[:, 2] / BLOCK_S).astype(np.int64)


def boot_idx(rng, n: int) -> np.ndarray:
    return rng.integers(0, n, n)


def ci(v: list) -> list:
    v = np.array(v, float)
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def cmd_report(a) -> None:
    S = trace_sets()
    data = {t: load(t) for t in S["T"] + [t for v in S["D"].values() for t in v]}
    rng = np.random.default_rng(SEED)
    rep = {"platforms": {}, "mix": {}, "chamfer": {}, "notes": {"N_BOOT": N_BOOT, "K_LEVELS": K_LEVELS, "margin_m": MARGIN}}
    keys = ("median_max", "share", "share_std", "auc")
    for plat, folds in (("outdoor", ("fifth", "central")), ("bike", ("ptbreeze",))):
        T = [t for t in S["T"] if t.startswith(plat + "/")]
        cat = lambda ts_, key, which="all": np.concatenate([part(data[t][key], which) for t in ts_]) if ts_ else np.zeros((0, 10))  # noqa: E731
        P = rep["platforms"][plat] = {"traces": len(T), "cells": {}}
        # box mix and frame counts
        mix = rep["mix"][plat] = {}
        for name, ts_, which in [("T80", T, "T80"), ("T20", T, "T20")] + [(f"D:{f}", S["D"][f], "all") for f in folds]:
            fr, bx = cat(ts_, "frames", which), cat(ts_, "boxes", which)
            fr = fr[fr[:, 3] == 1]
            mix[name] = {"frames_with_det": int(len(fr)), "vru_per_frame": float(fr[:, 4].mean()) if len(fr) else np.nan,
                         "veh_per_frame": float(fr[:, 5].mean()) if len(fr) else np.nan,
                         "vru_range_hist": np.histogram(bx[bx[:, 3] == 0][:, 4], RANGE_EDGES)[0].tolist(),
                         "veh_range_hist": np.histogram(bx[bx[:, 3] == 1][:, 4], RANGE_EDGES)[0].tolist(),
                         "vru_near_gt_cells_med": float(np.median(bx[(bx[:, 3] == 0) & (bx[:, 4] < 10)][:, 7])) if ((bx[:, 3] == 0) & (bx[:, 4] < 10)).any() else np.nan}
        for group, gname in ((0, "vru"), (1, "vehicle")):
            for near in (True, False):
                cell = P["cells"][f"{gname}_{'near' if near else 'far'}"] = {}
                ref20 = box_stats(cat(T, "boxes", "T20"), group, near)["hist"]
                s80, s20 = box_stats(cat(T, "boxes", "T80"), group, near, ref20), box_stats(cat(T, "boxes", "T20"), group, near, ref20)
                d = {k: [] for k in keys}
                for _ in range(N_BOOT):                      # paired cluster bootstrap over traces
                    pick = [T[i] for i in boot_idx(rng, len(T))]
                    r20 = box_stats(cat(pick, "boxes", "T20"), group, near)["hist"]
                    a80, a20 = box_stats(cat(pick, "boxes", "T80"), group, near, r20), box_stats(cat(pick, "boxes", "T20"), group, near, r20)
                    for k in keys:
                        d[k].append(a80[k] - a20[k])
                cell["T80"], cell["T20"] = {k: s80[k] for k in ("n",) + keys}, {k: s20[k] for k in ("n",) + keys}
                cell["T80_minus_T20"] = {k: {"est": s80[k] - s20[k], "ci": ci(d[k])} for k in keys}
                for f in folds:                              # T (all rows) minus D, standardised to D's range histogram; includes place differences
                    bd = cat(S["D"][f], "boxes")
                    refd = box_stats(bd, group, near)["hist"]
                    sd, st = box_stats(bd, group, near, refd), box_stats(cat(T, "boxes"), group, near, refd)
                    blk = blocks_of(bd) * 10 + np.concatenate([np.full(len(data[t]["boxes"]), i) for i, t in enumerate(S["D"][f])])
                    ub = np.unique(blk)
                    where = {u: np.flatnonzero(blk == u) for u in ub}
                    dd = {k: [] for k in keys}
                    for _ in range(N_BOOT):
                        pick = [T[i] for i in boot_idx(rng, len(T))]
                        bb = bd[np.concatenate([where[u] for u in ub[boot_idx(rng, len(ub))]])] if len(ub) else bd
                        rb = box_stats(bb, group, near)["hist"]
                        at, ad = box_stats(cat(pick, "boxes"), group, near, rb), box_stats(bb, group, near, rb)
                        for k in keys:
                            dd[k].append(at[k] - ad[k])
                    cell[f"D:{f}"] = {k: sd[k] for k in ("n",) + keys}
                    cell[f"T_minus_D:{f}"] = {k: {"est": st[k] - sd[k], "ci": ci(dd[k])} for k in keys}
        # Chamfer per frame (m), mean per set
        C = rep["chamfer"][plat] = {}
        for j, k in enumerate(K_LEVELS):
            col = 6 + j
            m = lambda ts_, which="all": float(cat(ts_, "frames", which)[:, col].mean())  # noqa: E731
            dif = []
            for _ in range(N_BOOT):
                pick = [T[i] for i in boot_idx(rng, len(T))]
                dif.append(m(pick, "T80") - m(pick, "T20"))
            c = C[f"k>={k}"] = {"T80": m(T, "T80"), "T20": m(T, "T20"), "T80_minus_T20": {"est": m(T, "T80") - m(T, "T20"), "ci": ci(dif)},
                                "n_T80": int(len(cat(T, "frames", "T80"))), "n_T20": int(len(cat(T, "frames", "T20")))}
            for f in folds:
                fd = cat(S["D"][f], "frames")
                blk = blocks_of(fd) * 10 + np.concatenate([np.full(len(data[t]["frames"]), i) for i, t in enumerate(S["D"][f])])
                ub = np.unique(blk)
                where = {u: np.flatnonzero(blk == u) for u in ub}
                dd = []
                for _ in range(N_BOOT):
                    pick = [T[i] for i in boot_idx(rng, len(T))]
                    dd.append(m(pick) - float(fd[np.concatenate([where[u] for u in ub[boot_idx(rng, len(ub))]]), col].mean()))
                c[f"D:{f}"] = float(fd[:, col].mean())
                c[f"T_minus_D:{f}"] = {"est": m(T) - float(fd[:, col].mean()), "ci": ci(dd)}
            # per-trace spread of T (all rows), for reading where a dev fold sits among training traces
            c["T_trace_p10_p50_p90"] = [float(x) for x in np.percentile([data[t]["frames"][:, col].mean() for t in T], [10, 50, 90])]

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, float) and np.isnan(o):
            return None
        return o
    out_dir().mkdir(parents=True, exist_ok=True)
    json.dump(clean(rep), open(out_dir() / "report.json", "w"), indent=1)
    print(json.dumps(clean(rep), indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--jobs", type=int, default=8)
    m.add_argument("--limit", type=int, default=0, help="first n traces only (timing)")
    sub.add_parser("report")
    a = ap.parse_args()
    {"measure": cmd_measure, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
