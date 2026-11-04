"""No-sensor baselines from training traces only (docs/experiments.md "Scoreboard"). Order: maps from training frames, then every
n-to-score curve on validation frames, then selection.json, and only then anything on test frames.

  python -m scoreboard.baselines --fold fifth [--jobs 24]
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from scoreboard import store
from scoreboard.defs import (DATA, FINAL_TRACES, FOLDS, FOVM, FOV_COLS, N_AZ, N_FOV, N_RNG, ON_EMPTY, RES, ROOT, assign_rows, dev_only, unpack)
from scoreboard.metrics import _CELLS, _TAU_BINS, COLUMNS, CURVE_VARS, cell_distance, frame_record, points

N_GRID = [1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000, 30000, 40000, 50000, 60000, 80000, 100000, 120000, 140000, 163000]
ONETRACE_VAL = 400   # validation frames the single-trace variant is selected on
MAX_CELLS = N_FOV * N_RNG
_GT: dict = {}
_TREES: dict = {}


def gt_array(trace: str):
    if trace not in _GT:
        dev_only([trace])
        _GT[trace] = np.load(DATA / "cache/lidar_bev/clean" / trace / "occ.npy", mmap_mode="r")
    return _GT[trace]


def gt_frame(trace: str, row: int) -> np.ndarray:
    return unpack(gt_array(trace)[row]) & FOVM[:, None]


def platform(trace: str) -> str:
    return trace.split("/")[0]


def trace_sums(items: list) -> dict:
    """trace -> (per-cell occupied count over its training rows [N_AZ, N_RNG], frames); GT read in row order, once per trace."""
    by: dict = {}
    for t, r, _ in items:
        by.setdefault(t, []).append(r)
    out = {}
    for t, rows in sorted(by.items()):
        a = gt_array(t)
        s = np.zeros((N_AZ, N_RNG), np.uint32)
        for r in np.sort(np.asarray(rows)):
            s += unpack(a[r])
        out[t] = (s, len(rows))
    return out


def ranked(sums: dict) -> np.ndarray:
    """FOV cell indices (flat [N_FOV, N_RNG]) by mean clean occupancy, highest first; ties: lower range, then lower azimuth."""
    total = np.sum([s for s, _ in sums.values()], 0, dtype=np.uint64)[FOV_COLS].astype(np.float64)
    az, rng = np.meshgrid(np.arange(N_FOV), np.arange(N_RNG), indexing="ij")
    return np.lexsort((az.ravel(), rng.ravel(), -total.ravel()))


def ranked_rings(sums: dict) -> np.ndarray:
    total = np.sum([s for s, _ in sums.values()], 0, dtype=np.uint64)[FOV_COLS].astype(np.float64).sum(0)
    az, rng = np.meshgrid(np.arange(N_FOV), np.arange(N_RNG), indexing="ij")
    return np.lexsort((az.ravel(), rng.ravel(), -total[rng.ravel()]))


def ring_grid() -> list:
    return sorted({max(1, round(n / N_FOV)) * N_FOV for n in N_GRID if n <= MAX_CELLS})


def map_of(order: np.ndarray, n: int) -> np.ndarray:
    fov = np.zeros(MAX_CELLS, bool)
    fov[order[:n]] = True
    out = np.zeros((N_AZ, N_RNG), bool)
    out[FOV_COLS] = fov.reshape(N_FOV, N_RNG)
    return out


def _trees(order_file: str, grid: tuple) -> tuple:
    key = (order_file, grid)
    if key not in _TREES:
        _TREES.clear()   # one order at a time per worker
        order = np.load(order_file)
        _TREES[key] = (order, [cKDTree(_CELLS[order[:n]]) for n in grid])
    return _TREES[key]


def curve_frame(args) -> np.ndarray:
    """One GT frame against the top-n maps of an order: float32 [len(grid), len(CURVE_VARS)], the same numbers as frame_record."""
    order_file, grid, trace, row = args
    order, trees = _trees(order_file, grid)
    g = gt_frame(trace, row)
    gx, _ = points(g)
    out = np.zeros((len(grid), len(CURVE_VARS)), np.float32)
    out[:, 3] = grid
    if not len(gx):
        out[:, 0] = ON_EMPTY * RES
        out[:, 1:3] = np.nan
        return out
    dc = cell_distance(g)[order]
    cum = np.cumsum(dc)
    within = [np.cumsum(dc < tb) for tb in _TAU_BINS]
    for k, (n, tree) in enumerate(zip(grid, trees)):
        dg = tree.query(gx, k=1)[0]
        dp_mean = cum[n - 1] / n
        out[k, 0], out[k, 1], out[k, 2] = (dg.mean() + dp_mean) / 2 * RES, dg.mean() * RES, dp_mean * RES
        for j, tb in enumerate(_TAU_BINS):
            p, r = within[j][n - 1] / n, float((dg < tb).mean())
            out[k, 4 + 3 * j], out[k, 5 + 3 * j], out[k, 6 + 3 * j] = p, r, (2 * p * r / (p + r) if p + r > 0 else 0.0)
    return out


def score_curve(pool, order_file: Path, grid: list, frames: list) -> np.ndarray:
    return np.stack(pool.map(curve_frame, [(str(order_file), tuple(grid), t, r) for t, r in frames], chunksize=8))   # [frames, grid, vars]


def full_record(args) -> np.ndarray:
    order_file, n, trace, row = args
    return frame_record(map_of(np.load(order_file, mmap_mode="r"), n), gt_frame(trace, row))


def write_records(pool, order_file: Path, n: int, frames: list, out: Path, config: dict) -> None:
    rec = np.stack(pool.map(full_record, [(str(order_file), n, t, r) for t, r in frames], chunksize=16))
    ts = np.array([float(np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy", mmap_mode="r")[r]) for t, r in frames])
    store.save_npz(out, "records", config, len(frames), rec=rec, columns=np.array(COLUMNS), trace=np.array([t for t, _ in frames]),
                   row=np.array([r for _, r in frames]), ts=ts)


def choose(curves: np.ndarray, grid: list) -> tuple:
    """-> n minimising mean Chamfer, n maximising mean F@0.5."""
    cd, f = np.nanmean(curves[:, :, CURVE_VARS.index("chamfer_m")], 0), np.nanmean(curves[:, :, CURVE_VARS.index("f05")], 0)
    return int(grid[int(cd.argmin())]), int(grid[int(f.argmax())]), cd.tolist(), f.tolist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", required=True, choices=list(FOLDS))
    ap.add_argument("--jobs", type=int, default=24)
    args = ap.parse_args()
    fold = args.fold
    out = ROOT / "baselines" / fold
    (out / "orders").mkdir(parents=True, exist_ok=True)
    test_traces = dev_only(FOLDS[fold])
    plat = platform(test_traces[0])
    train = assign_rows(fold, "train")
    val = sorted({(t, r) for t, r, _ in assign_rows(fold, "val")})
    assert not ({t for t, _, _ in train} | {t for t, _ in val}) & (set(test_traces) | FINAL_TRACES)
    print(f"{fold}: {len(train)} train, {len(val)} val frames", flush=True)
    sums_f = out / "trace_sums.npz"
    if not sums_f.exists():
        sums = trace_sums(train)
        store.save_npz(sums_f, "baseline_sums", {"fold": fold, "split": "train"}, sum(n for _, n in sums.values()), traces=np.array(list(sums)),
                       sums=np.stack([s for s, _ in sums.values()]), n_frames=np.array([n for _, n in sums.values()]))
    z = np.load(sums_f)
    sums = {str(t): (z["sums"][i], int(z["n_frames"][i])) for i, t in enumerate(z["traces"])}
    plat_sums = {t: v for t, v in sums.items() if platform(t) == plat}
    plat_val = [(t, r) for t, r in val if platform(t) == plat] or val     # ptbreeze: no bike validation frame exists (see selection.json)
    orders = {"fixed": ranked(sums), "ring": ranked_rings(sums), "platform": ranked(plat_sums or sums), **{f"trace__{t.replace('/', '_')}": ranked({t: sums[t]}) for t in sums},
              **{f"loto__{t.replace('/', '_')}": ranked({k: v for k, v in sums.items() if k != t}) for t in {t for t, _ in val}}}
    files = {}
    for k, o in orders.items():
        files[k] = out / "orders" / f"{k}.npy"
        if not files[k].exists():
            np.save(files[k], o)
    v400 = [val[i] for i in np.random.default_rng(0).permutation(len(val))[:ONETRACE_VAL]]
    sel_f = out / "selection.json"
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        if not sel_f.exists():
            sel = {"fold": fold, "selected_on": "validation frames of the fold's training traces (final traces excluded); test frames never read", "val_frames": len(val)}
            for name, grid, frames in (("fixed", N_GRID, val), ("ring", ring_grid(), val), ("platform", N_GRID, plat_val)):  # noqa: E501
                c = score_curve(pool, files[name], grid, frames)
                n_cd, n_f, mcd, mf = choose(c, grid)
                store.save_npz(out / "val" / f"{name}.npz", "baseline_curve", {"fold": fold, "variant": name, "split": "val"}, len(frames),
                               n_grid=np.array(grid), curves=c, vars=np.array(CURVE_VARS), trace=np.array([t for t, _ in frames]), row=np.array([r for _, r in frames]))
                sel[name] = {"n_cd": n_cd, "n_f": n_f, "mean_cd_by_n": mcd, "mean_f_by_n": mf, "n_grid": grid, "frames": len(frames), "val_traces": sorted({t for t, _ in frames})}
                print(f"{name}: n_cd {n_cd}, n_f {n_f}", flush=True)
            # sensitivity of the fixed map's n: each validation frame scored on a map that excludes its own trace
            c = np.empty((len(val), len(N_GRID), len(CURVE_VARS)), np.float32)
            idx: dict = {}
            for i, (t, _) in enumerate(val):
                idx.setdefault(t, []).append(i)
            for t, ii in idx.items():
                c[ii] = score_curve(pool, files[f"loto__{t.replace('/', '_')}"], N_GRID, [val[i] for i in ii])
            n_cd, n_f, mcd, mf = choose(c, N_GRID)
            sel["fixed_loto"] = {"n_cd": n_cd, "n_f": n_f, "mean_cd_by_n": mcd, "mean_f_by_n": mf, "n_grid": N_GRID, "note": "sensitivity only; the gate uses `fixed`"}
            store.save_npz(out / "val" / "fixed_loto.npz", "baseline_curve", {"fold": fold, "variant": "fixed_loto", "split": "val"}, len(val), n_grid=np.array(N_GRID), curves=c, vars=np.array(CURVE_VARS))
            print(f"fixed_loto: n_cd {n_cd}, n_f {n_f}", flush=True)
            # one training trace's own map, its own validation frames excluded
            mc, mf_ = {}, {}
            for t in sums:
                fr = [x for x in v400 if x[0] != t]
                c = score_curve(pool, files[f"trace__{t.replace('/', '_')}"], N_GRID, fr)
                mc[t], mf_[t] = np.nanmean(c[:, :, 0], 0), np.nanmean(c[:, :, CURVE_VARS.index("f05")], 0)
            tcd, tf = min(mc, key=lambda t: mc[t].min()), max(mf_, key=lambda t: mf_[t].max())
            sel["onetrace"] = {"trace_cd": tcd, "trace_f": tf, "n_cd": N_GRID[int(mc[tcd].argmin())], "n_f": N_GRID[int(mf_[tf].argmax())], "frames": len(v400), "n_grid": N_GRID}
            store.save_npz(out / "val" / "onetrace.npz", "baseline_curve", {"fold": fold, "variant": "onetrace", "split": "val"}, len(v400), n_grid=np.array(N_GRID), traces=np.array(list(mc)),
                           mean_cd=np.stack(list(mc.values())), mean_f=np.stack(list(mf_.values())))
            store.save_json(sel_f, "baseline_selection", sel, {"fold": fold})
            print(f"selection written for {fold}", flush=True)
        sel = json.load(open(sel_f))     # test frames only from here on, with the selection already on disk
        test = [(t, int(r)) for t in test_traces for r in range(len(gt_array(t)))]
        print(f"{fold}: {len(test)} test frames", flush=True)
        choices = {"fixed": (files["fixed"], sel["fixed"]["n_cd"], sel["fixed"]["n_f"], N_GRID), "ring": (files["ring"], sel["ring"]["n_cd"], sel["ring"]["n_f"], ring_grid()),
                   "platform": (files["platform"], sel["platform"]["n_cd"], sel["platform"]["n_f"], N_GRID)}
        for name, (f, n_cd, n_f, grid) in choices.items():
            cf = out / "test" / f"{name}.npz"
            if not cf.exists():
                c = score_curve(pool, f, grid, test)
                store.save_npz(cf, "baseline_curve", {"fold": fold, "variant": name, "split": "test", "note": "report only: n was chosen on validation frames"}, len(test), n_grid=np.array(grid), curves=c,
                               vars=np.array(CURVE_VARS), trace=np.array([t for t, _ in test]), row=np.array([r for _, r in test]))
            for target, n in (("cd", n_cd), ("f", n_f)):
                for split, fr in (("test", test), ("val", val)):
                    rf = ROOT / "records" / split / fold / f"baseline__{name}_{target}.npz"
                    if not rf.exists():
                        write_records(pool, f, n, fr, rf, {"method": "baseline", "variant": f"{name}_{target}", "fold": fold, "split": split, "n": n, "selected_on": "validation frames"})
                print(f"{name}_{target}: n {n}", flush=True)
        o = sel["onetrace"]
        for target, t, n in (("cd", o["trace_cd"], o["n_cd"]), ("f", o["trace_f"], o["n_f"])):
            f = files[f"trace__{t.replace('/', '_')}"]
            for split, fr in (("test", test), ("val", [x for x in val if x[0] != t])):
                rf = ROOT / "records" / split / fold / f"baseline__onetrace_{target}.npz"
                if not rf.exists():
                    write_records(pool, f, n, fr, rf, {"method": "baseline", "variant": f"onetrace_{target}", "fold": fold, "split": split, "n": n, "trace": t, "selected_on": f"{ONETRACE_VAL} validation frames"})
    print(f"BASELINES {fold} DONE", flush=True)


if __name__ == "__main__":
    main()
