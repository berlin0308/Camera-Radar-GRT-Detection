"""Tier 2, from stored logits, on CPU (docs/designs/scoreboard-data.md "Offline, from logits"). Stages skip finished outputs.

  python -m scoreboard.offline curves --split val     # threshold curves on validation frames
  python -m scoreboard.offline fmax                   # F-max on val_assigned, written to opoints.json
  python -m scoreboard.offline records                # per-frame records at R1 and F-max, validation and test; R, C, L on validation
  python -m scoreboard.offline curves --split test    # every 8th GT row
  python -m scoreboard.offline swap                   # R1, every 8th GT row
  python -m scoreboard.offline attribution            # R1, every 8th GT row
  python -m scoreboard.offline fine                   # 0.1-grid curves for key rows (AP sensitivity)
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from scoreboard import store
from scoreboard.defs import (CURVE_STRIDE, DATA, FOLDS, FOVM, FOV_COLS, GRID, N_AZ, N_RNG, RES, ROOT, SCEN, SEEDS, assign_rows, dev_only, input_key, r1_threshold, stored_columns,
                             threshold_level, to_full, unpack)
from scoreboard.metrics import COL, COLUMNS, CURVE_VARS, frame_record, points, threshold_curve
from scoreboard.store import LogitReader

BANDS_M = [(0, 5), (5, 10), (10, 15), (15, 1e9)]
SWAP_S = 30.0
ATTR_FIRST = [("ptbreeze", "hsmoke_s3"), ("ptbreeze", "night4_lsector3"), ("ptbreeze", "mud_s3")]
_GT = {}


def gt_frame(t: str, r: int) -> np.ndarray:
    if t not in _GT:
        dev_only([t])
        _GT[t] = np.load(DATA / "cache/lidar_bev/clean" / t / "occ.npy", mmap_mode="r")
    return unpack(_GT[t][r]) & FOVM[:, None]


def shards(split: str) -> list:
    """Every finished logit shard of a split as (fold, seed or None, method_mode or grt, key, trace_name, folder)."""
    out = []
    for fold in FOLDS:
        base = ROOT / "logits" / split / fold
        for meta in sorted(base.glob("**/meta.json")) if base.exists() else []:
            f = meta.parent
            parts = f.relative_to(base).parts
            if parts[0] == "grt":
                out.append((fold, None, "grt", parts[1], parts[2], f))
            else:
                out.append((fold, int(parts[0][1:]), parts[1], parts[2], parts[3], f))
    return out


def _trace(meta_dir: Path) -> str:
    return json.load(open(meta_dir / "meta.json"))["trace"]


def _output(kind: str, split: str, fold: str, seed, col: str, key: str, name: str, suffix: str = "") -> Path:
    if col == "grt":
        return ROOT / kind / split / fold / f"grt{suffix}" / f"{key}__{name}.npz"
    return ROOT / kind / split / fold / f"s{seed}" / f"{col}{suffix}" / f"{key}__{name}.npz"


def _scen(meta_dir: Path) -> list | None:
    return json.load(open(meta_dir / "meta.json")).get("scen")


def curve_task(args) -> str:
    split, fold, seed, col, key, name, folder, every = args
    out = _output("curves", split, fold, seed, col, key, name)
    if out.exists():
        return str(out)
    folder = Path(folder)
    t = _trace(folder)
    r = LogitReader(folder)
    idx = [i for i, rw in enumerate(r.rows) if every is None or int(rw) % every == 0]
    c = np.stack([threshold_curve(r.frame(i), gt_frame(t, int(r.rows[i]))) for i in idx]) if idx else np.zeros((0, len(GRID), len(CURVE_VARS)), np.float32)
    extra = {"scen": np.array(_scen(folder))[idx]} if _scen(folder) else {}
    store.save_npz(out, "curve", {"split": split, "fold": fold, "seed": seed, "column": col, "key": key, "trace": t, "every": every}, len(idx), curve=c, vars=np.array(CURVE_VARS), grid=GRID, row=r.rows[idx], ts=r.ts[idx], **extra)
    r.close()
    return str(out)


def record_task(args) -> str:
    split, fold, seed, col, key, name, folder, op, thr = args
    out = _output("records", split, fold, seed, col, key, name, f"__{op}")
    if out.exists():
        return str(out)
    folder = Path(folder)
    t = _trace(folder)
    r = LogitReader(folder)
    lv = threshold_level(thr)
    rec = np.stack([frame_record(to_full(r.frame(i) >= lv), gt_frame(t, int(r.rows[i]))) for i in range(len(r))])
    extra = {"scen": np.array(_scen(folder))} if _scen(folder) else {}
    store.save_npz(out, "records", {"split": split, "fold": fold, "seed": seed, "column": col, "key": key, "trace": t, "op": op, "threshold": thr, "nc_derived": "hsmoke" in key}, len(r), rec=rec, columns=np.array(COLUMNS), row=r.rows, ts=r.ts, **extra)
    r.close()
    return str(out)


def single_val_task(args) -> str:
    """R, C, L on validation frames under the frame's own scenario (or clean), from stored maps."""
    from fusion.g1_protocol import spec_of
    from scoreboard.tier1 import SingleSource
    sensor, fold, view, trace, frames = args
    out = ROOT / "records" / f"val_{view}" / fold / f"{sensor}__own" / f"{view}__{trace.replace('/', '_')}.npz"
    if out.exists():
        return str(out)
    ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
    rec, srcs = [], {}
    for row, scen in frames:
        spec = spec_of("clean" if view == "clean" else scen)
        k = {"R": spec["radar"], "C": spec["camera"], "L": spec["lidar"]}[sensor]
        src = srcs.setdefault(k, SingleSource(sensor, spec, trace))
        rec.append(frame_record(src.frame(row), gt_frame(trace, row)))
    rows = np.array([r for r, _ in frames])
    store.save_npz(out, "records", {"split": f"val_{view}", "fold": fold, "column": sensor, "trace": trace, "op": "own"}, len(frames), rec=np.stack(rec), columns=np.array(COLUMNS), row=rows, ts=ts[rows],
                   scen=np.array(["clean" if view == "clean" else s for _, s in frames]))
    return str(out)


def swap_partner(ts: np.ndarray, i: int) -> int | None:
    """The nearest row at least SWAP_S later, else at least SWAP_S earlier; None when the trace is too short."""
    j = int(np.searchsorted(ts, ts[i] + SWAP_S))
    if j < len(ts):
        return j
    j = int(np.searchsorted(ts, ts[i] - SWAP_S, side="right")) - 1
    return j if j >= 0 else None


def swap_task(args) -> str:
    fold, seed, col, key, name, folder, thr = args
    out = _output("records", "test", fold, seed, col, key, name, "__swap")
    if out.exists():
        return str(out)
    folder = Path(folder)
    t = _trace(folder)
    r = LogitReader(folder)
    ts_all = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
    lv = threshold_level(thr)
    rec, rows, tss, partner = [], [], [], []
    skipped = 0
    for i, rw in enumerate(r.rows):
        if int(rw) % CURVE_STRIDE:
            continue
        j = swap_partner(ts_all, int(rw))
        if j is None:
            skipped += 1
            continue
        rec.append(frame_record(to_full(r.frame(i) >= lv), gt_frame(t, j)))
        rows.append(int(rw)), tss.append(float(ts_all[rw])), partner.append(j)
    store.save_npz(out, "records", {"split": "test", "fold": fold, "seed": seed, "column": col, "key": key, "trace": t, "op": "swap", "threshold": thr, "skipped": skipped}, len(rec), rec=np.stack(rec), columns=np.array(COLUMNS), row=np.array(rows), ts=np.array(tss), partner=np.array(partner))
    r.close()
    return str(out)


LABELS = ["none", "L", "C", "R", "L+C", "L+R", "C+R", "L+C+R"]


def attribution_task(args) -> str:
    """False cells (predicted at R1, at least 0.5 m from any GT cell) by which inputs lie within 0.5 m, per range band. Also the true cells, for scale."""
    from scoreboard.tier1 import SingleSource
    fold, seed, col, row, key, name, folder, thr, mode = args
    out = ROOT / "attribution" / fold / f"s{seed}" / col / f"{key}__{name}.npz"
    if out.exists():
        return str(out)
    folder = Path(folder)
    t = _trace(folder)
    r = LogitReader(folder)
    spec = SCEN[row]
    srcs = {"L": SingleSource("L", spec, t) if "L" in mode else None, "C": SingleSource("C", spec, t) if "C" in mode else None, "R": SingleSource("R", spec, t)}
    lv = threshold_level(thr)
    tau = 0.5 / RES
    rows, false_c, true_c = [], [], []
    from scoreboard.metrics import _CELLS
    grid_rng = np.tile(np.arange(N_RNG), len(FOV_COLS))
    for i, rw in enumerate(r.rows):
        if int(rw) % CURVE_STRIDE:
            continue
        rw = int(rw)
        g = gt_frame(t, rw)
        gx, _ = points(g)
        pred = (r.frame(i) >= lv).ravel()
        cell = np.flatnonzero(pred)
        fc = np.zeros((8, 4), np.uint32)
        tc = np.zeros((8, 4), np.uint32)
        if len(cell):
            x = _CELLS[cell]
            d = cKDTree(gx).query(x, k=1)[0] if len(gx) else np.full(len(x), np.inf)
            codes = np.zeros(len(cell), int)
            for bit, s in (("L", 1), ("C", 2), ("R", 4)):
                if srcs[bit] is None:
                    continue
                ix, _ = points(srcs[bit].frame(rw))
                if len(ix):
                    codes += s * (cKDTree(ix).query(x, k=1)[0] < tau)
            label = np.array([0, 1, 2, 4, 3, 5, 6, 7])[codes]  # code bits (L, C, R) -> index in LABELS
            ranges = grid_rng[cell] * RES
            band = np.digitize(ranges, [5.0, 10.0, 15.0])
            np.add.at(fc, (label[d >= tau], band[d >= tau]), 1)
            np.add.at(tc, (label[d < tau], band[d < tau]), 1)
        rows.append(rw), false_c.append(fc), true_c.append(tc)
    store.save_npz(out, "attribution", {"fold": fold, "seed": seed, "column": col, "row": row, "key": key, "trace": t, "threshold": thr, "labels": LABELS, "bands_m": BANDS_M, "nc_derived": "hsmoke" in key}, len(rows), row=np.array(rows), false_cells=np.stack(false_c), true_cells=np.stack(true_c), labels=np.array(LABELS))
    r.close()
    return str(out)


FINE_LEVELS = np.arange(1, 161)        # logit > -9.9 ... > 6.0, step 0.1 (level = (t + 10) * 10)
FINE_RS = ["clean", "night_s3", "rain_s3", "smoke_s3", "mud_s3", "lsector_s3", "hsmoke_s3", "night4_lsector3", "lidar_dropout"]
FINE_EVERY = 40


def fine_task(args) -> str:
    """Threshold curve on the 0.1 grid, frame-mean values, every 40th GT row (test) or every frame (val_clean). Added 11/04 after scores had been seen: docs/experiments.md "Scoreboard"."""
    split, fold, seed, col, key, name, folder = args
    out = _output("curves_fine", split, fold, seed, col, key, name)
    if out.exists():
        return str(out)
    folder = Path(folder)
    t = _trace(folder)
    r = LogitReader(folder)
    idx = [i for i, rw in enumerate(r.rows) if split != "test" or int(rw) % FINE_EVERY == 0]
    c = np.stack([threshold_curve(r.frame(i), gt_frame(t, int(r.rows[i])), grid_levels=FINE_LEVELS) for i in idx])
    store.save_npz(out, "curve_fine", {"split": split, "fold": fold, "seed": seed, "column": col, "key": key, "trace": t}, len(idx), curve=c, vars=np.array(CURVE_VARS), levels=FINE_LEVELS, row=r.rows[idx])
    r.close()
    return str(out)


def stage_fine(jobs: int) -> None:
    columns = {"raa_rc_CR": "CR", "ralf_CR": "CR", "raa_rcl_CLR": "CLR", "ralf_CLR": "CLR"}
    keys = {col: {input_key(r, m) for r in FINE_RS} for col, m in columns.items()}
    keys["grt"] = {input_key(r, "R").split("__")[0] for r in FINE_RS}
    tasks = []
    for fold, seed, col, key, name, f in shards("test"):
        if col in keys and key in keys[col] and not _output("curves_fine", "test", fold, seed, col, key, name).exists():
            tasks.append(("test", fold, seed, col, key, name, str(f)))
    for fold, seed, col, key, name, f in shards("val_clean"):
        if col in keys and not _output("curves_fine", "val_clean", fold, seed, col, key, name).exists():
            tasks.append(("val_clean", fold, seed, col, key, name, str(f)))
    run(fine_task, tasks, jobs, "fine curves")


def run(fn, tasks: list, jobs: int, tag: str) -> None:
    print(f"{tag}: {len(tasks)} tasks", flush=True)
    if not tasks:
        return
    with mp.get_context("spawn").Pool(jobs) as pool:
        for k, _ in enumerate(pool.imap_unordered(fn, tasks, chunksize=1)):
            if k % 50 == 0 or k + 1 == len(tasks):
                print(f"{tag}: {k + 1}/{len(tasks)}", flush=True)


def stage_curves(split: str, jobs: int) -> None:
    every = None if split == "val" else CURVE_STRIDE
    splits = ["val_assigned", "val_clean"] if split == "val" else ["test"]
    tasks = []
    for sp in splits:
        for fold, seed, col, key, name, f in shards(sp):
            if not _output("curves", sp, fold, seed, col, key, name).exists():
                tasks.append((sp, fold, seed, col, key, name, str(f), every))
    run(curve_task, tasks, jobs, f"curves {split}")


def _mean_f(split: str, fold: str, seed, col: str) -> np.ndarray:
    fs = sorted((ROOT / "curves" / split / fold).glob(f"s{seed}/{col}/*.npz") if col != "grt" else (ROOT / "curves" / split / fold / "grt").glob("*.npz"))
    if not fs:
        raise FileNotFoundError(f"no curves for {split} {fold} {seed} {col}")
    return np.concatenate([np.load(f)["curve"][:, :, CURVE_VARS.index("f05")] for f in fs])


def stage_fmax() -> None:
    """Validation selects: the grid threshold with the highest mean F@0.5 on val_assigned, one value per (method_mode, fold, seed), held fixed across rows."""
    op = {}
    for fold in FOLDS:
        op[fold] = {"grt": {}}
        f = _mean_f("val_assigned", fold, None, "grt").mean(0)
        c = _mean_f("val_clean", fold, None, "grt").mean(0)
        op[fold]["grt"] = {"r1": "prob >= 3/255 (logit >= -4.431)", "fmax": float(GRID[int(f.argmax())]), "mean_f_by_thr": f.tolist(), "clean_view_f_by_thr": c.tolist()}
        for seed in SEEDS:
            op[fold][f"s{seed}"] = {}
            for col in ("raa_rc_CR", "raa_rc_R", "raa_rcl_CLR", "raa_rcl_CR", "ralf_CLR", "ralf_CR", "ralf_R"):
                f = _mean_f("val_assigned", fold, seed, col).mean(0)
                c = _mean_f("val_clean", fold, seed, col).mean(0)
                method = col.rsplit("_", 1)[0]
                op[fold][f"s{seed}"][col] = {"r1": r1_threshold(method, fold, seed), "fmax": float(GRID[int(f.argmax())]), "mean_f_by_thr": f.tolist(), "clean_view_f_by_thr": c.tolist()}
    op["grid"] = GRID.tolist()
    op["note"] = "F-max chosen on val_assigned with final traces removed; R1 is the stored value (its 1,500 validation frames included final traces, docs/experiments.md 'Scoreboard')"
    store.save_json(ROOT / "opoints.json", "opoints", op)
    print("F-MAX WRITTEN", flush=True)


def opoints() -> dict:
    f = ROOT / "opoints.json"
    if not f.exists():
        raise SystemExit("opoints.json is missing: run the fmax stage (selection first)")
    return json.load(open(f))


def _thr(op: dict, fold: str, seed, col: str, which: str):
    if col == "grt":
        return op[fold]["grt"]["fmax"] if which == "fmax" else None
    return op[fold][f"s{seed}"][col][which]


def stage_records(jobs: int) -> None:
    op = opoints()
    tasks = []
    for sp in ("val_assigned", "val_clean", "test"):
        for fold, seed, col, key, name, f in shards(sp):
            for which in ("r1", "fmax"):
                thr = _thr(op, fold, seed, col, which)
                if thr is None or _output("records", sp, fold, seed, col, key, name, f"__{which}").exists():
                    continue
                tasks.append((sp, fold, seed, col, key, name, str(f), which, thr))
    # report columns first, so the gate at both operating points lands early
    order = {"raa_rc_CR": 0, "raa_rcl_CLR": 0, "ralf_CR": 0, "ralf_CLR": 0, "grt": 1}
    tasks.sort(key=lambda x: order.get(x[3], 2))
    run(record_task, tasks, jobs, "records")
    single = []
    for fold in FOLDS:
        by = {}
        for t, r, s in assign_rows(fold, "val"):
            by.setdefault(t, []).append((r, s))
        for t, fr in by.items():
            for view in ("assigned", "clean"):
                for s in ("R", "C", "L"):
                    single.append((s, fold, view, t, sorted(fr)))
    run(single_val_task, single, jobs, "single val")


def stage_swap(jobs: int) -> None:
    op = opoints()
    tasks = []
    for fold, seed, col, key, name, f in shards("test"):
        if col == "grt" or _output("records", "test", fold, seed, col, key, name, "__swap").exists():
            continue
        tasks.append((fold, seed, col, key, name, str(f), _thr(op, fold, seed, col, "r1")))
    run(swap_task, tasks, jobs, "swap")


def stage_attribution(jobs: int) -> None:
    op = opoints()
    avail = {(fold, seed, col, key, name): f for fold, seed, col, key, name, f in shards("test") if col != "grt"}
    tasks = []
    for (fold, row) in ATTR_FIRST + [(f, r) for f in FOLDS for r in SCEN]:
        for seed in SEEDS:
            for col, mode in (("raa_rc_CR", "CR"), ("raa_rcl_CLR", "CLR"), ("ralf_CR", "CR"), ("ralf_CLR", "CLR")):
                key = input_key(row, mode)
                for t in FOLDS[fold]:
                    name = t.replace("/", "_")
                    f = avail.get((fold, seed, col, key, name))
                    task = (fold, seed, col, row, key, name, str(f), _thr(op, fold, seed, col, "r1"), mode)
                    if f is not None and task not in tasks and not (ROOT / "attribution" / fold / f"s{seed}" / col / f"{key}__{name}.npz").exists():
                        tasks.append(task)
    seen, uniq = set(), []
    for t in tasks:
        k = (t[0], t[1], t[2], t[4], t[5])
        if k not in seen:
            seen.add(k)
            uniq.append(t)
    run(attribution_task, uniq, jobs, "attribution")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["curves", "fmax", "records", "swap", "attribution", "fine"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    if a.stage == "curves":
        stage_curves(a.split, a.jobs)
    elif a.stage == "fmax":
        stage_fmax()
    elif a.stage == "records":
        stage_records(a.jobs)
    elif a.stage == "swap":
        stage_swap(a.jobs)
    elif a.stage == "fine":
        stage_fine(a.jobs)
    else:
        stage_attribution(a.jobs)
    print(f"OFFLINE {a.stage} DONE", flush=True)
