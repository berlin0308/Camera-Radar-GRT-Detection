"""Protocol v3.1 (docs/designs/baselines-clean-split.md): the CPU stages and gates of the corrected-split table. Writes under SCOREBOARD_ROOT
($IQ1M_DATA/scoreboard_v31) only; the old store and results/ are only read. Needs SCOREBOARD_PROFILE=v31, except the v3-path gate.

  python -m scoreboard.v31 frames                 # train / validation / test frame table, before and after (row lists only)
  python -m scoreboard.v31 gate1                  # the v3 forward path on old weights against the old store's pilot shards
  python -m scoreboard.v31 gate2_setup; gate2     # the v3.1 forward path on old weights against stored scores
  python -m scoreboard.v31 plan --stride 4        # after the gates pass: plan.json with the sha256 of the code that decides logits
  python -m scoreboard.v31 floors --split test    # no-training floors, as logit shards
  python -m scoreboard.v31 rcfar_check; rcfar     # R (CFAR): cache checks, then records
  python -m scoreboard.v31 curves --split val     # as scoreboard.offline, every finished shard
  python -m scoreboard.v31 opoints                # R1, F-max, cd_min per column, before any test record of that column
  python -m scoreboard.v31 records                # records at those points, and at the old R1 where it moved
  python -m scoreboard.v31 entropy_rows           # row lists of the LiDAR entropy export
  python -m scoreboard.v31 budget --margin 7      # exits non-zero past the budget stop
  python -m scoreboard.v31 ledger --stage-name x --seconds 3600
  python -m scoreboard.v31 projection             # what the rest would cost, into reports/projection.json and STATUS.md
  python -m scoreboard.v31 outside_check          # no new file under results/ or cache/ that this package could have written
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from fusion.dev_split import FINAL_TRACES
from scoreboard import offline, store
from scoreboard.defs import (DATA, FOLD_LONG, FOLDS, FOV_COLS, FOVM, GRID, N_AZ, N_RNG, PROFILE, ROOT, SCEN, assign_rows, dev_only, gt_frame, input_key, quantise, spec_of, unpack)
from scoreboard.metrics import COLUMNS, CURVE_VARS, frame_record

FLOOR_R1 = -4.5     # logit > -4.5 selects exactly prob >= 3/255, on means over 1, 2 or 3 sensors too (tests/test_v31.py)
FLOORS = ("floor_mean", "floor_max")
OLD_ROOT = DATA / "scoreboard"
NO_RADAR = ("cl",)
RCFAR = "rcfar"
GATE_FILES = ("gate1.json", "gate2.json", "gate3.json")
RUN_RE = r"(raa_|g1r_|ralf_|cl_|entropy_|raf_|unet_|v31)"


def _need_v31() -> None:
    if PROFILE != "v31":
        raise SystemExit("SCOREBOARD_PROFILE=v31 is required")
    if ROOT.resolve() == OLD_ROOT.resolve():
        raise SystemExit(f"SCOREBOARD_ROOT must not be the old store {OLD_ROOT}")


# ----- no-training floor -----

class FloorSource:
    """p_R (uint8 / 255) and the binary C, L of one trace under one scenario, with the presence rules of fusion.dataset._one_input."""

    SUB = {"radar": "radar_bev", "camera": "camera_bev", "lidar": "lidar_bev"}

    def __init__(self, spec: dict, trace: str, sensors: tuple) -> None:
        dev_only([trace])
        self.spec, self.sensors = spec, sensors
        self.arr, self.valid, self.mix, self.mix_valid = {}, {}, {}, {}
        for m in sensors:
            v = spec[m]
            self.arr[m], self.valid[m] = self._open(m, v, trace)
            o = (spec.get("mix") or {}).get(m)
            if o:
                self.mix[m], self.mix_valid[m] = self._open(m, o, trace)
        self.lts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")

    def _open(self, m: str, v: str, trace: str) -> tuple:
        if v == "full_dropout":
            return None, None
        d = DATA / "cache" / self.SUB[m] / v / trace
        f = d / "valid.npy"
        return np.load(d / ("prob.npy" if m == "radar" else "occ.npy"), mmap_mode="r"), (np.load(f) if f.exists() else None)

    def _read(self, m: str, arr, valid, i: int) -> np.ndarray | None:
        """float32 [1024, 256], or None when the sensor is absent in this frame."""
        if arr is None or (valid is not None and not valid[i]):
            return None
        if m == "radar":
            return np.asarray(arr[i], np.float32) / 255.0
        x = unpack(arr[i]).astype(np.float32)
        return None if (m == "lidar" and not x.any()) else x    # sensor health check, decided 2026-09-25

    def maps(self, i: int) -> list:
        """One (map [1024, 256], present per column [1024]) per sensor."""
        from augment.lidar_corrupt import sector_mask
        out = []
        for m in self.sensors:
            x = self._read(m, self.arr[m], self.valid[m], i)
            a = np.zeros((N_AZ, N_RNG), np.float32) if x is None else x
            present = np.full(N_AZ, x is not None)
            if m in self.mix:
                cols = sector_mask(float(self.lts[i]), float(self.spec["mix"]["sector_deg"]))
                y = self._read(m, self.mix[m], self.mix_valid[m], i)
                a = a.copy()
                a[cols] = 0.0 if y is None else y[cols]
                present[cols] = y is not None
            out.append((a, present))
        return out


def floor_score(kind: str, maps: list) -> np.ndarray:
    """maps: (map, present per column) per sensor. Mean over the sensors present in a column, or their max; 0 where none is."""
    stack = np.stack([a * p[:, None] for a, p in maps])
    if kind == "floor_max":
        return stack.max(0)
    n = np.sum([p for _, p in maps], axis=0).astype(np.float32)
    return stack.sum(0) / np.maximum(n, 1.0)[:, None]


def score_levels(s: np.ndarray) -> np.ndarray:
    """A score in [0, 1] -> the scoreboard's logit levels, [638, 256] uint8. The extremes clip to the store's levels."""
    p = np.clip(s[FOV_COLS].astype(np.float64), 1e-7, 1 - 1e-7)
    return quantise(np.log(p / (1 - p)))


SENSORS = {"CR": ("radar", "camera"), "CLR": ("radar", "camera", "lidar"), "R": ("radar",)}


def _floor_task(args) -> str:
    kind, mode, row_or_view, split, fold, trace, rows, scen, folder = args
    folder = Path(folder)
    if store.logit_done(folder):
        return str(folder)
    ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
    w = store.LogitWriter(folder, np.asarray(rows), ts[np.asarray(rows)], {"method": kind, "mode": mode, "seed": 0, "fold": fold, "key": row_or_view, "trace": trace, "split": split, "nc_derived": "hsmoke" in row_or_view, "scen": scen})
    try:
        if split == "test":
            src = FloorSource(SCEN[scen], trace, SENSORS[mode])
            for r in rows:
                w.add(score_levels(floor_score(kind, src.maps(int(r))))[None])
        else:      # a validation view: each frame's own scenario
            srcs = {}
            for r, s in zip(rows, scen):
                if s not in srcs:
                    srcs[s] = FloorSource(spec_of(s), trace, SENSORS[mode])
                w.add(score_levels(floor_score(kind, srcs[s].maps(int(r))))[None])
    except BaseException:
        w.abort()
        raise
    w.close()
    return str(folder)


def floor_tasks(split: str) -> list:
    from scoreboard.forward import Out, plan
    stride = plan()["stride"]
    tasks = []
    if split == "test":
        for fold, traces in FOLDS.items():
            out = Out(ROOT / "logits", "test", fold, [])
            for t in dev_only(traces):
                n = len(np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy"))
                rows = np.arange(0, n, stride).tolist()
                for kind in FLOORS:
                    for mode in ("CR", "CLR"):
                        seen = set()
                        for row in SCEN:
                            key = input_key(row, mode)
                            if key in seen:
                                continue
                            seen.add(key)
                            tasks.append((kind, mode, key, "test", fold, t, rows, row, str(out.folder(kind, mode, 0, key, t))))
    else:
        for fold in FOLDS:
            by = {}
            for t, r, s in assign_rows(fold, "val"):
                by.setdefault(t, []).append((r, s))
            for view in ("assigned", "clean"):
                out = Out(ROOT / "logits", f"val_{view}", fold, [])
                for t, fr in by.items():
                    fr = sorted(fr)
                    rows, scen = [r for r, _ in fr], ["clean" if view == "clean" else s for _, s in fr]
                    for kind in FLOORS:
                        for mode in ("CR", "CLR"):
                            tasks.append((kind, mode, view, f"val_{view}", fold, t, rows, scen, str(out.folder(kind, mode, 0, view, t))))
    return tasks


def stage_floors(split: str, jobs: int) -> None:
    tasks = [t for t in floor_tasks(split) if not store.logit_done(Path(t[-1]))]
    offline.run(_floor_task, tasks, jobs, f"floors {split}")


# ----- R (CFAR) records -----

def _rcfar_task(args) -> str:
    variant, fold, trace, folder, out = args
    out = Path(out)
    if out.exists():
        return str(out)
    d = Path(folder)
    occ = np.load(d / "occ.npy", mmap_mode="r")
    ts = np.load(d / "ts.npy")
    gt_ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
    if not np.isin(ts, gt_ts).all():
        raise ValueError(f"{d}: frames not aligned with GT")
    rows = np.searchsorted(gt_ts, ts)
    rec = np.stack([frame_record(unpack(occ[i]) & FOVM[:, None], gt_frame(trace, int(rows[i]))) for i in range(len(occ))])
    store.save_npz(out, "records", {"method": RCFAR, "mode": RCFAR, "key": variant, "trace": trace, "fold": fold, "split": "test", "op": "own"}, len(occ), rec=rec, columns=np.array(COLUMNS), row=rows, ts=ts)
    return str(out)


def stage_rcfar(jobs: int) -> None:
    tasks = []
    for fold, traces in FOLDS.items():
        for t in dev_only(traces):
            for v in sorted({s["radar"] for s in SCEN.values()}):
                folder = ROOT / "cache/rcfar" / v / t
                out = ROOT / "records/test" / fold / f"{RCFAR}__{v}__{t.replace('/', '_')}.npz"
                if not (folder / "ts.npy").exists():
                    raise SystemExit(f"{folder} is not finished")
                if not out.exists():
                    tasks.append((v, fold, t, str(folder), str(out)))
    offline.run(_rcfar_task, tasks, jobs, "rcfar records")


# ----- gates -----

def compare_shards(new: Path, old: Path) -> dict:
    """Two logit shards of the same (method, mode, key, trace, rows). -> identical rows and ts, share of cells differing, share differing by more than one level."""
    a, b = store.LogitReader(new), store.LogitReader(old)
    out = {"rows_equal": bool(np.array_equal(a.rows, b.rows)), "ts_equal": bool(np.array_equal(a.ts, b.ts)), "frames": len(a), "cells": 0, "cells_diff": 0, "cells_diff_gt1": 0}
    if out["rows_equal"]:
        for i in range(len(a)):
            x, y = a.frame(i).astype(np.int16), b.frame(i).astype(np.int16)
            out["cells"] += x.size
            out["cells_diff"] += int((x != y).sum())
            out["cells_diff_gt1"] += int((np.abs(x - y) > 1).sum())
    a.close(), b.close()
    out["ok"] = out["rows_equal"] and out["ts_equal"] and out["frames"] > 0 and out["cells_diff_gt1"] <= 1e-4 * max(out["cells"], 1)
    return out


def gate1(new_root: Path, old_root: Path = OLD_ROOT) -> dict:
    """Every shard of the old pilot must exist under new_root, freshly written, and match."""
    if new_root.resolve() == old_root.resolve():
        raise SystemExit("gate 1 compares two stores: the new root is the old store")
    base_old, base_new = old_root / "pilot/logits", new_root / "pilot/logits"
    res, problems = {}, []
    for meta in sorted(base_old.glob("**/meta.json")):
        rel = meta.parent.relative_to(base_old)
        n = base_new / rel
        if not (n / "meta.json").exists():
            problems.append(f"missing {rel}")
            continue
        if n.resolve() == meta.parent.resolve():
            problems.append(f"same folder {rel}")
            continue
        r = compare_shards(n, meta.parent)
        res[str(rel)] = r
        if not r["ok"]:
            problems.append(f"{rel}: {r}")
    tot = sum(r["cells"] for r in res.values())
    out = {"pass": not problems and bool(res), "shards": len(res), "cells": tot, "cells_diff": sum(r["cells_diff"] for r in res.values()), "cells_diff_gt1": sum(r["cells_diff_gt1"] for r in res.values()), "problems": problems[:50]}
    store.save_json(ROOT / "reports/gate1.json", "report", out)
    print(json.dumps({k: v for k, v in out.items() if k != "problems"}), flush=True)
    return out


PORTS_OLD = {"entropy": "pp_b1_mix", "raf": "pp_b2_raf_v2", "unet": "avail_unet_v1"}
GATE2 = "repro31" + (f"_{os.environ['V31_GATE_TAG']}" if os.environ.get("V31_GATE_TAG") else "")   # a rerun of the gates writes fresh shards under a new name


def gate2_setup() -> None:
    """A store of old weights behind the names of the v3.1 runs (fold fifth, seed 0), every 80th GT row: tests the v3.1 path, writes no real shard."""
    root = ROOT / GATE2
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    links = {"raa_rc_fifth_s0": DATA / "results/fusion/raa_rc_fifth_s0", "raa_rcl_fifth_s0": DATA / "results/fusion/raa_rcl_fifth_s0"}
    links.update({f"{m}_fifth_s0": DATA / "results/fusion" / old / "fold_fifth" for m, old in PORTS_OLD.items()})
    for name, src in links.items():
        if not (runs / name).exists():
            (runs / name).symlink_to(src)
    (root / "plan.json").write_text(json.dumps({"stride": 80, "gate": True, "skip": []}))


def _shard_scores(folder: Path, thr: float, trace: str) -> tuple:
    from scoreboard.defs import threshold_level, to_full
    r = store.LogitReader(folder)
    lv = threshold_level(thr)
    rows = [int(x) for x in r.rows]
    out = np.array([frame_record(to_full(r.frame(i) >= lv), gt_frame(trace, rows[i]))[COLUMNS.index("chamfer_m")] for i in range(len(r))])
    r.close()
    return rows, out


def gate2(bar_m: float = 0.01) -> dict:
    """R+C+L's new modes against stored raa_rcl_* per row, and old baseline weights' CR and R on clean against their stored scores."""
    base = ROOT / GATE2 / "logits/test/fifth/s0"
    t = "outdoor/fifth"
    name = t.replace("/", "_")
    res, problems = [], []
    thr_rcl = json.load(open(DATA / "results/fusion/raa_rcl_fifth_s0/threshold.json"))["chosen"]
    for row in SCEN:
        for mode in ("CR", "R"):
            f = base / f"raa_rcl_{mode}" / input_key(row, mode) / name
            if not (f / "meta.json").exists():
                problems.append(f"missing {f}")
                continue
            rows, mine = _shard_scores(f, thr_rcl, t)
            old = np.load(DATA / "results/chamfer" / f"raa_rcl_fifth_s0_{row}_{mode}" / t / "metrics.npz")["chamfer_m"][rows]
            res.append({"what": f"raa_rcl {mode} {row}", "mine": float(mine.mean()), "stored": float(old.mean())})
    for m, old_run in PORTS_OLD.items():
        thr = json.load(open(DATA / "results/fusion" / old_run / "fold_fifth/thresholds.json"))
        for mode in ("CR", "R"):
            f = base / f"{m}_{mode}" / input_key("clean", mode) / name
            if not (f / "meta.json").exists():
                problems.append(f"missing {f}")
                continue
            rows, mine = _shard_scores(f, float(thr[mode]), t)
            old = np.load(DATA / "results/chamfer" / f"fusion_{old_run}_clean_{mode}" / t / "metrics.npz")["chamfer_m"][rows]
            res.append({"what": f"{m} {mode} clean, old {old_run}", "mine": float(mine.mean()), "stored": float(old.mean())})
    for r in res:
        if abs(r["mine"] - r["stored"]) > bar_m:
            problems.append(f"{r['what']}: {r['mine']:.4f} vs stored {r['stored']:.4f}")
    out = {"pass": not problems and bool(res), "bar_m": bar_m, "cells": res, "worst_m": max((abs(r["mine"] - r["stored"]) for r in res), default=None), "problems": problems[:50]}
    store.save_json(ROOT / "reports/gate2.json", "report", out)
    print(json.dumps({k: v for k, v in out.items() if k != "cells"}), flush=True)
    return out


def parse_seed_stride(text: str | None) -> dict:
    """"1=16" -> {"1": 16}: seed 1's test shards keep every 16th GT row."""
    return {k: int(v) for k, v in (x.split("=") for x in text.split(","))} if text else {}


def write_plan(stride: int, seed_stride: dict | None = None) -> None:
    """Only passing gates write plan.json; training and forward stages refuse a code change after it."""
    for f in GATE_FILES:
        g = ROOT / "reports" / f
        if not g.exists() or not json.load(open(g)).get("pass"):
            raise SystemExit(f"{g} did not pass: no plan")
    for k, v in (seed_stride or {}).items():
        if v % stride:
            raise SystemExit(f"seed {k}: stride {v} is not a multiple of {stride}")
    store.save_json(ROOT / "plan.json", "plan", {"stride": stride, "seed_stride": seed_stride or {}, "skip": [], "code": store.code_hashes(), "time": time.strftime("%Y-%m-%d %H:%M:%S")})


def stage_code_check() -> None:
    store.check_code(json.load(open(ROOT / "plan.json")))


# ----- CFAR checks -----

def rcfar_check() -> None:
    """The clean path reproduces the existing cache bit for bit on the shared rows; a degraded variant differs from clean, so the option reached the workers."""
    from scoreboard.forward import plan
    stride = plan()["stride"]
    t = "outdoor/fifth"
    ref = np.load(DATA / "cache/radar_bev/cfar" / t / "occ.npy", mmap_mode="r")
    new = np.load(ROOT / "cache/rcfar/clean" / t / "occ.npy", mmap_mode="r")
    if not np.array_equal(np.asarray(ref[::stride]), np.asarray(new)):
        raise SystemExit("R (CFAR) clean differs from the existing cache")
    for v in sorted({s["radar"] for s in SCEN.values()} - {"clean"}):
        x = np.load(ROOT / "cache/rcfar" / v / t / "occ.npy", mmap_mode="r")
        if np.array_equal(np.asarray(x[:200]), np.asarray(new[:200])):
            raise SystemExit(f"R (CFAR) {v} equals clean: the degradation did not reach the workers")
    store.save_json(ROOT / "reports/rcfar_check.json", "report", {"pass": True, "clean_equal_rows": len(new)})
    print("R (CFAR) checks passed", flush=True)


# ----- operating points and records -----

def old_r1(col: str, fold: str, seed: int) -> float | None:
    """The stored R1 of the old run behind a CAPRA or GRLF column; None for a method the old store does not have."""
    name = {"raa_rc": f"raa_rc_{fold}_s{seed}", "raa_rcl": f"raa_rcl_{fold}_s{seed}", "ralf": f"g1r_{fold}_s{seed}"}.get(col.rsplit("_", 1)[0])
    f = DATA / "results/fusion" / str(name) / "threshold.json"
    return float(json.load(open(f))["chosen"]) if name and f.exists() else None


def r1_of(col: str, fold: str, seed: int) -> float | None:
    """R1 of a column: None if the method has none (C+L) or its anchor is not available."""
    from scoreboard.defs import run_dir
    method = col.rsplit("_", 1)[0]
    if method in FLOORS:
        return FLOOR_R1
    if method in NO_RADAR:
        return None
    return json.load(open(run_dir(method, fold, seed) / "threshold.json"))["chosen"]


def _curve_mean(root: Path, split: str, fold: str, seed, col: str, var: str) -> np.ndarray:
    d = root / "curves" / split / fold / ("grt" if col == "grt" else f"s{seed}/{col}")
    fs = sorted(d.glob("*.npz"))
    if not fs:
        raise FileNotFoundError(f"no curves in {d}")
    return np.nanmean(np.concatenate([np.load(f)["curve"][:, :, CURVE_VARS.index(var)] for f in fs]), 0)


def expected_val_shards(fold: str, seed, col: str) -> list:
    method, mode = col.rsplit("_", 1)
    from scoreboard.forward import Out
    traces = sorted({t for t, _, _ in assign_rows(fold, "val")})
    return [Out(ROOT / "logits", f"val_{v}", fold, []).folder(method, mode, seed, v, t) for v in ("assigned", "clean") for t in traces]


def pick(f_curve: np.ndarray, cd_curve: np.ndarray) -> dict:
    """Grid-edge flags go in the report: only R1 asserts on an edge."""
    i, j = int(np.argmax(f_curve)), int(np.argmin(cd_curve))
    return {"fmax": float(GRID[i]), "cdmin": float(GRID[j]), "fmax_edge": i in (0, len(GRID) - 1), "cdmin_edge": j in (0, len(GRID) - 1)}


def stage_opoints() -> None:
    """Validation selects, one value per (method_mode, fold, seed), held across rows. Refuses missing validation shards; a value already written cannot change, so a test
    record never sits behind a threshold chosen later."""
    f = ROOT / "opoints.json"
    op = json.load(open(f)) if f.exists() else {"grid": GRID.tolist()}
    found = {}
    for fold, seed, col, _, _, _ in offline.shards("val_assigned"):
        found.setdefault((fold, seed), set()).add(col)
    for (fold, seed), cols in sorted(found.items(), key=str):
        for col in sorted(cols):
            for s in expected_val_shards(fold, seed, col):
                if not store.logit_done(s):
                    raise SystemExit(f"{s} is missing: validation of {col} is incomplete")
            mf, md = _curve_mean(ROOT, "val_assigned", fold, seed, col, "f05"), _curve_mean(ROOT, "val_assigned", fold, seed, col, "chamfer_m")
            new = {"r1": r1_of(col, fold, seed), "r1_old": old_r1(col, fold, seed), **pick(mf, md), "mean_f_by_thr": mf.tolist(), "mean_cd_by_thr": md.tolist()}
            fo = op.setdefault(fold, {}).setdefault(f"s{seed}", {})
            if col in fo and {k: fo[col][k] for k in ("r1", "fmax", "cdmin")} != {k: new[k] for k in ("r1", "fmax", "cdmin")}:
                raise SystemExit(f"{fold} s{seed} {col}: operating point changed from {fo[col]['r1'], fo[col]['fmax'], fo[col]['cdmin']} to {new['r1'], new['fmax'], new['cdmin']}: resolve by hand")
            fo[col] = new
    for fold in FOLDS:
        if fold in op and "grt" not in op[fold]:
            old = json.load(open(OLD_ROOT / "opoints.json"))[fold]["grt"]
            md = _curve_mean(OLD_ROOT, "val_assigned", fold, None, "grt", "chamfer_m")
            mf = _curve_mean(OLD_ROOT, "val_assigned", fold, None, "grt", "f05")
            p = pick(mf, md)
            if p["fmax"] != old["fmax"]:
                raise SystemExit(f"{fold}: GRT F-max {p['fmax']} differs from the old store's {old['fmax']}")
            op[fold]["grt"] = {"r1": "prob >= 3/255", **p, "mean_cd_by_thr": md.tolist(), "mean_f_by_thr": mf.tolist()}
    op["note"] = "Protocol v3.1: validation frames contain no final trace. One value per method_mode, fold, seed, held fixed across rows."
    store.save_json(f, "opoints", op)
    with open(ROOT / "reports/opoints_history.jsonl", "a") as h:
        h.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}) + "\n")
    print("OPOINTS WRITTEN", flush=True)


def stage_records(jobs: int) -> None:
    op = offline.opoints()
    tasks = []
    for sp in ("val_assigned", "val_clean", "test"):
        for fold, seed, col, key, name, f in offline.shards(sp):
            if f"s{seed}" not in op.get(fold, {}) or col not in op[fold][f"s{seed}"]:
                raise SystemExit(f"{fold} s{seed} {col} has no operating point: run opoints first")
            e = op[fold][f"s{seed}"][col]
            which = {"r1": e["r1"], "fmax": e["fmax"], "cdmin": e["cdmin"]}
            if sp == "test" and e.get("r1_old") is not None and e.get("r1_old") != e["r1"]:
                which["r1old"] = e["r1_old"]
            for w, thr in which.items():
                if thr is not None and not offline._output("records", sp, fold, seed, col, key, name, f"__{w}").exists():
                    tasks.append((sp, fold, seed, col, key, name, str(f), w, thr))
    for fold in FOLDS:      # GRT at its own cd_min, from the old store's logits; its F-max records stay in the old store
        base = OLD_ROOT / "logits/test" / fold / "grt"
        for meta in sorted(base.glob("*/*/meta.json")) if fold in op else []:
            key, name = meta.parent.parent.name, meta.parent.name
            if not offline._output("records", "test", fold, None, "grt", key, name, "__cdmin").exists():
                tasks.append(("test", fold, None, "grt", key, name, str(meta.parent), "cdmin", op[fold]["grt"]["cdmin"]))
    offline.run(offline.record_task, tasks, jobs, "records")


# ----- LiDAR entropy rows -----

def entropy_rows() -> None:
    from scoreboard.forward import plan
    from scripts.t2_scale_assign import grt_train
    stride = plan()["stride"]
    d = ROOT / "cache/lidar_entropy_rows"
    held = [t for ts in FOLDS.values() for t in ts]
    for t in held + grt_train():
        dev_only([t])
        a = np.load(DATA / "cache/t2_scale/assign" / f"{t}.npz")["rows"]
        n = len(np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy"))
        rows = np.union1d(a, np.arange(0, n, stride)) if t in held else np.unique(a)
        f = d / f"{t}.npy"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, rows.astype(np.int64))
    print("entropy row lists written", flush=True)


# ----- frame table -----

def frame_table() -> dict:
    """Train and validation frames per fold and scenario, with and without the final traces, and draws per frame under the sampler. Row lists only."""
    from fusion.token_adapter_scale import MIX, fold_items
    out = {}
    for fold, long in FOLD_LONG.items():
        train, val, test = fold_items(long)
        before = {"train": {}, "val": {}}
        for t in sorted(FINAL_TRACES):    # the row lists only, for the before / after count
            a = np.load(DATA / "cache/t2_scale/assign" / f"{t}.npz")
            for s, sp in zip(a["scen"], a["split"]):
                d = before["train" if sp == "train" else "val"]
                d[str(s)] = d.get(str(s), 0) + 1
        after = {"train": {}, "val": {}}
        for name, items in (("train", train), ("val", val)):
            for _, _, s in items:
                after[name][s] = after[name].get(s, 0) + 1
                before[name][s] = before[name].get(s, 0) + 1
        ts = {t: int(len(np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy"))) for t in test}
        scen = sorted(after["train"])
        val_t = {x[0] for x in val}
        mass = {}
        for t, _, s in train:
            mass[t] = mass.get(t, 0.0) + MIX[s] / after["train"][s]
        rows_tv = {(t, r) for t, r, _ in train} & {(t, r) for t, r, _ in val}
        out[fold] = {"train_before": sum(before["train"].values()), "train_after": len(train), "val_before": sum(before["val"].values()), "val_after": len(val), "test_gt_rows": ts,
                     "by_scenario": {s: {"before": before["train"].get(s, 0), "after": after["train"][s], "draws_per_frame_before": MIX[s] * 320000 / before["train"][s], "draws_per_frame_after": MIX[s] * 320000 / after["train"][s]} for s in scen},
                     "sampler_mass_on_validation_traces": float(sum(v for t, v in mass.items() if t in val_t)), "val_traces": sorted(val_t), "rows_in_both_train_and_val": len(rows_tv)}
    return out


# ----- budget, status -----

RUN_ROWS = [("raa_rc", 1.25), ("raa_rcl", 0.6), ("ralf", 2.4), ("cl", 2.4), ("entropy", 2.4), ("raf", 2.4), ("unet", 2.4)]


def projection() -> dict:
    """Spent so far and, per method not trained, the cost of 3 folds at the measured rate where one exists (design's rate otherwise), plus logits."""
    lines = []
    d = ROOT / "ledger"
    for f in d.glob("*.jsonl") if d.exists() else []:
        lines += [json.loads(x) for x in f.read_text().splitlines()]
    train = {}
    for x in lines:
        m = re.match(r"train_(.+)_(fifth|central|ptbreeze)_s(\d)", x["stage"])
        if m:
            train.setdefault(m[1], []).append(x["gpu_s"] / 3600)
    per = {m: (float(np.mean(train[m])) if m in train else guess) for m, guess in RUN_ROWS}
    from scoreboard.defs import run_dir
    todo = {}
    for seed in (0, 1):
        for m, _ in RUN_ROWS:
            left = sum(not (run_dir(m, f, seed) / ("trained.ok" if m == "cl" else "threshold.json")).exists() for f in FOLDS)
            todo[f"{m}_s{seed}"] = {"folds_left": left, "train_gpu_h": left * per[m], "logits_gpu_h": left * 0.5}
    spent, gb = store.gpu_hours(), store._du(ROOT) / 1e9
    core = sum(v["train_gpu_h"] + v["logits_gpu_h"] for k, v in todo.items() if k.endswith("s0") and k.split("_s")[0] in ("raa_rc", "raa_rcl", "ralf"))
    seed0 = sum(v["train_gpu_h"] + v["logits_gpu_h"] for k, v in todo.items() if k.endswith("s0"))
    both = sum(v["train_gpu_h"] + v["logits_gpu_h"] for v in todo.values())
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "spent_gpu_h": spent, "disk_gb": gb, "stop_gpu_h": store.GPU_STOP_H, "stop_gb": store.DISK_STOP_GB, "rate_gpu_h_per_run": per,
           "left_core_rows_1_5_gpu_h": core, "left_seed0_gpu_h": seed0, "left_two_seeds_gpu_h": both, "todo": todo, "core_fits": spent + core < store.GPU_STOP_H}
    store.save_json(ROOT / "reports/projection.json", "report", out)
    cuts = ROOT / "reports/cuts.json"
    store.status_write({"1 Cost": f"{spent:.1f} GPU-h by the driver's ledger of {store.GPU_BUDGET_H:.0f} approved; {gb:.0f} GB of {store.DISK_BUDGET_GB:.0f}. Stops at {store.GPU_STOP_H} GPU-h and {store.DISK_STOP_GB} GB.",
                        "2 Estimate": f"Left, rows 1-5: {core:.1f} GPU-h. Left, seed 0 of every method: {seed0:.1f}. Left, two seeds of every method: {both:.1f}. Measured or assumed GPU-h per run: {json.dumps({k: round(v, 2) for k, v in per.items()})}.",
                        "3 Cuts": cuts.read_text() if cuts.exists() else "None."})
    print(json.dumps({k: v for k, v in out.items() if k != "todo"}, default=float), flush=True)
    if not out["core_fits"]:
        (ROOT / "STOPPED.md").write_text(f"Rows 1-5 do not fit: {spent:.1f} + {core:.1f} GPU-h against the stop of {store.GPU_STOP_H}. Ask Po-Lin.\n")
        raise SystemExit("rows 1-5 do not fit the budget: STOPPED.md")
    return out


def outside_check() -> None:
    """After each stage: no new file under results/ or cache/ that this package could have written. Other lanes share the root, so anything else is only logged."""
    marker = ROOT / ".started"
    found = subprocess.run(["find", str(DATA / "results"), str(DATA / "cache"), "-type", "f", "-newer", str(marker)], capture_output=True, text=True).stdout.split()
    ours = re.compile(rf"results/(fusion|chamfer|sweep|det3d)/{RUN_RE}|cache/radar_bev/cfar|cache/lidar_bev/u_[^/]+/.*entropy|cache/fusion_bev/{RUN_RE}")
    bad = [f for f in found if ours.search(f)]
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/outside_check.txt").write_text("\n".join(found) + "\n")
    if bad:
        raise SystemExit("files written outside the store: " + " ".join(bad[:20]))
    print(f"outside_check: {len(found)} other new files under results/ and cache/, none this package could have written", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["frames", "gate1", "gate2_setup", "gate2", "plan", "code_check", "floors", "rcfar", "rcfar_check", "curves", "opoints", "records", "entropy_rows", "budget", "ledger", "projection", "outside_check", "mark_start"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--stage-name", dest="name")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--seed-stride", help='plan: e.g. "1=16", a coarser test stride for that seed')
    ap.add_argument("--new-root")
    a = ap.parse_args()
    if a.stage != "gate1":
        _need_v31()
    mp.set_start_method("spawn", force=True)
    if a.stage == "frames":
        store.save_json(ROOT / "reports/frames.json", "report", frame_table())
    elif a.stage == "mark_start":
        if not (ROOT / ".started").exists():
            (ROOT / ".started").touch()
    elif a.stage == "gate1":
        if not gate1(Path(a.new_root))["pass"]:
            raise SystemExit("gate 1 failed")
    elif a.stage == "gate2_setup":
        gate2_setup()
    elif a.stage == "gate2":
        if not gate2()["pass"]:
            raise SystemExit("gate 2 failed")
    elif a.stage == "plan":
        write_plan(a.stride, parse_seed_stride(a.seed_stride))
    elif a.stage == "code_check":
        stage_code_check()
    elif a.stage == "floors":
        stage_floors(a.split, a.jobs)
    elif a.stage == "rcfar_check":
        rcfar_check()
    elif a.stage == "rcfar":
        stage_rcfar(a.jobs)
    elif a.stage == "curves":
        offline.stage_curves(a.split, a.jobs)
    elif a.stage == "opoints":
        stage_opoints()
    elif a.stage == "records":
        stage_records(a.jobs)
    elif a.stage == "entropy_rows":
        entropy_rows()
    elif a.stage == "budget":
        store.budget_check(a.margin)
    elif a.stage == "projection":
        projection()
    elif a.stage == "outside_check":
        outside_check()
    else:
        store.gpu_add(a.name, a.seconds)
    print(f"V31 {a.stage} DONE", flush=True)
