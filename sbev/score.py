"""Offline scoring of protocol v4 from stored logits (docs/experiments.md "Protocol v4"); CPU. Needs SCOREBOARD_PROFILE=v31 and SCOREBOARD_ROOT = the v4 store.

  python -m sbev.score curves      # threshold curves on the clean validation shards (scoreboard.offline.curve_task)
  python -m sbev.score opoints     # one cd_min (and F-max, for the appendix) per (fold, seed, column) from the CLEAN validation curves; a value already written cannot change
  python -m sbev.score records     # per-frame records of every test shard at those thresholds (scoreboard.offline.record_task)

The threshold is chosen on clean validation frames only: a model never sees a degraded frame in training or selection.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import time

import numpy as np

from scoreboard import offline, store
from scoreboard.defs import GRID, PROFILE, ROOT
from scoreboard.metrics import CURVE_VARS
from sbev.common import sb_root_v4


def _need() -> None:
    if PROFILE != "v31" or ROOT.resolve() != sb_root_v4().resolve():
        raise SystemExit(f"SCOREBOARD_PROFILE=v31 and SCOREBOARD_ROOT={sb_root_v4()} are required")
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)


def stage_curves(jobs: int) -> None:
    tasks = [("val_clean", fold, seed, col, key, name, str(f), None) for fold, seed, col, key, name, f in offline.shards("val_clean")
             if not offline._output("curves", "val_clean", fold, seed, col, key, name).exists()]
    offline.run(offline.curve_task, tasks, jobs, "curves val_clean")


def _curve_mean(fold: str, seed, col: str, var: str) -> np.ndarray:
    fs = sorted((ROOT / "curves" / "val_clean" / fold / f"s{seed}" / col).glob("*.npz"))
    if not fs:
        raise FileNotFoundError(f"no validation curves for {fold} s{seed} {col}")
    return np.nanmean(np.concatenate([np.load(f)["curve"][:, :, CURVE_VARS.index(var)] for f in fs]), 0)


def stage_opoints() -> None:
    f = ROOT / "opoints.json"
    op = json.load(open(f)) if f.exists() else {"grid": GRID.tolist()}
    found = {}
    for fold, seed, col, _, _, _ in offline.shards("val_clean"):
        found.setdefault((fold, seed), set()).add(col)
    for (fold, seed), cols in sorted(found.items(), key=str):
        for col in sorted(cols):
            cd, fs = _curve_mean(fold, seed, col, "chamfer_m"), _curve_mean(fold, seed, col, "f05")
            i, j = int(np.argmin(cd)), int(np.argmax(fs))
            new = {"cdmin": float(GRID[i]), "fmax": float(GRID[j]), "cdmin_edge": i in (0, len(GRID) - 1), "fmax_edge": j in (0, len(GRID) - 1),
                   "val_cd_at_cdmin": float(cd[i]), "mean_cd_by_thr": cd.tolist(), "mean_f_by_thr": fs.tolist()}
            fo = op.setdefault(fold, {}).setdefault(f"s{seed}", {})
            if col in fo and (fo[col]["cdmin"], fo[col]["fmax"]) != (new["cdmin"], new["fmax"]):
                raise SystemExit(f"{fold} s{seed} {col}: operating point changed from {fo[col]['cdmin'], fo[col]['fmax']} to {new['cdmin'], new['fmax']}: resolve by hand")
            fo[col] = new
    op["note"] = "Protocol v4: cd_min and F-max on CLEAN validation frames; one value per column, fold, seed, fixed across rows."
    store.save_json(f, "opoints", op)
    with open(ROOT / "reports/opoints_history.jsonl", "a") as h:
        h.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}) + "\n")
    print("OPOINTS WRITTEN", flush=True)


def stage_records(jobs: int) -> None:
    op = json.load(open(ROOT / "opoints.json"))
    tasks = []
    for fold, seed, col, key, name, f in offline.shards("test"):
        e = op.get(fold, {}).get(f"s{seed}", {}).get(col)
        if e is None:
            raise SystemExit(f"{fold} s{seed} {col} has no operating point: run opoints first")
        for w in ("cdmin", "fmax"):
            if not offline._output("records", "test", fold, seed, col, key, name, f"__{w}").exists():
                tasks.append(("test", fold, seed, col, key, name, str(f), w, e[w]))
    offline.run(offline.record_task, tasks, jobs, "records test")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["curves", "opoints", "records"])
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    _need()
    mp.set_start_method("spawn", force=True)
    {"curves": lambda: stage_curves(a.jobs), "opoints": stage_opoints, "records": lambda: stage_records(a.jobs)}[a.stage]()
    print(f"V4 score {a.stage} DONE", flush=True)
