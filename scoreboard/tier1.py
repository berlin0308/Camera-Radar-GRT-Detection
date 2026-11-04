"""Tier 1: per-frame records of R, C, L from stored maps on every GT row of every development test trace, for the report's 31 rows.

  python -m scoreboard.tier1 singles [--jobs 24]
"""
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np

from augment.lidar_corrupt import sector_mask
from scoreboard import store
from scoreboard.defs import DATA, FOLDS, FOVM, ROOT, SCEN, dev_only, unpack
from scoreboard.metrics import COLUMNS, frame_record

KEY = {"R": "radar", "C": "camera", "L": "lidar"}
SUB = {"R": "radar_bev", "C": "camera_bev", "L": "lidar_bev"}


def single_key(sensor: str, row: str) -> str:
    spec = SCEN[row]
    k = KEY[sensor]
    mix = (spec.get("mix") or {}).get(k)
    return f"{spec[k]}" + (f"__mix-{mix}-{spec['mix']['sector_deg']}" if mix else "")


def _single(args) -> str:
    """Same reads as scripts/protocol_v3_report._single, with the multi-tolerance record."""
    sensor, row, fold, trace, out = args
    out = Path(out)
    if out.exists():
        return str(out)
    dev_only([trace])
    spec = SCEN[row]
    gt = np.load(DATA / "cache/lidar_bev/clean" / trace / "occ.npy", mmap_mode="r")
    ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
    lts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    k, sub = KEY[sensor], SUB[sensor]
    v, mix = spec[k], (spec.get("mix") or {}).get(k)
    arr = None if v == "full_dropout" else np.load(DATA / "cache" / sub / v / trace / ("prob.npy" if sensor == "R" else "occ.npy"), mmap_mode="r")
    arr2 = None if mix is None else np.load(DATA / "cache" / sub / mix / trace / "occ.npy", mmap_mode="r")
    valid = DATA / "cache" / sub / str(v) / trace / "valid.npy"
    valid = np.load(valid) if valid.exists() else None
    rec = np.zeros((len(gt), len(COLUMNS)), np.float32)
    fov = FOVM[:, None]
    for i in range(len(gt)):
        g = unpack(gt[i]) & fov
        if arr is None or (valid is not None and not valid[i]):
            p = np.zeros_like(g)
        elif sensor == "R":
            p = np.asarray(arr[i]) >= 3
        else:
            p = unpack(arr[i])
        if arr2 is not None:
            cols = sector_mask(float(lts[i]), float(spec["mix"]["sector_deg"]))
            p[cols] = unpack(arr2[i])[cols]
        rec[i] = frame_record(p & fov, g)
    store.save_npz(out, "records", {"method": sensor, "mode": sensor, "key": single_key(sensor, row), "trace": trace, "fold": fold, "split": "test", "op": "own"}, len(gt),
                   rec=rec, columns=np.array(COLUMNS), row=np.arange(len(gt)), ts=ts)
    return str(out)


def singles(jobs: int) -> None:
    todo, seen = [], set()
    for fold, traces in FOLDS.items():
        for trace in traces:
            for row in SCEN:
                for s in KEY:
                    key = single_key(s, row)
                    if (s, trace, key) in seen:
                        continue
                    seen.add((s, trace, key))
                    todo.append((s, row, fold, trace, str(ROOT / "records/test" / fold / f"{s}__{key}__{trace.replace('/', '_')}.npz")))
    todo = [t for t in todo if not Path(t[4]).exists()]
    print(f"{len(todo)} single-sensor shards to do", flush=True)
    with mp.get_context("spawn").Pool(jobs) as pool:
        for n, o in enumerate(pool.imap_unordered(_single, todo)):
            print(f"{n + 1}/{len(todo)} {o}", flush=True)
    print("SINGLES DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["singles"])
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    singles(a.jobs)
