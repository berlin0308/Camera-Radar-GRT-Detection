"""Tier 1: per-frame records of R, C, L from stored maps on every GT row of every development test trace, for the report's 31 rows.

  python -m scoreboard.tier1 singles [--jobs 24]
"""
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np

from augment.lidar_corrupt import sector_mask
from scoreboard import store
from scoreboard.defs import DATA, FOLDS, FOVM, N_AZ, N_RNG, ROOT, SCEN, SENSOR_OF, dev_only, single_key, unpack
from scoreboard.metrics import COLUMNS, frame_record

SUB = {"R": "radar_bev", "C": "camera_bev", "L": "lidar_bev"}


class SingleSource:
    """A single sensor's stored map under a scenario spec, frame by frame: the reads of scripts/protocol_v3_report._single."""

    def __init__(self, sensor: str, spec: dict, trace: str) -> None:
        dev_only([trace])
        self.sensor, self.spec = sensor, spec
        k, sub = SENSOR_OF[sensor], SUB[sensor]
        v, mix = spec[k], (spec.get("mix") or {}).get(k)
        self.arr = None if v == "full_dropout" else np.load(DATA / "cache" / sub / v / trace / ("prob.npy" if sensor == "R" else "occ.npy"), mmap_mode="r")
        self.arr2 = None if mix is None else np.load(DATA / "cache" / sub / mix / trace / "occ.npy", mmap_mode="r")
        valid = DATA / "cache" / sub / str(v) / trace / "valid.npy"
        self.valid = np.load(valid) if valid.exists() else None
        self.lts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")

    def frame(self, i: int) -> np.ndarray:
        """bool [1024, 256] within the FOV."""
        if self.arr is None or (self.valid is not None and not self.valid[i]):
            p = np.zeros((N_AZ, N_RNG), bool)
        elif self.sensor == "R":
            p = np.asarray(self.arr[i]) >= 3
        else:
            p = unpack(self.arr[i])
        if self.arr2 is not None:
            cols = sector_mask(float(self.lts[i]), float(self.spec["mix"]["sector_deg"]))
            p = p.copy()
            p[cols] = unpack(self.arr2[i])[cols]
        return p & FOVM[:, None]


def _single(args) -> str:
    sensor, row, fold, trace, out = args
    out = Path(out)
    if out.exists():
        return str(out)
    src = SingleSource(sensor, SCEN[row], trace)
    gt = np.load(DATA / "cache/lidar_bev/clean" / trace / "occ.npy", mmap_mode="r")
    ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
    rec = np.zeros((len(gt), len(COLUMNS)), np.float32)
    for i in range(len(gt)):
        rec[i] = frame_record(src.frame(i), unpack(gt[i]) & FOVM[:, None])
    store.save_npz(out, "records", {"method": sensor, "mode": sensor, "key": single_key(sensor, row), "trace": trace, "fold": fold, "split": "test", "op": "own"}, len(gt),
                   rec=rec, columns=np.array(COLUMNS), row=np.arange(len(gt)), ts=ts)
    return str(out)


def singles(jobs: int) -> None:
    todo, seen = [], set()
    for fold, traces in FOLDS.items():
        for trace in traces:
            for row in SCEN:
                for s in SENSOR_OF:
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


def check() -> None:
    """Every new R, C, L record against the stored v3_single_* scores, every GT row of every row and trace. Writes reports/tier1_check.md; exits non-zero past 1e-4 m."""
    import sys
    from scoreboard.defs import old_metrics_name
    from scoreboard.load import record_path
    from scoreboard.metrics import COL
    worst_ch, worst_f, n, bad = 0.0, 0.0, 0, []
    for fold, traces in FOLDS.items():
        for t in traces:
            for row in SCEN:
                for s in SENSOR_OF:
                    z = np.load(record_path(s, s, row, fold, None, t))
                    o = np.load(DATA / "results/chamfer" / old_metrics_name(s, s, row, fold, 0) / t / "metrics.npz")
                    if not np.array_equal(z["ts"], o["ts"]):
                        bad.append(f"{s} {row} {t}: timestamps")
                    dc, df = np.abs(z["rec"][:, COL["chamfer_m"]] - o["chamfer_m"]).max(), np.abs(z["rec"][:, COL["f05"]] - o["f05"]).max()
                    worst_ch, worst_f, n = max(worst_ch, float(dc)), max(worst_f, float(df)), n + 1
                    if dc > 1e-4 or df > 1e-4:
                        bad.append(f"{s} {row} {t}: Chamfer {dc:.5f} F {df:.5f}")
    text = f"# Tier 1 check\n\n{n} (sensor, row, trace) cells, every GT row, against stored `v3_single_*`: worst per-frame |Chamfer| difference {worst_ch:.2e} m, worst per-frame |F@0.5| difference {worst_f:.2e}. Problems: {len(bad)}.\n\n" + "\n".join(bad[:50]) + "\n"
    store.save_text(ROOT / "reports" / "tier1_check.md", "report", text)
    print(text, flush=True)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["singles", "check"])
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    singles(a.jobs) if a.stage == "singles" else check()
