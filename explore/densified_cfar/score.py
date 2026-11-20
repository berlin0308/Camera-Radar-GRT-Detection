"""Scoring for the densified-CFAR probe (EXPLORATORY, CPU only; docs/explore/densified-cfar-prereg.md).

  python -m explore.densified_cfar.score val --variant d1_all          # cd_min on the validation frames -> runs/<v>/threshold.json
  python -m explore.densified_cfar.score prior                         # prior-only control: training-mean map, cd_min on validation
  python -m explore.densified_cfar.score raw --sets test_fifth [test_fifth__rain_s3 ...]   # raw CFAR rows for every input variant
  python -m explore.densified_cfar.score dens --variant d1_all --sets test_fifth ...      # densifier rows at the chosen threshold
  python -m explore.densified_cfar.score grt_check                     # recompute 100 stored R-GRT records from the GRT cache
  python -m explore.densified_cfar.score report                        # bootstrap, gap closed, tables -> OUT/report.json
Per-frame records (scoreboard.metrics.frame_record, FOV masked, Chamfer m) go to OUT/records/<row>.npz.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from explore.densified_cfar.common import DEGRADED, OUT, V4, VARIANTS, Points, gt_fov, occupancy, run_root, select, unpack_gt
from scoreboard.defs import FOV_COLS, GRID, N_FOV, N_RNG, to_full
from scoreboard.metrics import COL, COLUMNS, frame_record, threshold_curve, CURVE_VARS

REC = OUT / "records"
JOBS = 8


def _gt(set_name: str, i: int) -> np.ndarray:
    return to_full(unpack_gt(gt_fov(set_name)[i]))


def _score_chunk(args):
    kind, set_name, idx, extra = args
    out = []
    P = Points(set_name) if kind == "raw" else None
    B = np.load(extra["file"], mmap_mode="r") if kind in ("bin", "levels") else None
    for i in idx:
        g = _gt(set_name, i)
        if kind == "raw":
            pred = occupancy(select(P.get(i), *VARIANTS[extra["variant"]]))
        elif kind == "bin":
            pred = unpack_gt(B[i])
        elif kind == "const":
            pred = extra["map"]
        out.append(frame_record(to_full(pred), g))
    return out


def score_rows(kind: str, set_name: str, extra: dict) -> np.ndarray:
    n = len(json.load(open(OUT / "points" / set_name / "items.json")))
    chunks = np.array_split(np.arange(n), JOBS * 4)
    with ProcessPoolExecutor(JOBS) as ex:
        res = list(ex.map(_score_chunk, [(kind, set_name, c, extra) for c in chunks]))
    return np.asarray([r for c in res for r in c], np.float32)


def save(row: str, set_name: str, rec: np.ndarray) -> None:
    REC.mkdir(parents=True, exist_ok=True)
    items = json.load(open(OUT / "points" / set_name / "items.json"))
    ts = {}
    for t in {t for t, _ in items}:
        ts[t] = np.load(V4.parent / "cache/lidar_bev/clean" / t / "ts.npy")
    np.savez_compressed(REC / f"{row}.npz", rec=rec, columns=np.array(COLUMNS), row=np.array([r for _, r in items]),
                        trace=np.array([t for t, _ in items]), ts=np.array([ts[t][r] for t, r in items]))
    print(f"{row}: n={len(rec)} chamfer {np.nanmean(rec[:, COL['chamfer_m']]):.3f} m  f05 {np.nanmean(rec[:, COL['f05']]):.3f}", flush=True)


def _curve_chunk(args):
    set_name, file, idx = args
    L = np.load(file, mmap_mode="r")
    return np.stack([threshold_curve(np.asarray(L[i]), _gt(set_name, i)) for i in idx])


def val(a) -> None:
    d = run_root(a.variant, a.fold)
    vs = f"val_{a.fold}"
    f = d / f"{vs}.levels.npy"
    n = len(np.load(f, mmap_mode="r"))
    with ProcessPoolExecutor(JOBS) as ex:
        cur = np.concatenate(list(ex.map(_curve_chunk, [(vs, str(f), c) for c in np.array_split(np.arange(n), JOBS * 4)])))
    cd = cur[:, :, CURVE_VARS.index("chamfer_m")].mean(0)
    k = int(np.argmin(cd))
    res = {"variant": a.variant, "grid": GRID.tolist(), "mean_cd_by_thr": cd.tolist(), "cdmin": float(GRID[k]), "val_cd_at_cdmin": float(cd[k]),
           "edge": k in (0, len(GRID) - 1), "frames": n,
           "mean_f05_by_thr": cur[:, :, CURVE_VARS.index("f05")].mean(0).tolist()}
    json.dump(res, open(d / "threshold.json", "w"), indent=1)
    print(json.dumps({k_: res[k_] for k_ in ("variant", "cdmin", "val_cd_at_cdmin", "edge")}), flush=True)


def prior(a) -> None:
    g = gt_fov(f"train_{a.fold}")
    pdir = OUT / "prior" if a.fold == "fifth" else OUT / "prior" / a.fold
    s = np.zeros((N_FOV, N_RNG), np.float64)
    for i in range(0, len(g), 2000):
        s += unpack_gt(g[i:i + 2000]).sum(0)
    p = s / len(g)
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    rows = []
    gv = gt_fov(f"val_{a.fold}")
    for t in GRID:
        m = lp > t
        recs = [frame_record(to_full(m), to_full(unpack_gt(gv[i]))) for i in range(0, len(gv), 3)]   # every 3rd validation frame per threshold
        rows.append(float(np.mean([r[COL["chamfer_m"]] for r in recs])))
    k = int(np.argmin(rows))
    thr = float(GRID[k])
    pdir.mkdir(parents=True, exist_ok=True)
    np.save(pdir / "mean.npy", p.astype(np.float32))
    json.dump({"grid": GRID.tolist(), "val_cd_by_thr_every3rd": rows, "cdmin": thr, "cells": int((lp > thr).sum())}, open(pdir / "threshold.json", "w"), indent=1)
    print(f"prior: cd_min {thr} (val {rows[k]:.3f} m), {(lp > thr).sum()} cells", flush=True)
    for set_name in a.sets:
        tag = set_name.replace("test_", "", 1)
        save(f"prior__{tag}", set_name, score_rows("const", set_name, {"map": lp > thr}))


def raw(a) -> None:
    for set_name in a.sets:
        tag = set_name.replace("test_", "", 1)
        for v in a.variants or VARIANTS:
            if (REC / f"cfar_{v}__{tag}.npz").exists():
                continue
            save(f"cfar_{v}__{tag}", set_name, score_rows("raw", set_name, {"variant": v}))


def dens(a) -> None:
    d = run_root(a.variant, a.fold)
    thr = json.load(open(d / "threshold.json"))["cdmin"]
    for set_name in a.sets:
        tag = set_name.replace("test_", "", 1)
        f = d / f"{set_name}.thr{thr:+.1f}.npy"
        save(f"dens_{a.variant}__{tag}", set_name, score_rows("bin", set_name, {"file": str(f)}))


def grt_check(a) -> None:
    """Recompute stored R-GRT records (protocol v4, threshold -4.0 on fold fifth) for 100 frames from the GRT probability cache."""
    from sbev.forward import prob_levels
    from scoreboard.defs import threshold_level
    z = np.load(V4 / "records/test/fifth/s0/rgrt_CR__cdmin/r-clean__outdoor_fifth.npz")
    thr = json.load(open(V4 / "opoints.json"))["fifth"]["s0"]["rgrt_CR"]["cdmin"]
    prob = np.load(V4.parent / "cache/radar_bev/clean/outdoor/fifth/prob.npy", mmap_mode="r")
    gt = np.load(V4.parent / "cache/lidar_bev/clean/outdoor/fifth/occ.npy", mmap_mode="r")
    d = []
    for k in np.linspace(0, len(z["row"]) - 1, 100).astype(int):
        r = int(z["row"][k])
        lv = prob_levels(np.asarray(prob[r:r + 1]), FOV_COLS)[0]
        pred = to_full(lv >= threshold_level(thr))
        g = np.unpackbits(gt[r], axis=-1, count=N_RNG).astype(bool)
        g[np.setdiff1d(np.arange(1024), FOV_COLS)] = False
        d.append(frame_record(pred, g)[COL["chamfer_m"]] - z["rec"][k, COL["chamfer_m"]])
    d = np.abs(np.array(d))
    print(f"GRT check: thr {thr}, max |recomputed - stored| chamfer {d.max():.2e} m over {len(d)} frames", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["val", "prior", "raw", "dens", "grt_check"])
    ap.add_argument("--variant")
    ap.add_argument("--variants", nargs="+")
    ap.add_argument("--fold", default="fifth")
    ap.add_argument("--sets", nargs="+", default=["test_fifth"])
    a = ap.parse_args()
    {"val": val, "prior": prior, "raw": raw, "dens": dens, "grt_check": grt_check}[a.what](a)


if __name__ == "__main__":
    main()
