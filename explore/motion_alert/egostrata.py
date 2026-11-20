"""explore/motion-alert part 2 (6, 7), EXPLORATORY: near detection by ego-speed bin of the row (SLAM speed; < 0.3, 0.3-1.2, >= 1.2 m/s), per column and
fold, for all / moving / stopped VRU (motion-v5; other motion strata demoted to ignore regions) and vehicles. A bin keeps only its own frames. Recall at
the column's validation operating point (0.1 FP / frame on the near series of its class) and AP; 10 s block bootstrap. Pre-registered in
docs/explore/motion-alert-prereg.md. Read only.

  IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 SCOREBOARD_ROOT=V5_ROOT=<root>/data_s4/scoreboard_v5 SCOREBOARD_PROFILE=v31 \
      nice -n 19 python explore/motion_alert/egostrata.py
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = str(min(int(os.environ.get(_v, "8")), 8))

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from iq1m_paths import DATA, SWEEP_DATA  # noqa: E402

OUT = SWEEP_DATA / "explore/motion-alert"
BINS = [("< 0.3", 0.0, 0.3), ("0.3 to 1.2", 0.3, 1.2), (">= 1.2", 1.2, math.inf)]
COLS = {"fifth": ["c", "cr_tok", "cr_cfar_1", "cr_grt", "r_grt", "r_cfar_5"], "central": ["c", "cr_grt", "r_grt", "r_cfar_5"],
        "ptbreeze": ["c", "cr_grt", "r_grt", "r_cfar_5"]}
MIN_BOX, MIN_BLOCK = 40, 15


def main() -> None:
    from detect.gt_build import truth_from_records
    from eval import det_score as S
    from eval import strata_score as ST
    from eval import v5_score as V
    from eval.det_rescore import series_of
    from explore.motion_alert.closing import val_threshold
    from explore.motion_strata import motion_maps
    from fusion.dev_split import refuse_final
    recs, _ = V.label_set("det-gt-v1-dev")
    mm = motion_maps()["v5"]
    kf = lambda b: (b["trace"], b["row"], b["source"], b["src_idx"])
    R = {"bins": BINS, "folds": {}}
    pooled = {}                                  # (col, stratum, group, bin) -> list of (frames, truth, blocks offset) for pooling
    off = 0
    for fold, cols in COLS.items():
        F = V.Fold(fold, recs, "det-gt-v1-dev")
        refuse_final(list(F.traces))
        have = [c for c in cols if F.has(c, 0, "clean")]
        print(fold, "columns with clean test + validation forwards:", have, flush=True)
        speed = {t: np.load(Path(DATA) / "cache/radar_bev/clean" / t / "speed.npy") for t in F.traces}
        ego = {(t, r): float(speed[t][r]) for t, r in F.keys}
        truths = {"all": F.truth("S0")}
        for st in ("moving", "stopped"):
            truths[st] = truth_from_records(F.recs, "S0", F.rows, lambda b, st=st: mm.get(kf(b), "unknown") != st)
        RF = {"columns": have, "frames_per_bin": {}, "cells": {}}
        keys_in = {b: [k for k in F.keys if lo <= ego[k] < hi] for b, lo, hi in BINS}
        RF["frames_per_bin"] = {b: len(v) for b, v in keys_in.items()}
        for col in have:
            fr = {(t, r): d for t, r, d in F.frames(col, 0, "clean")}
            thr = {g: val_threshold(col, fold, F, g) for g in ("vru", "vehicle")}
            for st, tr in truths.items():
                for g in ("vru", "vehicle"):
                    if g == "vehicle" and st != "all":
                        continue
                    for b, _, _ in BINS:
                        ks = keys_in[b]
                        frames = [(t, r, fr[(t, r)]) for t, r in ks]
                        ser = series_of(frames, tr, F.blocks, F.nb, "near")[g]
                        hit = series_of(frames, tr, F.blocks, F.nb, "near", thr={"vru": thr["vru"], "vehicle": thr["vehicle"]})[g]
                        n, nbk = ST.cell_support({k: tr[k] for k in ks}, F.blocks, g, "near")
                        cell = {"n": int(n), "blocks": int(nbk), "small": bool(n < MIN_BOX or nbk < MIN_BLOCK), "thr": thr[g]}
                        if n > 0:
                            cell["ap"] = [ser.value(), *S.ci([ser.value(w) for w in F.W])]
                            cell["recall"] = [hit.recall_at(-1.0), *S.ci([hit.recall_at(-1.0, w) for w in F.W])]
                        RF["cells"][f"{col}|{st}|{g}|{b}"] = cell
                        pooled.setdefault((col, st, g, b), []).append((fold, [(t, r, fr[(t, r)], thr) for t, r in ks], {k: tr[k] for k in ks},
                                                                      {k: F.blocks[k] + off for k in ks}))
            print(fold, col, "done", flush=True)
        off += F.nb
        R["folds"][fold] = RF
    # pooled over the folds where a column exists (recall and AP over the union; blocks kept apart per fold)
    W = S.boot_weights(off)
    R["pooled"] = {}
    for (col, st, g, b), parts in pooled.items():
        if len(parts) < 2:
            continue
        frames, frames_thr, truth, blocks = [], [], {}, {}
        for fold, fl, tr, bl in parts:
            for t, r, d, thr in fl:
                frames.append((t, r, d))
                frames_thr.append((t, r, [p for p in d if p[1] >= thr[p[0]]]))
            truth.update(tr)
            blocks.update(bl)
        ser = series_of(frames, truth, blocks, off, "near")[g]
        hit = series_of(frames_thr, truth, blocks, off, "near")[g]
        n, nbk = ST.cell_support(truth, blocks, g, "near")
        cell = {"folds": [p[0] for p in parts], "n": int(n), "blocks": int(nbk), "small": bool(n < MIN_BOX or nbk < MIN_BLOCK)}
        if n > 0:
            cell["ap"] = [ser.value(), *S.ci([ser.value(w) for w in W])]
            cell["recall"] = [hit.recall_at(-1.0), *S.ci([hit.recall_at(-1.0, w) for w in W])]
        R["pooled"][f"{col}|{st}|{g}|{b}"] = cell
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "egostrata.json").write_text(json.dumps(R, indent=1))
    print("EGOSTRATA DONE", flush=True)


if __name__ == "__main__":
    main()
