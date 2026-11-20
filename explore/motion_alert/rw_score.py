"""explore/motion-alert part 3 scoring, EXPLORATORY: the real-world detections of realworld/rw_bench.py (columns C, C+R-GRT = cr_tok, C+R-CFAR = cr_cfar_1;
fold fifth, seed 0, rw_clean) on the near VRU truths of det-gt-rw-A-v1 / det-gt-rw-B-v1, split by the two-model Claude motion consensus (views v2,
rw_label.py; exploratory, no human audit) into moving / stopped; every other counted truth is an ignore region (as explore/motion_strata.py). Cells:
A day, A night, B night, night pooled. Recall at the fifth-validation operating point (0.1 FP / frame, near series of the class, after the column's
validation NMS) and AP; 10 s block bootstrap over all real-world blocks (rw_bench's block rule). Pre-registered: docs/explore/motion-alert-prereg.md.

  IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 SCOREBOARD_ROOT=V5_ROOT=<root>/data_s4/scoreboard_v5 SCOREBOARD_PROFILE=v31 python explore/motion_alert/rw_score.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from iq1m_paths import SWEEP_DATA  # noqa: E402

OUT = SWEEP_DATA / "explore/motion-alert"
LAB = OUT / "rw_motion"
COLS = ("c", "cr_tok", "cr_cfar_1")
MIN_BOX, MIN_BLOCK = 40, 15


def main() -> None:
    from detect.gt_build import truth_from_records
    from eval import det_score as S
    from eval import strata_score as ST
    from eval import v5_score as V
    from eval.det_rescore import series_of
    from explore.motion_alert.closing import val_threshold
    from realworld import rw_bench as RB
    from sbev.det_decode import load_det
    key = json.load(open(LAB / "key.json"))["items"]
    con = json.load(open(LAB / "consensus.json"))
    lab = {(p["trace"], p["row"], p["source"], p["src_idx"]): con[i]["label"] for i, p in key.items() if i in con and con[i]["label"] is not None}
    recs_dev, _ = V.label_set("det-gt-v1-dev")
    F5 = V.Fold("fifth", recs_dev, "det-gt-v1-dev")
    thr = {c: {g: val_threshold(c, "fifth", F5, g) for g in ("vru", "vehicle")} for c in COLS}
    nms = json.load(open(RB.store() / "nms.json"))["radius_m"]
    truth = {st: {} for st in ("moving", "stopped")}
    blocks, keys, frames, off = {}, {}, {c: {} for c in COLS}, 0
    kf = lambda b: (b["trace"], b["row"], b["source"], b["src_idx"])
    for b in ("A", "B"):
        recs, rows, _ = RB.load_set(b)
        for st in truth:
            truth[st].update(truth_from_records(recs, "S0", rows, lambda r, st=st: lab.get(kf(r)) != st))
        kb = [(t, r) for t in sorted(rows) for r in rows[t]]
        lts = {t: np.load(RB.root_of(b) / "cache/lidar_bev/clean" / t / "lidar_ts.npy") for t in rows}
        bl, off = RB.blocks_for(kb, lts, off)
        blocks.update(bl)
        keys[b] = kb
        for c in COLS:
            for t in sorted(rows):
                d = load_det(RB.store() / "det" / c / RB.ROW / t / "det.npz")
                for r in rows[t]:
                    frames[c][(t, r)] = S.nms([(g, s, x, y, 0.5, 0.5, 0.0) for g, s, x, y in d[r]], nms[c])
    W = S.boot_weights(off)
    sets = {"A day": [k for k in keys["A"] if RB.cond_of(k[0]) == "day"], "A night": [k for k in keys["A"] if RB.cond_of(k[0]) == "night"],
            "B night": keys["B"]}
    sets["night pooled"] = sets["A night"] + sets["B night"]
    R = {"thresholds": thr, "nms": nms, "labels": {}, "cells": {}, "diffs": {}, "blocks_total": off}
    lc = Counter()
    for i, p in key.items():
        if i in con:
            lc[(p["batch"], p["cond"], con[i]["label"], bool(con[i].get("disagree")))] += 1
    R["labels"] = {"|".join(map(str, k)): v for k, v in sorted(lc.items(), key=lambda kv: str(kv[0]))}
    for name, ks in sets.items():
        for st in truth:
            tr = {k: truth[st][k] for k in ks}
            n, nb = ST.cell_support(tr, blocks, "vru", "near")
            ser, hit = {}, {}
            for c in COLS:
                fr = [(t, r, frames[c][(t, r)]) for t, r in ks]
                ser[c] = series_of(fr, tr, blocks, off, "near")["vru"]
                hit[c] = series_of(fr, tr, blocks, off, "near", thr=thr[c])["vru"]
                cell = {"n": int(n), "blocks": int(nb), "small": bool(n < MIN_BOX or nb < MIN_BLOCK)}
                if n:
                    cell["recall"] = [hit[c].recall_at(-1.0), *S.ci([hit[c].recall_at(-1.0, w) for w in W])]
                    cell["ap"] = [ser[c].value(), *S.ci([ser[c].value(w) for w in W])]
                R["cells"][f"{name}|{st}|{c}"] = cell
            if n:
                for c in ("cr_tok", "cr_cfar_1"):
                    R["diffs"][f"{name}|{st}|{c}-c"] = {
                        "recall": [hit[c].recall_at(-1.0) - hit["c"].recall_at(-1.0), *S.ci([hit[c].recall_at(-1.0, w) - hit["c"].recall_at(-1.0, w) for w in W])],
                        "ap": [ser[c].value() - ser["c"].value(), *S.ci([ser[c].value(w) - ser["c"].value(w) for w in W])]}
    h = R["cells"].get("night pooled|stopped|c"), R["cells"].get("night pooled|stopped|cr_tok")
    R["headline"] = (f"Standing people at night: camera recall {h[0]['recall'][0]:.2f}, C+R-GRT {h[1]['recall'][0]:.2f} ({h[0]['n']} boxes)"
                     if h[0] and h[0]["n"] else "Real captures: moving and standing people, day and night")
    (OUT / "rw_scores.json").write_text(json.dumps(R, indent=1))
    fm = lambda v: "n/a" if v is None else f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
    fd = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    M = ["# Part 3: real captures, recall and AP by motion (consensus) x condition (generated by explore/motion_alert/rw_score.py)", "",
         f"Operating points (fifth validation, 0.1 FP/frame): {json.dumps({c: round(v['vru'], 4) for c, v in thr.items()})}; NMS {nms}", "",
         "| row set | motion | n boxes (blocks) | C recall | C+R-GRT recall | C+R-CFAR recall | C AP | C+R-GRT AP | C+R-CFAR AP | C+R-GRT - C recall | C+R-GRT - C AP |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in sets:
        for st in truth:
            cl = {c: R["cells"][f"{name}|{st}|{c}"] for c in COLS}
            if not cl["c"]["n"]:
                M.append(f"| {name} | {st} | 0 | | | | | | | | |")
                continue
            dd = R["diffs"][f"{name}|{st}|cr_tok-c"]
            sm = " (n too small)" if cl["c"]["small"] else ""
            M.append(f"| {name} | {st}{sm} | {cl['c']['n']} ({cl['c']['blocks']}) | " + " | ".join(fm(cl[c].get("recall")) for c in COLS) + " | "
                     + " | ".join(fm(cl[c].get("ap")) for c in COLS) + f" | {fd(dd['recall'])} | {fd(dd['ap'])} |")
    M += ["", "Label counts (batch | condition | consensus | disagree): " + json.dumps(R["labels"])]
    (OUT / "rw_scores.md").write_text("\n".join(M) + "\n")
    print("\n".join(M))


if __name__ == "__main__":
    main()
