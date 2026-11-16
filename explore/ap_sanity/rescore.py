"""AP sanity (Explore, docs/explore/ap-sanity.md): CPU rescoring of the STORED v5 detections of fold fifth, seed 0, clean row. EXPLORATORY.

No model, no GPU, no formal result is written. Reads det.npz under $V5_ROOT (read only) and the frozen det-gt-v1-dev labels; writes one JSON under
$IQ1M_DATA/explore/ap-sanity/. Only the development fold fifth is opened (fusion.dev_split.refuse_final).

  IQ1M_DATA=<data_s4> nice -n 19 envs/grt/bin/python explore/ap_sanity/rescore.py [--out PATH]

What it measures (every item is a rescoring of the same stored detections):
  e0  baseline AP per column, class, bucket (reproduces v5_class_ap.json)
  e1  match-radius sweep (VRU centre; vehicle footprint and vehicle centre-only)
  e2  nuScenes-style AP: mean over {0.5, 1, 2, 4} m of AP with recall and precision below 0.1 clipped (devkit calc_ap), centre distance for both classes
  e3  ignore regions removed (absorbed detections become false positives); S1-S3 scorings
  e4  GT source: OpenBox-origin boxes only / VoxelNeXt-origin boxes only (the other source's boxes become ignore regions)
  e5  time-shift control: detections of a row 25 rows away scored against this row's GT (must collapse towards the no-sensor prior)
  e6  GT census: boxes per frame, share of empty frames, blocks with a near VRU
  e7  the no-sensor prior in 0-2.5 m: where the GT boxes are and what the prior outputs
  e8  frames with at least one counted GT in the bucket only (empty frames' false positives removed)
"""
import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from eval import det_score as S  # noqa: E402
from eval import v5_score as V  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

COLS = ("c", "cr_grt", "cr_cfar", "r_grt")
GROUPS = S.GROUPS
OUT = DATA / "explore/ap-sanity/rescore_fifth_s0.json"


def series_r(frames, truth, blocks, nb, bucket, radius=None, centre_only=False, only_gt_frames=False):
    """frames [(trace, row, dets)] -> {g: Series}; radius {g: m} overrides det-v1's; centre_only: centre distance for vehicles too."""
    ser = {g: S.Series(nb) for g in GROUPS}
    for t, r, d in frames:
        m = S.match_frame(d, truth[(t, r)], bucket, radius=radius, centre_only=centre_only)
        for g in GROUPS:
            if only_gt_frames and m["n"][g] == 0:
                continue
            ser[g].add(m[g], m["n"][g], blocks[(t, r)], (t, r))
    return {g: v.freeze() for g, v in ser.items()}


def nuscenes_faithful(series, min_recall=0.1, min_precision=0.1):
    """nuScenes devkit calc_ap on a Series: prec = TP/(TP+FP), rec = TP/npos, np.interp on 101 recall levels (right=0), no monotone envelope."""
    tp = series.tp.astype(float)
    npos = float(series.nt.sum())
    if len(tp) == 0 or npos <= 0:
        return 0.0
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    prec = ctp / (ctp + cfp)
    rec = ctp / npos
    p = np.interp(np.linspace(0, 1, 101), rec, prec, right=0)
    p = p[int(round(100 * min_recall)) + 1:] - min_precision
    p[p < 0] = 0
    return float(np.mean(p) / (1 - min_precision))


def ap_all(frames, truth, blocks, nb, buckets=("near", "far", "all"), **kw):
    out = {}
    for b in buckets:
        s = series_r(frames, truth, blocks, nb, b, **kw)
        out[b] = {g: {"ap": s[g].value(), "n": float(s[g].nt.sum())} for g in GROUPS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    from fusion.dev_split import refuse_final
    t0 = time.time()
    recs, labels = V.label_set("det-gt-v1-dev")
    F = V.Fold("fifth", recs, "det-gt-v1-dev")
    refuse_final(list(F.traces))
    truth = F.truth("S0")
    blocks, nb = F.blocks, F.nb
    res = {"label": "EXPLORATORY: fold fifth, seed 0, clean row, stored detections rescored on CPU; descriptive, no bootstrap", "labels": labels,
           "n_keys": len(F.keys), "n_blocks": nb}
    log = lambda *x: print(f"{time.time() - t0:7.0f}s", *x, flush=True)  # noqa: E731

    log("loading frames")
    F.prior_ap()
    frames = {col: F.frames(col, 0, "clean") for col in COLS}
    frames["prior"] = [(t, r, F._prior) for t, r in F.keys]
    res["nms"] = {col: F.nms(col, 0) for col in COLS}
    log("frames ready", {c: len(f) for c, f in frames.items()})

    # e0 baseline
    res["e0"] = {col: ap_all(frames[col], truth, blocks, nb) for col in frames}
    log("e0", {c: round(res["e0"][c]["near"]["vru"]["ap"], 3) for c in res["e0"]})

    # e1 radius sweeps
    vru_r, veh_fp, veh_ce = [0.25, 0.5, 1.0, 2.0, 4.0], [0.5, 1.0, 2.5, 4.0], [0.5, 1.0, 2.0, 2.5, 4.0]
    e1 = {}
    for col in ("c", "cr_grt", "cr_cfar", "r_grt", "prior"):
        e1[col] = {"vru_centre": {}, "vehicle_footprint": {}, "vehicle_centre": {}}
        for d in vru_r:
            r = ap_all(frames[col], truth, blocks, nb, ("near", "all"), radius={"vru": d, "vehicle": 2.5})
            e1[col]["vru_centre"][d] = (r["near"]["vru"], r["all"]["vru"])
        for d in veh_fp:
            r = ap_all(frames[col], truth, blocks, nb, ("near", "all"), radius={"vru": 1.0, "vehicle": d})
            e1[col]["vehicle_footprint"][d] = (r["near"]["vehicle"], r["all"]["vehicle"])
        for d in veh_ce:
            r = ap_all(frames[col], truth, blocks, nb, ("near", "all"), radius={"vru": 1.0, "vehicle": d}, centre_only=True)
            e1[col]["vehicle_centre"][d] = (r["near"]["vehicle"], r["all"]["vehicle"])
        log("e1", col)
    res["e1"] = e1

    # e2 nuScenes-style AP (centre distance for both classes; vehicles also with the footprint)
    e2 = {}
    th = [0.5, 1.0, 2.0, 4.0]
    for col in frames:
        e2[col] = {}
        for b in ("near", "far", "all"):
            for mode, co in (("centre", True), ("footprint_vehicle", False)):
                per = {g: {} for g in GROUPS}
                for d in th:
                    s = series_r(frames[col], truth, blocks, nb, b, radius={"vru": d, "vehicle": d}, centre_only=co)
                    for g in GROUPS:
                        if mode == "footprint_vehicle" and g == "vru":
                            continue
                        per[g][d] = {"det_v1_envelope": V.nuscenes_ap_of(s[g]), "devkit_interp": nuscenes_faithful(s[g]), "plain_101pt": s[g].value()}
                for g in GROUPS:
                    if per[g]:
                        per[g]["mean_envelope"] = float(np.mean([per[g][d]["det_v1_envelope"] for d in th]))
                        per[g]["mean_devkit"] = float(np.mean([per[g][d]["devkit_interp"] for d in th]))
                        per[g]["mean_plain"] = float(np.mean([per[g][d]["plain_101pt"] for d in th]))
                e2[col][f"{b}/{mode}"] = {g: v for g, v in per.items() if v}
        log("e2", col)
    res["e2"] = e2

    # e3 ignore regions off; scorings S1-S3
    noign = {k: [t for t in v if t.kind == "counted"] for k, v in truth.items()}
    res["e3"] = {"no_ignore": {col: ap_all(frames[col], noign, blocks, nb, ("near", "all")) for col in ("c", "cr_grt", "cr_cfar", "r_grt", "prior")},
                 "scorings": {sc: {col: ap_all(frames[col], F.truth(sc), blocks, nb, ("near", "all")) for col in ("c", "cr_grt", "prior")} for sc in V.SCORINGS},
                 "ignore_counts": {g: sum(1 for v in truth.values() for t in v if t.kind == "ignore" and t.group == g) for g in GROUPS},
                 "ignore_tags": dict(Counter((t.group, t.tag) for v in truth.values() for t in v if t.kind == "ignore"))}
    res["e3"]["ignore_tags"] = {f"{k[0]}/{k[1]}": v for k, v in res["e3"]["ignore_tags"].items()}
    log("e3")

    # e4 GT source
    res["e4"] = {}
    for src in ("openbox", "voxelnext"):
        tr = F.truth("S0", src)
        res["e4"][src] = {col: ap_all(frames[col], tr, blocks, nb, ("near", "all")) for col in ("c", "cr_grt", "cr_cfar", "prior")}
    log("e4")

    # e5 time-shift control (same trace, 25 rows away, wrapping)
    e5 = {}
    for col in ("c", "cr_grt", "cr_cfar"):
        fr = frames[col]
        byt = {}
        for i, (t, r, d) in enumerate(fr):
            byt.setdefault(t, []).append(i)
        e5[col] = {}
        for k in (0, 5, 25, 100):
            sh = []
            for t, idx in byt.items():
                for j, i in enumerate(idx):
                    src = fr[idx[(j + k) % len(idx)]][2]
                    sh.append((fr[i][0], fr[i][1], src))
            e5[col][k] = ap_all(sh, truth, blocks, nb, ("near", "all"))
        log("e5", col)
    res["e5"] = e5

    # e6 GT census
    cen = {}
    for g in GROUPS:
        for b, (lo, hi) in (("near", (0.0, 10.0)), ("far", (10.0, 22.37)), ("all", (0.0, 22.37))):
            per_frame = []
            blk = set()
            for k in F.keys:
                n = sum(1 for t in truth[k] if t.group == g and t.kind == "counted" and lo <= math.hypot(t.x, t.y) < hi and S.in_region(t.x, t.y))
                per_frame.append(n)
                if n:
                    blk.add(blocks[k])
            pf = np.array(per_frame)
            cen[f"{g}/{b}"] = {"boxes": int(pf.sum()), "frames": len(pf), "frames_empty_share": float((pf == 0).mean()), "mean_per_frame": float(pf.mean()),
                               "max_per_frame": int(pf.max()), "blocks_with_gt": len(blk), "blocks": nb}
    res["e6"] = cen
    log("e6")

    # e7 the prior in 0-2.5 m
    near_gt = []
    for k in F.keys:
        for t in truth[k]:
            if t.kind == "counted" and t.group in GROUPS and math.hypot(t.x, t.y) < 2.5 and S.in_region(t.x, t.y):
                near_gt.append((t.group, k[1], blocks[k], round(t.x, 2), round(t.y, 2), round(t.l, 2), round(t.w, 2)))
    cl = Counter((g, round(x * 2) / 2, round(y * 2) / 2) for g, _, _, x, y, _, _ in near_gt)
    pd = [(g, round(s, 3), round(x, 2), round(y, 2)) for g, s, x, y, *_ in F._prior]
    res["e7"] = {"n_gt_0_2.5": Counter(g for g, *_ in near_gt), "blocks_with_gt": {g: len({b for gg, _, b, *_ in near_gt if gg == g}) for g in GROUPS},
                 "top_cells_0.5m": [[list(k), v] for k, v in cl.most_common(12)], "prior_dets_per_frame": len(F._prior),
                 "prior_dets_within_2.5m": [p for p in pd if math.hypot(p[2], p[3]) < 2.5], "prior_dets_all": pd[:60]}
    res["e7"]["n_gt_0_2.5"] = dict(res["e7"]["n_gt_0_2.5"])
    res["e7"]["gt_rows_sample"] = near_gt[:40]
    log("e7")

    # e8 frames with GT only
    res["e8"] = {col: ap_all(frames[col], truth, blocks, nb, ("near", "all"), only_gt_frames=True) for col in ("c", "cr_grt", "cr_cfar", "prior")}
    log("e8")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    log("wrote", a.out)


if __name__ == "__main__":
    main()
