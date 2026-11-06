"""det-v1 re-scoring of stored detection boxes (docs/designs/detection-protocol.md §6.1). CPU only, no model.

  a0  The stored Protocol v3 item 11 heads (results/det3d/head_<method>_<fold>_s<seed>/raw) against the EXISTING OpenBox
      teacher: once with the legacy rule (centre radii 1 / 2 m, no region filter: must reproduce the stored AP) and once
      with det-v1 matching (vehicle footprint 2.5 m, region and edge band), per bucket. No label set needed.

  interim  A6: the same stored heads on the frozen det-v1 label set (label rows only): AP per class and bucket under S0-S3, paired
           dAP to R, occluded-VRU and in-sector recall at each head's stored threshold, swap control, the D7 pair check.

  python eval/det_rescore.py a0 --jobs 8
  python eval/det_rescore.py interim --version det-gt-v1-dev
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

FOLD_TRACES = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}
METHODS = ["r", "ralf_rc", "raa_rc", "ralf_rcl", "raa_rcl", "l", "c"]
ROWS = ["clean", "night_s3", "smoke_s3", "mud_s3", "rain_s3", "lsector_s3", "hsmoke_s3", "lidar_dropout"]
ORACLE_REF = {"clean", "night_s3"}           # rule 1: L and C+L+R reference only on these rows
OUT = DATA / "results/det_v1"


def method_of(run: str) -> str:
    """head_<method>_<fold>_s<seed> -> method."""
    return run[len("head_"):].rsplit("_", 2)[0]


def guard(traces: list) -> list:
    from fusion.dev_split import refuse_final
    return refuse_final(traces)


def legacy_truth(trace: str) -> dict:
    """GT row -> [Truth]: the OpenBox teacher as detect.head_v3.teacher filters it, every box counted."""
    import detect.head_v3 as HV
    return {r: [S.Truth(g, x, y, l, w, yaw) for g, x, y, l, w, yaw in bs] for r, bs in HV.teacher(guard([trace])[0]).items()}


def load_raw(run: str, row: str, trace: str):
    from detect.head_v3 import _unflat
    z = np.load(DATA / "results/det3d" / run / "raw" / f"{row}__{trace.replace('/', '_')}.npz")
    rows = z["rows"].tolist()
    return rows, _unflat(z["head"], len(rows))


def score_run(args) -> dict:
    run, fold = args
    os.nice(10)
    sel = json.load(open(DATA / "results/det3d" / f"{run}.json"))["selection"]["head"]
    nms_r = {g: sel[g]["nms"] for g in S.GROUPS}
    thr = {g: sel[g]["thr"] for g in S.GROUPS}
    traces = guard(FOLD_TRACES[fold])
    truths = {t: legacy_truth(t) for t in traces}
    t0 = {t: float(np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy")[0]) for t in traces}
    lts = {t: np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy") for t in traces}
    res = {}
    for row in ROWS:
        if not all((DATA / "results/det3d" / run / "raw" / f"{row}__{t.replace('/', '_')}.npz").exists() for t in traces):
            continue
        frames = []
        for t in traces:
            rows, boxes = load_raw(run, row, t)
            for r, b in zip(rows, boxes):
                if r in truths[t]:
                    frames.append((t, r, S.nms(b, nms_r), truths[t][r]))
        blk_off, blocks = {}, []
        for t in traces:                              # blocks per trace, pooled across a fold's traces (§4.8)
            blk_off[t] = sum(len(np.unique(S.blocks_of(lts[u], t0[u]))) for u in traces[:traces.index(t)])
        for t, r, _, _ in frames:
            blocks.append(blk_off[t] + int(S.blocks_of([lts[t][r]], t0[t])[0]))
        nb = max(blocks) + 1
        out = {}
        for rule, kw, buckets in (("legacy", dict(region=False, centre_only=True, radius={"vru": 1.0, "vehicle": 2.0}), [None]),
                                  ("det_v1", {}, ["near", "far", "all"])):
            for bk in buckets:
                ser = {g: S.Series(nb) for g in S.GROUPS}
                for (t, r, d, tr), b in zip(frames, blocks):
                    m = S.match_frame(d, tr, bk, **kw)
                    for g in S.GROUPS:
                        ser[g].add(m[g], m["n"][g], b, (t, r))
                for g in S.GROUPS:
                    s = ser[g].freeze()
                    out[f"{rule}/{bk or 'all'}/{g}"] = {"ap": s.value(), "recall_at_thr": s.recall_at(thr[g]), "n": float(s.nt.sum()), "frames": len(frames)}
        out["reference_only"] = bool(method_of(run) in ("l", "raa_rcl", "ralf_rcl") and row in ORACLE_REF)
        res[row] = out
    return {"run": run, "fold": fold, "rows": res}


def cmd_a0(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(f"head_{m}_{f}_s{s}", f) for m in METHODS for f in FOLD_TRACES for s in (0, 1)
            if (DATA / "results/det3d" / f"head_{m}_{f}_s{s}.json").exists()]
    with Pool(a.jobs) as p:
        res = p.map(score_run, jobs, chunksize=1)
    # check: the legacy rule must reproduce the stored AP
    worst = 0.0
    for r in res:
        stored = json.load(open(DATA / "results/det3d" / f"{r['run']}.json"))["test"]
        for row, v in r["rows"].items():
            for g, rad in (("vru", 1.0), ("vehicle", 2.0)):
                worst = max(worst, abs(v[f"legacy/all/{g}"]["ap"] - stored[row]["head"][g][f"AP@{rad}"]))
    json.dump({"what": "A0: stored item-11 heads vs the existing OpenBox teacher, legacy rule and det-v1 matching", "max_abs_legacy_ap_diff": worst,
               "runs": res}, open(OUT / "a0_legacy_footprint.json", "w"), indent=1)
    lines = ["# A0: stored heads vs the existing OpenBox teacher, legacy rule vs det-v1 matching", "",
             f"Generated by `eval/det_rescore.py a0`. Reproduction of the stored AP by the legacy rule: max |diff| = {worst:.2e}.", "",
             "Clean row, AP. Legacy = centre 1 m / 2 m, every candidate. det-v1 = vehicle footprint 2.5 m, region with edge band; buckets by GT range.", "",
             "| run | VRU legacy | VRU det-v1 near | VRU det-v1 all | vehicle legacy | vehicle det-v1 near | vehicle det-v1 all |", "|---|---|---|---|---|---|---|"]
    for r in sorted(res, key=lambda r: r["run"]):
        v = r["rows"].get("clean")
        if not v:
            continue
        f = lambda k: f"{v[k]['ap']:.3f}"
        ref = " (ref)" if v["reference_only"] else ""
        lines.append(f"| {r['run']}{ref} | {f('legacy/all/vru')} | {f('det_v1/near/vru')} | {f('det_v1/all/vru')} | {f('legacy/all/vehicle')} | {f('det_v1/near/vehicle')} | {f('det_v1/all/vehicle')} |")
    (OUT / "a0_legacy_footprint.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------ A6: interim Table 5 (legacy heads on det-v1)

SECTOR_S3_DEG = 120.0                           # lsector_s3 = LiDAR mud S3 = 120 deg persistent sector (configs/degradation.yaml)
SCORINGS = ("S0", "S1", "S2", "S3")


def frame_blocks(trace_rows: list, traces: list) -> dict:
    """(trace, row) -> block index, 10 s blocks per trace, pooled across a fold's traces (§4.8)."""
    out, off = {}, 0
    for t in traces:
        lts = np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy")
        rs = [r for tt, r in trace_rows if tt == t]
        b = S.blocks_of(lts[rs], float(lts[0]))
        u = {v: i for i, v in enumerate(np.unique(b))}
        for r, v in zip(rs, b):
            out[(t, r)] = off + u[v]
        off += len(u)
    return out


def swap_partner(trace: str, rows: list) -> dict:
    """§4.6: row -> the nearest label row (in time) whose ego position is >= 22.4 m away; poses from _lidar/pose.npz, else >= 30 s later."""
    lts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    ts = lts[rows]
    sw = S.CFG["swap"]
    try:
        p = np.load(DATA / "iq1m" / trace / "_lidar/pose.npz")
        pos = p["pos"][np.clip(np.searchsorted(p["t"], ts), 0, len(p["t"]) - 1)][:, :2]
    except (FileNotFoundError, KeyError):
        pos = None
    out = {}
    for i, r in enumerate(rows):
        if pos is not None:
            ok = np.flatnonzero(np.hypot(*(pos - pos[i]).T) >= sw["min_ego_displacement_m"])
        else:
            ok = np.flatnonzero(ts >= ts[i] + sw["fallback_gap_s"])
        if len(ok):
            out[r] = int(rows[ok[np.argmin(np.abs(ts[ok] - ts[i]))]])
    return out


def series_of(frames: list, truth: dict, blocks: dict, nb: int, bucket: str, thr: dict | None = None) -> dict:
    """frames: [(trace, row, dets)] -> {g: Series}; thr: keep only detections at or above the class threshold (for recall)."""
    ser = {g: S.Series(nb) for g in S.GROUPS}
    for t, r, d in frames:
        dd = d if thr is None else [p for p in d if p[1] >= thr[p[0]]]
        m = S.match_frame(dd, truth[(t, r)], bucket)
        for g in S.GROUPS:
            ser[g].add(m[g], m["n"][g], blocks[(t, r)], (t, r))
    return {g: v.freeze() for g, v in ser.items()}


def subset_recall(frames: list, truth: dict, thr: dict, keep, group: str = "vru") -> tuple:
    """Recall at the class threshold over the GT boxes for which keep(trace, row, truth) is true: (matched, n)."""
    hit = n = 0
    for t, r, d in frames:
        tr = truth[(t, r)]
        sel = [i for i, x in enumerate(tr) if x.group == group and x.kind == "counted" and keep(t, r, x)]
        if not sel:
            continue
        m = S.match_frame([p for p in d if p[1] >= thr[p[0]]], tr, "all")
        n += len(sel)
        hit += sum(i in m["matched"] for i in sel)
    return hit, n


def interim_fold(args) -> dict:
    fold, version, light = args
    os.nice(10)
    from detect.gt_candidates import label_rows_with_teacher
    from augment.lidar_corrupt import sector_mask
    traces = guard(FOLD_TRACES[fold])
    from detect.gt_build import ROOT, provisional_records, truth_from_records
    from detect.prior_detector import FOLD_TRACES as ALL_TRACES
    all_traces = sorted({t for ts in ALL_TRACES.values() for t in ts})
    all_rows = {t: [int(r) for r in label_rows_with_teacher(t)[0]] for t in all_traces}
    if version.startswith("provisional:"):
        all_recs = provisional_records(version.split(":", 1)[1])        # PROVISIONAL: working labels, not a frozen label set
    else:
        from detect.gt_build import verify
        bad = verify(version)
        assert not bad, bad
        all_recs = json.load(open(ROOT / version / "boxes.json"))
    recs = [b for b in all_recs if b["trace"] in traces]
    t_s0_all = truth_from_records(all_recs, "S0", all_rows)
    T, occluded = {}, defaultdict(list)
    for sc in SCORINGS:
        T[sc] = truth_from_records(recs, sc, {t: all_rows[t] for t in traces})
    near_lo, near_hi = S.CFG["buckets"]["near"]
    for b in recs:                                          # occluded pedestrians, by record (not by matching truth coordinates)
        if b["final"] == "pedestrian" and b["e"] < S.CFG["occluded_extent_m"] and near_lo <= b["range"] < near_hi:
            occluded[(b["trace"], b["row"])].append(S.Truth("vru", b["x"], b["y"], b["l"], b["w"], b["yaw"]))
    rows = {t: [int(r) for r in label_rows_with_teacher(t)[0]] for t in traces}
    keys = [(t, r) for t in traces for r in rows[t]]
    blocks = frame_blocks(keys, traces)
    nb = max(blocks.values()) + 1
    W = S.boot_weights(nb)
    swap = {t: swap_partner(t, rows[t]) for t in traces}
    lts = {t: np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy") for t in traces}
    res = {"fold": fold, "frames": len(keys), "blocks": nb, "runs": {}}
    sers = {}
    for m in METHODS:
        for seed in (0, 1):
            run = f"head_{m}_{fold}_s{seed}"
            if not (DATA / "results/det3d" / f"{run}.json").exists():
                continue
            sel = json.load(open(DATA / "results/det3d" / f"{run}.json"))["selection"]["head"]
            nms_r, thr = {g: sel[g]["nms"] for g in S.GROUPS}, {g: sel[g]["thr"] for g in S.GROUPS}
            out = {}
            for row in ROWS:
                frames = []
                for t in traces:
                    p = DATA / "results/det3d" / run / "raw" / f"{row}__{t.replace('/', '_')}.npz"
                    if not p.exists():
                        break
                    rr, bx = load_raw(run, row, t)
                    have = dict(zip(rr, bx))
                    frames += [(t, r, S.nms(have[r], nms_r)) for r in rows[t] if r in have]
                else:
                    v = {"frames": len(frames)}
                    for sc in SCORINGS:
                        buckets = ("near", "far", "all") if sc == "S0" else ("near",)
                        for bk in buckets:
                            s2 = series_of(frames, T[sc], blocks, nb, bk)
                            for g in S.GROUPS:
                                v[f"{sc}/{bk}/{g}/ap"] = s2[g].value()
                                if sc == "S0" and bk == "near" and row == "clean" and not light:
                                    v[f"{sc}/{bk}/{g}/ci"] = S.ci(np.array([s2[g].value(w) for w in W]))
                                v[f"{sc}/{bk}/{g}/n"] = float(s2[g].nt.sum())
                                sers[(run, row, sc, bk, g)] = s2[g]
                    occ = {k: v_ for k, v_ in occluded.items()}       # occluded pedestrians as the only counted boxes: their recall
                    h, n = subset_recall([f for f in frames if (f[0], f[1]) in occ], occ, thr, lambda t, r, x: True)
                    v["occluded_vru_near_recall"], v["occluded_vru_near_n"] = (h / n if n else None), n
                    if row == "lsector_s3":
                        def in_sector(t, r, x):
                            cols = sector_mask(float(lts[t][r]), SECTOR_S3_DEG)
                            az = S.az_deg(x.x, x.y)
                            return bool(cols[int(np.clip(round((az + 90) / 180 * (len(cols) - 1)), 0, len(cols) - 1))])
                        for g in S.GROUPS:
                            h, n = subset_recall(frames, T["S0"], thr, in_sector, g)
                            v[f"in_sector_{g}_recall"], v[f"in_sector_{g}_n"] = (h / n if n else None), n
                    if row == "clean":
                        sw = [(t, swap[t][r], d) for t, r, d in frames if r in swap[t]]
                        s3 = series_of(sw, T["S0"], blocks, nb, "near")
                        for g in S.GROUPS:
                            v[f"swap/near/{g}/ap"] = s3[g].value()
                    out[row] = v
            res["runs"][run] = {"method": m, "seed": seed, "reference_rows": sorted(ORACLE_REF) if m in ("l", "raa_rcl", "ralf_rcl") else [], "rows": out}
    # no-sensor prior (§4.6) and skill, S0
    from detect import prior_detector as PD
    t_all = t_s0_all
    val = PD.val_rows(fold)
    vk = [(t, r) for t in sorted(val) for r in sorted(val[t]) if (t, r) in t_all]
    vb = frame_blocks(vk, sorted(val))
    c = PD.counts(fold)
    k = PD.select_k(c, vk, t_all, vb, max(vb.values()) + 1)
    PD.save(fold, c, k)
    pdet = PD.detections(c, k)
    res["prior"] = {"k": k, "val_frames": len(vk)}
    prior_ser = {}
    for bk in ("near", "all"):
        ps = series_of([(t, r, pdet) for t, r in keys], T["S0"], blocks, nb, bk)
        for g in S.GROUPS:
            res["prior"][f"{bk}/{g}/ap"] = ps[g].value()
            prior_ser[(bk, g)] = ps[g]
    res["skill"] = {}
    for (run, row, sc, bk, g), s_ in sers.items():
        if sc == "S0" and (bk, g) in prior_ser and not light:
            res["skill"][f"{run}|{row}|{bk}|{g}"] = S.skill(s_, prior_ser[(bk, g)], W)
    # paired dAP to R (same seed), every scoring, near bucket
    res["vs_r"] = {}
    for (run, row, sc, bk, g), s_ in ([] if light else sers.items()):
        m_, seed = res["runs"][run]["method"], res["runs"][run]["seed"]
        if bk != "near" or m_ == "r":
            continue
        r_key = (f"head_r_{fold}_s{seed}", row, sc, bk, g)
        if r_key in sers:
            res["vs_r"][f"{run}|{row}|{sc}|{g}"] = S.paired(s_, sers[r_key], W)
    # pair check (D7): GRLF (R+C) and GRLF (R+C+L) heads read the same map when LiDAR is absent
    res["pair_check"] = {}
    for seed in (0, 1):
        a_, b_ = f"head_ralf_rc_{fold}_s{seed}", f"head_ralf_rcl_{fold}_s{seed}"
        for g in S.GROUPS:
            k1, k2 = (a_, "lidar_dropout", "S0", "near", g), (b_, "lidar_dropout", "S0", "near", g)
            if k1 in sers and k2 in sers:
                d = abs(sers[k1].value() - sers[k2].value())
                res["pair_check"][f"s{seed}/{g}"] = {"abs_dap": d, "pass": d <= S.CFG["pair_check_max_abs_ap"]}
    return res


def cmd_interim(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(min(a.jobs, 3)) as p:
        res = p.map(interim_fold, [(f, a.version, a.light) for f in FOLD_TRACES])
    tag = a.version.replace(":", "_")
    what = ("PROVISIONAL (pre-review, pre-audit): legacy OpenBox-trained heads (not independent) on the working det-v1 labels"
            if a.version.startswith("provisional:") else "A6: interim Table 5, legacy OpenBox-trained heads (not independent) on the det-v1 label set")
    json.dump({"version": a.version, "what": what, "folds": res}, open(OUT / f"interim_{tag}.json", "w"), indent=1)
    print("->", OUT / f"interim_{tag}.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["a0", "interim"])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--version", default="det-gt-v1-dev")
    ap.add_argument("--light", action="store_true", help="no bootstrap (AP point values only)")
    a = ap.parse_args()
    {"a0": cmd_a0, "interim": cmd_interim}[a.cmd](a)


if __name__ == "__main__":
    main()
