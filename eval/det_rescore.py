"""det-v1 re-scoring of stored detection boxes (docs/designs/detection-protocol.md §6.1). CPU only, no model.

  a0  The stored Protocol v3 item 11 heads (results/det3d/head_<method>_<fold>_s<seed>/raw) against the EXISTING OpenBox
      teacher: once with the legacy rule (centre radii 1 / 2 m, no region filter: must reproduce the stored AP) and once
      with det-v1 matching (vehicle footprint 2.5 m, region and edge band), per bucket. No label set needed.

  python eval/det_rescore.py a0 --jobs 8
"""
import argparse
import json
import os
import sys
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
    from scoreboard.defs import dev_only
    return dev_only(traces)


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["a0"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    {"a0": cmd_a0}[a.cmd](a)


if __name__ == "__main__":
    main()
