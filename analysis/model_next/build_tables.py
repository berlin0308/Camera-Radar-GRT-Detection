"""Stage 1 of the failure-mode analysis: per-truth and per-detection tables for one fold and seed (explore/model-next; CPU, dev folds only).

Reads the detections saved by infer_clean_cpu.py (or a weather pickle from detect/rtok_weather.py with --weather COND), applies each head's selected NMS radius,
matches with failure_lib.traced_match (asserted equal to eval/det_score.match_frame), and writes
  $IQ1M_DATA/explore/model-next/tables/<tag>_<fold>_s<seed>_{truths,dets}.pkl   (pandas DataFrames)

  IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 nice -n 19 python analysis/model_next/build_tables.py --fold fifth --seed 0
"""
import argparse
import math
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import failure_lib as FL  # noqa: E402
from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

OUT = DATA / "explore/model-next"


def nearest_candidate(cands: list, g: str, x: float, y: float) -> tuple:
    """Nearest teacher candidate of ANY label to a detection (by centre distance), for the false-positive audit -> (final, source, group, dist, src_cls)."""
    best = None
    for b in cands:
        d = math.hypot(x - b["x"], y - b["y"])
        if best is None or d < best[3]:
            best = (b["final"], b["source"], b["group"], d, b["src_cls"])
    return best if best and best[3] < 2.5 else (None, None, None, float("nan"), None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weather", default=None, help="a condition such as rain_s1: reads results/det_v1/rtok/weather/dets instead of the clean pickle")
    ap.add_argument("--kinds", nargs="+", default=["rtok", "rmap", "rlogits"])
    ap.add_argument("--check", type=int, default=40, help="frames re-checked against det_score.match_frame")
    a = ap.parse_args()
    tag = a.weather or "clean"
    if a.weather:
        P = pickle.load(open(DATA / f"results/det_v1/rtok/weather/dets/{a.weather}_{a.fold}_s{a.seed}.pkl", "rb"))
    else:
        P = pickle.load(open(OUT / f"dets/clean_{a.fold}_s{a.seed}.pkl", "rb"))
    kinds = [k for k in a.kinds if k in P["dets"]]
    keys = list(P["dets"][kinds[0]])
    ctx = FL.Context(a.fold, keys, DATA)
    TR, DT = [], []
    ncheck = 0
    for fi, key in enumerate(keys):
        trace, row = key
        truths, recs = ctx.truth[key], ctx.truth_rec[key]
        cands = ctx.cands.get(key, [])
        ego = ctx.ego_speed(trace, row)
        base = {}
        for ti, (t, b) in enumerate(zip(truths, recs)):
            if t.kind != "counted":
                continue
            xs, ys = ctx.footprint_points(t)
            c1, c5 = ctx.cfar_counts(trace, row, xs, ys) if ctx.pose_valid(trace, row) or True else (np.nan, np.nan)
            base[ti] = dict(fold=a.fold, trace=trace, row=row, ti=ti, group=t.group, x=t.x, y=t.y, range=math.hypot(t.x, t.y), az=S.az_deg(t.x, t.y),
                            l=t.l, w=t.w, yaw=t.yaw, cap=t.cap, source=b["source"], src_cls=b["src_cls"], conf=(b.get("claude") or {}).get("confidence"),
                            rider=(b.get("claude") or {}).get("rider"), e=b["e"], final=b["final"], routing=b["routing"],
                            motion=ctx.motion.get((trace, row, b["source"], b["src_idx"]), "none"), map_max=ctx.map_response(trace, row, xs, ys),
                            cfar1=c1, cfar5=c5, ego_v=ego, in_region=S.in_region(t.x, t.y),
                            crowd=sum(1 for j, u in enumerate(truths) if j != ti and u.group == t.group and math.hypot(u.x - t.x, u.y - t.y) < 2.0),
                            **dict(zip(("wx", "wy"), ctx.world(trace, row, t.x, t.y))), world_ok=ctx.pose_valid(trace, row))
        for kind in kinds:
            raw = P["dets"][kind][key]
            dets = S.nms(raw, P["nms"][kind])
            if ncheck < a.check and fi % max(1, len(keys) // a.check) == 0:
                FL.check_against_match_frame(dets, truths)
                ncheck += 1
            m = FL.traced_match(dets, truths)
            for ti, rec in base.items():
                t = truths[ti]
                cand = [(d[1], d) for d in dets if d[0] == t.group and S.distance(t.group, d[2], d[3], t) < S.radii()[t.group]]
                h = m["truth_hit"].get(ti)
                rec[f"{kind}_hit"] = h is not None
                rec[f"{kind}_score"] = dets[h][1] if h is not None else 0.0
                rec[f"{kind}_cand"] = max((c[0] for c in cand), default=0.0)
                rec[f"{kind}_cand_raw"] = max((d[1] for d in raw if d[0] == t.group and S.distance(t.group, d[2], d[3], t) < S.radii()[t.group]), default=0.0)     # before NMS
                rec[f"{kind}_other_cls"] = max((d[1] for d in dets if d[0] != t.group and S.distance(d[0], d[2], d[3], t, centre_only=True) < S.radii()[d[0]]), default=0.0)
                if h is not None:
                    d = dets[h]
                    r_t, r_d = math.hypot(t.x, t.y), math.hypot(d[2], d[3])
                    az_t, az_d = math.atan2(t.y, t.x), math.atan2(d[3], d[2])
                    rec[f"{kind}_dr"], rec[f"{kind}_dlat"] = r_d - r_t, r_d * (az_d - az_t)
                else:
                    rec[f"{kind}_dr"] = rec[f"{kind}_dlat"] = np.nan
            for r in m["dets"]:
                d = dets[r["i"]]
                rng = math.hypot(d[2], d[3])
                xs = d[2] + np.array([-.3, 0, .3, -.3, 0, .3, -.3, 0, .3])
                ys = d[3] + np.array([-.3, -.3, -.3, 0, 0, 0, .3, .3, .3])
                cf = nearest_candidate(cands, r["g"], d[2], d[3]) if r["out"] in ("fp", "dup", "fp_band") else (None,) * 3 + (np.nan, None)
                DT.append(dict(fold=a.fold, trace=trace, row=row, kind=kind, group=r["g"], score=r["s"], x=d[2], y=d[3], range=rng, out=r["out"],
                               truth=r["t"], near=r["near"], map_disc=ctx.map_response(trace, row, xs, ys) if r["out"] in ("fp", "dup", "fp_band", "tp") else np.nan,
                               cand_final=cf[0], cand_source=cf[1], cand_group=cf[2], cand_dist=cf[3], cand_cls=cf[4]))
        TR.extend(base.values())
        if fi % 500 == 0:
            print(f"{tag} {a.fold} s{a.seed}: {fi}/{len(keys)} frames", flush=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(TR).to_pickle(OUT / f"tables/{tag}_{a.fold}_s{a.seed}_truths.pkl")
    pd.DataFrame(DT).to_pickle(OUT / f"tables/{tag}_{a.fold}_s{a.seed}_dets.pkl")
    print("done", tag, a.fold, a.seed, len(TR), "counted truths", len(DT), "detections", "checked frames", ncheck)


if __name__ == "__main__":
    main()
