"""Stage 1 (explore/standing-vru): per-truth hit / score tables for the v5 detection columns on a development fold, seed 0. CPU only, dev folds only.

For each (column, row) the v5 detections (eval/v5_score.Fold.frames: det.npz, NMS radius chosen on the column's validation rows) are matched with
analysis/model_next/failure_lib.traced_match (a copy of det_score.match_frame's rules, asserted equal to it) against the S0 truths of det-gt-v1-dev, on the
same test rows and with the same truth indices (`ti`) as explore/model-next's truth tables, so the two can be joined on (trace, row, ti).
Output: $IQ1M_DATA/explore/standing-vru/tables/<fold>_<column>__<row>.pkl = {"T": DataFrame[trace,row,ti,hit,score,cand,cand_raw], "D": DataFrame of detections}.

  source scripts/lib/paths.sh; export IQ1M_DATA=$CAPSTONE_ROOT/data_s4 IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 SCOREBOARD_ROOT=$IQ1M_DATA/scoreboard_v5 SCOREBOARD_PROFILE=v31 V5_ROOT=$IQ1M_DATA/scoreboard_v5
  nice -n 19 python analysis/standing_vru/build_cols.py --fold fifth --cols c cr_grt cr_grt_5 cr_cfar_1 r_grt r_cfar_5 --rows clean night_s4 ...
"""
import argparse
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis/model_next"))

import pandas as pd  # noqa: E402

import failure_lib as FL  # noqa: E402
from eval import det_score as S  # noqa: E402
from eval import v5_score as V  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

OUT = DATA / "explore/standing-vru/tables"
MN = DATA / "explore/model-next/tables"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", required=True)
    ap.add_argument("--cols", nargs="+", required=True)
    ap.add_argument("--rows", nargs="+", required=True)
    a = ap.parse_args()
    from fusion.dev_split import refuse_final
    V.check_config()
    recs, _ = V.label_set("det-gt-v1-dev")
    F = V.Fold(a.fold, recs, "det-gt-v1-dev")
    refuse_final(F.traces)
    T0 = pd.read_pickle(MN / f"clean_{a.fold}_s0_truths.pkl")
    keys = sorted(set(zip(T0.trace, T0.row)))
    truth = F.truth("S0")
    for k, g in T0.groupby(["trace", "row"]):                 # same truths, same order as the model-next tables
        tl = truth[k]
        for r in g.itertuples():
            t = tl[r.ti]
            assert (t.group, t.kind) == (r.group, "counted") and abs(t.x - r.x) < 1e-6 and abs(t.y - r.y) < 1e-6, (k, r.ti)
    OUT.mkdir(parents=True, exist_ok=True)
    rad = S.radii()
    for col in a.cols:
        for row in a.rows:
            path = OUT / f"{a.fold}_{col}__{row}.pkl"
            if path.exists():
                continue
            if not F.has(col, 0, row):
                print("skip (no detections)", col, row, flush=True)
                continue
            t0 = time.time()
            fm = {(t, r): d for t, r, d in F.frames(col, 0, row)}
            raw = {}
            from sbev.det_decode import load_det
            from sbev.forward_v5 import det_path
            for t in F.traces:
                for r, ds in load_det(det_path(col, 0, row, t)).items():
                    raw[(t, r)] = ds
            TR, DT = [], []
            for key in keys:
                dets, truths = fm[key], truth[key]
                m = FL.traced_match(dets, truths)
                for r in T0[(T0.trace == key[0]) & (T0.row == key[1])].itertuples():
                    t = truths[r.ti]
                    h = m["truth_hit"].get(r.ti)
                    near = [d[1] for d in dets if d[0] == t.group and S.distance(t.group, d[2], d[3], t) < rad[t.group]]
                    nraw = [d[1] for d in raw[key] if d[0] == t.group and S.distance(t.group, d[2], d[3], t) < rad[t.group]]
                    TR.append(dict(trace=key[0], row=key[1], ti=r.ti, hit=h is not None, score=dets[h][1] if h is not None else 0.0,
                                   cand=max(near, default=0.0), cand_raw=max(nraw, default=0.0)))
                for rec in m["dets"]:
                    d = dets[rec["i"]]
                    DT.append(dict(trace=key[0], row=key[1], group=rec["g"], score=rec["s"], x=d[2], y=d[3], range=math.hypot(d[2], d[3]),
                                   out=rec["out"], truth=rec["t"]))
            pd.to_pickle({"T": pd.DataFrame(TR), "D": pd.DataFrame(DT), "nms": F.nms(col, 0)}, path)
            print(f"{a.fold} {col} {row}: {len(keys)} frames, {len(TR)} truths, {len(DT)} dets in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
