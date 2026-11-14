"""R-tok / R-map under the v5 weather rows already inferred by the weather run: AP and recall by motion label (seed 0, three dev folds pooled, descriptive).

Reads the tables of build_tables.py --weather COND. The operating point is each head's own 0.1 false positives per frame on that condition's rows
(NOT the clean threshold: the weather protocol fixes the clean one, this table asks a different question: what is left once the head is re-thresholded).
The registered weather scoring is detect/rtok_weather.py's; this table is a stratified descriptive companion and decides nothing.

  IQ1M_DATA=<root>/data_s4 python analysis/model_next/weather_strata.py --conds clean rain_s1 rain_s3 snow_s2 --out <dir>
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import report as R  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, hdr = [], ["condition", "head", "VRU AP 0-10 m", "VRU recall@op", "VRU moving recall", "VRU stopped recall", "vehicle AP 0-10 m", "vehicle recall@op", "FP/frame VRU at clean-thr"]
    clean_thr = None
    for c in a.conds:
        T, D = R.load(c)
        nfr = {f: int(D[D.fold == f].groupby(["trace", "row"]).ngroups) for f in T.fold.unique()}
        thr = R.op_thresholds(D, nfr)
        if c == "clean":
            clean_thr = thr
        T = R.status_cols(T, thr)
        for k in ("rtok", "rmap"):
            if f"{k}_hit" not in T or R.sub(T, k).empty:
                continue
            t = R.sub(T, k)
            v = t[(t.group == "vru") & t.in_region & (t.range < 10)]
            h = t[(t.group == "vehicle") & t.in_region & (t.range < 10)]
            fpf = ""
            if clean_thr and (k, "vru") in clean_thr and c != "clean":
                d = D[(D.kind == k) & (D.group == "vru") & D.out.isin(["fp", "dup"]) & (D.score >= clean_thr[(k, "vru")])]
                fpf = f"{len(d) / sum(nfr.values()):.2f}"
            rows.append([c, R.NAME[k], f"{R.ap_entries(T, D, k, 'vru', 0, 10):.2f}", R.short(R.rate_ci(v, f"{k}_tp")),
                         R.short(R.rate_ci(v[v.motion == "moving"], f"{k}_tp")), R.short(R.rate_ci(v[v.motion == "stopped"], f"{k}_tp")),
                         f"{R.ap_entries(T, D, k, 'vehicle', 0, 10):.2f}", R.short(R.rate_ci(h, f"{k}_tp")), fpf])
    txt = "\n".join(R.md(rows, hdr))
    Path(a.out).joinpath("tables_weather.md").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
