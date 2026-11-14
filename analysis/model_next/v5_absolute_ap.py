"""Absolute S0 AP (VRU / vehicle, near and far) of the v5 Phase-1 columns that already have detections on fifth, seed 0. CPU, read-only.

The interim log (scoreboard_v5/logs/interim_fifth.log) holds paired DIFFERENCES only; this script puts the levels beside them, because a +0.06 difference means
something different at AP 0.30 than at AP 0.85. Library use of eval/v5_score.Fold (no edits). Descriptive, interim, one fold, one seed, no CI, no outcome word.

  IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 SCOREBOARD_ROOT=<root>/scoreboard_v5 SCOREBOARD_PROFILE=v31 V5_ROOT=<root>/scoreboard_v5 \
  nice -n 19 python analysis/model_next/v5_absolute_ap.py --out <json>
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from eval import v5_score as V  # noqa: E402

COLS = ["c", "cr_grt", "r_grt", "cr_grt_5", "r_grt_5_mean", "cr_cfar_1", "r_cfar_1", "r_cfar_5", "r_ra"]
FAMS = ("night", "rain", "snow", "smoke", "mud")
ROWS = ["clean"] + [f"{f}_s{k}" for f in FAMS for k in (1, 2, 3, 4)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", default="fifth")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs, labels = V.label_set("det-gt-v1-dev")
    F = V.Fold(a.fold, recs, "det-gt-v1-dev")
    res = {}
    for col in COLS:
        for row in ROWS:
            try:
                if not F.has(col, a.seed, row):
                    continue
                v = {f"{g}_{b}": F.series(col, a.seed, row, "S0", g, b).value() for g in ("vru", "vehicle") for b in ("near", "far")}
            except (SystemExit, FileNotFoundError, KeyError) as e:      # a column or row without detections yet
                print("skip", col, row, str(e)[:80])
                continue
            res[f"{col}|{row}"] = v
            print(col, row, {k: round(x, 3) for k, x in v.items()}, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
