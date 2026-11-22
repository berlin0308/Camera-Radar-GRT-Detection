"""EXPLORATORY, not pre-registered: is the finetune's gain specific to degraded radar? (docs/explore/cr-grt-robust-ft.md)

  python -m explore.robust_ft.gap        -> $IQ1M_DATA/explore/cr-grt-robust-ft/results/radar_cost_fifth_s0.json
Radar cost of a column on a row = AP(row) - AP(row_rc): the same frames with the same camera degradation, radar degraded vs clean.
For C+R-GRT, its finetune and C+R-CFAR, and the change of the cost (finetune minus clean-trained C+R-GRT), each with the paired 10 s
block bootstrap of eval/v5_score.py (the same resample weights as every other cell). VRU near, S0. Descriptive; no reading rule.
"""
import json

import numpy as np

from explore.robust_ft.cr_grt_ft import BASE, COLUMN, FOLD, SEED, exp_root, route_det_paths

ROWS = ("rain_s3", "rain_s4", "snow_s3", "snow_s4", "mud_s3", "smoke_s3")


def main() -> None:
    from eval import v5_score as V
    from eval import det_score as S
    route_det_paths()
    recs, _ = V.label_set("det-gt-v1-dev")
    F = V.Fold(FOLD, recs, "det-gt-v1-dev")
    sc = V.SCORINGS[0]
    out = {"label": "EXPLORATORY, not pre-registered: radar cost AP(row) - AP(row_rc), fifth s0, VRU near, S0", "rows": {}}
    for row in ROWS:
        ser = {(col, r): F.series(col, SEED, r, sc) for col in (BASE, COLUMN, "cr_cfar") for r in (row, row + "_rc")}
        cost = lambda col, w=None: ser[(col, row)].value(w) - ser[(col, row + "_rc")].value(w)  # noqa: E731
        rec = {}
        for col in (BASE, COLUMN, "cr_cfar"):
            lo, hi = S.ci(np.array([cost(col, w) for w in F.W]))
            rec[col] = {"cost": cost(col), "ci": [lo, hi]}
        d = np.array([cost(COLUMN, w) - cost(BASE, w) for w in F.W])
        lo, hi = S.ci(d)
        rec["change"] = {"diff": cost(COLUMN) - cost(BASE), "ci": [lo, hi]}
        out["rows"][row] = rec
        print(row, {k: (round(v["cost"], 3) if "cost" in v else round(v["diff"], 3), [round(x, 3) for x in v["ci"]]) for k, v in rec.items()}, flush=True)
    p = exp_root() / "results" / "radar_cost_fifth_s0.json"
    p.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", p)


if __name__ == "__main__":
    main()
