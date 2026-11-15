"""v5 extra 1 report (docs/designs/v5-extra-rtok.md section 4): C+R-tok against C+R-GRT, C+R-CFAR, C+R-CFAR-1 and C, VRU and vehicle near, on one fold and seed.

Interim: one fold, one seed, descriptive. No outcome word. eval/v5_score.py's Fold (det-v1 matching, per-column NMS radius chosen on its validation rows,
paired 10 s block bootstrap under one set of weights, scorings S0-S3), labels det-gt-v1-dev. Per row and class: AP of every column present, and
  cr_tok - cr_grt, cr_tok - cr_cfar, cr_tok - cr_cfar_1, cr_tok - c
as S0 point [S0 95 % CI] (range of the S0-S3 points). A column without detections on the fold (C+R-CFAR before it is forwarded) is left out and named.
C on `<family>_s<k>_rc` reads `<family>_s<k>` (C reads no radar), on radar_absent C clean; C has no camera_absent row.
CPU only: nice -n 19, 8 threads.

  python scripts/v5x_tok_contrast.py --fold fifth --seed 0 --out $V5_ROOT/v5x/results/cr_tok_fifth_s0.json
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from eval import det_score as S  # noqa: E402
from eval import v5_score as V  # noqa: E402

COLUMNS = ("c", "cr_grt", "cr_tok", "cr_cfar_1", "cr_cfar")
OTHERS = ("cr_grt", "cr_cfar", "cr_cfar_1", "c")
GROUPS = ("vru", "vehicle")
LABEL = "interim: one fold, one seed, descriptive"
NAMES = {"c": "C", "cr_grt": "C+R-GRT", "cr_tok": "C+R-tok", "cr_cfar_1": "C+R-CFAR-1", "cr_cfar": "C+R-CFAR"}


def rows_in_order() -> list:
    """[(regime, row)]: the interim table's 39 rows."""
    w = ("rain", "snow", "smoke", "mud")
    return ([("clean", "clean")] + [("camera degraded, radar clean", r) for r in [f"night_s{k}" for k in (1, 2, 3, 4)] + [f"{f}_s{k}_rc" for f in w for k in (1, 2, 3, 4)]]
            + [("camera and radar degraded", f"{f}_s{k}") for f in w for k in (1, 2, 3, 4)] + [("one sensor absent", r) for r in ("camera_absent", "radar_absent")])


def row_for(col: str, row: str) -> str | None:
    """The det row a column is read on for a table row (C reads no radar)."""
    if col != "c":
        return row
    if row == "camera_absent":
        return None
    if row == "radar_absent":
        return "clean"
    return row[:-3] if row.endswith("_rc") else row


def diff(a: dict, b: dict, W: np.ndarray) -> dict:
    out = {}
    for sc in a:
        d = np.array([a[sc].value(w) - b[sc].value(w) for w in W])
        lo, hi = S.ci(d)
        out[sc] = {"diff": a[sc].value() - b[sc].value(), "ci": [lo, hi], "a": a[sc].value(), "b": b[sc].value()}
    return out


def cell(v: dict | None) -> str:
    if v is None:
        return "-"
    pts = [v[sc]["diff"] for sc in V.SCORINGS]
    s0 = v["S0"]
    return f"{s0['diff']:+.3f} [{s0['ci'][0]:+.3f}, {s0['ci'][1]:+.3f}] ({min(pts):+.3f}..{max(pts):+.3f})"


def render(d: dict) -> str:
    cols = d["columns"]
    out = [f"**{d['label']}.** Fold {d['fold']}, seed {d['seed']}, near, labels {d['provenance']['labels']['version']}; {d['n_blocks']} blocks of 10 s, "
           f"{d['resamples']} resamples. Contrasts: S0 point [S0 95 % CI] (range of the S0-S3 points). `*` = every column of the row is below the skill floor "
           "(prior + 0.05)." + (f" Not scored (no detections on the fold): {', '.join(NAMES[c] for c in d['missing'])}." if d["missing"] else "")]
    for g in GROUPS:
        floor = d["prior_ap_s0"][g] + V.CLAIMS["skill_guard_ap_above_prior"]
        others = [o for o in OTHERS if o in cols]
        out += ["", f"### {g.upper() if g == 'vru' else g.capitalize()} near (prior AP {d['prior_ap_s0'][g]:.3f}, skill floor {floor:.3f})", "",
                "| Regime | Row | " + " | ".join(f"AP {NAMES[c]}" for c in cols) + " | " + " | ".join(f"C+R-tok - {NAMES[o]}" for o in others) + " |",
                "|" + "---|" * (2 + len(cols) + len(others))]
        for regime, row in rows_in_order():
            rec = d["rows"][g][row]
            aps = [rec["ap"].get(c) for c in cols]
            star = " *" if max(a for a in aps if a is not None) < floor else ""
            out.append(f"| {regime} | {row}{star} | " + " | ".join("-" if a is None else f"{a:.3f}" for a in aps) + " | "
                       + " | ".join(cell(rec["diff"].get(o)) for o in others) + " |")
    out += ["", "C on `_rc` rows is C on the full row (C reads no radar); on radar_absent it is C clean; C has no camera_absent row."]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", default="fifth")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--version", default="det-gt-v1-dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--render", action="store_true", help="only write the markdown of an existing --out JSON")
    a = ap.parse_args()
    out_md = Path(a.out).with_suffix(".md")
    if a.render:
        out_md.write_text(render(json.loads(Path(a.out).read_text())) + "\n")
        print(out_md.read_text())
        return
    from fusion.dev_split import refuse_final
    c = V.constants()
    recs, labels = V.label_set(a.version)
    F = V.Fold(a.fold, recs, a.version)
    refuse_final(list(F.traces))
    cols = [col for col in COLUMNS if F.has(col, a.seed, "clean")]
    if "cr_tok" not in cols:
        raise SystemExit("cr_tok has no detections on this fold")
    d = {"label": LABEL, "fold": a.fold, "seed": a.seed, "bucket": "near", "provenance": V.provenance(labels, c), "n_blocks": F.nb,
         "resamples": int(F.W.shape[0]), "columns": cols, "missing": [col for col in COLUMNS if col not in cols],
         "prior_ap_s0": {g: F.prior_ap(g) for g in GROUPS}, "nms": {col: F.nms(col, a.seed) for col in cols}, "rows": {g: {} for g in GROUPS}}
    for g in GROUPS:
        for regime, row in rows_in_order():
            ser = {}
            for col in cols:
                r = row_for(col, row)
                if r is not None:
                    ser[col] = {sc: F.series(col, a.seed, r, sc, group=g) for sc in V.SCORINGS}
            d["rows"][g][row] = {"regime": regime, "ap": {col: s["S0"].value() for col, s in ser.items()},
                                 "ap_by_scoring": {col: {sc: x.value() for sc, x in s.items()} for col, s in ser.items()},
                                 "diff": {o: diff(ser["cr_tok"], ser[o], F.W) for o in OTHERS if o in ser}}
            print(g, row, {o: round(v["S0"]["diff"], 3) for o, v in d["rows"][g][row]["diff"].items()}, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(d, indent=1, default=float))
    out_md.write_text(render(d) + "\n")
    print("wrote", a.out, "and", out_md)


if __name__ == "__main__":
    main()
