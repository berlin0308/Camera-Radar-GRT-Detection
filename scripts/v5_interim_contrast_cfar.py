"""v5 interim regime contrast (docs/designs/v5-detection-first.md 17.2) with every Phase 1a/1b fusion column that has detections, seed 0, one fold: the
interim table of docs/results/v5-interim-fifth-s0.md extended to C+R-CFAR and C+R-CFAR-1, VRU and vehicle near. Interim: one fold, one seed, descriptive.

Per row and class: AP of every column present, then for each fusion column F: F - C and F - max(C, R_F) (max per bootstrap resample, as D3), R_F = its
front end's radar-only head (C+R-GRT: R-GRT; C+R-GRT-5: R-GRT-5 mean; C+R-CFAR: R-CFAR-5; C+R-CFAR-1: R-CFAR-1); and C+R-GRT - C+R-CFAR (D2's quantity:
which front end is ahead). Row mapping as the interim table: C on `_rc` rows reads the full row, the radar-only heads read `clean` there; on camera_absent
the contrast is against R_F clean, on radar_absent against C clean. eval/v5_score.py's Fold (det-v1 matching, per-column NMS on validation, paired 10 s
block bootstrap, S0-S3). CPU only.

  python scripts/v5_interim_contrast_cfar.py --out $V5_ROOT/results/interim/contrast_fifth_s0_cfar.json [--rows clean night_s4]
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402

from eval import det_score as S  # noqa: E402
from eval import v5_score as V  # noqa: E402
from v5x_tok_contrast import rows_in_order  # noqa: E402

FUSION = {"cr_grt": "r_grt", "cr_grt_5": "r_grt_5_mean", "cr_cfar": "r_cfar_5", "cr_cfar_1": "r_cfar_1"}
NAMES = {"c": "C", "cr_grt": "C+R-GRT", "cr_grt_5": "C+R-GRT-5", "cr_cfar": "C+R-CFAR", "cr_cfar_1": "C+R-CFAR-1", "r_grt": "R-GRT",
         "r_grt_5_mean": "R-GRT-5", "r_cfar_5": "R-CFAR-5", "r_cfar_1": "R-CFAR-1"}
GROUPS = ("vru", "vehicle")


def c_row(row):
    return None if row == "camera_absent" else "clean" if row == "radar_absent" else row[:-3] if row.endswith("_rc") else row


def r_row(row):
    return None if row == "radar_absent" else "clean" if row == "camera_absent" or row.endswith("_rc") else row


def diff(a, b, W, other=None):
    out = {}
    for sc in a:
        if other is None:
            d = np.array([a[sc].value(w) - b[sc].value(w) for w in W])
            bp = b[sc].value()
        else:
            d = np.array([a[sc].value(w) - max(b[sc].value(w), other[sc].value(w)) for w in W])
            bp = max(b[sc].value(), other[sc].value())
        lo, hi = S.ci(d)
        out[sc] = {"diff": a[sc].value() - bp, "ci": [lo, hi]}
    return out


def cell(v):
    if v is None:
        return "-"
    pts = [v[sc]["diff"] for sc in V.SCORINGS]
    return f"{v['S0']['diff']:+.3f} [{v['S0']['ci'][0]:+.3f}, {v['S0']['ci'][1]:+.3f}] ({min(pts):+.3f}..{max(pts):+.3f})"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", default="fifth")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--version", default="det-gt-v1-dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", nargs="*", help="only these rows (a quick check); default all 39")
    a = ap.parse_args()
    from fusion.dev_split import refuse_final
    c = V.constants()
    recs, labels = V.label_set(a.version)
    F = V.Fold(a.fold, recs, a.version)
    refuse_final(list(F.traces))
    fus = [f for f in FUSION if F.has(f, a.seed, "clean")]
    heads = [FUSION[f] for f in fus if F.has(FUSION[f], a.seed, "clean")]
    rows = [(k, r) for k, r in rows_in_order() if not a.rows or r in a.rows]
    d = {"label": "interim: one fold, one seed, descriptive", "fold": a.fold, "seed": a.seed, "provenance": V.provenance(labels, c), "fusion": fus, "heads": heads,
         "missing": [f for f in FUSION if f not in fus], "prior_ap_s0": {g: F.prior_ap(g) for g in GROUPS}, "rows": {g: {} for g in GROUPS}}
    for g in GROUPS:
        for regime, row in rows:
            ser = lambda col, r: {sc: F.series(col, a.seed, r, sc, group=g) for sc in V.SCORINGS} if r else None   # noqa: E731
            Cs = ser("c", c_row(row))
            rec = {"regime": regime, "ap": {}, "diff": {}}
            if Cs:
                rec["ap"]["c"] = Cs["S0"].value()
            for f in fus:
                A = ser(f, row)
                rec["ap"][f] = A["S0"].value()
                Rs = ser(FUSION[f], r_row(row)) if FUSION[f] in heads else None
                if Rs:
                    rec["ap"][FUSION[f]] = Rs["S0"].value()
                rec["diff"][f"{f}-c"] = diff(A, Cs, F.W) if Cs else None
                rec["diff"][f"{f}-best"] = diff(A, Cs, F.W, Rs) if Cs and Rs else diff(A, Rs, F.W) if Rs else None
            if "cr_grt" in fus and "cr_cfar" in fus:
                rec["diff"]["cr_grt-cr_cfar"] = diff(ser("cr_grt", row), ser("cr_cfar", row), F.W)
            d["rows"][g][row] = rec
            print(g, row, {k: round(v["S0"]["diff"], 3) for k, v in rec["diff"].items() if v}, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(d, indent=1, default=float))
    cols = ["c"] + fus + heads
    md = [f"**{d['label']}.** Fold {a.fold}, seed {a.seed}, near, labels {labels['version']}. Contrast cells: S0 point [S0 95 % CI] (range of S0-S3 points). "
          "\"best\" = max(C, R_F) per resample (on camera_absent: R_F; on radar_absent: C)." + (f" Not present: {', '.join(NAMES[x] for x in d['missing'])}." if d["missing"] else "")]
    keys = [k for f in fus for k in (f"{f}-c", f"{f}-best")] + (["cr_grt-cr_cfar"] if "cr_grt" in fus and "cr_cfar" in fus else [])
    for g in GROUPS:
        md += ["", f"### {g} near (prior AP {d['prior_ap_s0'][g]:.3f})", "",
               "| Regime | Row | " + " | ".join(f"AP {NAMES[x]}" for x in cols) + " | " + " | ".join(keys) + " |", "|" + "---|" * (2 + len(cols) + len(keys))]
        for regime, row in rows:
            r = d["rows"][g][row]
            md.append(f"| {regime} | {row} | " + " | ".join(f"{r['ap'][x]:.3f}" if x in r["ap"] else "-" for x in cols) + " | "
                      + " | ".join(cell(r["diff"].get(k)) for k in keys) + " |")
    Path(a.out).with_suffix(".md").write_text("\n".join(md) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
