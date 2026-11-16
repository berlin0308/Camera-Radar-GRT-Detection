"""v5 extra 2 report (docs/designs/v5-extra-lidar.md section 4): C+L+R against C+L, VRU and vehicle near, fold fifth, one seed.

Interim: one fold, one seed. eval/v5_score.py's Fold (det-v1 matching, per-column NMS radius chosen on validation, paired 10 s block bootstrap, S0-S3).
Primary: AP(C+L+R) - AP(C+L) per row, with v5's cell rule (eval.v5_score.compare: margin 0.05 and its sensitivities, the statement only if S0-S3 agree,
the skill guard), worded for this pair: lower bound >= margin -> "radar needed"; upper bound < margin -> "C+L good enough"; else "unresolved"; "no skill".
Rows (rule 1, LiDAR oracle): claim rows are the LiDAR-degraded rows (rain, snow, smoke, mud S1-S4; full_dropout; sector30, sector60); their radar-clean
variants are descriptive; clean and night S1-S4 are reference only (the GT is LiDAR). Beside the primary: AP of C, C+R-GRT, C+R-tok where they exist
(C and C+R-* on full_dropout / sector rows read their clean row, whose inputs those rows do not change). CPU only.

  python scripts/v5x_lidar_contrast.py --clr cl_r_tok --out $V5_ROOT/v5x/results/cl_fifth_s0.json
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval import v5_score as V  # noqa: E402

GROUPS = ("vru", "vehicle")
FAM = ("rain", "snow", "smoke", "mud")
WORDS = {"grt_needed": "radar needed", "good_enough": "C+L good enough", "unresolved": "unresolved", "no_skill": "no skill"}
NAMES = {"c": "C", "cr_grt": "C+R-GRT", "cr_tok": "C+R-tok", "c_l": "C+L", "cl_r_grt": "C+L+R-GRT", "cl_r_tok": "C+L+R-tok"}


def rows_in_order() -> list:
    return ([("claim (LiDAR degraded)", f"{f}_s{k}") for f in FAM for k in (1, 2, 3, 4)] + [("claim (LiDAR degraded)", r) for r in ("full_dropout", "sector30", "sector60")]
            + [("descriptive (LiDAR degraded, radar clean)", f"{f}_s{k}_rc") for f in FAM for k in (1, 2, 3, 4)]
            + [("reference only (rule 1)", r) for r in ["clean"] + [f"night_s{k}" for k in (1, 2, 3, 4)]])


def row_for(col: str, row: str) -> str | None:
    """Det row of a column for a table row: the L columns have every row; C and C+R-* read no LiDAR."""
    if col in ("c_l", "cl_r_grt", "cl_r_tok"):
        return row
    if row in ("full_dropout", "sector30", "sector60"):
        return "clean"
    if col == "c" and row.endswith("_rc"):
        return row[:-3]
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clr", required=True, choices=["cl_r_grt", "cl_r_tok"], help="the C+L+R column trained (front-end rule, docs/designs/v5-extra-lidar.md 2.3)")
    ap.add_argument("--fold", default="fifth")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--version", default="det-gt-v1-dev")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from fusion.dev_split import refuse_final
    c = V.constants()
    recs, labels = V.label_set(a.version)
    F = V.Fold(a.fold, recs, a.version)
    refuse_final(list(F.traces))
    refs = [col for col in ("c", "cr_grt", "cr_tok") if F.has(col, a.seed, "clean")]
    d = {"label": "interim: one fold, one seed", "fold": a.fold, "seed": a.seed, "clr": a.clr, "provenance": V.provenance(labels, c), "n_blocks": F.nb,
         "reference_columns": refs, "prior_ap_s0": {g: F.prior_ap(g) for g in GROUPS}, "rows": {g: {} for g in GROUPS}}
    for g in GROUPS:
        for kind, row in rows_in_order():
            cell = F.cell((a.clr, a.seed), ("c_l", a.seed), [row], c, group=g)
            ap_ = {col: F.series(col, a.seed, row_for(col, row), "S0", group=g).value() for col in ["c_l", a.clr] + refs}
            d["rows"][g][row] = {"kind": kind, "ap": ap_, "cell": cell, "words": WORDS[cell["primary"]["statement"]]}
            s0 = cell["scorings"]["S0"]
            print(g, row, f"{s0['diff']:+.3f} [{s0['ci'][0]:+.3f}, {s0['ci'][1]:+.3f}]", d["rows"][g][row]["words"], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(d, indent=1, default=float))
    md = [f"**Interim: one fold, one seed.** Fold {a.fold}, seed {a.seed}, near, {NAMES[a.clr]} - C+L. S0 point [S0 95 % CI] (range of S0-S3 points); words at "
          "margin 0.05 when S0-S3 agree. Clean and night are reference only (rule 1)."]
    for g in GROUPS:
        md += ["", f"### {g} near (prior {d['prior_ap_s0'][g]:.3f})", "",
               "| Kind | Row | " + " | ".join(f"AP {NAMES[x]}" for x in ["c_l", a.clr] + refs) + f" | {NAMES[a.clr]} - C+L | Words |", "|" + "---|" * (5 + len(refs))]
        for kind, row in rows_in_order():
            r = d["rows"][g][row]
            sc = r["cell"]["scorings"]
            pts = [sc[s]["diff"] for s in V.SCORINGS]
            md.append(f"| {kind} | {row} | " + " | ".join(f"{r['ap'][x]:.3f}" for x in ["c_l", a.clr] + refs)
                      + f" | {sc['S0']['diff']:+.3f} [{sc['S0']['ci'][0]:+.3f}, {sc['S0']['ci'][1]:+.3f}] ({min(pts):+.3f}..{max(pts):+.3f}) | {r['words']} |")
    Path(a.out).with_suffix(".md").write_text("\n".join(md) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
