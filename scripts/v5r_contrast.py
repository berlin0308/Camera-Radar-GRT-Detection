"""v5 robust training report (docs/designs/v5-robust-train.md sections 0 and 6): C+L_r and C+L+R-GRT_r (option C) beside the clean-trained C+L and C+L+R-GRT,
VRU and vehicle near, fold fifth, seed 0. Interim: one fold, one seed, robust-trained. CPU only.

eval/v5_score.py's Fold, as scripts/v5x_lidar_contrast.py: det-v1 matching, NMS radius per column chosen on validation, the paired 10 s block bootstrap,
S0-S3, v5's cell rule (eval.v5_score.compare: margin 0.05 and its sensitivities 0.025 / 0.10, the statement only if S0-S3 agree, the skill guard).
  1. robust - clean, same column (c_l_v5r - c_l, cl_r_grt_v5r - cl_r_grt): lower bound >= margin "robust training helps"; upper bound < margin "no gain at the
     margin"; else "unresolved"; "no skill". Words on the claim rows; clean and night are reference only (the cost of robust training there).
  2. cl_r_grt_v5r - c_l_v5r: the clean-trained contrast's words ("radar needed", "C+L good enough", ...) on held-out rows only; seen rows carry no words.
  3. descriptive: (C+L+R_r - C+L_r) - (C+L+R - C+L) per row, S0 point and 95 % interval over the same bootstrap weights; no words.

  python scripts/v5r_contrast.py --out $V5_ROOT/v5r/results/v5r_fifth_s0.json
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from eval import v5_score as V  # noqa: E402

GROUPS = ("vru", "vehicle")
FAM = ("rain", "snow", "smoke", "mud")
NAMES = {"c_l": "C+L", "cl_r_grt": "C+L+R-GRT", "c_l_v5r": "C+L_r", "cl_r_grt_v5r": "C+L+R-GRT_r"}
ROBUST = {"c_l_v5r": "c_l", "cl_r_grt_v5r": "cl_r_grt"}
W1 = {"grt_needed": "robust training helps", "good_enough": "no gain at the margin", "unresolved": "unresolved", "no_skill": "no skill"}
W2 = {"grt_needed": "radar needed", "good_enough": "C+L good enough", "unresolved": "unresolved", "no_skill": "no skill"}


def row_class(row: str) -> str:
    """Section 0's classes under option C."""
    if row in ("clean",) or row.startswith("night_"):
        return "reference only (rule 1)"
    if row.endswith("_rc"):
        return "descriptive (radar clean)"
    if row == "full_dropout":
        return "seen"
    if row in ("sector30", "sector60"):
        return "held out, near family"
    fam, lvl = row.rsplit("_s", 1)
    if fam in ("rain", "snow"):
        return "seen" if int(lvl) <= 2 else "held out, severity"
    return {"smoke": "held out, near family", "mud": "held out, far family"}[fam]


def rows_in_order() -> list:
    return ([f"{f}_s{k}" for f in FAM for k in (1, 2, 3, 4)] + ["full_dropout", "sector30", "sector60"]
            + [f"{f}_s{k}_rc" for f in FAM for k in (1, 2, 3, 4)] + ["clean"] + [f"night_s{k}" for k in (1, 2, 3, 4)])


def claim_row(row: str) -> bool:
    return row_class(row) not in ("reference only (rule 1)", "descriptive (radar clean)")


def did(F, row: str, seed: int, group: str) -> dict:
    s = {c: F.series(c, seed, row, "S0", group=group) for c in NAMES}
    d = np.array([(s["cl_r_grt_v5r"].value(w) - s["c_l_v5r"].value(w)) - (s["cl_r_grt"].value(w) - s["c_l"].value(w)) for w in F.W])
    point = (s["cl_r_grt_v5r"].value() - s["c_l_v5r"].value()) - (s["cl_r_grt"].value() - s["c_l"].value())
    lo, hi = V.S.ci(d)
    return {"did": point, "ci": [lo, hi]}


def fmt(cell: dict) -> str:
    sc = cell["scorings"]
    pts = [sc[s]["diff"] for s in V.SCORINGS]
    return f"{sc['S0']['diff']:+.3f} [{sc['S0']['ci'][0]:+.3f}, {sc['S0']['ci'][1]:+.3f}] ({min(pts):+.3f}..{max(pts):+.3f})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
    for col in NAMES:
        if not F.has(col, a.seed, "clean"):
            raise SystemExit(f"{col}: no detections")
    d = {"label": "interim: one fold, one seed, robust-trained (v5r option C)", "fold": a.fold, "seed": a.seed, "provenance": V.provenance(labels, c),
         "n_blocks": F.nb, "nms": {col: F.nms(col, a.seed) for col in NAMES}, "prior_ap_s0": {g: F.prior_ap(g) for g in GROUPS}, "rows": {g: {} for g in GROUPS}}
    for g in GROUPS:
        for row in rows_in_order():
            kind = row_class(row)
            ap_ = {col: F.series(col, a.seed, row, "S0", group=g).value() for col in NAMES}
            r = {"class": kind, "ap": ap_, "robust_minus_clean": {}, "did": did(F, row, a.seed, g)}
            for rob, base in ROBUST.items():
                cell = F.cell((rob, a.seed), (base, a.seed), [row], c, group=g)
                r["robust_minus_clean"][rob] = {"cell": cell, "words": W1[cell["primary"]["statement"]] if claim_row(row) else kind}
            cell = F.cell(("cl_r_grt_v5r", a.seed), ("c_l_v5r", a.seed), [row], c, group=g)
            r["radar"] = {"cell": cell, "words": W2[cell["primary"]["statement"]] if kind.startswith("held out") else kind}
            d["rows"][g][row] = r
            print(g, row, kind, "| radar", fmt(cell), r["radar"]["words"], "| DiD", f"{r['did']['did']:+.3f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(d, indent=1, default=float))
    md = [f"**Interim: one fold, one seed, robust-trained (v5r option C).** Fold {a.fold}, seed {a.seed}, near. S0 point [S0 95 % CI] (range of S0-S3 "
          "points); words at margin 0.05 when S0-S3 agree. Radar words on held-out rows only; clean and night are reference only (rule 1)."]
    for g in GROUPS:
        md += ["", f"### {g} near: C+L+R-GRT_r - C+L_r (prior {d['prior_ap_s0'][g]:.3f})", "",
               "| Class | Row | AP C+L_r | AP C+L+R-GRT_r | C+L+R-GRT_r - C+L_r | Words | AP C+L | AP C+L+R-GRT | DiD (r - clean) [95 %] |", "|" + "---|" * 9]
        for row in rows_in_order():
            r = d["rows"][g][row]
            md.append(f"| {r['class']} | {row} | {r['ap']['c_l_v5r']:.3f} | {r['ap']['cl_r_grt_v5r']:.3f} | {fmt(r['radar']['cell'])} | {r['radar']['words']} | "
                      f"{r['ap']['c_l']:.3f} | {r['ap']['cl_r_grt']:.3f} | {r['did']['did']:+.3f} [{r['did']['ci'][0]:+.3f}, {r['did']['ci'][1]:+.3f}] |")
        md += ["", f"### {g} near: robust - clean, same column", "", "| Class | Row | C+L_r - C+L | Words | C+L+R-GRT_r - C+L+R-GRT | Words |", "|" + "---|" * 6]
        for row in rows_in_order():
            r = d["rows"][g][row]["robust_minus_clean"]
            md.append(f"| {d['rows'][g][row]['class']} | {row} | {fmt(r['c_l_v5r']['cell'])} | {r['c_l_v5r']['words']} | {fmt(r['cl_r_grt_v5r']['cell'])} | "
                      f"{r['cl_r_grt_v5r']['words']} |")
    Path(a.out).with_suffix(".md").write_text("\n".join(md) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
