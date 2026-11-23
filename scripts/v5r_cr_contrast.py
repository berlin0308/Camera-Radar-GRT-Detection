"""The robust C+R pair's report (docs/designs/v5-robust-train.md section 0a, the reading rule): cr_grt_v5r and cr_cfar_v5r beside the clean-trained
cr_grt and cr_cfar, fold fifth, seed 0, VRU near (the rule) and vehicle near (secondary). Interim, exploratory (v5 section 17.5): one fold, one seed. CPU only.

eval/v5_score.py's Fold (det-gt-v1-dev, NMS radius per column on val_clean, the paired 10 s block bootstrap, S0-S3) and its cell rule (compare: margin 0.05,
sensitivities 0.025 / 0.10, a statement only if S0-S3 agree, the skill guard).
  (a) cr_grt_v5r - cr_cfar_v5r on every row: "GRT needed" / "CFAR good enough" / "unresolved" / "no skill"; beside it cr_grt - cr_cfar; the S1-S4 family
      means (D2's form, not a D2 verdict)
  (b) radar cost AP(row) - AP(row_rc) per column on rain / snow / smoke / mud S1-S4, S0 point and 95 % interval; its change robust - clean-trained per radar
      type; GRT's cost minus CFAR's within each pair. Descriptive
  (c) robust - clean-trained per column on every row: "robust training helps" / "no gain at the margin" / "unresolved" / "no skill"; and the D3-form statement
      "robust training costs AP" (upper bound < -m under every scoring) / "no loss at the margin" (lower bound >= -m under every scoring) / "unresolved"
  (d) row classes; held-out families (rain, snow S3-S4: both rows; smoke, mud S1-S4: >= 3 of 4) and the four readings of the outcome table

  python scripts/v5r_cr_contrast.py --out $V5_ROOT/v5r/cr/results/v5r_cr_fifth_s0.json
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
COLS = ("cr_grt_v5r", "cr_cfar_v5r", "cr_grt", "cr_cfar")
NAMES = {"cr_grt_v5r": "C+R-GRT_r", "cr_cfar_v5r": "C+R-CFAR_r", "cr_grt": "C+R-GRT", "cr_cfar": "C+R-CFAR"}
ROBUST = {"cr_grt_v5r": "cr_grt", "cr_cfar_v5r": "cr_cfar"}
WA = {"grt_needed": "GRT needed", "good_enough": "CFAR good enough", "unresolved": "unresolved", "no_skill": "no skill"}
WC = {"grt_needed": "robust training helps", "good_enough": "no gain at the margin", "unresolved": "unresolved", "no_skill": "no skill"}
LABEL = "interim, exploratory: one fold, one seed, robust-trained (v5r option C, C+R)"


def held_out(fam: str) -> list:
    return [f"{fam}_s{k}" for k in ((3, 4) if fam in ("rain", "snow") else (1, 2, 3, 4))]


def row_class(row: str) -> str:
    if row.endswith("_rc"):
        return row_class(row[:-3]) + " (radar clean)"
    if row == "clean" or row.startswith("night_"):
        return "not trained, reference"
    if row in ("camera_absent", "radar_absent"):
        return "seen"
    fam, lvl = row.rsplit("_s", 1)
    if fam in ("rain", "snow"):
        return "seen" if int(lvl) <= 2 else "held out, severity"
    return {"smoke": "held out, near family (weak)", "mud": "held out, far family"}[fam]


def rows_in_order() -> list:
    return (["clean"] + [f"night_s{k}" for k in (1, 2, 3, 4)] + [f"{f}_s{k}" for f in FAM for k in (1, 2, 3, 4)]
            + [f"{f}_s{k}_rc" for f in FAM for k in (1, 2, 3, 4)] + ["camera_absent", "radar_absent"])


def cost_statement(cell: dict, margin: float) -> str:
    """The D3-form statement on a robust - clean-trained difference: costs AP / no loss at the margin / unresolved, each under every scoring."""
    sc = cell["scorings"]
    if all(sc[s]["ci"][1] < -margin for s in V.SCORINGS):
        return "robust training costs AP"
    if all(sc[s]["ci"][0] >= -margin for s in V.SCORINGS):
        return "no loss at the margin"
    return "unresolved"


def interval(F, fn) -> dict:
    """S0 point and 95 % interval of fn(w) over the fold's bootstrap weights (fn(None) = the point)."""
    lo, hi = V.S.ci(np.array([fn(w) for w in F.W]))
    return {"value": float(fn(None)), "ci": [float(lo), float(hi)]}


def radar_cost(F, row: str, seed: int, group: str) -> dict:
    s = {(c, r): F.series(c, seed, r, "S0", group=group) for c in COLS for r in (row, row + "_rc")}
    cost = lambda c, w: s[(c, row)].value(w) - s[(c, row + "_rc")].value(w)  # noqa: E731
    out = {c: interval(F, lambda w, c=c: cost(c, w)) for c in COLS}
    for rob, base in ROBUST.items():
        out[f"change_{rob}"] = interval(F, lambda w, r=rob, b=base: cost(r, w) - cost(b, w))
    out["grt_minus_cfar_robust"] = interval(F, lambda w: cost("cr_grt_v5r", w) - cost("cr_cfar_v5r", w))
    out["grt_minus_cfar_clean"] = interval(F, lambda w: cost("cr_grt", w) - cost("cr_cfar", w))
    return out


def family_reads(words: list, fam: str) -> str:
    """X when X holds on both held-out rows (rain, snow) or on >= 3 of 4 (smoke, mud); else mixed with counts."""
    need = 2 if fam in ("rain", "snow") else 3
    for w in set(words):
        if words.count(w) >= need:
            return w
    return "mixed (" + ", ".join(f"{w} {words.count(w)}" for w in sorted(set(words))) + ")"


def readings(d: dict, g: str = "vru") -> dict:
    """The outcome table of section 0a, applied mechanically on the held-out families (VRU near)."""
    R = d["rows"][g]
    out = {}
    for fam in FAM:
        rows = held_out(fam)
        fa = d["families"][g][fam]
        r1 = fa["robust"] == "GRT needed" and fa["clean_trained"] != "GRT needed" and \
            any(d["radar_cost"][g][r]["grt_minus_cfar_robust"]["ci"][0] > 0 for r in rows)
        r2 = fa["robust_minus_clean"]["cr_grt_v5r"] == "robust training helps" and \
            all(d["radar_cost"][g][r]["change_cr_grt_v5r"]["ci"][0] <= 0 <= d["radar_cost"][g][r]["change_cr_grt_v5r"]["ci"][1] for r in rows)
        out[fam] = {"grt_carries_information": r1, "gain_is_the_camera_branchs": r2, "cfar_good_enough": fa["robust"] == "CFAR good enough"}
    ref = ["clean"] + [f"night_s{k}" for k in (1, 2, 3, 4)]
    out["robust_costs_on_clean_or_night"] = {c: [r for r in ref if R[r]["robust_minus_clean"][c]["cost_words"] == "robust training costs AP"] for c in ROBUST}
    return out


def fmt(cell: dict) -> str:
    sc = cell["scorings"]
    pts = [sc[s]["diff"] for s in V.SCORINGS]
    return f"{sc['S0']['diff']:+.3f} [{sc['S0']['ci'][0]:+.3f}, {sc['S0']['ci'][1]:+.3f}] ({min(pts):+.3f}..{max(pts):+.3f})"


def fi(x: dict) -> str:
    return f"{x['value']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"


def score(F, c: dict, seed: int) -> dict:
    d = {"label": LABEL, "rows": {g: {} for g in GROUPS}, "families": {g: {} for g in GROUPS}, "radar_cost": {g: {} for g in GROUPS}}
    for g in GROUPS:
        for row in rows_in_order():
            r = {"class": row_class(row), "ap": {col: F.series(col, seed, row, "S0", group=g).value() for col in COLS}}
            cell = F.cell(("cr_grt_v5r", seed), ("cr_cfar_v5r", seed), [row], c, group=g)
            base = F.cell(("cr_grt", seed), ("cr_cfar", seed), [row], c, group=g)
            r["primary"] = {"cell": cell, "words": WA[cell["primary"]["statement"]],
                            "sens": {k: WA[v["statement"]] for k, v in cell.items() if k.startswith("sens_")}}
            r["clean_trained"] = {"cell": base, "words": WA[base["primary"]["statement"]]}
            r["robust_minus_clean"] = {}
            for rob, b in ROBUST.items():
                rc = F.cell((rob, seed), (b, seed), [row], c, group=g)
                r["robust_minus_clean"][rob] = {"cell": rc, "words": WC[rc["primary"]["statement"]], "cost_words": cost_statement(rc, c["margin"]),
                                                "cost_sens": {m: cost_statement(rc, m) for m in c["sensitivities"]}}
            d["rows"][g][row] = r
            print(g, row, r["class"], "| GRT_r - CFAR_r", fmt(cell), r["primary"]["words"], flush=True)
        for fam in FAM:
            rows = [f"{fam}_s{k}" for k in (1, 2, 3, 4)]
            for row in rows:
                d["radar_cost"][g][row] = radar_cost(F, row, seed, g)
            mean = F.cell(("cr_grt_v5r", seed), ("cr_cfar_v5r", seed), rows, c, group=g)
            mean_base = F.cell(("cr_grt", seed), ("cr_cfar", seed), rows, c, group=g)
            ho = held_out(fam)
            R = d["rows"][g]
            d["families"][g][fam] = {
                "mean_class": "held out" if fam in ("smoke", "mud") else "mixed (S1, S2 seen; S3, S4 held out)",
                "mean_robust": {"cell": mean, "words": WA[mean["primary"]["statement"]]},
                "mean_clean_trained": {"cell": mean_base, "words": WA[mean_base["primary"]["statement"]]},
                "held_out_rows": ho,
                "robust": family_reads([R[r]["primary"]["words"] for r in ho], fam),
                "clean_trained": family_reads([R[r]["clean_trained"]["words"] for r in ho], fam),
                "robust_minus_clean": {rob: family_reads([R[r]["robust_minus_clean"][rob]["words"] for r in ho], fam) for rob in ROBUST},
            }
    d["readings"] = readings(d)
    return d


def markdown(d: dict) -> str:
    md = [f"**{d['label'][0].upper() + d['label'][1:]}.** Fold {d['fold']}, seed {d['seed']}, near. Cells: S0 point [S0 95 % CI] (range of the S0-S3 points); "
          "words at margin 0.05 when S0-S3 agree (v5's cell rule, skill guard). VRU near is the rule; vehicle near is secondary."]
    for g in GROUPS:
        R = d["rows"][g]
        md += ["", f"### {g} near (a): C+R-GRT_r - C+R-CFAR_r (prior {d['prior_ap_s0'][g]:.3f})", "",
               "| Class | Row | AP GRT_r | AP CFAR_r | GRT_r - CFAR_r | Words | AP GRT | AP CFAR | GRT - CFAR (clean-trained) | Words |", "|" + "---|" * 10]
        for row in rows_in_order():
            r = R[row]
            md.append(f"| {r['class']} | {row} | {r['ap']['cr_grt_v5r']:.3f} | {r['ap']['cr_cfar_v5r']:.3f} | {fmt(r['primary']['cell'])} | {r['primary']['words']} | "
                      f"{r['ap']['cr_grt']:.3f} | {r['ap']['cr_cfar']:.3f} | {fmt(r['clean_trained']['cell'])} | {r['clean_trained']['words']} |")
        md += ["", f"### {g} near: families (held-out rows; the S1-S4 mean in D2's form, not a D2 verdict)", "",
               "| Family | Held-out rows | (a) robust | (a) clean-trained | (c) GRT_r - GRT | (c) CFAR_r - CFAR | S1-S4 mean class | mean GRT_r - CFAR_r | Words | mean GRT - CFAR | Words |",
               "|" + "---|" * 11]
        for fam in FAM:
            f = d["families"][g][fam]
            md.append(f"| {fam} | {', '.join(f['held_out_rows'])} | {f['robust']} | {f['clean_trained']} | {f['robust_minus_clean']['cr_grt_v5r']} | "
                      f"{f['robust_minus_clean']['cr_cfar_v5r']} | {f['mean_class']} | {fmt(f['mean_robust']['cell'])} | {f['mean_robust']['words']} | "
                      f"{fmt(f['mean_clean_trained']['cell'])} | {f['mean_clean_trained']['words']} |")
        md += ["", f"### {g} near (b): radar cost AP(row) - AP(row_rc), S0 [95 %]; descriptive", "",
               "| Class | Row | GRT_r | CFAR_r | GRT | CFAR | change GRT (r - clean) | change CFAR (r - clean) | GRT - CFAR cost, robust | GRT - CFAR cost, clean-trained |",
               "|" + "---|" * 10]
        for row, x in d["radar_cost"][g].items():
            md.append(f"| {row_class(row)} | {row} | {fi(x['cr_grt_v5r'])} | {fi(x['cr_cfar_v5r'])} | {fi(x['cr_grt'])} | {fi(x['cr_cfar'])} | "
                      f"{fi(x['change_cr_grt_v5r'])} | {fi(x['change_cr_cfar_v5r'])} | {fi(x['grt_minus_cfar_robust'])} | {fi(x['grt_minus_cfar_clean'])} |")
        md += ["", f"### {g} near (c): robust - clean-trained, same column", "",
               "| Class | Row | GRT_r - GRT | Words | Cost words | CFAR_r - CFAR | Words | Cost words |", "|" + "---|" * 8]
        for row in rows_in_order():
            r = R[row]["robust_minus_clean"]
            md.append(f"| {R[row]['class']} | {row} | {fmt(r['cr_grt_v5r']['cell'])} | {r['cr_grt_v5r']['words']} | {r['cr_grt_v5r']['cost_words']} | "
                      f"{fmt(r['cr_cfar_v5r']['cell'])} | {r['cr_cfar_v5r']['words']} | {r['cr_cfar_v5r']['cost_words']} |")
    rd = d["readings"]
    md += ["", "### Readings of the outcome table (VRU near, held-out families; applied mechanically)", "",
           "| Family | GRT carries information CFAR lacks | Gain is the camera branch's | CFAR good enough |", "|---|---|---|---|"]
    for fam in FAM:
        md.append(f"| {fam} | {'yes' if rd[fam]['grt_carries_information'] else 'no'} | {'yes' if rd[fam]['gain_is_the_camera_branchs'] else 'no'} | "
                  f"{'yes' if rd[fam]['cfar_good_enough'] else 'no'} |")
    costs = rd["robust_costs_on_clean_or_night"]
    md += ["", "Robust training costs AP on clean or night: " + "; ".join(f"{NAMES[c]}: {', '.join(v) if v else 'none'}" for c, v in costs.items()) + "."]
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", default="fifth", choices=["fifth"])
    ap.add_argument("--seed", type=int, default=0, choices=[0])
    ap.add_argument("--version", default="det-gt-v1-dev")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from fusion.dev_split import refuse_final
    c = V.constants()
    recs, labels = V.label_set(a.version)
    F = V.Fold(a.fold, recs, a.version)
    refuse_final(list(F.traces))
    for col in COLS:
        if not F.has(col, a.seed, "clean"):
            raise SystemExit(f"{col}: no detections")
    d = score(F, c, a.seed)
    d.update({"fold": a.fold, "seed": a.seed, "provenance": V.provenance(labels, c), "n_blocks": F.nb, "nms": {col: F.nms(col, a.seed) for col in COLS},
              "prior_ap_s0": {g: F.prior_ap(g) for g in GROUPS}})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(d, indent=1, default=float))
    Path(a.out).with_suffix(".md").write_text(markdown(d))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
