"""v5 Phase 2 core on three dev folds, seed 0: the section 17.2 headline per fold for C+R-GRT and C+R-CFAR, and D3 as a cross-check. CPU only.

Columns: C, C+R-GRT, C+R-CFAR (5-sweep) and the radar-only heads R-GRT and R-CFAR-5 on fifth, central and ptbreeze (Phase 2 and the C+R-CFAR tranche,
2026-11-21). D1, D2 and D3 as registered come from eval/v5_score.py score itself; C+R-CFAR-1, C+R-GRT-5 and fifth's seed 1 are not trained on these folds.

  headline   docs/designs/v5-detection-first.md section 17.2, VRU near, per regime row, for F in {C+R-GRT, C+R-CFAR}: AP(F) - AP(C) and c(F, r) = AP(F) -
             max(AP(C), AP(R_F)), max per resample (R_F: R-GRT for C+R-GRT, R-CFAR-5 for C+R-CFAR), and beside it AP(C+R-GRT) - AP(C+R-CFAR); the
             camera-absent and radar-absent rows against the sensor that is present. Descriptive, no word.
             The row mapping and the arithmetic are scripts/v5_interim_contrast.py's (imported, unchanged).
  D3         eval/v5_score.d3_row per ROWS21 row and fold (rule max; min is the sensitivity), eval/v5_score.d3_verdict over fifth, central and ptbreeze,
             exactly as score() computes it (section 4.3). Registered claim, dev folds.
Everything uses eval/v5_score.py's Fold: det-v1 matching, 101-point AP, each column's NMS radius chosen on validation, the paired 10 s block bootstrap, S0-S3.

  nice -n 19 python scripts/v5_p2_contrast.py fold --fold central --out $V5_ROOT/results/phase2/fold_central_s0.json     # one process per fold
  python scripts/v5_p2_contrast.py combine --dir $V5_ROOT/results/phase2                                                  # D3 verdict + markdown
  python scripts/v5_p2_contrast.py registered --dir $V5_ROOT/results/phase2    # markdown of v5_score_s0.json (eval/v5_score.py score --out ...)
  nice -n 19 python scripts/v5_p2_contrast.py estimate --dir $V5_ROOT/results/phase2  # section 17.3: per fold and the fold mean, S0-S3
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from eval import v5_score as V  # noqa: E402
import v5_interim_contrast as IC  # noqa: E402

FOLDS = ("fifth", "central", "ptbreeze")
LABEL = "Phase 2 core: one seed, three dev folds"
FUSION = {"cr_grt": "r_grt", "cr_cfar": "r_cfar_5"}            # section 17.2's R_F


def fold_record(fold: str, seed: int, version: str) -> dict:
    from fusion.dev_split import refuse_final
    from sbev.common import ROWS21
    c = V.constants()
    recs, labels = V.label_set(version)
    F = V.Fold(fold, recs, version)
    refuse_final(list(F.traces))
    cols = ("c", *FUSION, *FUSION.values())
    for col in cols:
        if not F.has(col, seed, "clean"):
            raise SystemExit(f"{fold}: {col} has no detections")
    ser = lambda col, row: {sc: F.series(col, seed, row, sc) for sc in V.SCORINGS}     # noqa: E731
    out = {"label": LABEL, "fold": fold, "seed": seed, "group": "vru", "bucket": "near", "provenance": V.provenance(labels, c), "n_blocks": F.nb,
           "resamples": int(F.W.shape[0]), "prior_ap_s0": F.prior_ap(), "nms": {col: F.nms(col, seed) for col in cols}, "rows": {}, "d3": {}}
    for regime, rows in IC.REGIMES:
        for row in rows:
            rec = {"regime": regime, "ap": {}}
            cr, rr = IC.c_row(row), IC.r_row(row)
            Cs = ser("c", cr) if cr else None
            if Cs:
                rec["ap"]["c"] = {sc: s.value() for sc, s in Cs.items()}
            for fcol, rcol in FUSION.items():
                A = ser(fcol, row)
                rec["ap"][fcol] = {sc: s.value() for sc, s in A.items()}
                Rs = ser(rcol, rr) if rr else None
                if Cs:
                    rec[f"{fcol}-c"] = IC.diff(A, Cs, F.W)
                if Rs:
                    rec["ap"][rcol] = {sc: s.value() for sc, s in Rs.items()}
                    rec[f"{fcol}-{rcol}"] = IC.diff(A, Rs, F.W)
                if Cs and Rs:
                    rec[f"{fcol}-max(c,{rcol})"] = IC.diff(A, {sc: (Rs[sc], Cs[sc]) for sc in Cs}, F.W, pick=max)
            rec["cr_grt-cr_cfar"] = IC.diff(ser("cr_grt", row), ser("cr_cfar", row), F.W)
            out["rows"][row] = rec
            print(fold, row, {k: round(v["S0"]["diff"], 3) for k, v in rec.items() if k not in ("regime", "ap")}, flush=True)
    for rule in ("max", "min"):
        out["d3"][rule] = {r: V.d3_row(ser("cr_grt", r), ser("r_grt", r), ser("c", r), F.W, c["margin"], rule) for r in ROWS21}
    return out


def combine(d: Path) -> dict:
    recs = {f: json.loads((d / f"fold_{f}_s0.json").read_text()) for f in FOLDS if (d / f"fold_{f}_s0.json").exists()}
    res = {"label": LABEL, "folds": list(recs), "d3": {}}
    for rule, key in (("max", "verdict"), ("min", "sensitivity_min")):
        res["d3"][key] = V.d3_verdict({f: {r: v["row"] for r, v in rec["d3"][rule].items()} for f, rec in recs.items()})
    (d / "phase2_s0.json").write_text(json.dumps(res, indent=1, default=float))
    (d / "phase2_s0.md").write_text(render(recs, res) + "\n")
    return res


def render(recs: dict, res: dict) -> str:
    md = [f"**{LABEL}.** Seed 0, VRU near. S0 point [S0 95 % CI] (range of S0-S3 points). Descriptive headline (section 17.2), no word; D3 as registered."]
    md += ["", "### D3 (registered, section 4.3): rows ok / worse / neither of 21, per fold", "", "| Fold | rule | ok | worse | neither |", "|---|---|---|---|---|"]
    for f, rec in recs.items():
        for rule in ("max", "min"):
            rows = [v["row"] for v in rec["d3"][rule].values()]
            md.append(f"| {f} | {rule} | {rows.count('ok')} | {rows.count('worse')} | {rows.count('neither')} |")
    md += ["", f"D3 verdict (max): **{res['d3']['verdict']['verdict']}**; sensitivity (min): {res['d3']['sensitivity_min']['verdict']} "
           "(cross-check of eval/v5_score.py score, which reports D1 to D3 as registered)."]
    for f, rec in recs.items():
        floor = rec["prior_ap_s0"] + V.CLAIMS["skill_guard_ap_above_prior"]
        md += ["", f"### {f} (prior {rec['prior_ap_s0']:.3f}, skill floor {floor:.3f}; {rec['n_blocks']} blocks)", "",
               "| Regime | Row | AP C | AP C+R-GRT | AP C+R-CFAR | AP R-GRT | AP R-CFAR-5 | C+R-GRT - max(C, R-GRT) | C+R-CFAR - max(C, R-CFAR-5) | "
               "C+R-GRT - C | C+R-CFAR - C | C+R-GRT - C+R-CFAR | D3 row (max) |", "|" + "---|" * 13]
        for row, r in rec["rows"].items():
            ap = lambda col: f"{r['ap'][col]['S0']:.3f}" if col in r["ap"] else "-"      # noqa: E731
            absent = row in ("camera_absent", "radar_absent")
            star = " *" if max(v["S0"] for v in r["ap"].values()) < floor else ""
            best = lambda F, R: IC._cell(r, f"{F}-{R}") if absent else IC._cell(r, f"{F}-max(c,{R})")      # noqa: E731
            md.append(f"| {r['regime']} | {row}{star} | {ap('c')} | {ap('cr_grt')} | {ap('cr_cfar')} | {ap('r_grt')} | {ap('r_cfar_5')} | "
                      f"{best('cr_grt', 'r_grt')} | {best('cr_cfar', 'r_cfar_5')} | {IC._cell(r, 'cr_grt-c')} | {IC._cell(r, 'cr_cfar-c')} | "
                      f"{IC._cell(r, 'cr_grt-cr_cfar')} | {rec['d3']['max'].get(row, {}).get('row', '-')} |")
    md += ["", "On the absent rows the max column is against the sensor that is present (camera_absent: the radar-only head on clean; radar_absent: C on clean, in the "
           "minus-C column). C on `_rc` rows is C on the full row; the radar-only heads on `_rc` rows are their clean row. `*`: every column below the skill floor."]
    return "\n".join(md)


def _sc(cell: dict) -> str:
    """A compare() result as S0 point [S0 CI] (range of S0-S3 points)."""
    return IC._cell({"x": cell["scorings"]}, "x")


def _st(cell: dict) -> str:
    """The primary statement, its margin sensitivities, and the skill guard."""
    sens = ", ".join(f"{k[5:]}: {v['statement']}" for k, v in cell.items() if k.startswith("sens_"))
    sk = "" if "skill" not in cell or cell["skill"]["ok"] else " (below the skill floor)"
    return f"**{cell['primary']['statement']}**{sk}" + (f" (margin {sens})" if sens else "")


def registered(path: Path, out: Path) -> str:
    """Markdown of eval/v5_score.py score's JSON (D1, D2, D3 as registered; the 17.3 estimate; Table A descriptive). Renders, computes nothing."""
    r = json.loads(path.read_text())
    folds = [f for f in FOLDS if f in r["d2"]]
    d1, d2, d3 = r["d1"], r["d2"], r["d3"]
    md = ["**Registered scoring (eval/v5_score.py score, seed 0).** C+R-GRT minus C+R-CFAR (5-sweep), VRU near; S0 point [S0 95 % CI] (range of S0-S3 "
          "points); the statement holds only if every scoring agrees.", "",
          "### D1 and the section 17.3 estimate: clean, per fold", "",
          "| Fold | AP(C+R-GRT) - AP(C+R-CFAR), clean | statement | radar used (C+R-GRT, C+R-CFAR) | GT source (OpenBox, VoxelNeXt) |", "|---|---|---|---|---|"]
    for f in folds:
        v = d1[f]
        u = v["radar_used"]["by_column"]
        md.append(f"| {f} | {_sc(v['cell'])} | {_st(v['cell'])} | {u.get('cr_grt')}, {u.get('cr_cfar')} | "
                  f"{v['gt_source'].get('openbox')}, {v['gt_source'].get('voxelnext')} |")
    vd = d1["verdict"]
    md += ["", f"D1 verdict: **{vd['verdict']}**; reasons: {'; '.join(vd.get('reasons') or ['-'])}. Controls scored: {d1.get('controls') or 'none'}."]
    md += ["", "### D2: degraded families (mean over S1-S4), per fold", "", "| Family | " + " | ".join(folds) + " |", "|---|" + "---|" * len(folds)]
    for fam in V.FAMILIES:
        md.append(f"| {fam} | " + " | ".join(f"{_sc(d2[f][fam])} {_st(d2[f][fam])}" for f in folds) + " |")
    vd = d2["verdict"]
    md += ["", f"D2 verdict: **{vd['verdict']}** (needs >= 3 of 5 families with one outcome on all three folds); GRT needed: {vd['grt_needed_families'] or 'none'}; "
           f"good enough: {vd['good_enough_families'] or 'none'}."]
    vd = d3["verdict"]
    md += ["", f"### D3", "", f"D3 verdict (max): **{vd['verdict']}**; ok rows {vd.get('ok_rows')}, worse rows {vd.get('worse_rows')}"
           + (f"; sensitivity (min): {d3['sensitivity_min']['verdict']}" if "sensitivity_min" in d3 else "") + "."]
    md += ["", "### Table A (descriptive): clean, C+R-GRT minus C+R-CFAR by class group and distance", "",
           "| Cell | " + " | ".join(folds) + " |", "|---|" + "---|" * len(folds)]
    for cell in r["table_a"][folds[0]]:
        md.append(f"| {cell} | " + " | ".join(f"{_sc(r['table_a'][f][cell])} {_st(r['table_a'][f][cell])}" for f in folds) + " |")
    txt = "\n".join(md)
    out.write_text(txt + "\n")
    return txt


def estimate_fold(fold: str, version: str) -> dict:
    """Section 17.3 on one fold: clean VRU near AP(C+R-GRT) - AP(C+R-CFAR), seed 0, per scoring: the point and the fold's bootstrap draws."""
    from fusion.dev_split import refuse_final
    recs, _ = V.label_set(version)
    F = V.Fold(fold, recs, version)
    refuse_final(list(F.traces))
    out = {}
    for sc in V.SCORINGS:
        a, b = F.series("cr_grt", 0, "clean", sc), F.series("cr_cfar", 0, "clean", sc)
        out[sc] = {"diff": a.value() - b.value(), "draws": [a.value(w) - b.value(w) for w in F.W]}
    return out


def estimate_combine(per_fold: dict) -> dict:
    """The fold mean of section 17.3: mean of the fold points; interval = percentile CI of the mean of the folds' k-th draws (folds resampled
    independently, each with its own weights; sbev/report_conditions.py's rule). Sampling interval only: no seed term (section 17.8)."""
    from eval import det_score as S
    out = {"folds": {}, "mean": {}}
    for f, rec in per_fold.items():
        out["folds"][f] = {sc: {"diff": v["diff"], "ci": S.ci(np.asarray(v["draws"]))} for sc, v in rec.items()}
    for sc in next(iter(per_fold.values())):
        d = np.mean([np.asarray(per_fold[f][sc]["draws"]) for f in per_fold], axis=0)
        out["mean"][sc] = {"diff": float(np.mean([per_fold[f][sc]["diff"] for f in per_fold])), "ci": S.ci(d)}
    return out


def estimate_md(res: dict) -> str:
    scs = list(res["mean"])
    cell = lambda v: f"{v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]"      # noqa: E731
    md = ["**Section 17.3: clean C+R-GRT - C+R-CFAR (5-sweep), VRU near, seed 0, as an estimate.** Point [95 % sampling interval of the paired "
          "10 s block bootstrap]. Fold mean: mean of the fold points; interval of the mean of the folds' draws, folds resampled independently. "
          "No seed term (fifth seed 1 not trained, section 17.8), so the interval carries no seed variation and is a lower limit on the uncertainty. "
          "No outcome word; the 0.05 margin is a reference only.", "", "| Fold | " + " | ".join(scs) + " |", "|---|" + "---|" * len(scs)]
    for f, v in res["folds"].items():
        md.append(f"| {f} | " + " | ".join(cell(v[sc]) for sc in scs) + " |")
    md.append("| **mean of the folds** | " + " | ".join(cell(res["mean"][sc]) for sc in scs) + " |")
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["fold", "combine", "registered", "estimate"])
    ap.add_argument("--fold", choices=FOLDS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--version", default="det-gt-v1-dev")
    ap.add_argument("--out")
    ap.add_argument("--dir")
    a = ap.parse_args()
    if a.what == "fold":
        rec = fold_record(a.fold, a.seed, a.version)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rec, indent=1, default=float))
        print("wrote", a.out)
    elif a.what == "estimate":
        d = Path(a.dir)
        res = estimate_combine({f: estimate_fold(f, a.version) for f in FOLDS})
        (d / "estimate_s0.json").write_text(json.dumps(res, indent=1, default=float))
        (d / "estimate_s0.md").write_text(estimate_md(res))
        print(estimate_md(res))
    elif a.what == "registered":
        print(registered(Path(a.dir) / "v5_score_s0.json", Path(a.dir) / "registered_s0.md"))
    else:
        print(json.dumps({k: v for k, v in combine(Path(a.dir))["d3"].items()}, indent=1, default=float))


if __name__ == "__main__":
    main()
