"""v5 motion series (docs/designs/v5-detection-first.md sections 6, 6.1, 4.2; Amendment A Table B) on the frozen motion-v5 labels: the formal Phase 1
re-derivation of docs/explore/motion-audit.md section 4b. CPU only, existing forwards only (clean rows, seed 0: no other seed has forwards).

Labels: det-gt-v1-dev (eval/v5_score.label_set, verified) and motion-v5 (detect/motion_v5.load, hash-checked). Every motion cell is read twice:
`auto` (Amendment A only) and `motion` (automatic + motion-v5). A stratum keeps the counted truths of its motion; every other counted truth becomes an
ignore region (eval/strata_score.demote_other, as Amendment A). Scored with eval/v5_score.Fold: det-v1 matching, each column's NMS radius chosen on its
validation rows, paired 10 s block bootstrap (2,000 resamples, the same weights for every series of a fold), scorings S0 to S3.

Per fold, class (VRU primary, vehicle secondary) and reading:
  * support of moving / stopped / unknown (S0 counted near truths in the evaluation region) and eligibility (unknown share <= 0.40, both cells >= 40 boxes
    in >= 15 blocks: eval/v5_score.motion_eligible); an ineligible fold is reported, marked, not dropped;
  * AP per column and motion (S0, with its bootstrap interval);
  * per pair, delta(moving) and delta(stopped) with the cell rule of 4.2 (outcome words at 0.05 stated only if S0 to S3 agree; "n too small" below the
    minimum cell), and DiD_M = delta(moving) - delta(stopped) per scoring (eval/v5_score.did_m). H_M words (supported / contradicted / unresolved) only
    for the registered pairs (fusion C+R-GRT - C+R-CFAR, radar-only R-GRT - R-CFAR-5) on eligible folds, and only if S0 to S3 give the same word,
    else "unresolved (scorings differ)". Other pairs: intervals only. Never a claim.

  IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 SCOREBOARD_ROOT=V5_ROOT=<root>/data_s4/scoreboard_v5 SCOREBOARD_PROFILE=v31 \
    python scripts/v5_motion_series.py --out $V5_ROOT/results/motion/motion_series_s0.json [--compare docs/explore/motion-audit-assets/motion_strata.json]
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from detect import motion_v5 as MV  # noqa: E402
from detect.gt_build import truth_from_records  # noqa: E402
from eval import det_score as S  # noqa: E402
from eval import strata_score as ST  # noqa: E402
from eval import v5_score as V  # noqa: E402

VERSION = "det-gt-v1-dev"
COLS = {"fifth": ["c", "cr_grt", "cr_cfar", "cr_cfar_1", "r_grt", "r_cfar_5", "r_cfar_occ"], "central": ["r_grt", "r_cfar_5", "r_cfar_occ"],
        "ptbreeze": ["r_grt", "r_cfar_5", "r_cfar_occ"]}
REGISTERED = {"cr_grt-cr_cfar": "fusion pair", "r_grt-r_cfar_5": "radar-only pair"}
DESCRIPTIVE = {"r_cfar_5-r_cfar_occ": "attribution: Doppler + power", "cr_grt-c": "fusion gain over C", "cr_cfar_1-c": "CFAR-1 fusion gain over C"}
NAMES = {"c": "C", "cr_grt": "C+R-GRT", "cr_cfar": "C+R-CFAR", "cr_cfar_1": "C+R-CFAR-1", "r_grt": "R-GRT head", "r_cfar_5": "R-CFAR-5 head",
         "r_cfar_occ": "R-CFAR occ-only head"}
READINGS = ("auto", "motion")
GROUPS = ("vru", "vehicle")
SEED, ROW = 0, "clean"


def h_m(per_scoring: dict, eligible: bool) -> str:
    if not eligible:
        return "descriptive (ineligible)"
    w = {sc: v["words"] for sc, v in per_scoring.items()}
    return ST.stated(w) if len(set(w.values())) == 1 else "unresolved (scorings differ)"


def score_fold(f: str, recs: list, mv: dict, c: dict) -> dict:
    F = V.Fold(f, recs, VERSION)
    cols = COLS[f]
    frames = {col: F.frames(col, SEED, ROW) for col in cols}
    out = {"nms": {col: F.nms(col, SEED) for col in cols}, "blocks": F.nb, "rows": sum(len(v) for v in F.rows.values())}
    for rd in READINGS:
        mm = {k: r[rd] for k, r in mv.items()}
        for g in GROUPS:
            truths = {sc: {st: truth_from_records(F.recs, sc, F.rows, ST.demote_other(mm, st)) for st in ST.MOTIONS} for sc in V.SCORINGS}
            sup = {st: ST.cell_support(truths["S0"][st], F.blocks, g, "near") for st in ST.MOTIONS}
            total = sum(s[0] for s in sup.values())
            elig = V.motion_eligible(sup["unknown"][0], total, sup["moving"], sup["stopped"], c)
            ser = {col: {sc: {st: V.series_for(frames[col], truths[sc][st], F.blocks, F.nb, g, "near") for st in ("moving", "stopped")}
                         for sc in V.SCORINGS} for col in cols}
            cell = {"support": {st: list(v) for st, v in sup.items()}, "unknown_share": sup["unknown"][0] / max(total, 1), "eligible": elig,
                    "ap": {col: {st: [ser[col]["S0"][st].value(), *S.ci([ser[col]["S0"][st].value(w) for w in F.W])] for st in ("moving", "stopped")}
                           for col in cols}, "pairs": {}}
            for name in {**REGISTERED, **DESCRIPTIVE}:
                x, y = name.split("-")
                if x not in cols or y not in cols:
                    continue
                p = {st: ST.cell_result({sc: [(ser[x][sc][st], ser[y][sc][st])] for sc in V.SCORINGS}, sup[st], F.W, c["strata"])
                     for st in ("moving", "stopped")}
                for st in ("moving", "stopped"):           # the interval also where the cell is below the minimum (cell_result gives none there)
                    if p[st]["status"] != "scored":
                        p[st]["scorings"] = {sc: ST.paired_mean([(ser[x][sc][st], ser[y][sc][st])], F.W) for sc in V.SCORINGS}
                dm = {sc: V.did_m(ser[x][sc], ser[y][sc], F.W, elig) for sc in V.SCORINGS}
                p["did_m"] = dm
                p["h_m"] = h_m(dm, elig) if name in REGISTERED else None
                cell["pairs"][name] = p
            out.setdefault(rd, {})[g] = cell
            print(time.strftime("%H:%M:%S"), f, rd, g, "support", sup, "eligible", elig, flush=True)
    return out


# ----- rendering and the comparison with the exploratory run -----

def fd(v):
    return f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"


def s0(p, st):
    v = p[st]["scorings"]["S0"]
    return [v["diff"], *v["ci"]]


def s0_did(p):
    v = p["did_m"]["S0"]
    return [v["did_m"], *v["ci"]]


def span(p, st):
    pts = [p[st]["scorings"][sc]["diff"] for sc in V.SCORINGS]
    return f"{min(pts):+.2f}..{max(pts):+.2f}"


def statement(p, st):
    return p[st]["primary"]["statement"] if p[st]["status"] == "scored" else p[st]["status"]


def compare(R: dict, E: dict) -> list:
    """Cells whose S0 point estimate moved by > 0.02 or whose words changed, against explore/motion_strata.py (its reading 'v5' = 'motion' here)."""
    rows = []
    for f in COLS:
        for rd, erd in (("auto", "auto"), ("motion", "v5")):
            for g in GROUPS:
                a, e = R[f][rd][g], E[f][erd][g]
                if a["eligible"] != e["eligible"]:
                    rows.append([f, rd, g, "eligibility", e["eligible"], a["eligible"], ""])
                for name in a["pairs"]:
                    if name not in e["pairs"]:
                        continue
                    pa, pe = a["pairs"][name], e["pairs"][name]
                    for st in ("moving", "stopped"):
                        d = s0(pa, st)[0] - pe[st][0]
                        if abs(d) > 0.02:
                            rows.append([f, rd, g, f"{name} {st}", f"{pe[st][0]:+.3f}", f"{s0(pa, st)[0]:+.3f}", f"{d:+.3f}"])
                    d = s0_did(pa)[0] - pe["did_m"]["did_m"]
                    if abs(d) > 0.02:
                        rows.append([f, rd, g, f"{name} DiD_M", f"{pe['did_m']['did_m']:+.3f}", f"{s0_did(pa)[0]:+.3f}", f"{d:+.3f}"])
                    if name in REGISTERED:
                        ew = pe["did_m"]["words"] if e["eligible"] else "descriptive (ineligible)"
                        if pa["h_m"] != ew:
                            rows.append([f, rd, g, f"{name} H_M words", ew, pa["h_m"], ""])
    return rows


def md(rows, header):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def render(R: dict, cmp_rows: list | None) -> str:
    M = ["# v5 motion series on the frozen motion-v5 (generated by scripts/v5_motion_series.py)", "",
         f"Labels {R['provenance']['labels']['version']} (MANIFEST sha256 {R['provenance']['labels']['manifest_sha256'][:12]}), motion-v5 labels.json sha256 "
         f"{R['motion_v5']['labels_sha256'][:12]}. Clean, seed 0, near, paired 10 s block bootstrap (2,000). Deltas: S0 point [95 % CI] (range of the point over S0-S3). "
         "Outcome words of 4.2 at 0.05 (stated only if S0-S3 agree). H_M words only for the registered pairs on eligible folds, and only if S0-S3 agree.", ""]
    for g in GROUPS:
        rows = []
        for f in COLS:
            for rd in READINGS:
                cl = R[f][rd][g]
                s = cl["support"]
                rows.append([f, rd, f"{s['moving'][0]} ({s['moving'][1]})", f"{s['stopped'][0]} ({s['stopped'][1]})", s["unknown"][0],
                             f"{cl['unknown_share']:.2f}", "yes" if cl["eligible"] else "**no**"])
        M += [f"## {g.upper()} near{' (secondary: no bar)' if g == 'vehicle' else ''}", "", "Support: S0 counted truths in the evaluation region, boxes (10 s blocks).", "",
              *md(rows, ["fold", "reading", "moving", "stopped", "unknown", "unknown share", "eligible"]), ""]
        rows = []
        for f, cols in COLS.items():
            for col in cols:
                rows.append([f, NAMES[col]] + [f"{R[f][rd][g]['ap'][col][st][0]:.2f} [{R[f][rd][g]['ap'][col][st][1]:.2f}, {R[f][rd][g]['ap'][col][st][2]:.2f}]"
                                                for rd in READINGS for st in ("moving", "stopped")])
        M += ["AP by motion (S0):", "", *md(rows, ["fold", "column", "moving, auto", "stopped, auto", "moving, motion", "stopped, motion"]), ""]
        rows = []
        for f in COLS:
            for name, label in {**REGISTERED, **DESCRIPTIVE}.items():
                for rd in READINGS:
                    p = R[f][rd][g]["pairs"].get(name)
                    if p is None:
                        continue
                    x, y = name.split("-")
                    rows.append([f, f"{NAMES[x]} - {NAMES[y]} ({label})", rd,
                                 f"{fd(s0(p, 'moving'))} ({span(p, 'moving')}) {statement(p, 'moving') if name in REGISTERED else ''}".strip(),
                                 f"{fd(s0(p, 'stopped'))} ({span(p, 'stopped')}) {statement(p, 'stopped') if name in REGISTERED else ''}".strip(),
                                 fd(s0_did(p)), p["h_m"] or ""])
        M += ["Paired differences, DiD_M = delta(moving) - delta(stopped):", "",
              *md(rows, ["fold", "difference", "reading", "delta moving", "delta stopped", "DiD_M (S0)", "H_M"]), ""]
    if cmp_rows is not None:
        M += ["## Against the exploratory run (explore/motion_strata.py, S0, seed 0; its reading 'v5' = 'motion')", "",
              "Cells whose S0 point estimate moved by more than 0.02, or whose eligibility or H_M words changed (exploratory words were read on S0 alone).", ""]
        M += md(cmp_rows, ["fold", "reading", "class", "cell", "exploratory", "formal", "change"]) if cmp_rows else ["None."]
        M += [""]
    return "\n".join(M) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="JSON path; the markdown table goes next to it")
    ap.add_argument("--compare", default=None, help="explore/motion_strata.py's motion_strata.json")
    ap.add_argument("--render-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if a.render_only:
        R = json.load(open(out))
    else:
        c = V.constants()
        recs, labels = V.label_set(VERSION)
        mv = MV.load()
        man = json.load(open(MV.OUT / "MANIFEST.json"))
        R = {"provenance": V.provenance(labels, c), "motion_v5": {"version": man["version"], "labels_sha256": man["labels_sha256"],
                                                                     "manifest_sha256": MV.sha(MV.OUT / "MANIFEST.json")},
             "seed": SEED, "row": ROW, "scorings": list(V.SCORINGS)}
        for f in COLS:
            R[f] = score_fold(f, recs, mv, c)
        R = json.loads(json.dumps(R, default=float))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(R, indent=1))
    cmp_rows = compare(R, json.load(open(a.compare))) if a.compare else None
    if cmp_rows is not None:
        R["vs_exploratory"] = cmp_rows
        out.write_text(json.dumps(R, indent=1))
    txt = render(R, cmp_rows)
    out.with_suffix(".md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
