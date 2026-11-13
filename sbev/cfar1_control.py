"""Protocol v4 Amendment A, section 5 control: how much of C+R-CFAR's edge do the 5 radar sweeps explain? (docs/designs/v4-amendment-strata.md)

C+R-CFAR-1 (`sbev_cfar1`: the same network and training as C+R-CFAR, but a 1-sweep CFAR map) is compared on the stored Track A records, fold fifth, CPU only, with
C+R-CFAR (5 sweeps, `sbev_cfar`) and C+R-GRT (`sbev_grt`). Everything is Chamfer (m) or F@0.5 at the column's own `cd_min` (chosen on clean validation frames), on the
same test frames, with the paired 10 s block bootstrap of sbev/report.py (the fold's shared resampling weights), so every interval is that of a paired difference.

  * per row (21 rows + camera_absent, radar_absent): mean of (CFAR-1 - CFAR-5) and (CFAR-1 - GRT), Chamfer and F@0.5, with the CI;
  * per condition (clean, night, rain, snow, smoke, mud): the mean over the severities S1-S4, one resampling (same weights for the four rows);
  * mCE with C+R-CFAR as the reference (sbev.report.mce_boot), for CFAR-1 and for GRT, and mCE of CFAR-1 with GRT as the reference;
  * share of the edge: CFAR's edge over GRT is cd(GRT) - cd(CFAR-5); the sweeps explain share = (cd(CFAR-1) - cd(CFAR-5)) / (cd(GRT) - cd(CFAR-5)).
    1 = CFAR-1 is as bad as GRT (all of the edge is the sweeps), 0 = CFAR-1 is as good as CFAR-5, > 1 = CFAR-1 is worse than GRT, < 0 = CFAR-1 is better than CFAR-5.
    Reported only where CFAR-5 beats GRT with a CI that excludes 0 (an edge to explain; elsewhere GRT is better or tied, and the ratio is a quotient of noise or has the
    wrong sign); its CI is the percentile CI of the ratio over the same resamples.

  SCOREBOARD_PROFILE=v31 SCOREBOARD_ROOT=$IQ1M_DATA/scoreboard_v4 python -m sbev.cfar1_control      # writes $IQ1M_DATA/results/v4_amend/cfar1/cfar1_control.{json,md}
"""
import json
import time
from pathlib import Path

import numpy as np

from sbev.common import CONDITIONS, FAILURE_ROWS, ROWS21

ONE, FIVE, GRT = "sbev_cfar1", "sbev_cfar", "sbev_grt"
GROUPS = {"clean": ["clean"], **{c: [f"{c}_s{l}" for l in (1, 2, 3, 4)] for c in CONDITIONS}}
SINGLE = list(FAILURE_ROWS)


def series(F, c: str, rows: list, key: str) -> np.ndarray:
    """Per-frame values of column c averaged over `rows` (all rows are on the same frames)."""
    return np.mean([F.data[(c, r)][key] for r in rows], axis=0)


def stat(F, a: str, b: str, rows: list, key: str) -> dict:
    """Mean of (a - b) over the rows and its paired block-bootstrap CI."""
    d = series(F, a, rows, key) - series(F, b, rows, key)
    draws = F.boot([d])[:, 0]
    lo, hi = F.ci(draws)
    return {"diff": float(d.mean()), "ci": [float(lo), float(hi)]}


def share(F, rows: list) -> dict:
    """Share of CFAR's edge over GRT that the sweeps explain, in Chamfer; None where CFAR-5 does not beat GRT with a CI that excludes 0."""
    s1, s5, sg = (series(F, c, rows, "cd") for c in (ONE, FIVE, GRT))
    num, den = s1 - s5, sg - s5
    d = F.boot([num, den])
    elo, ehi = F.ci(d[:, 1])
    out = {"edge": float(den.mean()), "edge_ci": [float(elo), float(ehi)], "sweeps": float(num.mean())}
    if elo > 0:                                         # CFAR-5 is better than GRT (lower Chamfer) with a CI that excludes 0
        r = d[:, 0] / d[:, 1]
        lo, hi = F.ci(r)
        out.update(share=float(num.mean() / den.mean()), share_ci=[float(lo), float(hi)])
    else:
        out.update(share=None, share_ci=None)
    return out


def mce_of(F, c: str, ref: str) -> dict:
    """mCE of c against ref (sum over S1-S4 of the Chamfer ratio, mean over the five conditions) with its CI, as sbev.report."""
    A = F.boot([F.data[(c, r)]["cd"] for r in ROWS21])
    B = F.boot([F.data[(ref, r)]["cd"] for r in ROWS21])
    idx = {r: i for i, r in enumerate(ROWS21)}
    ce = lambda M, cond: M[:, [idx[f"{cond}_s{l}"] for l in (1, 2, 3, 4)]].sum(1)      # noqa: E731
    draws = np.mean([ce(A, cond) / ce(B, cond) for cond in CONDITIONS], axis=0)
    point = float(np.mean([sum(F.cd(c, f"{cond}_s{l}") for l in (1, 2, 3, 4)) / sum(F.cd(ref, f"{cond}_s{l}") for l in (1, 2, 3, 4)) for cond in CONDITIONS]))
    lo, hi = F.ci(draws)
    return {"mce": point, "ci": [float(lo), float(hi)]}


def compute(F) -> dict:
    out = {"rows": {}, "groups": {}, "mce": {}, "share": {}}
    pairs = {"cfar1_minus_cfar5": (ONE, FIVE), "cfar1_minus_grt": (ONE, GRT)}
    for r in ROWS21 + SINGLE:
        out["rows"][r] = {n: {"cd": stat(F, a, b, [r], "cd"), "f": stat(F, a, b, [r], "f")} for n, (a, b) in pairs.items()}
    for g, rows in {**GROUPS, "all_21": list(ROWS21), "degraded_20": [r for r in ROWS21 if r != "clean"]}.items():
        out["groups"][g] = {n: {"cd": stat(F, a, b, rows, "cd"), "f": stat(F, a, b, rows, "f")} for n, (a, b) in pairs.items()}
        out["share"][g] = share(F, rows)
    out["mce"] = {"cfar1_vs_cfar5": mce_of(F, ONE, FIVE), "grt_vs_cfar5": mce_of(F, GRT, FIVE), "cfar1_vs_grt": mce_of(F, ONE, GRT)}
    out["means"] = {c: {r: [F.cd(c, r), F.f(c, r)] for r in ROWS21 + SINGLE} for c in (ONE, FIVE, GRT)}
    return out


def cell(v: dict, n: int = 3) -> str:
    lo, hi = v["ci"]
    return f"{v['diff']:+.{n}f} [{lo:+.{n}f}, {hi:+.{n}f}]" + ("*" if lo > 0 or hi < 0 else "")


def markdown(res: dict, fold: str) -> str:
    m = res["mce"]
    f = lambda d: f"{d['mce']:.3f} [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}]"        # noqa: E731
    L = [f"# C+R-CFAR-1 (1 sweep) against C+R-CFAR (5 sweeps) and C+R-GRT, fold {fold} (Amendment A, section 5 control)\n",
         f"Generated by `sbev/cfar1_control.py` on {time.strftime('%Y-%m-%d %H:%M')} from the stored Track A records (CPU). Differences are signed (first minus second); "
         "Chamfer in m (negative = the first is better), F@0.5 (positive = the first is better); 95% paired 10 s block-bootstrap CI; `*` = the CI excludes 0. "
         "Each model at its own `cd_min` / `F-max` from clean validation. Seed 0, single run per column.\n",
         "## mCE (reference C+R-CFAR = 1)\n", "| model | mCE [CI] |", "|---|---|",
         f"| C+R-CFAR-1 (1 sweep) | {f(m['cfar1_vs_cfar5'])} |", f"| C+R-GRT | {f(m['grt_vs_cfar5'])} |",
         f"\nWith C+R-GRT as the reference, C+R-CFAR-1 has mCE {f(m['cfar1_vs_grt'])}.\n",
         "## By condition (mean over S1-S4; Chamfer m)\n",
         "| condition | CFAR-1 | CFAR-5 | GRT | CFAR-1 - CFAR-5 | CFAR-1 - GRT | edge = GRT - CFAR-5 (positive: CFAR-5 better) | share of the edge the sweeps explain |", "|---|---:|---:|---:|---|---|---|---|"]
    rows_of = {**GROUPS, "all_21": list(ROWS21), "degraded_20": [r for r in ROWS21 if r != "clean"]}
    for g in list(GROUPS) + ["degraded_20", "all_21"]:
        rs = rows_of[g]
        mean = {c: np.mean([res["means"][c][r][0] for r in rs]) for c in (ONE, FIVE, GRT)}
        s = res["share"][g]
        sh = "no CFAR edge (GRT better or tie)" if s["share"] is None else f"{s['share']:.2f} [{s['share_ci'][0]:.2f}, {s['share_ci'][1]:.2f}]"
        d = res["groups"][g]
        L.append(f"| {g} | {mean[ONE]:.3f} | {mean[FIVE]:.3f} | {mean[GRT]:.3f} | {cell(d['cfar1_minus_cfar5']['cd'])} | {cell(d['cfar1_minus_grt']['cd'])} | "
                 f"{s['edge']:+.3f} [{s['edge_ci'][0]:+.3f}, {s['edge_ci'][1]:+.3f}] | {sh} |")
    L += ["", "## By condition, F@0.5\n", "| condition | CFAR-1 - CFAR-5 | CFAR-1 - GRT |", "|---|---|---|"]
    for g in list(GROUPS) + ["degraded_20", "all_21"]:
        d = res["groups"][g]
        L.append(f"| {g} | {cell(d['cfar1_minus_cfar5']['f'])} | {cell(d['cfar1_minus_grt']['f'])} |")
    L += ["", "## Per row (Chamfer m | F@0.5)\n", "| row | CFAR-1 - CFAR-5 (m) | CFAR-1 - GRT (m) | CFAR-1 - CFAR-5 (F) | CFAR-1 - GRT (F) |", "|---|---|---|---|---|"]
    for r, d in res["rows"].items():
        a, b = d["cfar1_minus_cfar5"], d["cfar1_minus_grt"]
        L.append(f"| {r} | {cell(a['cd'])} | {cell(b['cd'])} | {cell(a['f'])} | {cell(b['f'])} |")
    return "\n".join(L) + "\n"


def main() -> None:
    from iq1m_paths import DATA
    from sbev.report import load_folds
    op, folds, Fs = load_folds()
    if "fifth" not in Fs or ONE not in Fs["fifth"].cols:
        raise SystemExit("fold fifth has no C+R-CFAR-1 records yet: run the offline scoring first")
    res = compute(Fs["fifth"])
    out = Path(DATA) / "results/v4_amend/cfar1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cfar1_control.json").write_text(json.dumps(res, indent=1))
    (out / "cfar1_control.md").write_text(markdown(res, "fifth"))
    print(markdown(res, "fifth"))


if __name__ == "__main__":
    main()
