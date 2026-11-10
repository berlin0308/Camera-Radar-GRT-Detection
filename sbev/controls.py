"""Protocol v4 Amendment A, section 5, the two CPU controls (docs/designs/v4-amendment-strata.md):

  prior   No-sensor prior row. The scoreboard's fixed map from training rows (`fixed`, n = selection.json n_cd, chosen on validation) scored with the scoreboard's Chamfer on exactly
          the v4 test frames of each fold. GT is the clean LiDAR frame in every row, so the prior's number does not depend on the row: one value per fold. Reference lines: that prior
          and the empty map (ON_EMPTY bins x range resolution = 5.59 m). For every column and row: mean Chamfer minus both references, with the paired 10 s block bootstrap CI.
  phi     Follow the failing sensor. Per frame e_C, e_R, e_F = Chamfer of C (camera only), R-GRT, C+R-GRT (the columns' own cd_min). Frames with |e_C - e_R| < gap are excluded
          (gap = 0.2 m ASSUMED in the amendment; the excluded share is reported). phi = clip((e_F - min) / (max - min), 0, 1): 0 follows the better single sensor, 1 the worse.
          Per row and fold: mean phi over the kept frames (CI: block bootstrap of the ratio sum(phi) / count), the share of kept frames with e_F above both. A row "follows the worse
          sensor" if the CI lower bound of mean phi is above 0.5. Descriptive, no pass bar.

Both read only Track A records on the development folds; no strata, no motion label, no AP. CPU only (nice 19, <= 8 workers).

  SCOREBOARD_PROFILE=v31 SCOREBOARD_ROOT=$IQ1M_DATA/scoreboard_v4 python -m sbev.controls --jobs 8      # writes $IQ1M_DATA/results/v4_amend/controls.json and prints the markdown
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

GAP_M = 0.2           # ASSUMED (amendment section 5)
PHI_COLS = ("sbev_c", "rgrt", "sbev_grt")      # camera only, R-GRT, C+R-GRT; MetaBEV is added where scored


def phi_stats(e_c: np.ndarray, e_r: np.ndarray, e_f: np.ndarray, gap: float = GAP_M) -> dict:
    """Per-frame phi, the kept mask and the above-both flag (all [N])."""
    lo, hi = np.minimum(e_c, e_r), np.maximum(e_c, e_r)
    keep = np.abs(e_c - e_r) >= gap
    den = np.where(keep, hi - lo, 1.0)
    phi = np.where(keep, np.clip((e_f - lo) / den, 0.0, 1.0), 0.0)
    above = keep & (e_f > hi)
    return {"phi": phi, "keep": keep.astype(float), "above": above.astype(float)}


def ratio_ci(F, num: np.ndarray, den: np.ndarray) -> tuple:
    """Point estimate and 95% percentile CI of sum(num) / sum(den) over frames, block bootstrap with the fold's shared weights."""
    d = F.boot([num, den])
    r = d[:, 0] / np.where(d[:, 1] > 0, d[:, 1], np.nan)
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return float(num.sum() / den.sum()) if den.sum() > 0 else float("nan"), float(lo), float(hi)


def _prior_frame(a: tuple) -> float:
    from scoreboard.baselines import full_record
    from scoreboard.metrics import COLUMNS
    return float(full_record(a)[COLUMNS.index("chamfer_m")])


def frames_of(fold: str, F) -> list:
    """(trace, row) of the Fold's frames, in the order of its series (traces pooled in order)."""
    from scoreboard.defs import FOLDS
    ref = next(iter(F.data.values()))
    tr = [t for t, ts in zip(FOLDS[fold], ref["ts"]) for _ in range(len(ts))]
    rows = ref["rows"]
    assert len(tr) == len(rows)
    return list(zip(tr, [int(r) for r in rows]))


def prior_per_frame(fold: str, F, jobs: int) -> tuple:
    from scoreboard.defs import DATA
    base = DATA / "scoreboard/baselines" / fold          # the frozen training-row maps live in the original scoreboard root
    n = json.load(open(base / "selection.json"))["fixed"]["n_cd"]
    args = [(str(base / "orders/fixed.npy"), n, t, r) for t, r in frames_of(fold, F)]
    with mp.get_context("spawn").Pool(jobs) as pool:
        cd = np.array(pool.map(_prior_frame, args, chunksize=16))
    return cd, n


def delta_ci(F, series: np.ndarray, ref) -> tuple:
    """Mean of (series - ref) with the percentile CI; ref is a vector or a scalar."""
    diff = series - ref
    d = F.boot([diff])[:, 0]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def run(jobs: int) -> dict:
    from scoreboard.defs import ON_EMPTY, RES
    from sbev.common import ROWS21
    from sbev.report import load_folds
    _, folds, Fs = load_folds()
    empty = ON_EMPTY * RES
    out = {"gap_m": GAP_M, "empty_map_m": empty, "folds": {}}
    for f in folds:
        F = Fs[f]
        prior, n = prior_per_frame(f, F, jobs)
        o = {"prior_n": n, "prior_mean_m": float(prior.mean()), "prior_ci": [float(x) for x in np.percentile(F.boot([prior])[:, 0], [2.5, 97.5])], "rows": {}, "phi": {}}
        for (c, r), d in F.data.items():
            o["rows"].setdefault(c, {})[r] = {"mean_m": float(d["cd"].mean()), "vs_prior": delta_ci(F, d["cd"], prior), "vs_empty": delta_ci(F, d["cd"], empty)}
        for fused in [c for c in ("sbev_grt", "sbev_grt_md") if c in F.cols]:
            o["phi"][fused] = {}
            for r in ROWS21:
                s = phi_stats(F.data[("sbev_c", r)]["cd"], F.data[("rgrt", r)]["cd"], F.data[(fused, r)]["cd"])
                m, lo, hi = ratio_ci(F, s["phi"], s["keep"])
                ab, alo, ahi = ratio_ci(F, s["above"], s["keep"])
                o["phi"][fused][r] = {"phi": [m, lo, hi], "above_both": [ab, alo, ahi], "kept_share": float(s["keep"].mean()), "worse": bool(lo > 0.5)}
        out["folds"][f] = o
    return out


def markdown(res: dict) -> str:
    L = ["## No-sensor prior and empty map\n",
         f"Empty map = {res['empty_map_m']:.2f} m. Prior = scoreboard `fixed` map (n from validation), scored on the v4 test frames. Mean Chamfer (m) with the 95% CI; the prior does not depend on the row.\n",
         "| fold | prior n | prior (m) | CI |", "|---|---:|---:|---|"]
    for f, o in res["folds"].items():
        L.append(f"| {f} | {o['prior_n']} | {o['prior_mean_m']:.3f} | [{o['prior_ci'][0]:.3f}, {o['prior_ci'][1]:.3f}] |")
    L += ["", "Rows where a column's mean is above the empty map (worse than outputting nothing):\n", "| fold | column | rows above empty map |", "|---|---|---|"]
    for f, o in res["folds"].items():
        for c, rs in o["rows"].items():
            bad = [r for r, v in rs.items() if v["vs_empty"][1] > 0]
            L.append(f"| {f} | {c} | {', '.join(bad) if bad else 'none'} |")
    L += ["", f"## Follow the failing sensor (|e_C - e_R| >= {res['gap_m']} m kept; phi 0 = follows the better single sensor, 1 = the worse)\n"]
    for f, o in res["folds"].items():
        for fused, rs in o["phi"].items():
            L += [f"### {f}, {fused}\n", "| row | kept | mean phi [CI] | above both | follows worse |", "|---|---:|---:|---:|---|"]
            for r, v in rs.items():
                p, a = v["phi"], v["above_both"]
                L.append(f"| {r} | {v['kept_share']:.2f} | {p[0]:.2f} [{p[1]:.2f}, {p[2]:.2f}] | {a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}] | {'yes' if v['worse'] else 'no'} |")
            L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    from iq1m_paths import DATA
    res = run(a.jobs)
    out = Path(DATA) / "results/v4_amend"
    out.mkdir(parents=True, exist_ok=True)
    (out / "controls.json").write_text(json.dumps(res, indent=1))
    print(markdown(res))


if __name__ == "__main__":
    main()
