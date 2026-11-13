"""docs/v4-trackA-results.md from the v4 store's records (docs/experiments.md "Protocol v4"). Needs SCOREBOARD_PROFILE=v31 and SCOREBOARD_ROOT = the v4 store.

Every number is Chamfer (m) at the column's `cd_min` (chosen on clean validation frames) or F@0.5 on the same frames, every 4th GT row of the fold's test traces. Per fold:
  CE_c  = sum_s CD(model, c, s) / sum_s CD(C+R-CFAR, c, s), s = S1..S4;  mCE = mean over night, rain, snow, smoke, mud   (reference: C+R-CFAR, so its mCE is 1)
  RR_c  = sum_s F(model, c, s) / (4 F(model, clean));  mRR = mean over the five conditions
  worst row = max over the 21 rows of the row's mean Chamfer
Paired 10 s block bootstrap (2,000 resamples, scripts/protocol_v3_report.py) for every difference. Verdicts are the pre-registered table, applied as written.

  python -m sbev.report
"""
import json
import time
from pathlib import Path

import numpy as np

from scoreboard.defs import FOLDS, PROFILE, ROOT
from scoreboard.metrics import COLUMNS as MCOLS
from sbev.common import COLUMNS, CONDITIONS, FAILURE_ROWS, MODE, ROWS21, sb_root_v4
from sbev.data import row_spec, shard_key
from sbev.budget import ledger_rows
from sbev.report_conditions import conditions_section

REPO = Path(__file__).resolve().parents[1]
FOLD_NAMES = ["fifth", "central", "ptbreeze"]
MAIN = ["sbev_c", "rgrt", "sbev_cfar", "sbev_grt"]
REF = "sbev_cfar"
CD, F05 = MCOLS.index("chamfer_m"), MCOLS.index("f05")


def skind(col: str) -> str:
    return {"sbev_c": "none", "rgrt": "radar"}.get(col, "grt")


def per_frame(col: str, fold: str, seed: int, row: str, op: str = "cdmin") -> dict:
    """{'cd', 'f', 'ts', 'rows'}: per-frame values of a column on a row, test traces pooled in order."""
    key = shard_key(row_spec(row), skind(col))
    cd, f, ts, rows = [], [], [], []
    for t in FOLDS[fold]:
        z = np.load(ROOT / "records/test" / fold / f"s{seed}" / f"{col}_{MODE}__{op}" / f"{key}__{t.replace('/', '_')}.npz")
        cd.append(z["rec"][:, CD])
        f.append(z["rec"][:, F05])
        ts.append(z["ts"])
        rows.append(z["row"])
    return {"cd": np.concatenate(cd), "f": np.concatenate(f), "ts": ts, "rows": np.concatenate(rows)}


def boot_tools():
    from scripts.protocol_v3_report import blocks, boot_means, ci, resample_weights
    return blocks, boot_means, ci, resample_weights


class Fold:
    """All frame-level series of one fold, one block structure, one set of resampling weights, shared by every column."""

    def __init__(self, fold: str, cols: dict) -> None:
        self.fold, self.cols = fold, cols       # cols: column -> seed
        blocks, self.boot_means, self.ci, rw = boot_tools()
        self.data, self.mean = {}, {}
        for c, seed in cols.items():
            names = list(ROWS21) + ([] if c in ("sbev_c", "rgrt") else list(FAILURE_ROWS))
            for r in names:
                self.data[(c, r)] = per_frame(c, fold, seed, r)
        ref = next(iter(self.data.values()))
        self.bid, nb = blocks({t: ts for t, ts in zip(FOLDS[fold], ref["ts"])})
        self.W = rw(nb)
        for k, d in self.data.items():
            assert np.array_equal(d["rows"], ref["rows"]), f"{k}: frames differ"
            self.mean[k] = (float(d["cd"].mean()), float(d["f"].mean()))

    def boot(self, series: list) -> np.ndarray:
        """series: per-frame vectors on the fold's frames -> [NB, k] resampled means."""
        return self.boot_means(np.stack(series), self.bid, self.W)

    def cd(self, c: str, r: str) -> float:
        return self.mean[(c, r)][0]

    def f(self, c: str, r: str) -> float:
        return self.mean[(c, r)][1]


def ce_table(F: Fold, c: str, ref: str = REF) -> dict:
    """CE per condition, mCE, RR per condition, mRR, worst row, and the mCE bootstrap draws against the reference."""
    out = {"ce": {}, "rr": {}}
    for cond in CONDITIONS:
        rows = [f"{cond}_s{l}" for l in (1, 2, 3, 4)]
        out["ce"][cond] = sum(F.cd(c, r) for r in rows) / sum(F.cd(ref, r) for r in rows)
        out["rr"][cond] = sum(F.f(c, r) for r in rows) / (4 * F.f(c, "clean"))
    out["mce"], out["mrr"] = float(np.mean(list(out["ce"].values()))), float(np.mean(list(out["rr"].values())))
    out["worst"] = max(F.cd(c, r) for r in ROWS21)
    out["worst_row"] = max(ROWS21, key=lambda r: F.cd(c, r))
    return out


def mce_boot(F: Fold, c: str, ref: str = REF) -> tuple:
    """Bootstrap draws of mCE(c against ref) and of worst(c) - worst(ref), with the point estimates."""
    A = F.boot([F.data[(c, r)]["cd"] for r in ROWS21])
    B = F.boot([F.data[(ref, r)]["cd"] for r in ROWS21])
    idx = {r: i for i, r in enumerate(ROWS21)}
    mce = np.mean([A[:, [idx[f"{cond}_s{l}"] for l in (1, 2, 3, 4)]].sum(1) / B[:, [idx[f"{cond}_s{l}"] for l in (1, 2, 3, 4)]].sum(1) for cond in CONDITIONS], axis=0)
    return mce, A.max(1) - B.max(1)


def verdicts(F: Fold, grt: str = "sbev_grt") -> dict:
    ci = F.ci
    clean = F.boot([F.data[(grt, "clean")]["cd"] - F.data[(REF, "clean")]["cd"]])[:, 0]
    mce, dworst = mce_boot(F, grt)
    t = ce_table(F, grt)
    r = ce_table(F, REF)
    out = {"c1_clean_diff": F.cd(grt, "clean") - F.cd(REF, "clean"), "c1_clean_ci": ci(clean), "mce": t["mce"], "mce_ci": ci(mce), "worst_diff": t["worst"] - r["worst"], "worst_diff_ci": ci(dworst)}
    out["c1_clean"] = out["c1_clean_ci"][1] < 0
    out["c1_clean_kill"] = out["c1_clean_ci"][1] >= 0 or out["c1_clean_diff"] >= 0
    out["c1_degraded"] = t["mce"] < 1 and t["worst"] < r["worst"]
    # C2: C+R-GRT no worse than min(R-GRT, C) on the same frames
    rows, tol, per = 0, 0, {}
    for r_ in ROWS21:
        best = min(F.cd("rgrt", r_), F.cd("sbev_c", r_))
        d = F.boot([F.data[(grt, r_)]["cd"] - (F.data[("rgrt", r_)]["cd"] if F.cd("rgrt", r_) <= F.cd("sbev_c", r_) else F.data[("sbev_c", r_)]["cd"])])[:, 0]
        ok = F.cd(grt, r_) <= best
        ok_tol = ci(d)[0] <= 0
        rows += ok
        tol += ok_tol
        per[r_] = (F.cd(grt, r_), F.cd("rgrt", r_), F.cd("sbev_c", r_), ok, ok_tol)
    out.update({"c2_rows": rows, "c2_rows_tolerant": tol, "c2": rows >= 19, "c2_per_row": per})
    return out


def fmt(x, n=3):
    return f"{x:.{n}f}"


def load_folds() -> tuple:
    """(operating points, folds that have the four main columns, {fold: Fold} with seed-0 series of every scored column)."""
    if PROFILE != "v31" or ROOT.resolve() != sb_root_v4().resolve():
        raise SystemExit(f"SCOREBOARD_PROFILE=v31 and SCOREBOARD_ROOT={sb_root_v4()} are required")
    op = json.load(open(ROOT / "opoints.json"))
    have = {f: {c for c in COLUMNS if f"{c}_{MODE}" in op.get(f, {}).get("s0", {})} for f in FOLD_NAMES}
    folds = [f for f in FOLD_NAMES if {"sbev_c", "rgrt", "sbev_cfar", "sbev_grt"} <= have[f]]
    Fs = {}
    for f in folds:
        cols = {c: 0 for c in COLUMNS if c in have[f] and c != "sbev_grt_md"}
        if "sbev_grt_md" in have[f]:
            cols["sbev_grt_md"] = 0
        Fs[f] = Fold(f, cols)
    return op, folds, Fs


def main() -> None:
    op, folds, Fs = load_folds()
    gpu_h = sum(r["gpu_s"] for r in ledger_rows(ROOT / "ledger")) / 3600       # the Track A line; the own lines (OWN_LINES: amend, explore, realworld) have their own
    L = ["# Protocol v4, Track A: C+R-GRT against C+R-CFAR in Simple-BEV (results)\n",
         f"Generated by `sbev/report.py` on {time.strftime('%Y-%m-%d %H:%M')} from `$IQ1M_DATA/scoreboard_v4`. Protocol: `docs/experiments.md` \"Protocol v4\" (written before any score). "
         f"Folds with all four columns: {', '.join(folds) or 'none'}. Every Simple-BEV column starts from the nuScenes camera encoder (non-commercial terms): not for the Oshkosh deliverable. "
         f"GPU-h used (Track A ledger line, wall time x 1 GPU, failed steps included): **{gpu_h:.1f}** (approved 157, extended by Po-Lin to about 171, queue stop raised to 178 on 2026-11-11 for the seed-1 C+R-CFAR forwards).\n"]
    V = {f: verdicts(Fs[f]) for f in folds}
    # ---- verdict table
    L += ["## Verdicts, as pre-registered\n", "| claim | pass condition | " + " | ".join(folds) + " | verdict |", "|---|---|" + "---|" * (len(folds) + 1)]
    allf = len(folds) == 3
    def row(name, cond, cells, ok):
        L.append(f"| {name} | {cond} | " + " | ".join(cells) + f" | {'**PASS**' if ok and allf else ('KILL' if allf else 'incomplete')} |")
    row("C1, clean", "C+R-GRT below C+R-CFAR, CI excluding 0, every fold", [f"{fmt(V[f]['c1_clean_diff'])} m, CI [{fmt(V[f]['c1_clean_ci'][0])}, {fmt(V[f]['c1_clean_ci'][1])}] {'pass' if V[f]['c1_clean'] else 'fail'}" for f in folds],
        all(V[f]["c1_clean"] for f in folds))
    row("C1, degraded", "mCE < 1 and a lower worst row, every fold", [f"mCE {fmt(V[f]['mce'])} [{fmt(V[f]['mce_ci'][0])}, {fmt(V[f]['mce_ci'][1])}], worst Δ {V[f]['worst_diff']:+.3f} {'pass' if V[f]['c1_degraded'] else 'fail'}" for f in folds],
        all(V[f]["c1_degraded"] for f in folds))
    row("C2", ">= 19 of 21 rows, every fold", [f"{V[f]['c2_rows']} / 21 (CI tolerance: {V[f]['c2_rows_tolerant']}) {'pass' if V[f]['c2'] else 'fail'}" for f in folds], all(V[f]["c2"] for f in folds))
    L += ["\nC2 is read on row means (C+R-GRT not above min(R-GRT, C) on the same frames); the count in brackets lets a row pass when the paired CI of the difference includes 0. "
          "A kill on any fold kills the claim. Final folds: not touched.\n"]
    # ---- per fold tables
    for f in folds:
        F = Fs[f]
        L += [f"## Fold {f}\n", "### Chamfer (m) per row at `cd_min`; F@0.5 in the second table\n", "| row | " + " | ".join(COLUMNS[c][0] for c in MAIN) + " |", "|---|" + "---:|" * len(MAIN)]
        for r in ROWS21:
            L.append(f"| {r} | " + " | ".join(fmt(F.cd(c, r)) for c in MAIN) + " |")
        L += ["", "| row | " + " | ".join(COLUMNS[c][0] for c in MAIN) + " |", "|---|" + "---:|" * len(MAIN)]
        for r in ROWS21:
            L.append(f"| {r} | " + " | ".join(fmt(F.f(c, r)) for c in MAIN) + " |")
        L += ["", "### CE, mCE, mRR, worst row (reference C+R-CFAR; R-GRT is a single sensor, listed for reading)\n", "| column | " + " | ".join(f"CE {c}" for c in CONDITIONS) + " | mCE | mRR | worst row (m) |", "|---|" + "---:|" * (len(CONDITIONS) + 3)]
        for c in MAIN + (["sbev_grt_md"] if "sbev_grt_md" in F.cols else []):
            t = ce_table(F, c)
            L.append(f"| {COLUMNS[c][0]} | " + " | ".join(fmt(t["ce"][k]) for k in CONDITIONS) + f" | {fmt(t['mce'])} | {fmt(t['mrr'])} | {fmt(t['worst'])} ({t['worst_row']}) |")
        L += ["", "### C2 rows: C+R-GRT against min(R-GRT, C)\n", "| row | C+R-GRT | R-GRT | C | best single | no worse | CI tolerant |", "|---|---:|---:|---:|---|---|---|"]
        for r, (g, rg, cc, ok, okt) in V[f]["c2_per_row"].items():
            L.append(f"| {r} | {fmt(g)} | {fmt(rg)} | {fmt(cc)} | {'R-GRT' if rg <= cc else 'C'} | {'yes' if ok else 'NO'} | {'yes' if okt else 'NO'} |")
        L += ["", "### Sensor failure (camera absent: no image features; radar absent: empty radar input; no model trained on either)\n", "| column | camera absent | radar absent | clean |", "|---|---:|---:|---:|"]
        for c in ("sbev_cfar", "sbev_grt") + (("sbev_grt_md",) if "sbev_grt_md" in F.cols else ()):
            L.append(f"| {COLUMNS[c][0]} | {fmt(F.cd(c, 'camera_absent'))} / {fmt(F.f(c, 'camera_absent'))} | {fmt(F.cd(c, 'radar_absent'))} / {fmt(F.f(c, 'radar_absent'))} | {fmt(F.cd(c, 'clean'))} / {fmt(F.f(c, 'clean'))} |")
        L += ["", "(Chamfer m / F@0.5.)\n", "### Operating points (clean validation)\n", "| column | cd_min | F-max | cd_min on the grid edge |", "|---|---:|---:|---|"]
        for c in F.cols:
            e = op[f]["s0"][f"{c}_{MODE}"]
            L.append(f"| {COLUMNS[c][0]} | {e['cdmin']} | {e['fmax']} | {'yes' if e['cdmin_edge'] else 'no'} |")
        L.append("")
    # ---- secondary: MetaBEV dropout
    md = [f for f in folds if "sbev_grt_md" in Fs[f].cols]
    if md:
        L += ["## Pre-registered secondary: C+R-GRT with MetaBEV switched-modality training (reported whether or not C2 passes)\n", "| fold | clean Δ vs C+R-CFAR (CI) | mCE | worst row | C2 rows | camera absent | radar absent |", "|---|---|---:|---:|---:|---|---|"]
        for f in md:
            v = verdicts(Fs[f], "sbev_grt_md")
            L.append(f"| {f} | {v['c1_clean_diff']:+.3f} [{fmt(v['c1_clean_ci'][0])}, {fmt(v['c1_clean_ci'][1])}] | {fmt(v['mce'])} | {fmt(ce_table(Fs[f], 'sbev_grt_md')['worst'])} | {v['c2_rows']} / 21 | "
                     f"{fmt(Fs[f].cd('sbev_grt_md', 'camera_absent'))} | {fmt(Fs[f].cd('sbev_grt_md', 'radar_absent'))} |")
        L.append("")
    # ---- seed check
    if "s1" in op.get("fifth", {}) and "sbev_grt_CR" in op["fifth"]["s1"] and "sbev_cfar_CR" in op["fifth"]["s1"] and "fifth" in Fs:
        F1 = Fold("fifth", {"sbev_c": 0, "rgrt": 0, "sbev_cfar": 1, "sbev_grt": 1})
        L += ["## Seed check (fold fifth, C+R-GRT and C+R-CFAR only)\n", "| | seed 0 | seed 1 | seed-to-seed difference |", "|---|---:|---:|---:|"]
        F0 = Fs["fifth"]
        for c in ("sbev_cfar", "sbev_grt"):
            L.append(f"| {COLUMNS[c][0]} clean Chamfer (m) | {fmt(F0.cd(c, 'clean'))} | {fmt(F1.cd(c, 'clean'))} | {F1.cd(c, 'clean') - F0.cd(c, 'clean'):+.3f} |")
        g0, g1 = F0.cd("sbev_grt", "clean") - F0.cd("sbev_cfar", "clean"), F1.cd("sbev_grt", "clean") - F1.cd("sbev_cfar", "clean")
        gap = max(abs(F1.cd(c, "clean") - F0.cd(c, "clean")) for c in ("sbev_cfar", "sbev_grt"))
        L += [f"| clean C1 gap (GRT − CFAR) | {g0:+.3f} | {g1:+.3f} | {g1 - g0:+.3f} |", "",
              f"The clean C1 gap is {'larger' if abs(g0) > gap and abs(g1) > gap else 'NOT larger'} than the largest seed-to-seed difference of one column ({gap:.3f} m).\n"]
        v1 = verdicts(F1)
        L += [f"Seed 1 alone: C1 clean {'pass' if v1['c1_clean'] else 'fail'}, mCE {fmt(v1['mce'])}, C2 {v1['c2_rows']} / 21.\n"]
    seed1 = "s1" in op.get("fifth", {}) and "sbev_grt_CR" in op["fifth"]["s1"] and "sbev_cfar_CR" in op["fifth"]["s1"]
    L += conditions_section(Fs, folds, seed1)
    L += ["## Disclosures and what was not run\n",
          "- Every weather row is simulated, with radar degradation protocol v3.2 (`e682a06`); night radar = clean by construction; camera and LiDAR degradation unchanged. Rain, snow and smoke camera images depend on call order (see `docs/simple-bev-pilot-results.md`): each image set is made once, so every column sees the same pixels.",
          "- C+R-CFAR accumulates 5 ego-motion-compensated sweeps (pose from `_radar/pose.npz`, planar compensation, radar frame = LiDAR frame ASSUMED); C+R-GRT sees 1 frame. **The CFAR reference gets temporal context that GRT does not; this works against C1.**",
          "- C+R-CFAR's meta channels are validity, power, Doppler and sweep lag (4 of the official 16); the BEV loss is on the polar grid after resampling; the decoder is loaded from the camera-only nuScenes checkpoint (`sbev/released_init.py`); extrinsics ASSUMED identity; bf16 autocast.",
          "- One seed per column (seed check: fifth, C+R-GRT and C+R-CFAR only). R-GRT is GRT's probability map thresholded at its own clean-validation `cd_min`, on the quantised level grid.",
          "- Not run: C3 (C+L+R), Track B, Table 5 heads, the C+R-RA dense control, the GRT multi-frame aggregate, the rain S4 radome-film sensitivity row, the final folds.",
          # added after readout (v5 reporting addendum, PR #38, adopted by Po-Lin 2026-11-13; docs/results/explore-b7-insample.md)
          "- **Added after readout on 2026-11-13 (v5 reporting addendum, PR #38).** In-sample GRT maps (`docs/results/explore-b7-insample.md`, EXPLORATORY): GRT's occupancy map is about 30 % better in Chamfer on the frames GRT took gradients on than on its own validation part of the same traces (handheld 0.353 against 0.479 m, bike 0.531 against 0.768 m, at logit >= -4.0, R-GRT's operating point on fifth and central), and 68.5 / 69.0 / 70.7 % of the fusion training frames (fifth / central / ptbreeze) are such frames, while no validation or test frame is. C+R-GRT was therefore trained on a more accurate radar map than it was tested on, and C+R-CFAR was not. **This is a one-sided confound against C+R-GRT for C1 and C2**; its size in fusion Chamfer was not measured (no control run). The verdicts above are unchanged.\n"]
    text = "\n".join(L) + "\n"
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports/v4_trackA_report.md").write_text(text)
    (REPO / "docs/v4-trackA-results.md").write_text(text)
    json.dump({f: {k: v for k, v in V[f].items() if k != "c2_per_row"} for f in folds}, open(ROOT / "reports/v4_verdicts.json", "w"), indent=1, default=float)
    print(text[:2500], flush=True)
    print("V4 REPORT WRITTEN", flush=True)


if __name__ == "__main__":
    main()
