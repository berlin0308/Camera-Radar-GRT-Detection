"""Tier 2 summary tables from the store: operating points, F comparison on validation and test, tolerance AP, directed Chamfer, buckets, first-hit, swap control,
false-cell attribution, gate maps. Measurements only; PROPOSED rules stay labelled. Writes reports/tier2_summary.md.

  python -m scoreboard.report
"""
import json

import numpy as np

from scoreboard import store
from scoreboard.defs import COLUMNS, FOLDS, ROOT, SCEN, SEEDS, input_key, reference_only
from scoreboard.gate import _bootstrap
from scoreboard.load import records
from scoreboard.metrics import CURVE_VARS, tolerance_ap

FUSION = [("ralf", "CR"), ("raa_rc", "CR"), ("ralf", "CLR"), ("raa_rcl", "CLR")]
KEY_ROWS = ["clean", "night_s3", "rain_s3", "smoke_s3", "mud_s3", "lsector_s3", "hsmoke_s3", "night4_lsector3", "lidar_dropout"]
_W: dict = {}


def paired_gap(a, b, col="f05"):
    """Mean a − b with a paired block bootstrap CI, joined on (trace, frame)."""
    blocks, boot_means, ci, resample_weights = _bootstrap()
    j = a[["trace", "frame", "ts", col]].merge(b[["trace", "frame", col]], on=["trace", "frame"], suffixes=("_a", "_b"))
    bid, nb = blocks({t: g["ts"].to_numpy() for t, g in j.groupby("trace", sort=False)})
    if nb not in _W:
        _W[nb] = resample_weights(nb)
    d = (j[f"{col}_a"] - j[f"{col}_b"]).to_numpy(np.float64)
    lo, hi = ci(boot_means(d[None], bid, _W[nb])[:, 0])
    return float(d.mean()), lo, hi, len(j), nb


def fmt(d):
    return f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]" + (" includes 0" if d[1] <= 0 <= d[2] else "")


def _r_records(op, split):
    return ("R", "R", None) if op == "r1" else ("grt", None, "fmax")


def f_comparison(out):
    out.append("\n## Clean F@0.5: fusion minus R, paired bootstrap\n")
    out += ["On validation, each model's F-max was selected on `val_assigned`, so this compares validated operating points, not held-out ones. Test rows report the same pair.\n",
            "| fold | seed | split | operating point | RAA (R+C) − R | RALF (R+C) − R | n frames |", "|---|---|---|---|---|---|---|"]
    res = {}
    for fold in FOLDS:
        for seed in SEEDS:
            for split, row in (("val_clean", None), ("test", "clean")):
                for op in ("r1", "fmax"):
                    method, mode, ro = _r_records(op, split)
                    try:
                        r = records(method, mode, row or "clean", fold, None, split=split, op=ro, columns=["f05"])
                        a = records("raa_rc", "CR", row or "clean", fold, seed, split=split, op=op, columns=["f05"])
                        b = records("ralf", "CR", row or "clean", fold, seed, split=split, op=op, columns=["f05"])
                    except FileNotFoundError as e:
                        out.append(f"| {fold} | {seed} | {split} | {op} | missing: {e.filename} | | |")
                        continue
                    da, db = paired_gap(a, r), paired_gap(b, r)
                    res[f"{fold}|{seed}|{split}|{op}"] = {"raa_rc": da, "ralf": db}
                    out.append(f"| {fold} | {seed} | {split} | {op} | {fmt(da)} | {fmt(db)} | {da[3]} |")
    return res


def _means(df, cols):
    return {c: float(np.nanmean(df[c])) for c in cols}


def op_table(out):
    op = json.load(open(ROOT / "opoints.json"))
    out.append("\n## Operating points (F-max chosen on `val_assigned`; R1 stored)\n")
    out += ["| fold | column | R1 s0 / s1 | F-max s0 / s1 |", "|---|---|---|---|"]
    for fold in FOLDS:
        out.append(f"| {fold} | grt | prob ≥ 3/255 | {op[fold]['grt']['fmax']} |")
        for col in ("raa_rc_CR", "raa_rc_R", "raa_rcl_CLR", "raa_rcl_CR", "ralf_CLR", "ralf_CR", "ralf_R"):
            a, b = op[fold]["s0"][col], op[fold]["s1"][col]
            out.append(f"| {fold} | {col} | {a['r1']} / {b['r1']} | {a['fmax']} / {b['fmax']} |")


def ap_table(out):
    out.append("\n## Tolerance AP from threshold curves (`ap_grid_T`, grid −8 … +3), validation and test separately\n")
    out += ["| fold | seed | split | column | row | AP@0.25 | AP@0.5 | AP@1.0 |", "|---|---|---|---|---|---|---|---|"]
    def ap(fs):
        c = np.concatenate([np.load(f)["curve"] for f in fs])
        m = np.nanmean(c, 0)
        return [tolerance_ap(m[:, CURVE_VARS.index(f"p{n}")], m[:, CURVE_VARS.index(f"r{n}")]) for n in ("025", "05", "10")]
    for fold, ts in FOLDS.items():
        for seed in SEEDS:
            for split in ("val_clean", "val_assigned"):
                for col in ("raa_rc_CR", "ralf_CR", "raa_rcl_CLR", "ralf_CLR"):
                    fs = sorted((ROOT / "curves" / split / fold / f"s{seed}" / col).glob("*.npz"))
                    if fs:
                        a = ap(fs)
                        out.append(f"| {fold} | {seed} | {split} | {col} | all | {a[0]:.3f} | {a[1]:.3f} | {a[2]:.3f} |")
            for row in KEY_ROWS:
                for m, mode in FUSION:
                    col = f"{m}_{mode}"
                    if reference_only(m, mode, row):
                        continue
                    fs = [ROOT / "curves/test" / fold / f"s{seed}" / col / f"{input_key(row, mode)}__{t.replace('/', '_')}.npz" for t in ts]
                    if all(f.exists() for f in fs):
                        a = ap(fs)
                        out.append(f"| {fold} | {seed} | test | {col} | {row} | {a[0]:.3f} | {a[1]:.3f} | {a[2]:.3f} |")
        fs = [ROOT / "curves/test" / fold / "grt" / f"{input_key('clean', 'R').split('__')[0]}__{t.replace('/', '_')}.npz" for t in ts]
        if all(f.exists() for f in fs):
            a = ap(fs)
            out.append(f"| {fold} | | test | grt | clean | {a[0]:.3f} | {a[1]:.3f} | {a[2]:.3f} |")


def ap_fine_table(out):
    """How much the registered AP depends on its grid and on counting an empty frame as precision 0."""
    from scoreboard.defs import GRID
    from scoreboard.metrics import ap_with_prediction
    from scoreboard.offline import FINE_LEVELS, FINE_RS
    coarse = np.isin(FINE_LEVELS, np.round((GRID + 10) * 10).astype(int))
    out.append("\n## AP@0.5 sensitivity (added after scores had been seen; docs/experiments.md \"Scoreboard\")\n")
    out += ["Same frames on each line (every 40th GT row on test, every frame on `val_clean`). A: the registered definition, grid −8 … +3. B: the same convention on the 0.1 grid. C: 0.1 grid, frame-mean precision skipping frames with no prediction at that threshold.\n",
            "| fold | seed | split | row | column | A registered | B fine | C fine, frames with a prediction |", "|---|---|---|---|---|---|---|---|"]
    def line(fold, seed, split, row, col, fs):
        c = np.concatenate([np.load(f)["curve"] for f in fs])
        m = np.nanmean(c, 0)
        pi, ri = CURVE_VARS.index("p05"), CURVE_VARS.index("r05")
        keep = np.isin(FINE_LEVELS, np.round((GRID + 10) * 10).astype(int)) & coarse
        a, b = tolerance_ap(m[keep, pi], m[keep, ri]), tolerance_ap(m[:, pi], m[:, ri])
        out.append(f"| {fold} | {seed} | {split} | {row} | {col} | {a:.3f} | {b:.3f} | {ap_with_prediction(c):.3f} |")
    for fold, ts in FOLDS.items():
        for split in ("val_clean", "test"):
            for seed in SEEDS:
                for col, mode in (("raa_rc_CR", "CR"), ("ralf_CR", "CR"), ("raa_rcl_CLR", "CLR"), ("ralf_CLR", "CLR")):
                    if split == "val_clean":
                        fs = sorted((ROOT / "curves_fine/val_clean" / fold / f"s{seed}" / col).glob("*.npz"))
                        if fs and not col.endswith("CLR"):
                            line(fold, seed, split, "clean", col, fs)
                        continue
                    for row in FINE_RS:
                        if reference_only(col.rsplit("_", 1)[0], mode, row):
                            continue
                        fs = [ROOT / "curves_fine/test" / fold / f"s{seed}" / col / f"{input_key(row, mode)}__{t.replace('/', '_')}.npz" for t in ts]
                        if all(f.exists() for f in fs):
                            line(fold, seed, split, row, col, fs)
        for row in FINE_RS:
            fs = [ROOT / "curves_fine/test" / fold / "grt" / f"{input_key(row, 'R').split('__')[0]}__{t.replace('/', '_')}.npz" for t in ts]
            if all(f.exists() for f in fs):
                line(fold, "", "test", row, "grt", fs)


def split_tables(out):
    """Directed terms, buckets, first-hit on the rows Research asked about, at R1 and F-max."""
    cols = ["chamfer_m", "d_gt_m", "d_pred_m", "cells_pred", "on_empty", "f05", "p05", "r05", "f025", "f10", "fh_mae_m", "fh_cov", "fh_false", "fh_r05", "b0_10_chamfer_m", "b0_10_f05", "b0_10_cells_gt", "b10_22_chamfer_m", "b10_22_f05", "b10_22_cells_gt"]
    out.append("\n## Directed Chamfer, buckets, first-hit (test, seed 0 and 1; every 2nd GT row). Bucket means are over frames with GT in the bucket\n")
    out += ["| fold | seed | row | column | op | CD | GT→pred | pred→GT | cells | on_empty | F@.25 / .5 / 1 | P / R @.5 | 0–10 m CD / F | 10–22.4 m CD / F | first-hit MAE / cov / false / r@.5 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for fold in FOLDS:
        for seed in SEEDS:
            for row in KEY_ROWS:
                for op in ("r1", "fmax"):
                    for (m, mode), lab in list(COLUMNS.items()):
                        if m in ("C", "L") and op == "fmax":
                            continue
                        meth, mo, o = (m, mode, None if m in ("R", "C", "L") else op)
                        if m == "R" and op == "fmax":
                            meth, mo, o = "grt", None, "fmax"
                        try:
                            d = records(meth, mo, row, fold, None if m in ("R", "C", "L") or meth == "grt" else seed, op=o, columns=cols)
                        except FileNotFoundError:
                            continue
                        b0, b1 = d[d["b0_10_cells_gt"] > 0], d[d["b10_22_cells_gt"] > 0]
                        v = _means(d, cols)
                        ref = " †" if reference_only(m, mode, row) else ""
                        out.append(f"| {fold} | {seed} | {row} | {lab}{ref} | {op} | {v['chamfer_m']:.3f} | {v['d_gt_m']:.3f} | {v['d_pred_m']:.3f} | {v['cells_pred']:.0f} | {v['on_empty']:.3f} | {v['f025']:.3f} / {v['f05']:.3f} / {v['f10']:.3f} | {v['p05']:.3f} / {v['r05']:.3f} | "
                                   f"{np.nanmean(b0['b0_10_chamfer_m']):.3f} / {np.nanmean(b0['b0_10_f05']):.3f} | {np.nanmean(b1['b10_22_chamfer_m']):.3f} / {np.nanmean(b1['b10_22_f05']):.3f} | {v['fh_mae_m']:.3f} / {v['fh_cov']:.3f} / {v['fh_false']:.3f} / {v['fh_r05']:.3f} |")


def swap_table(out):
    out.append("\n## Swap control (R1; GT of the same trace ≥ 30 s away; every 8th GT row). A drop close to 0 means the map carries little frame-specific information\n")
    out += ["| fold | seed | row | column | CD matched / swapped | F@.5 matched / swapped |", "|---|---|---|---|---|---|"]
    for fold in FOLDS:
        for seed in SEEDS:
            for row in KEY_ROWS:
                for m, mode in FUSION:
                    try:
                        s = records(m, mode, row, fold, seed, op="swap", columns=["chamfer_m", "f05"])
                        r = records(m, mode, row, fold, seed, op="r1", columns=["chamfer_m", "f05"], frames=set(s["frame"].tolist()))
                    except FileNotFoundError:
                        continue
                    out.append(f"| {fold} | {seed} | {row} | {COLUMNS[(m, mode)]} | {r['chamfer_m'].mean():.3f} / {s['chamfer_m'].mean():.3f} | {r['f05'].mean():.3f} / {s['f05'].mean():.3f} |")


def attribution_table(out):
    out.append("\n## False cells at R1 by source and range (share of a frame's false cells; absolute count per frame in the last column)\n")
    out.append("Labels: which of L, C, R inputs lie within 0.5 m of the false cell (`none` = none of them: the model generated it). Every 8th GT row.\n")
    out += ["| fold | seed | row | column | none | L | C | R | L+C | L+R | C+R | L+C+R | 0–5 / 5–10 / 10–15 / 15–22.4 m | false cells per frame |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for fold, ts in FOLDS.items():
        for seed in SEEDS:
            for row in SCEN:
                for m, mode in FUSION:
                    col = f"{m}_{mode}"
                    fs = [ROOT / "attribution" / fold / f"s{seed}" / col / f"{input_key(row, mode)}__{t.replace('/', '_')}.npz" for t in ts]
                    if not all(f.exists() for f in fs):
                        continue
                    c = np.concatenate([np.load(f)["false_cells"] for f in fs]).astype(np.float64)   # [frames, labels, bands]
                    tot = c.sum(0)
                    n = tot.sum()
                    lab = tot.sum(1) / max(n, 1)
                    band = tot.sum(0) / max(n, 1)
                    out.append(f"| {fold} | {seed} | {row} | {COLUMNS[(m, mode)]} | " + " | ".join(f"{x:.2f}" for x in lab) + " | " + " / ".join(f"{x:.2f}" for x in band) + f" | {n / len(c):.0f} |")


def gate_maps(out):
    out.append("\n## GRLF gate weights by row (mean over FOV cells, every 40th GT row; order R, L, C, keep radar)\n")
    out += ["| fold | seed | row | mode | R | L | C | keep radar | keep radar, 0–10 m | keep radar, 10–22.4 m |", "|---|---|---|---|---|---|---|---|---|---|"]
    from scoreboard.defs import FOVM
    fov = FOVM.reshape(256, 4).any(1)
    near = int(10 / (0.0874 * 4))
    for fold, ts in FOLDS.items():
        for seed in SEEDS:
            for row in KEY_ROWS:
                for mode in ("CLR", "CR", "R"):
                    fs = [ROOT / "gates" / fold / f"s{seed}" / mode / f"{input_key(row, mode)}__{t.replace('/', '_')}.npz" for t in ts]
                    if not all(f.exists() for f in fs):
                        continue
                    w = np.concatenate([np.load(f)["w4"] for f in fs]).astype(np.float32) / 255.0   # [N, 4, 256, 64]
                    w = w[:, :, fov]
                    out.append(f"| {fold} | {seed} | {row} | {mode} | " + " | ".join(f"{w[:, k].mean():.3f}" for k in range(4)) + f" | {w[:, 3, :, :near].mean():.3f} | {w[:, 3, :, near:].mean():.3f} |")


def residual_table(out):
    """CAPRA output minus GRT logit on the same radar variant, cells where neither side clips, every 40th GT row."""
    from scoreboard.defs import FOV_COLS, N_RNG, RES
    from scoreboard.load import residual
    near = int(10 / RES)
    out.append("\n## CAPRA residual: output minus GRT logit (logits; cells where neither side clips, every 40th GT row)\n")
    out += ["| fold | seed | row | column | mean | mean abs, 0-10 m | mean abs, 10-22.4 m | share positive | unclipped cells |", "|---|---|---|---|---|---|---|---|---|"]
    for fold, ts in FOLDS.items():
        for seed in SEEDS:
            for row in KEY_ROWS:
                for m, mode in (("raa_rc", "CR"), ("raa_rc", "R"), ("raa_rcl", "CLR")):
                    tot = np.zeros(6)
                    for t in ts:
                        for _, d, ok in residual(m, row, fold, seed, t, mode=mode, frames=range(0, 10**7, 40)):
                            a, o = np.abs(d), ok
                            tot += [float(d[o].sum()), float(a[:, :near][o[:, :near]].sum()), float(o[:, :near].sum()), float(a[:, near:][o[:, near:]].sum()), float(o[:, near:].sum()), float((d[o] > 0).sum())]
                    n = tot[2] + tot[4]
                    if n:
                        out.append(f"| {fold} | {seed} | {row} | {m}_{mode} | {tot[0] / n:+.3f} | {tot[1] / max(tot[2], 1):.3f} | {tot[3] / max(tot[4], 1):.3f} | {tot[5] / n:.3f} | {n / (len(FOV_COLS) * N_RNG):.0f} frames' worth |")


def main() -> None:
    out = ["# Scoreboard Tier 2 summary\n", "Exploratory, development folds. Measurements only: `PROPOSED` rules are labelled, and nothing here adopts one. Validation selects, test reports. † = reference only (rule 1).\n"]
    res = {}
    op_table(out)
    res["clean_f"] = f_comparison(out)
    ap_table(out)
    ap_fine_table(out)
    split_tables(out)
    swap_table(out)
    attribution_table(out)
    gate_maps(out)
    residual_table(out)
    store.save_text(ROOT / "reports" / "tier2_summary.md", "report", "\n".join(out) + "\n")
    store.save_json(ROOT / "reports" / "tier2_summary.json", "report", res)
    print("REPORT DONE", flush=True)


if __name__ == "__main__":
    main()
