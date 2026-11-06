"""Protocol v3.1 tables (docs/designs/baselines-clean-split.md): measurements only. Validation selects, test only reports. Gate: PROPOSED.

  python -m scoreboard.v31_report --seeds 0        # reports/long.csv, ecdf_<fold>.npz + .png, old_vs_new.json, ablation.json, v31_report.md, v31_rows.md

Fixed maps and R, C, L are read from the old store: their definitions and frames did not change. Every column is scored on the same frames, every 4th GT row (plan.json). A cell that
does not exist is left out of long.csv and shown as `-`, never as a number. Every read names its store.
"""
import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from scoreboard import store
from scoreboard.defs import COLUMNS, DATA, FOLDS, PROFILE, ROOT, SCEN, V31_MODES, nc_derived, old_metrics_name, reference_only
from scoreboard.gate import skill_arrays, state
from scoreboard.load import records

OLD = DATA / "scoreboard"
ECDF_M = np.arange(0.0, 12.0001, 0.05)
TIERS = {"0 clean": ["clean"],
         "1 seen S2-S3": [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (2, 3)] + ["lsector_s2", "lsector_s3", "lidar_dropout"],
         "2 unseen S1 / S4": [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (1, 4)] + ["lsector_s1", "lsector_s4", "smokeplume_s4", "night4_lsector3"],
         "3 unseen simulator": ["hsmoke_s2", "hsmoke_s3", "hsmoke_s4"]}
KEY_ROWS = ["clean", "night_s3", "rain_s3", "snow_s3", "smoke_s3", "mud_s3", "lsector_s3", "lidar_dropout", "hsmoke_s3"]
DEGRADED_L = [r for r in SCEN if r not in ("clean", "night_s1", "night_s2", "night_s3", "night_s4")]
OPS = ("r1", "fmax", "cdmin")
FIELDS = ["method", "mode", "column", "row", "fold", "seed", "op", "threshold", "frames", "blocks", "cd", "cd_lo", "cd_hi", "cd_median", "cd_q25", "cd_q75", "d_gt", "d_pred", "f05", "f05_lo", "f05_hi", "p05", "r05",
          "on_empty", "cells_pred", "ss_cd", "ss_cd_lo", "ss_cd_hi", "ss_f", "ss_f_lo", "ss_f_hi", "gate", "d_cd_vs_R", "d_cd_vs_R_lo", "d_cd_vs_R_hi", "d_f_vs_R", "d_f_vs_R_lo", "d_f_vs_R_hi", "reference_only", "nc_derived", "port"]
COLS = ["chamfer_m", "d_gt_m", "d_pred_m", "f05", "p05", "r05", "on_empty", "cells_pred"]
PORTS = ("entropy", "raf")
BINARY = ("C", "L", "rcfar")      # one operating point
CAPTION = ("Training differs across columns, by each recipe: CAPRA (R+C) 320,000 draws, CAPRA (R+C+L) 128,000 more from a warm start, GRLF-type heads at most 192,000; CAPRA uses its final weights, the others a validation-selected `best.pt`. "
           "Recipes were chosen earlier on data that included final traces and on these folds, and development exposure differs by method. On fold ptbreeze all weather training and all validation frames are handheld. R1 favours radar-anchored heads by construction; a fair cross-head read is Chamfer at `cd_min` and F at F-max. "
           "`hsmoke_*` rows are CC BY-NC derived (rule 11). L and C+L+R on clean and night rows are reference only (rule 1). Entropy-steered fusion and RAF-style reliability are **our ports**, with no claim to reproduce those papers' numbers. Old results stay in place and were trained with final-trace frames.")


def stride() -> int:
    return json.load(open(ROOT / "plan.json"))["stride"]


def seed1_stride() -> int | None:
    return json.load(open(ROOT / "plan.json")).get("seed_stride", {}).get("1")


def boot():
    from scripts.protocol_v3_report import blocks, boot_means, ci, resample_weights
    return blocks, boot_means, ci, resample_weights


_W: dict = {}


def weights(nb: int):
    if nb not in _W:
        _W[nb] = boot()[3](nb)
    return _W[nb]


def on_rows(df, st: int):
    return df[df["frame"] % st == 0].reset_index(drop=True)


def load_cell(method, mode, row, fold, seed, op, st, columns=None):
    """Per-frame records of a column on the frames every column shares. None if the cell does not exist. Each branch names the store it reads."""
    columns = columns or COLS
    try:
        if method in ("R", "C", "L"):
            return on_rows(records(method, method, row, fold, None, columns=columns, root=OLD), st)
        if method == "grt":      # R at F-max: old store. At cd_min: this store, from the old store's logits
            return on_rows(records("grt", None, row, fold, None, op=op, columns=columns, root=OLD if op == "fmax" else ROOT), st)
        if method == "rcfar":
            return on_rows(records("rcfar", "rcfar", row, fold, None, columns=columns, root=ROOT), st)
        return records(method, mode, row, fold, 0 if method.startswith("floor") else seed, op=op, columns=columns, root=ROOT)
    except FileNotFoundError:
        return None


def thr_of(op_table, method, mode, fold, seed, op):
    if method in ("R", "C", "L", "rcfar"):
        return None
    if method == "grt":
        return op_table[fold]["grt"][op]
    s = 0 if method.startswith("floor") else seed
    return op_table[fold][f"s{s}"][f"{method}_{mode}"][op]


def cell(method, mode, row, fold, seed, op, bc, bf, ref, st, op_table) -> dict | None:
    m = load_cell(method, mode, row, fold, seed, op, st)
    if m is None:
        return None
    blocks, boot_means, ci, _ = boot()
    s = skill_arrays(m, bc, bf)
    j = m.merge(ref[["trace", "frame", "chamfer_m", "f05"]].rename(columns={"chamfer_m": "cd_r", "f05": "f_r"}), on=["trace", "frame"])
    bid, nb = blocks({t: g["ts"].to_numpy() for t, g in j.groupby("trace", sort=False)})
    b = boot_means(np.stack([j[c].to_numpy(np.float64) for c in ("chamfer_m", "f05", "cd_r", "f_r")]), bid, weights(nb))
    cd = j["chamfer_m"].to_numpy(np.float64)
    q25, med, q75 = np.percentile(cd, [25, 50, 75])
    label = COLUMNS.get((method, mode), f"{method} {mode}")
    out = {"method": method, "mode": mode, "column": label, "row": row, "fold": fold, "seed": seed, "op": op, "threshold": thr_of(op_table, method, mode, fold, seed, op), "frames": len(j), "blocks": nb,
           "cd": float(cd.mean()), "cd_lo": ci(b[:, 0])[0], "cd_hi": ci(b[:, 0])[1], "cd_median": float(med), "cd_q25": float(q25), "cd_q75": float(q75),
           "d_gt": float(np.nanmean(j["d_gt_m"])), "d_pred": float(np.nanmean(j["d_pred_m"])), "f05": float(j["f05"].mean()), "f05_lo": ci(b[:, 1])[0], "f05_hi": ci(b[:, 1])[1],
           "p05": float(j["p05"].mean()), "r05": float(j["r05"].mean()), "on_empty": float(j["on_empty"].mean()), "cells_pred": float(j["cells_pred"].mean()),
           "ss_cd": s["ss_cd"], "ss_cd_lo": s["ss_cd_ci"][0], "ss_cd_hi": s["ss_cd_ci"][1], "ss_f": s["ss_f"], "ss_f_lo": s["ss_f_ci"][0], "ss_f_hi": s["ss_f_ci"][1],
           "gate": state(s, method, mode, row), "d_cd_vs_R": float(cd.mean() - j["cd_r"].mean()), "d_cd_vs_R_lo": ci(b[:, 0] - b[:, 2])[0], "d_cd_vs_R_hi": ci(b[:, 0] - b[:, 2])[1],
           "d_f_vs_R": float(j["f05"].mean() - j["f_r"].mean()), "d_f_vs_R_lo": ci(b[:, 1] - b[:, 3])[0], "d_f_vs_R_hi": ci(b[:, 1] - b[:, 3])[1],
           "reference_only": reference_only(method, mode, row), "nc_derived": nc_derived(row), "port": method in PORTS}
    out["_ecdf"] = np.searchsorted(np.sort(cd), ECDF_M, side="right") / len(cd)
    return out


def _fold_task(args) -> tuple:
    fold, seed, cols, op, st = args
    op_table = json.load(open(ROOT / "opoints.json"))
    bc = records("baseline", "fixed_cd", None, fold, split="test", columns=["chamfer_m", "f05"], root=OLD)
    bf = records("baseline", "fixed_f", None, fold, split="test", columns=["chamfer_m", "f05"], root=OLD)
    rows, ecdf = [], {}
    for row in SCEN:
        ref = load_cell("R" if op == "r1" else "grt", None, row, fold, seed, op, st, ["chamfer_m", "f05"])
        for method, mode in cols:
            if method in BINARY + ("R",) and op != "r1":
                continue
            if method == "cl" and op == "r1":      # no R1: blank in the R1 table, never a number from another operating point
                continue
            c = cell(method, mode, row, fold, seed, op, bc, bf, ref, st, op_table)
            if c is None:
                continue
            ecdf[f"{method}|{mode}|{row}|{seed}|{op}"] = c.pop("_ecdf")
            rows.append(c)
    return rows, fold, ecdf


# ----- old against new, on the same frames -----

def _old(method, mode, row, fold, seed, traces, st):
    """The old run's values on the shared rows: the old store's R1 records where they exist (same code path), else its stored metrics.npz. -> (DataFrame columns), source."""
    import pandas as pd
    try:
        d = on_rows(records(method, mode, row, fold, seed, op="r1", columns=["chamfer_m", "f05"], root=OLD), st)
        return d, "records"
    except FileNotFoundError:
        out = []
        for t in traces:
            z = np.load(DATA / "results/chamfer" / old_metrics_name(method, mode, row, fold, seed) / t / "metrics.npz")
            k = np.arange(0, len(z["ts"]), st)
            out.append(pd.DataFrame({"trace": t, "frame": k, "chamfer_m": z["chamfer_m"][k].astype(np.float32), "f05": z["f05"][k].astype(np.float32), "ts": z["ts"][k]}))
        return pd.concat(out, ignore_index=True), "metrics.npz"


def tier_of(row: str) -> str:
    return next(k for k, v in TIERS.items() if row in v)


def old_vs_new(st: int, seeds: list) -> list:
    """new sN - old sN for CAPRA and GRLF, per row, mode, fold, on the same frames. Marked if |delta| > the old seed gap and the CI excludes 0: a mark is not a finding (see the table's text)."""
    blocks, boot_means, ci, _ = boot()
    out = []
    for fold, traces in FOLDS.items():
        for method, mode in (("raa_rc", "CR"), ("raa_rc", "R"), ("raa_rcl", "CLR"), ("raa_rcl", "CR"), ("raa_rcl", "R"), ("ralf", "CLR"), ("ralf", "CR"), ("ralf", "R")):
            for row in SCEN:
                for seed in seeds:
                    new = load_cell(method, mode, row, fold, seed, "r1", st, ["chamfer_m", "f05"])
                    if new is None:
                        continue
                    o, src = _old(method, mode, row, fold, seed, traces, st)
                    o1, _ = _old(method, mode, row, fold, 1 - seed, traces, st)
                    j = new.merge(o[["trace", "frame", "chamfer_m", "f05"]].rename(columns={"chamfer_m": "cd_o", "f05": "f_o"}), on=["trace", "frame"]).merge(
                        o1[["trace", "frame", "chamfer_m", "f05"]].rename(columns={"chamfer_m": "cd_o1", "f05": "f_o1"}), on=["trace", "frame"])
                    assert len(j) == len(new), (fold, method, mode, row, len(j), len(new))
                    bid, nb = blocks({t: g["ts"].to_numpy() for t, g in j.groupby("trace", sort=False)})
                    v = np.stack([j[c].to_numpy(np.float64) for c in ("chamfer_m", "f05", "cd_o", "f_o")])
                    b = boot_means(v, bid, weights(nb))
                    gap_cd, gap_f = abs(j["cd_o"].mean() - j["cd_o1"].mean()), abs(j["f_o"].mean() - j["f_o1"].mean())
                    dc, df = float(v[0].mean() - v[2].mean()), float(v[1].mean() - v[3].mean())
                    lc, hc, lf, hf = *ci(b[:, 0] - b[:, 2]), *ci(b[:, 1] - b[:, 3])
                    out.append({"fold": fold, "seed": seed, "method": method, "mode": mode, "row": row, "tier": tier_of(row), "old_source": src, "cd_new": float(v[0].mean()), "cd_old": float(v[2].mean()), "d_cd": dc, "d_cd_lo": lc, "d_cd_hi": hc, "gap_cd": float(gap_cd),
                                "cd_marked": bool(abs(dc) > gap_cd and (lc > 0 or hc < 0)), "f_new": float(v[1].mean()), "f_old": float(v[3].mean()), "d_f": df, "d_f_lo": lf, "d_f_hi": hf, "gap_f": float(gap_f), "f_marked": bool(abs(df) > gap_f and (lf > 0 or hf < 0))})
    return out


SEED_COLS = tuple((m, mode) for m, modes in V31_MODES.items() for mode in modes)     # every trained column; a cut or absent cell (C+L at R1) is skipped


def seed_gap(st: int, seeds: list) -> list:
    """s1 - s0 of each column with a seed 1, per row and operating point, on seed 1's frames (a subset of seed 0's), paired CI over frames."""
    if 1 not in seeds:
        return []
    blocks, boot_means, ci, _ = boot()
    out = []
    for fold in FOLDS:
        for method, mode in SEED_COLS:
            for op in ("cdmin", "fmax", "r1"):
                for row in SCEN:
                    x, y = load_cell(method, mode, row, fold, 1, op, st, ["chamfer_m", "f05"]), load_cell(method, mode, row, fold, 0, op, st, ["chamfer_m", "f05"])
                    if x is None or y is None:
                        continue
                    j = x.merge(y[["trace", "frame", "chamfer_m", "f05"]].rename(columns={"chamfer_m": "cd0", "f05": "f0"}), on=["trace", "frame"])
                    assert len(j) == len(x), (fold, method, mode, op, row, len(j), len(x))
                    bid, nb = blocks({t: g["ts"].to_numpy() for t, g in j.groupby("trace", sort=False)})
                    v = np.stack([j[c].to_numpy(np.float64) for c in ("chamfer_m", "f05", "cd0", "f0")])
                    b = boot_means(v, bid, weights(nb))
                    out.append({"fold": fold, "method": method, "mode": mode, "op": op, "row": row, "tier": tier_of(row), "frames": len(j), "cd_s1": float(v[0].mean()), "cd_s0": float(v[2].mean()), "d_cd": float(v[0].mean() - v[2].mean()),
                                "d_cd_lo": ci(b[:, 0] - b[:, 2])[0], "d_cd_hi": ci(b[:, 0] - b[:, 2])[1], "f_s1": float(v[1].mean()), "f_s0": float(v[3].mean()), "d_f": float(v[1].mean() - v[3].mean()),
                                "d_f_lo": ci(b[:, 1] - b[:, 3])[0], "d_f_hi": ci(b[:, 1] - b[:, 3])[1]})
    return out


def seed_table(rows: list) -> list:
    if not rows:
        return []
    out = [f"\n## Seed 1 against seed 0, every trained column, on seed 1's frames (every {seed1_stride()}th GT row, a subset of seed 0's). Signed tier mean of s1 − s0 and the tier means\n",
           "Columns in `reports/cuts.json` are left out. Headlines above stay seed 0. The CI resamples frames, not runs.\n",
           "| fold | column | mode | op | tier | s0 Chamfer | s1 Chamfer | mean Δ | rows with CI excluding 0, s1 better / worse | s0 F | s1 F | mean ΔF |", "|---|---|---|---|---|---:|---:|---:|---|---:|---:|---:|"]
    for k in sorted({(r["fold"], r["method"], r["mode"], r["op"], r["tier"]) for r in rows}):
        v = [r for r in rows if (r["fold"], r["method"], r["mode"], r["op"], r["tier"]) == k]
        out.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | {np.mean([r['cd_s0'] for r in v]):.3f} | {np.mean([r['cd_s1'] for r in v]):.3f} | {np.mean([r['d_cd'] for r in v]):+.3f} | "
                   f"{sum(r['d_cd_hi'] < 0 for r in v)} / {sum(r['d_cd_lo'] > 0 for r in v)} of {len(v)} | {np.mean([r['f_s0'] for r in v]):.3f} | {np.mean([r['f_s1'] for r in v]):.3f} | {np.mean([r['d_f'] for r in v]):+.3f} |")
    return out + [""]


ABLATIONS = {"raa_rc": [("camera absent", "R", "CR")], "raa_rcl": [("LiDAR absent", "CR", "CLR"), ("camera and LiDAR absent", "R", "CLR")]}
for _m in ("ralf", "entropy", "raf", "unet"):
    ABLATIONS[_m] = ABLATIONS["raa_rcl"]


def ablation(st: int, seeds: list) -> list:
    """Each method against its own full mode, same row, same frames, paired CI. CAPRA first."""
    blocks, boot_means, ci, _ = boot()
    out = []
    for fold in FOLDS:
        for seed in seeds:
            for method, pairs in ABLATIONS.items():
                for row in SCEN:
                    for label, a, b_ in pairs:
                        x, y = load_cell(method, a, row, fold, seed, "r1", st, ["chamfer_m", "f05"]), load_cell(method, b_, row, fold, seed, "r1", st, ["chamfer_m", "f05"])
                        if x is None or y is None:
                            continue
                        j = x.merge(y[["trace", "frame", "chamfer_m", "f05"]].rename(columns={"chamfer_m": "cd2", "f05": "f2"}), on=["trace", "frame"])
                        bid, nb = blocks({t: g["ts"].to_numpy() for t, g in j.groupby("trace", sort=False)})
                        v = np.stack([j[c].to_numpy(np.float64) for c in ("chamfer_m", "f05", "cd2", "f2")])
                        b = boot_means(v, bid, weights(nb))
                        out.append({"fold": fold, "seed": seed, "method": method, "row": row, "tier": tier_of(row), "ablation": label, "cd": float(v[0].mean()), "cd_full": float(v[2].mean()), "d_cd": float(v[0].mean() - v[2].mean()), "d_cd_lo": ci(b[:, 0] - b[:, 2])[0], "d_cd_hi": ci(b[:, 0] - b[:, 2])[1],
                                    "f": float(v[1].mean()), "f_full": float(v[3].mean()), "d_f": float(v[1].mean() - v[3].mean()), "d_f_lo": ci(b[:, 1] - b[:, 3])[0], "d_f_hi": ci(b[:, 1] - b[:, 3])[1]})
    return out


def radar_value(st: int, seeds: list) -> list:
    """`unet` CLR against `cl`, same head with and without radar, rows with degraded LiDAR, each at its own operating point."""
    blocks, boot_means, ci, _ = boot()
    out = []
    for fold in FOLDS:
        for seed in seeds:
            for op in ("fmax", "cdmin"):
                for row in DEGRADED_L:
                    x, y = load_cell("unet", "CLR", row, fold, seed, op, st, ["chamfer_m", "f05"]), load_cell("cl", "CL", row, fold, seed, op, st, ["chamfer_m", "f05"])
                    if x is None or y is None:
                        continue
                    j = x.merge(y[["trace", "frame", "chamfer_m", "f05"]].rename(columns={"chamfer_m": "cd2", "f05": "f2"}), on=["trace", "frame"])
                    bid, nb = blocks({t: g["ts"].to_numpy() for t, g in j.groupby("trace", sort=False)})
                    v = np.stack([j[c].to_numpy(np.float64) for c in ("chamfer_m", "f05", "cd2", "f2")])
                    b = boot_means(v, bid, weights(nb))
                    out.append({"fold": fold, "seed": seed, "op": op, "row": row, "unet_cd": float(v[0].mean()), "cl_cd": float(v[2].mean()), "d_cd": float(v[0].mean() - v[2].mean()), "d_cd_lo": ci(b[:, 0] - b[:, 2])[0], "d_cd_hi": ci(b[:, 0] - b[:, 2])[1],
                                "unet_f": float(v[1].mean()), "cl_f": float(v[3].mean()), "d_f": float(v[1].mean() - v[3].mean()), "d_f_lo": ci(b[:, 1] - b[:, 3])[0], "d_f_hi": ci(b[:, 1] - b[:, 3])[1]})
    return out


def selection_gap(op_table: dict) -> list:
    """Report-only: the test metric at the chosen threshold against the best grid threshold on test frames, every 8th GT row, pooled over each column's keys. Selects nothing."""
    from scoreboard.metrics import CURVE_VARS
    out = []
    for fold in FOLDS:
        for s, cols in op_table.get(fold, {}).items():
            if s == "grt":
                continue
            for col, e in cols.items():
                fs = sorted((ROOT / "curves/test" / fold / s / col).glob("*.npz"))
                if not fs:
                    continue
                c = np.concatenate([np.load(f)["curve"] for f in fs])
                grid = op_table["grid"]
                cd, f = np.nanmean(c[:, :, CURVE_VARS.index("chamfer_m")], 0), np.nanmean(c[:, :, CURVE_VARS.index("f05")], 0)
                out.append({"fold": fold, "seed": s, "column": col, "cd_at_cdmin": float(cd[grid.index(e["cdmin"])]), "cd_best_on_test": float(cd.min()), "cd_gap": float(cd[grid.index(e["cdmin"])] - cd.min()),
                            "f_at_fmax": float(f[grid.index(e["fmax"])]), "f_best_on_test": float(f.max()), "f_gap": float(f.max() - f[grid.index(e["fmax"])]), "cdmin_edge": e.get("cdmin_edge"), "fmax_edge": e.get("fmax_edge")})
    return out


# ----- tables -----

def _f(x, n=3):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"


def headline(long: list, op: str, main: list) -> list:
    """Columns x tiers, per fold, seed 0: the tier's row mean and worst row. `-` if any row of the tier is missing: a missing row would remove a possible worst row."""
    name = {"r1": "R1 (favours radar-anchored heads; C+L has none)", "fmax": "F-max (read F here)", "cdmin": "`cd_min` (read Chamfer here)"}[op]
    out = [f"\n## Headline at {name}: Chamfer (m) row mean / worst row; F@0.5 row mean / worst row\n"]
    seeds = [0]    # design "Seed 1": headlines stay seed 0 until seed 1 covers every method; seed 1 has its own table
    idx = {(r["method"], r["mode"], r["fold"], r["seed"], r["op"], r["row"]): r for r in long}
    for fold in FOLDS:
        out += [f"### {fold}\n", "| column | " + " | ".join(TIERS) + " |", "|---|" + "---|" * len(TIERS)]
        for method, mode in main:
            want = "r1" if method in BINARY + ("R",) else op
            if method in BINARY + ("R",) and op != "r1":
                continue
            cells = []
            for name_t, rows in TIERS.items():
                vals = []
                for seed in seeds:
                    v = [idx.get((method, mode, fold, seed, want, r)) for r in rows]
                    if all(v):
                        vals.append((np.mean([x["cd"] for x in v]), max(x["cd"] for x in v), np.mean([x["f05"] for x in v]), min(x["f05"] for x in v)))
                tag = " ref" if (method == "L" or mode in ("CLR", "CL")) and name_t == "0 clean" else ""
                cells.append(f"{np.mean([x[0] for x in vals]):.3f} / {np.mean([x[1] for x in vals]):.3f}; {np.mean([x[2] for x in vals]):.3f} / {np.mean([x[3] for x in vals]):.3f}{tag}" if vals else "-")
            if method in ("grt",):
                continue
            out.append(f"| {COLUMNS.get((method, mode), method + ' ' + mode)} | " + " | ".join(cells) + " |")
        if op != "r1":   # R at the same operating point, from GRT's logits
            cells = []
            for rows in TIERS.values():
                vals = []
                for seed in seeds:
                    v = [idx.get(("grt", None, fold, seed, op, r)) for r in rows]
                    if all(v):
                        vals.append((np.mean([x["cd"] for x in v]), max(x["cd"] for x in v), np.mean([x["f05"] for x in v]), min(x["f05"] for x in v)))
                cells.append(f"{np.mean([x[0] for x in vals]):.3f} / {np.mean([x[1] for x in vals]):.3f}; {np.mean([x[2] for x in vals]):.3f} / {np.mean([x[3] for x in vals]):.3f}" if vals else "-")
            out.append("| R (GRT) | " + " | ".join(cells) + " |")
        out.append("")
    return out


def row_table(long: list, op: str, main: list, rows=None, seed=0) -> list:
    out = [f"\n## By row at {op}, seed {seed}: Chamfer mean (median) / F@0.5, gate state\n"]
    idx = {(r["method"], r["mode"], r["fold"], r["seed"], r["op"], r["row"]): r for r in long}
    cols = [c for c in main if not (c[0] in BINARY + ("R",) and op != "r1") and not (c[0] == "cl" and op == "r1")]
    for fold in FOLDS:
        out += [f"### {fold}\n", "| row | " + " | ".join(COLUMNS.get(c, c[0] + " " + c[1]) for c in cols) + " |", "|---|" + "---|" * len(cols)]
        for row in rows or SCEN:
            line = []
            for method, mode in cols:
                v = idx.get((method, mode, fold, seed, op, row))
                line.append(f"{v['cd']:.3f} ({v['cd_median']:.3f}) / {v['f05']:.3f} {v['gate']}" if v else "-")
            out.append(f"| {row} | " + " | ".join(line) + " |")
        out.append("")
    return out


GATE_ADOPTED = "`ADOPTED at cd_min, Po-Lin 2026-11-07`"
GATE_NOT_HERE = "`not adopted at this operating point: the gate is adopted at cd_min only (2026-11-07)`"


def gate_counts(long: list, op: str) -> list:
    label = GATE_ADOPTED if op == "cdmin" else GATE_NOT_HERE
    out = [f"\n## Gate states at {op} ({label})\n", "| column | pass | below | unresolved | reference |", "|---|---|---|---|---|"]
    for c in sorted({(r["method"], r["mode"]) for r in long if r["op"] == op and r["method"] != "grt"}, key=str):
        v = [r["gate"] for r in long if (r["method"], r["mode"]) == c and r["op"] == op]
        out.append(f"| {COLUMNS.get(c, c[0] + ' ' + str(c[1]))} | " + " | ".join(str(v.count(x)) for x in ("pass", "below", "unresolved", "reference")) + " |")
    return out + [""]


def old_new_table(rows: list) -> list:
    out = ["\n## Old split against corrected split, same frames (new sN − old sN)\n",
           "**The read is the signed mean per tier.** A row's mark means `|Δ|` exceeds the old seed gap and the CI excludes 0; **a mark is not a finding**: if the runs were exchangeable, about half the cells would pass the gap test by symmetry, and the CI resamples frames, not runs, so it barely filters. With one new seed this answers the question descriptively only.\n",
           "| fold | seed | column | mode | tier | mean ΔChamfer | mean ΔF@0.5 | rows marked, Chamfer | rows marked, F |", "|---|---|---|---|---|---:|---:|---:|---:|"]
    keys = sorted({(r["fold"], r["seed"], r["method"], r["mode"], r["tier"]) for r in rows})
    for fold, seed, m, mo, tier in keys:
        v = [r for r in rows if (r["fold"], r["seed"], r["method"], r["mode"], r["tier"]) == (fold, seed, m, mo, tier)]
        out.append(f"| {fold} | {seed} | {m} | {mo} | {tier} | {np.mean([r['d_cd'] for r in v]):+.3f} | {np.mean([r['d_f'] for r in v]):+.3f} | {sum(r['cd_marked'] for r in v)} / {len(v)} | {sum(r['f_marked'] for r in v)} / {len(v)} |")
    n = max(len(rows), 1)
    out += [f"\nMarked fraction over all cells: Chamfer {sum(r['cd_marked'] for r in rows) / n:.2f}, F@0.5 {sum(r['f_marked'] for r in rows) / n:.2f} (null rate about 0.5 before the CI filter).\n",
            "### Marked cells\n", "| fold | seed | column | mode | row | old | new | Δ [CI] | old seed gap | old source |", "|---|---|---|---|---|---:|---:|---|---:|---|"]
    for r in rows:
        if r["cd_marked"]:
            out.append(f"| {r['fold']} | {r['seed']} | {r['method']} | {r['mode']} | {r['row']} | {r['cd_old']:.3f} | {r['cd_new']:.3f} | CD {r['d_cd']:+.3f} [{r['d_cd_lo']:+.3f}, {r['d_cd_hi']:+.3f}] | {r['gap_cd']:.3f} | {r['old_source']} |")
        if r["f_marked"]:
            out.append(f"| {r['fold']} | {r['seed']} | {r['method']} | {r['mode']} | {r['row']} | {r['f_old']:.3f} | {r['f_new']:.3f} | F {r['d_f']:+.3f} [{r['d_f_lo']:+.3f}, {r['d_f_hi']:+.3f}] | {r['gap_f']:.3f} | {r['old_source']} |")
    return out + [""]


def ablation_table(rows: list) -> list:
    out = ["\n## Ablation, each method against its own full mode at R1, same frames (absent − full; positive ΔChamfer = worse). Key rows; all in `ablation.json`\n", "| fold | seed | method | absent | row | Chamfer full → absent | Δ [CI] | F full → absent | Δ [CI] |", "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in rows if r["row"] in KEY_ROWS), key=lambda r: (r["method"] not in ("raa_rc", "raa_rcl"), r["fold"], r["seed"], r["method"], r["ablation"], KEY_ROWS.index(r["row"]))):
        out.append(f"| {r['fold']} | {r['seed']} | {r['method']} | {r['ablation']} | {r['row']} | {r['cd_full']:.3f} → {r['cd']:.3f} | {r['d_cd']:+.3f} [{r['d_cd_lo']:+.3f}, {r['d_cd_hi']:+.3f}] | {r['f_full']:.3f} → {r['f']:.3f} | {r['d_f']:+.3f} [{r['d_f_lo']:+.3f}, {r['d_f_hi']:+.3f}] |")
    return out + [""]


def radar_value_table(rows: list) -> list:
    out = ["\n## U-Net with radar against C+L without it: same head, rows with degraded LiDAR (`unet` CLR − `cl`; negative ΔChamfer = radar helps)\n", "| fold | seed | op | rows | mean ΔChamfer | CI excludes 0, better / worse | mean ΔF@0.5 |", "|---|---|---|---:|---:|---|---:|"]
    for k in sorted({(r["fold"], r["seed"], r["op"]) for r in rows}):
        v = [r for r in rows if (r["fold"], r["seed"], r["op"]) == k]
        out.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(v)} | {np.mean([r['d_cd'] for r in v]):+.3f} | {sum(r['d_cd_hi'] < 0 for r in v)} / {sum(r['d_cd_lo'] > 0 for r in v)} | {np.mean([r['d_f'] for r in v]):+.3f} |")
    return out + [""]


def frame_section() -> list:
    t = json.load(open(ROOT / "reports/frames.json"))
    st = stride()
    out = ["\n## Frames\n", "| fold | train before | train after | val before | val after | test GT rows | scored test rows | sampler mass on traces that also give validation frames | rows in both train and val |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for fold, v in t.items():
        n = sum(v["test_gt_rows"].values())
        out.append(f"| {fold} | {v['train_before']:,} | {v['train_after']:,} | {v['val_before']:,} | {v['val_after']:,} | {n:,} | {sum(len(range(0, x, st)) for x in v['test_gt_rows'].values()):,} | {v['sampler_mass_on_validation_traces']:.3f} | {v['rows_in_both_train_and_val']} |")
    out += ["\n### Frames and draws per frame by scenario (320,000 draws, CAPRA R+C)\n", "| fold | scenario | frames before | after | draws per frame before | after |", "|---|---|---:|---:|---:|---:|"]
    for fold, v in t.items():
        for s, x in v["by_scenario"].items():
            out.append(f"| {fold} | {s} | {x['before']:,} | {x['after']:,} | {x['draws_per_frame_before']:.1f} | {x['draws_per_frame_after']:.1f} |")
    return out + [""]


def threshold_section(op: dict) -> list:
    from scoreboard.defs import run_dir
    out = ["\n## Operating points (logit threshold)\n", "| fold | seed | column | R1 | old R1 | count ratio at R1 | F-max | `cd_min` | at a grid edge |", "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for fold in FOLDS:
        for s, cols in sorted(op.get(fold, {}).items()):
            if s == "grt":
                e = cols
                out.append(f"| {fold} | | GRT | prob ≥ 3/255 | | | {_f(e['fmax'], 1)} | {_f(e['cdmin'], 1)} | {'yes' if e['fmax_edge'] or e['cdmin_edge'] else ''} |")
                continue
            for col, v in sorted(cols.items()):
                ratio = "-"
                f = run_dir(col.rsplit("_", 1)[0], fold, int(s[1:])) / "threshold.json"
                if f.exists():
                    tj = json.load(open(f))
                    c = tj.get("cells", {}).get(str(tj.get("chosen")))
                    ratio = tj.get("count_ratio") if "count_ratio" in tj else (c / tj["radar_cells"] if c else None)
                    ratio = _f(ratio, 2)
                out.append(f"| {fold} | {s} | {col} | {_f(v['r1'], 1)} | {_f(v.get('r1_old'), 1)} | {ratio} | {_f(v['fmax'], 1)} | {_f(v['cdmin'], 1)} | {'yes' if v['fmax_edge'] or v['cdmin_edge'] else ''} |")
    return out + [""]


def gap_table(rows: list) -> list:
    out = ["\n## Selection gap: test metric at the validation-chosen threshold against the best grid threshold on test frames. Report-only, every 8th GT row, pooled over keys\n", "| fold | seed | column | Chamfer at `cd_min` | best on test | gap | F at F-max | best on test | gap |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {r['fold']} | {r['seed']} | {r['column']} | {r['cd_at_cdmin']:.3f} | {r['cd_best_on_test']:.3f} | {r['cd_gap']:.3f} | {r['f_at_fmax']:.3f} | {r['f_best_on_test']:.3f} | {r['f_gap']:.3f} |")
    return out + [""]


def entropy_refs() -> list:
    from scoreboard.defs import run_dir
    out = []
    for fold in FOLDS:
        for s in (0, 1):
            f = run_dir("entropy", fold, s) / "run_config.json"
            if f.exists():
                out.append(f"- {fold} s{s}: `EntropyFusion.ref` {json.load(open(f)).get('entropy_ref')} (R, L, C; bits)")
    return (["\n## Frozen entropy reference of our port\n", "A running average over every present training frame, degraded ones included; not a clean reference.\n"] + out + [""]) if out else []


def ecdf_figure(ecdf: dict, fold: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = ["clean", "night_s3", "smoke_s3", "mud_s3"]
    cols = [("R", "R", "r1"), ("rcfar", "rcfar", "r1"), ("C", "C", "r1"), ("floor_max", "CR", "cdmin"), ("raa_rc", "CR", "cdmin"), ("ralf", "CR", "cdmin"), ("raa_rcl", "CLR", "cdmin"), ("ralf", "CLR", "cdmin"), ("cl", "CL", "cdmin"), ("unet", "CR", "cdmin"), ("entropy", "CR", "cdmin"), ("raf", "CR", "cdmin")]
    fig, ax = plt.subplots(1, len(rows), figsize=(4 * len(rows), 3.4), sharey=True, constrained_layout=True)
    for a, row in zip(ax, rows):
        for m, mo, op in cols:
            k = f"{m}|{mo}|{row}|0|{op}"
            if k in ecdf:
                a.plot(ECDF_M, ecdf[k], lw=1.1, label=COLUMNS.get((m, mo), m))
        a.set(title=row, xlabel="Chamfer (m)", xlim=(0, 6))
        a.grid(alpha=.3)
    ax[0].set_ylabel("share of frames")
    ax[-1].legend(fontsize=6, loc="lower right")
    fig.suptitle(f"Empirical CDF of per-frame Chamfer, {fold}, seed 0; thresholded columns at cd_min")
    fig.savefig(path, dpi=140)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    if PROFILE != "v31" or ROOT.resolve() == OLD.resolve():
        raise SystemExit("needs SCOREBOARD_PROFILE=v31 and a SCOREBOARD_ROOT other than the old store")
    st = stride()
    extra = [(m, mo) for m in ("raa_rc", "raa_rcl", "ralf", "entropy", "raf", "unet") for mo in ("CR", "R")] + [("raa_rcl", "CLR")]
    cols = list(dict.fromkeys(list(COLUMNS) + extra))
    tasks = [(fold, seed, cols, op, st) for fold in FOLDS for seed in a.seeds for op in OPS]
    long, ecdfs = [], {f: {} for f in FOLDS}
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        for rows, fold, e in pool.imap_unordered(_fold_task, tasks):
            long += rows
            ecdfs[fold].update(e)
    grt_rows = _grt_long(a.seeds, st)
    long += grt_rows
    (ROOT / "reports").mkdir(exist_ok=True)
    with open(ROOT / "reports/long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in sorted(long, key=lambda r: (r["fold"], r["seed"], str(r["method"]), str(r["mode"]), r["row"], r["op"])):
            w.writerow({k: r.get(k) for k in FIELDS})
    for fold, e in ecdfs.items():
        np.savez_compressed(ROOT / f"reports/ecdf_{fold}.npz", m=ECDF_M, **{k.replace("|", "__"): v for k, v in e.items()})
        ecdf_figure(e, fold, ROOT / f"reports/ecdf_{fold}.png")
    on, ab, rv, sg = old_vs_new(st, a.seeds), ablation(st, a.seeds), radar_value(st, a.seeds), seed_gap(st, a.seeds)
    op = json.load(open(ROOT / "opoints.json"))
    gaps = selection_gap(op)
    for name, obj in (("old_vs_new", on), ("ablation", ab), ("radar_value", rv), ("selection_gap", gaps), ("seed_gap", sg)):
        json.dump(obj, open(ROOT / f"reports/{name}.json", "w"), default=float, indent=0)
    main_cols = list(COLUMNS)
    lines = ["# Protocol v3.1 tables (corrected split). Measurements only\n", "Development folds only. Claim gate: adopted at `cd_min` (Po-Lin, 2026-11-07); its states at F-max and R1 are not adopted. Every column is scored on every "
             f"{st}th GT row of the same frames; seed 1 (every trained column) on every {seed1_stride()}th, a subset.\n", CAPTION + "\n"]
    lines += frame_section() + threshold_section(op)
    lines += headline(long, "cdmin", main_cols) + headline(long, "fmax", main_cols) + headline(long, "r1", main_cols)
    lines += gate_counts(long, "cdmin") + gate_counts(long, "fmax") + gate_counts(long, "r1")
    lines += old_new_table(on) + seed_table(sg) + ablation_table(ab) + radar_value_table(rv) + gap_table(gaps) + entropy_refs()
    for o in ("cdmin", "fmax", "r1"):
        lines += row_table(long, o, main_cols, KEY_ROWS)
    lines += ["\nEvery row, every mode and every CI: `long.csv`, `v31_rows.md`. ECDF per cell: `ecdf_<fold>.npz`, figures `ecdf_<fold>.png`.\n"]
    store.save_text(ROOT / "reports/v31_report.md", "report", "\n".join(lines) + "\n", {"seeds": a.seeds})
    full = ["# Protocol v3.1, every row\n", CAPTION + "\n"]
    for seed in a.seeds:
        for o in OPS:
            full += row_table(long, o, main_cols, None, seed)
    store.save_text(ROOT / "reports/v31_rows.md", "report", "\n".join(full) + "\n", {"seeds": a.seeds})
    print("V31 REPORT DONE", flush=True)


def _grt_long(seeds: list, st: int) -> list:
    """R (GRT) at F-max and cd_min, so each thresholded column has R at the same kind of operating point. No seed: repeated per seed for the table."""
    op_table = json.load(open(ROOT / "opoints.json"))
    out = []
    for fold in FOLDS:
        if fold not in op_table:
            continue
        bc = records("baseline", "fixed_cd", None, fold, split="test", columns=["chamfer_m", "f05"], root=OLD)
        bf = records("baseline", "fixed_f", None, fold, split="test", columns=["chamfer_m", "f05"], root=OLD)
        for op in ("fmax", "cdmin"):
            for row in SCEN:
                m = load_cell("grt", None, row, fold, None, op, st)
                if m is None:
                    continue
                c = cell("grt", None, row, fold, None, op, bc, bf, m[["trace", "frame", "chamfer_m", "f05"]], st, op_table)
                c.pop("_ecdf")
                c["column"] = "R (GRT)"
                for s in seeds:
                    out.append({**c, "seed": s})
    return out


if __name__ == "__main__":
    main()
