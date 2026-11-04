"""Skill columns and the proposed gate, per fold and seed, for all rows and columns of the protocol v3 report.

  python -m scoreboard.gate --tier 1
PROPOSED: not adopted, Po-Lin decides. Definitions: docs/experiments.md "Scoreboard".
"""
import argparse
import json

import numpy as np

from scoreboard import store
from scoreboard.defs import COLUMNS, FOLDS, ROOT, SCEN, SEEDS, reference_only

ROWS = list(SCEN)
_W: dict = {}


def _bootstrap():
    from scripts.protocol_v3_report import blocks, boot_means, ci, resample_weights
    return blocks, boot_means, ci, resample_weights


def skill_arrays(m, bc, bf) -> dict:
    """m: method DataFrame (chamfer_m, f05, trace, frame, ts); bc, bf: baseline DataFrames. Inner join on (trace, frame)."""
    blocks, boot_means, ci, resample_weights = _bootstrap()
    j = m.merge(bc[["trace", "frame", "chamfer_m"]].rename(columns={"chamfer_m": "cd_b"}), on=["trace", "frame"]).merge(
        bf[["trace", "frame", "f05"]].rename(columns={"f05": "f_b"}), on=["trace", "frame"])
    bid, nb = blocks({t: g["ts"].to_numpy() for t, g in j.groupby("trace", sort=False)})
    if nb not in _W:
        _W[nb] = resample_weights(nb)
    b = boot_means(np.stack([j["chamfer_m"].to_numpy(np.float64), j["f05"].to_numpy(np.float64), j["cd_b"].to_numpy(np.float64), j["f_b"].to_numpy(np.float64)]), bid, _W[nb])
    cd, f, cd_b, f_b = (float(j[c].mean()) for c in ("chamfer_m", "f05", "cd_b", "f_b"))
    ss_cd, ss_f = 1 - b[:, 0] / b[:, 2], (b[:, 1] - b[:, 3]) / (1 - b[:, 3])
    return {"cd": cd, "f": f, "cd_fixed": cd_b, "f_fixed": f_b, "ss_cd": 1 - cd / cd_b, "ss_f": (f - f_b) / (1 - f_b), "ss_cd_ci": ci(ss_cd), "ss_f_ci": ci(ss_f), "n": len(j), "blocks": nb}


def state(s: dict, method: str, mode: str, row: str) -> str:
    if reference_only(method, mode, row):
        return "reference"
    if s["ss_cd_ci"][0] > 0 and s["ss_f_ci"][0] > 0:
        return "pass"
    if s["ss_cd_ci"][1] < 0 or s["ss_f_ci"][1] < 0:
        return "below"
    return "unresolved"


def _at_n(fold: str, n: int, col: str):
    """The fixed map's per-frame score at another n, from the saved test curve (the design's sensitivity check; nothing is selected here)."""
    import pandas as pd
    z = np.load(ROOT / "baselines" / fold / "test" / "fixed.npz")
    k = list(z["n_grid"]).index(n)
    v = [str(x) for x in z["vars"]].index(col)
    return pd.DataFrame({col: z["curves"][:, k, v], "trace": z["trace"].astype(str), "frame": z["row"]})


def sensitivity(res: dict, op: str) -> list:
    """If the leave-one-trace-out curve picks another n, repeat the states with that n and list what changes."""
    from scoreboard.load import records, selection
    out = ["\n## Sensitivity: n chosen with each validation frame's own trace left out of the map (`fixed_loto`)\n"]
    for fold in FOLDS:
        s = selection(fold)
        a, b = s["fixed"], s["fixed_loto"]
        if (a["n_cd"], a["n_f"]) == (b["n_cd"], b["n_f"]):
            out.append(f"- {fold}: same n ({a['n_cd']}, {a['n_f']}).")
            continue
        bc, bf = _at_n(fold, b["n_cd"], "chamfer_m"), _at_n(fold, b["n_f"], "f05")
        changed, total = [], 0
        for k, v in res.items():
            f, sd, method, mode, row = k.split("|")
            if f != fold:
                continue
            total += 1
            single = method in ("R", "C", "L")
            if method == "R" and op == "fmax":
                m = records("grt", None, row, fold, None, op="fmax", columns=["chamfer_m", "f05"])
            else:
                m = records(method, mode, row, fold, None if single else int(sd), op=None if single else op, columns=["chamfer_m", "f05"])
            st = state(skill_arrays(m, bc, bf), method, mode, row)
            if st != v["state"]:
                changed.append(f"{sd} {COLUMNS[(method, mode)]} {row}: {v['state']} -> {st}")
        out.append(f"- {fold}: `fixed` n = ({a['n_cd']}, {a['n_f']}), `fixed_loto` n = ({b['n_cd']}, {b['n_f']}). {len(changed)} of {total} cells change state" + (": " + "; ".join(changed) if changed else "."))
    return out + [""]


def rows_by_state(res: dict) -> list:
    """Per row: how many fusion cells (fold x seed x non-reference column) are in each state."""
    cols = [c for c in COLUMNS if c[0] in ("ralf", "raa_rc", "raa_rcl")]
    out = ["\n## Fusion columns by row: pass / below / unresolved over fold x seed (reference cells left out)\n", "| row | " + " | ".join(COLUMNS[c] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for row in ROWS:
        line = []
        for m, mo in cols:
            v = [x["state"] for k, x in res.items() if k.split("|")[2:] == [m, mo, row]]
            line.append("reference" if v and all(x == "reference" for x in v) else f"{v.count('pass')} / {v.count('below')} / {v.count('unresolved')}")
        out.append(f"| {row} | " + " | ".join(line) + " |")
    return out + [""]


def main() -> None:
    from scoreboard.load import records, selection
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tier", type=int, default=1, choices=[1, 2])
    ap.add_argument("--op", default=None, help="tier 2: r1 or fmax")
    a = ap.parse_args()
    op = "stored" if a.tier == 1 else (a.op or "r1")
    tag = f"tier{a.tier}" + (f"_{op}" if a.tier == 2 else "")
    out = ["# Scoreboard gate table (" + ("stored scores, every GT row" if a.tier == 1 else f"logit-derived records, every 2nd GT row, operating point {op}") + ")\n",
           "**PROPOSED: not adopted, Po-Lin decides.** Exploratory; development folds only. A cell is `SS_CD [CI] / SS_F [CI] state`: `pass` = both CI lower bounds > 0, `below` = an upper bound < 0, `unresolved` otherwise, `reference` = L or C+L+R where LiDAR is not degraded (rule 1). "
           "CD_fixed and F_fixed come from the validation-selected fixed maps (`fixed_cd`, `fixed_f`).\n"]
    cols = list(COLUMNS.items())
    res = {}
    for fold in FOLDS:
        sel = selection(fold)
        bc, bf = records("baseline", "fixed_cd", None, fold, split="test", columns=["chamfer_m", "f05"]), records("baseline", "fixed_f", None, fold, split="test", columns=["chamfer_m", "f05"])
        out += [f"\n## Fold {fold}\n", f"Selected on validation: `fixed_cd` n = {sel['fixed']['n_cd']}, `fixed_f` n = {sel['fixed']['n_f']}. On test: CD_fixed {bc['chamfer_m'].mean():.3f} m, F_fixed {bf['f05'].mean():.3f}.\n"]
        for seed in SEEDS:
            out += [f"### Seed {seed}\n", "| row | " + " | ".join(lab for _, lab in cols) + " |", "|---|" + "---|" * len(cols)]
            for row in ROWS:
                line = []
                for (method, mode), _ in cols:
                    single = method in ("R", "C", "L")
                    try:
                        if method == "R" and op == "fmax":
                            m = records("grt", None, row, fold, None, op="fmax", columns=["chamfer_m", "f05"])
                        else:
                            m = records(method, mode, row, fold, None if single else seed, op=None if single else op, columns=["chamfer_m", "f05"])
                    except FileNotFoundError:
                        line.append("not available")
                        continue
                    s = skill_arrays(m, bc, bf)
                    st = state(s, method, mode, row)
                    s["state"] = st
                    res[f"{fold}|{seed}|{method}|{mode}|{row}"] = s
                    line.append(f"{s['ss_cd']:+.3f} [{s['ss_cd_ci'][0]:+.3f}, {s['ss_cd_ci'][1]:+.3f}] / {s['ss_f']:+.3f} [{s['ss_f_ci'][0]:+.3f}, {s['ss_f_ci'][1]:+.3f}] {st}")
                out.append(f"| {row} | " + " | ".join(line) + " |")
            out.append("")
    out.append("\n## Count of cells by state\n")
    out += ["| column | pass | below | unresolved | reference |", "|---|---|---|---|---|"]
    for (method, mode), lab in cols:
        vals = [v["state"] for k, v in res.items() if k.split("|")[2:4] == [method, mode]]
        out.append(f"| {lab} | " + " | ".join(str(vals.count(x)) for x in ("pass", "below", "unresolved", "reference")) + " |")
    out.append("\n## Mud S3, every fold and seed\n")
    out += ["| fold | seed | column | CD (m) | CD_fixed | SS_CD [CI] | F@0.5 | F_fixed | SS_F [CI] | state |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in res.items():
        f, s, method, mode, row = k.split("|")
        if row == "mud_s3":
            out.append(f"| {f} | {s} | {COLUMNS[(method, mode)]} | {v['cd']:.3f} | {v['cd_fixed']:.3f} | {v['ss_cd']:+.3f} [{v['ss_cd_ci'][0]:+.3f}, {v['ss_cd_ci'][1]:+.3f}] | {v['f']:.3f} | {v['f_fixed']:.3f} | {v['ss_f']:+.3f} [{v['ss_f_ci'][0]:+.3f}, {v['ss_f_ci'][1]:+.3f}] | {v['state']} |")
    out.append("\n## Rows where every non-reference fusion column passes on every fold and seed\n")
    fusion = [c for c, _ in cols if c[0] in ("ralf", "raa_rc", "raa_rcl")]
    good = []
    for row in ROWS:
        v = [res[f"{f}|{s}|{m}|{mo}|{row}"]["state"] for f in FOLDS for s in SEEDS for m, mo in fusion if f"{f}|{s}|{m}|{mo}|{row}" in res]
        if v and all(x in ("pass", "reference") for x in v):
            good.append(row)
    out.append(", ".join(good) + f" ({len(good)} of {len(ROWS)})\n" if good else f"None of {len(ROWS)}.\n")
    out += sensitivity(res, op)
    out += rows_by_state(res)
    store.save_text(ROOT / "reports" / f"gate_{tag}.md", "report", "\n".join(out) + "\n", {"tier": a.tier, "op": op})
    store.save_json(ROOT / "reports" / f"gate_{tag}.json", "report", res, {"tier": a.tier, "op": op})
    print("GATE DONE", flush=True)


if __name__ == "__main__":
    main()
