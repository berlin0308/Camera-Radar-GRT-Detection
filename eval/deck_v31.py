"""Notebook figures for the protocol v3.1 results (2026-11-06), from scripts/v31_extract.py's v31.json; no store access, no GPU.

  python -m eval.deck_v31 --extract <v31_extract folder> --out <new folder>

v31_lines_<fold>.png  Chamfer at `cd_min` (top) and F@0.5 at F-max (bottom) against severity for each weather: CAPRA (R+C), GRLF (R+C),
                      GRT, the camera alone, U-Net (R+C) and the fixed map. R+C only: R+C+L has its own slide (rule 1).
v31_paired.png        CAPRA - GRLF (R+C), paired, every weather row x fold x metric: ✓ CAPRA better (95 % CI clear of 0),
                      × GRLF better, ? unresolved. Colours: pass teal, error orange, unresolved grey (docs/design-system.md).
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from eval.style import FP, GOOD, MUTED, SURFACE, UNRESOLVED, apply, line_kwargs  # noqa: E402

MODE = "light"
CONDS = ("night", "rain", "snow", "smoke", "mud")
WEATHER = ["clean"] + [f"{c}_s{i}" for c in CONDS for i in (1, 2, 3, 4)]
OP = {"cd": "cdmin", "f": "fmax"}
FIELD = {"cd": "cd", "f": "f05"}
# (legend name for line_kwargs, long.csv column); C is binary: one map, the same at every operating point (its R1 row)
LINES = [("CAPRA (R+C)", "CAPRA (R+C)"), ("GRLF (R+C)", "GRLF (R+C)"), ("GRT", "R (GRT)"), ("C", "C"), ("U-Net", "U-Net (R+C)")]
FOLD_NAME = {"fifth": "fifth (outdoor/fifth)", "central": "central (outdoor/shadyside.central)", "ptbreeze": "ptbreeze (bike/ptbreeze.back + .out)"}


def value(d: dict, column: str, row: str, fold: str, metric: str) -> float:
    op = "r1" if column == "C" else OP[metric]
    c = d["long"].get(f"{column}|{row}|{fold}|{op}")
    return float("nan") if c is None else c[FIELD[metric]]


def state(p: dict, metric: str) -> str:
    """✓ CAPRA better, × GRLF better, ? the CI touches 0. Lower Chamfer and higher F are better."""
    lo, hi = p["lo"], p["hi"]
    if metric == "cd":
        return "✓" if hi < 0 else "×" if lo > 0 else "?"
    return "✓" if lo > 0 else "×" if hi < 0 else "?"


def save(fig, out: Path, name: str) -> Path:
    p = out / f"{name}.png"
    if p.exists():
        raise FileExistsError(f"{p} exists: pass a new --out folder, a stored figure is never overwritten")
    fig.savefig(p, dpi=130, bbox_inches="tight", pad_inches=0.1, facecolor=SURFACE[MODE])
    plt.close(fig)
    return p


def fig_lines(out: Path, d: dict, fold: str) -> tuple:
    fig, ax = plt.subplots(2, 5, figsize=(14.0, 6.4), sharey="row")
    nums = {}
    for j, cond in enumerate(CONDS):
        rows = ["clean"] + [f"{cond}_s{i}" for i in (1, 2, 3, 4)]
        for i, metric in enumerate(("cd", "f")):
            a = ax[i, j]
            a.axhline(d["fixed"][fold]["cd" if metric == "cd" else "f05"], color=MUTED[MODE], lw=1, ls=(0, (1, 2)))
            for name, column in reversed(LINES):
                ys = [value(d, column, r, fold, metric) for r in rows]
                a.plot(range(5), ys, **line_kwargs(name, MODE))
                nums[f"{metric}/{cond}/{column}"] = [round(y, 3) for y in ys]
            a.set_xticks(range(5), ["clean", "S1", "S2", "S3", "S4"], fontsize=10)
            a.grid(True)
            if metric == "cd":
                a.set_title(cond, fontsize=13)
                a.set_yscale("log"), a.set_ylim(0.25, 7)
                a.set_yticks([0.3, 0.5, 1, 2, 5], ["0.3", "0.5", "1", "2", "5"])
                a.minorticks_off()
            else:
                a.set_ylim(0, 1)
    ax[0, 0].set_ylabel("Chamfer (m) at cd_min\nlower is better", fontsize=11)
    ax[1, 0].set_ylabel("F@0.5 m at F-max\nhigher is better", fontsize=11)
    h = [Line2D([], [], **line_kwargs(n, MODE), label=lab) for n, lab in
         (("CAPRA (R+C)", "CAPRA (R+C)"), ("GRLF (R+C)", "GRLF (R+C)"), ("GRT", "GRT"), ("C", "camera"), ("U-Net", "U-Net (R+C)"))]
    h.append(Line2D([], [], color=MUTED[MODE], lw=1, ls=(0, (1, 2)), label="fixed map (no sensor)"))
    fig.legend(handles=h, ncol=6, loc="lower center", frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return save(fig, out, f"v31_lines_{fold}"), nums


def fig_paired(out: Path, d: dict) -> tuple:
    folds = d["folds"]
    cols = [(f, m) for f in folds for m in ("cd", "f")]
    fill = {"✓": GOOD[MODE], "×": FP[MODE], "?": UNRESOLVED[MODE]}
    fig, ax = plt.subplots(figsize=(13.0, 7.4))
    counts = {f"{f}|{m}": {"✓": 0, "×": 0, "?": 0} for f, m in cols}
    for i, row in enumerate(WEATHER):
        for j, (fold, metric) in enumerate(cols):
            p = d["paired"][f"R+C|{row}|{fold}|{metric}"]
            s = state(p, metric)
            counts[f"{fold}|{metric}"][s] += 1
            x = j + (j // 2) * 0.25
            ax.add_patch(plt.Rectangle((x, i), 0.96, 0.9, color=fill[s], alpha=0.16 if s == "?" else 0.22, lw=0))
            txt = f"{p['d']:+.3f} {s}"
            ax.text(x + 0.48, i + 0.45, txt, ha="center", va="center", fontsize=10.5, color="#111111" if s == "?" else fill[s] if s == "✓" else "#C2410C")
    for j, (fold, metric) in enumerate(cols):
        x = j + (j // 2) * 0.25
        ax.text(x + 0.48, -0.55, "ΔChamfer (m)" if metric == "cd" else "ΔF@0.5", ha="center", va="center", fontsize=11)
        if metric == "cd":
            ax.text(x + 0.98, -1.35, fold, ha="center", va="center", fontsize=13, weight="bold")
    ax.set_yticks([i + 0.45 for i in range(len(WEATHER))], [r.replace("_s", " S") for r in WEATHER], fontsize=11)
    ax.set_xlim(-0.05, len(cols) + 0.55), ax.set_ylim(len(WEATHER), -1.8)
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)
    ax.tick_params(length=0)
    fig.text(0.5, 0.01, "CAPRA − GRLF, both R+C, paired on the same frames, 10 s block bootstrap. ✓ CAPRA better (95 % CI clear of 0)   × GRLF better   ? unresolved. "
             "Chamfer at cd_min, F at F-max.", ha="center", fontsize=10.5, color=MUTED[MODE])
    return save(fig, out, "v31_paired"), counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--extract", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    apply(MODE)
    d = json.load(open(Path(a.extract) / "v31.json"))
    nums = {}
    for fold in d["folds"]:
        p, nums[f"lines_{fold}"] = fig_lines(out, d, fold)
        print(p)
    p, nums["paired_counts"] = fig_paired(out, d)
    print(p)
    (out / "numbers.json").write_text(json.dumps(nums, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
