"""docs/results/explore-classical-learned-A.md and the figure, from <OUT>/analysis.pkl (explore.gate.analysis) and, when present, <OUT>/realworld_result.json.

  python -m explore.gate.report_a
"""
import json
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from explore.gate import oracle  # noqa: E402
from explore.gate.analysis import CONDS, FOLDS, GROUPS, PRIMARY, SELECTORS, group_of  # noqa: E402
from explore.gate.paths import OUT  # noqa: E402

SECOND = ["S-i-w", "S-ii-w", "S-iii-w", "S-iv-w", "S-ii-F", "S-iii-F"]
LABEL = {"S-i": "S-i single cue", "S-ii": "S-ii radar LR", "S-iii": "S-iii radar+camera LR", "S-iv": "S-iv camera LR"}
METRIC = {"cd": "Chamfer (m)", "f": "F@0.5"}


class Agg:
    """Means and bootstrap draws of a set of rows, one fold or the mean over the folds (mean of the three folds' numbers; draws averaged)."""

    def __init__(self, res: dict) -> None:
        self.res = res

    def one(self, scheme: str, fold: str, rows: list, name: str, metric: str) -> tuple:
        m, d = self.res["means"][scheme][fold], self.res["draws"][scheme][fold]
        rows = [r for r in rows if (r, name, metric) in m]
        sgn = -1.0 if metric == "f" else 1.0           # F is stored negated (cost form)
        return sgn * float(np.mean([m[(r, name, metric)] for r in rows])), sgn * np.mean([d[(r, name, metric)] for r in rows], axis=0)

    def row_oracle(self, scheme: str, fold: str, rows: list, metric: str) -> tuple:
        m, d = self.res["means"][scheme][fold], self.res["draws"][scheme][fold]
        rows = [r for r in rows if (r, "G", metric) in m]
        sgn = -1.0 if metric == "f" else 1.0
        pt = np.mean([min(m[(r, "G", metric)], m[(r, "C", metric)]) for r in rows])
        dr = np.mean([np.minimum(d[(r, "G", metric)], d[(r, "C", metric)]) for r in rows], axis=0)
        return sgn * float(pt), sgn * dr

    def get(self, scheme: str, folds: list, rows_of, name: str, metric: str) -> tuple:
        """rows_of(fold) -> rows; name: G, C, Of, Or (row oracle), B (best fixed, by the point mean on this set) or S:<selector>."""
        pts, drs = [], []
        for f in folds:
            rows = rows_of(f)
            if name == "Or":
                p, d = self.row_oracle(scheme, f, rows, metric)
            elif name == "B":
                g, c = self.one(scheme, f, rows, "G", metric), self.one(scheme, f, rows, "C", metric)
                better = (lambda a, b: a < b) if metric == "cd" else (lambda a, b: a > b)
                p, d = g if better(g[0], c[0]) or g[0] == c[0] else c
            else:
                p, d = self.one(scheme, f, rows, name, metric)
            pts.append(p)
            drs.append(d)
        return float(np.mean(pts)), np.mean(drs, axis=0)


def ci(d: np.ndarray, sign: float = 1.0) -> tuple:
    lo, hi = np.percentile(sign * d, [2.5, 97.5])
    return lo, hi


def fmt(p: float, d: np.ndarray | None = None, n: int = 3, signed: bool = False) -> str:
    s = f"{p:+.{n}f}" if signed else f"{p:.{n}f}"
    if d is None:
        return s
    lo, hi = np.percentile(d, [2.5, 97.5])
    f = f"{lo:+.{n}f}, {hi:+.{n}f}" if signed else f"{lo:.{n}f}, {hi:.{n}f}"
    return f"{s} [{f}]" + ("*" if (signed and (lo > 0 or hi < 0)) else "")


def pct(x: float) -> str:
    return "n/a" if np.isnan(x) else f"{100 * x:.0f}%"


class Report:
    def __init__(self) -> None:
        with open(OUT / "analysis.pkl", "rb") as fh:
            self.res = pickle.load(fh)
        self.A = Agg(self.res)
        self.rows = self.res["rows"]
        self.L: list = []
        self.weather = [r for r in self.rows if group_of(r) in CONDS]
        self.sets = {"clean": ["clean"], **{c: [r for r in self.rows if group_of(r) == c] for c in CONDS}, "camera_absent": ["camera_absent"], "radar_absent": ["radar_absent"]}
        self.sets_agg = {"weather (20 rows)": self.weather, "all 23 rows": list(self.rows), "23 rows minus clean (22)": [r for r in self.rows if r != "clean"]}

    def w(self, *lines) -> None:
        self.L.extend(lines)

    # ---- one comparison: a selector (or an oracle) on a row set, per fold and over the folds
    def stats(self, scheme: str, rows: list, sel: str, metric: str, folds=None) -> dict:
        folds = folds or FOLDS
        out = {}
        for f in folds + ["mean"]:
            fl = FOLDS if f == "mean" else [f]
            ro = lambda _f: rows
            S = self.A.get(scheme, fl, ro, "S:" + sel, metric) if sel else None
            G, C = self.A.get(scheme, fl, ro, "G", metric), self.A.get(scheme, fl, ro, "C", metric)
            B, Of, Or = self.A.get(scheme, fl, ro, "B", metric), self.A.get(scheme, fl, ro, "Of", metric), self.A.get(scheme, fl, ro, "Or", metric)
            sgn = 1.0 if metric == "cd" else -1.0               # "gain" is a decrease in cost: positive when better
            d = {"G": G, "C": C, "B": B, "Of": Of, "Or": Or}
            if S is not None:
                d["S"] = S
                d["S-B"] = (S[0] - B[0], S[1] - B[1])
                d["share_f"] = (float(oracle.share_recovered(sgn * B[0], sgn * S[0], sgn * Of[0])), oracle.share_recovered(sgn * B[1], sgn * S[1], sgn * Of[1]))
                d["share_r"] = (float(oracle.share_recovered(sgn * B[0], sgn * S[0], sgn * Or[0])), oracle.share_recovered(sgn * B[1], sgn * S[1], sgn * Or[1]))
            out[f] = d
        return out

    def oracle_tables(self) -> None:
        self.w("## 1. Oracle bounds (no choice involved)\n",
               "Per-row oracle: the better of the two columns' row means (knows the row, nothing about its frames). Per-frame oracle: the better column on every frame (knows every score). "
               "Both against C+R-GRT (G) and C+R-CFAR (C); `best fixed` = the better of G and C on that row set, chosen in hindsight. A row set's number is the mean of its rows' means. "
               "Brackets: 95% CI of the paired 10 s block bootstrap (2,000 resamples, seed 0); `*` = the CI of the difference excludes 0.\n")
        for metric in ("cd", "f"):
            self.w(f"### 1{'a' if metric == 'cd' else 'b'}. {METRIC[metric]}, per fold and over the folds\n")
            for f in FOLDS + ["mean"]:
                self.w(f"**{'Mean over the folds' if f == 'mean' else 'Fold ' + f}**\n", "| row set | C+R-GRT | C+R-CFAR | best fixed | per-row oracle | per-frame oracle | per-row gain vs best fixed | per-frame gain vs best fixed |", "|---|---:|---:|---:|---:|---:|---:|---:|")
                for name, rows in {**self.sets, **self.sets_agg}.items():
                    st = self.stats("lofo", rows, None, metric)[f]
                    sg = 1 if metric == "cd" else -1
                    gr = (sg * (st["B"][0] - st["Or"][0]), sg * (st["B"][1] - st["Or"][1]))
                    gf = (sg * (st["B"][0] - st["Of"][0]), sg * (st["B"][1] - st["Of"][1]))
                    rel = lambda g: f" ({100 * g[0] / st['B'][0]:.0f}%)" if metric == "cd" and st["B"][0] else ""
                    self.w(f"| {name} | {fmt(st['G'][0])} | {fmt(st['C'][0])} | {fmt(st['B'][0])} | {fmt(st['Or'][0])} | {fmt(st['Of'][0])} | {fmt(gr[0], gr[1], signed=True)}{rel(gr)} | {fmt(gf[0], gf[1], signed=True)}{rel(gf)} |")
                self.w("")

    def selector_tables(self, scheme: str, title: str, sets: dict, note: str) -> None:
        self.w(f"## {title}\n", note + "\n")
        for metric in ("cd", "f"):
            for name, rows in sets.items():
                self.w(f"### {METRIC[metric]}, {name}\n",
                       "| selector | " + " | ".join(FOLDS + ["mean over the folds"]) + " |", "|---|" + "---:|" * (len(FOLDS) + 1))
                st = {s: self.stats(scheme, rows, s, metric) for s in PRIMARY + SECOND}
                base = st["S-ii"]
                for lab, key in (("C+R-GRT", "G"), ("C+R-CFAR", "C"), ("best fixed", "B")):
                    self.w(f"| {lab} | " + " | ".join(fmt(base[f][key][0]) for f in FOLDS + ["mean"]) + " |")
                for s in PRIMARY + SECOND:
                    self.w(f"| {s} | " + " | ".join(f"{fmt(st[s][f]['S'][0])} ({fmt(st[s][f]['S-B'][0], st[s][f]['S-B'][1], signed=True)})" for f in FOLDS + ["mean"]) + " |")
                self.w(f"| per-row oracle | " + " | ".join(fmt(base[f]["Or"][0]) for f in FOLDS + ["mean"]) + " |",
                       f"| per-frame oracle | " + " | ".join(fmt(base[f]["Of"][0]) for f in FOLDS + ["mean"]) + " |", "",
                       "Selector cells: value (difference to the best fixed column, CI; negative = better for Chamfer, positive = better for F). Share of the per-frame oracle gap recovered:\n",
                       "| selector | " + " | ".join(FOLDS + ["mean over the folds"]) + " |", "|---|" + "---:|" * (len(FOLDS) + 1))
                for s in PRIMARY + SECOND:
                    self.w(f"| {s} | " + " | ".join(f"{pct(st[s][f]['share_f'][0])} [{pct(np.nanpercentile(st[s][f]['share_f'][1], 2.5))}, {pct(np.nanpercentile(st[s][f]['share_f'][1], 97.5))}]" for f in FOLDS + ["mean"]) + " |")
                self.w("")

    def group_table(self, scheme: str, title: str, sels: list, metric: str = "cd") -> None:
        self.w(f"### {title}\n", "| group | C+R-GRT | C+R-CFAR | best fixed | " + " | ".join(sels) + " | per-row oracle | per-frame oracle | share of frame gap: " + ", ".join(sels) + " |",
               "|---|---:|---:|---:|" + "---:|" * len(sels) + "---:|---:|" + "---:|")
        for name, rows in {**{k: v for k, v in self.sets.items() if k != "clean" or scheme == "lofo"}, "weather (20 rows)": self.weather}.items():
            st = {s: self.stats(scheme, rows, s, metric)["mean"] for s in sels}
            b = st[sels[0]]
            self.w(f"| {name} | {fmt(b['G'][0])} | {fmt(b['C'][0])} | {fmt(b['B'][0])} | " + " | ".join(fmt(st[s]["S"][0]) for s in sels) + f" | {fmt(b['Or'][0])} | {fmt(b['Of'][0])} | "
                   + ", ".join(pct(st[s]["share_f"][0]) for s in sels) + " |")
        self.w("")

    def auc_table(self) -> None:
        a = self.res["auc"]
        self.w("## 5. Cue AUC for the target (C+R-GRT better than C+R-CFAR on the frame, Chamfer)\n",
               "AUC > 0.5: a higher cue value goes with GRT being better; < 0.5: with CFAR being better. `pooled`: all 23 rows of the scope together (partly the row-level \"which weather is this\"); "
               "`within-row`: mean of the AUCs inside single rows (rows with at least 30 frames of each class), which isolates frame-level information. Frames with a Chamfer tie are left out.\n",
               "| cue | group | pooled fifth | pooled central | pooled ptbreeze | pooled all folds | within-row, all folds (rows used) |", "|---|---|---:|---:|---:|---:|---:|")
        from explore.gate.table import CAM, RADAR
        for c in RADAR + CAM:
            wr = a["all"]["within_row"][c]
            self.w(f"| {c} | {'radar' if c in RADAR else 'camera'} | " + " | ".join(f"{a[s]['pooled'][c]:.3f}" for s in FOLDS + ["all"]) + f" | {wr[0]:.3f} ({wr[1]}) |")
        self.w("", "Pooled AUC inside each group (all folds), where a cue could tell GRT from CFAR frames *within the same weather*:\n",
               "| cue | " + " | ".join(["clean"] + GROUPS) + " |", "|---|" + "---:|" * (len(GROUPS) + 1))
        for c in RADAR + CAM:
            self.w(f"| {c} | " + " | ".join(f"{a['all']['by_group'][g][c]:.3f}" for g in ["clean"] + GROUPS) + " |")
        self.w("")

    def write(self, path: Path) -> None:
        path.write_text("\n".join(self.L) + "\n")


def main() -> None:
    R = Report()
    R.oracle_tables()
    R.selector_tables("lofo", "2. Leave-one-fold-out selectors (fit on two folds, score the third)",
                      {"all 23 rows": R.sets_agg["all 23 rows"], "weather (20 rows)": R.weather},
                      "Row sets are means of row means. Brackets are paired-bootstrap CIs of the test frames only; the fit is one draw, so the intervals are optimistic about fit variance.")
    R.w("### 2c. LOFO by group, mean over the folds\n")
    R.group_table("lofo", "Chamfer (m)", PRIMARY)
    R.group_table("lofo", "F@0.5", PRIMARY, "f")
    R.selector_tables("loco", "3. Leave-one-condition-out (a weather never seen in fitting)",
                      {"22 held-out rows (20 weather + 2 sensor-absent)": R.sets_agg["23 rows minus clean (22)"], "weather (20 rows)": R.weather},
                      "Each group's rows are scored by a selector fitted on all other rows of all three folds (clean included).")
    R.w("### 3c. LOCO by held-out group, mean over the folds\n")
    R.group_table("loco", "Chamfer (m)", PRIMARY)
    R.group_table("loco", "F@0.5", PRIMARY, "f")
    R.selector_tables("strict", "4. Leave-one-fold-and-condition-out (new trace and new weather)",
                      {"22 held-out rows (20 weather + 2 sensor-absent)": R.sets_agg["23 rows minus clean (22)"], "weather (20 rows)": R.weather}, "Fit: the other two folds and the other groups.")
    R.w("### 4c. Strict split by held-out group, mean over the folds\n")
    R.group_table("strict", "Chamfer (m)", PRIMARY)
    R.auc_table()
    R.write(OUT / "report_a_body.md")
    print("report body written:", len(R.L), "lines")


if __name__ == "__main__":
    main()
