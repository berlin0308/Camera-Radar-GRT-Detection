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
                self.w("", "Share of the per-row oracle gap recovered (above 100%: the selector beats the per-row oracle by using frame-level information):\n",
                       "| selector | " + " | ".join(FOLDS + ["mean over the folds"]) + " |", "|---|" + "---:|" * (len(FOLDS) + 1))
                for s in PRIMARY + SECOND:
                    self.w(f"| {s} | " + " | ".join(f"{pct(st[s][f]['share_r'][0])} [{pct(np.nanpercentile(st[s][f]['share_r'][1], 2.5))}, {pct(np.nanpercentile(st[s][f]['share_r'][1], 97.5))}]" for f in FOLDS + ["mean"]) + " |")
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


    # ---- numbers used by the summary and the reading aids
    def key(self, scheme, rows, sel, metric="cd"):
        return self.stats(scheme, rows, sel, metric)

    def per_row_table(self) -> None:
        self.w("## 6. Where it fails: every row, selector S-iii (radar + camera cues) under the three splits (mean over the folds, Chamfer m)\n",
               "`S - best of the two` is the selector minus the better of the two columns on that row (positive = the selector is worse than simply choosing the right column for the row). `*`: CI excludes 0.\n",
               "| row | C+R-GRT | C+R-CFAR | per-frame oracle | S-iii LOFO | S-iii LOCO | S-iii strict | LOFO: S - best of two | LOCO: S - best of two | strict: S - best of two | GRT choice rate (LOFO) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in self.rows:
            cells, diffs = {}, {}
            for sch in ("lofo", "loco", "strict"):
                if r == "clean" and sch != "lofo":
                    cells[sch], diffs[sch] = "n/a", "n/a"
                    continue
                st = self.A.get(sch, FOLDS, lambda f: [r], "S:S-iii", "cd")
                b = self.A.get(sch, FOLDS, lambda f: [r], "Or", "cd")
                cells[sch] = fmt(st[0])
                diffs[sch] = fmt(st[0] - b[0], st[1] - b[1], signed=True)
            g, c, o = (self.A.get("lofo", FOLDS, lambda f: [r], n, "cd") for n in ("G", "C", "Of"))
            rate = np.mean([self.res["choice_rate"]["lofo"][(f, r)]["S-iii"] for f in FOLDS])
            self.w(f"| {r} | {fmt(g[0])} | {fmt(c[0])} | {fmt(o[0])} | {cells['lofo']} | {cells['loco']} | {cells['strict']} | {diffs['lofo']} | {diffs['loco']} | {diffs['strict']} | {rate:.2f} |")
        self.w("")

    def aids(self) -> list:
        """The three reading aids of design 3.7, evaluated."""
        out = []
        wk = self.key("lofo", self.weather, "S-iii")["mean"]
        rel = (wk["B"][0] - wk["Of"][0]) / wk["B"][0]
        out.append(("gap worth chasing: per-frame oracle beats the best fixed column by >= 10% of its Chamfer on the weather mean", rel >= 0.10, f"{100 * rel:.1f}% (best fixed {wk['B'][0]:.3f}, per-frame oracle {wk['Of'][0]:.3f})"))
        for sel in ("S-ii", "S-iii"):
            ok, det = True, []
            for f in FOLDS:
                st = self.stats("lofo", list(self.rows), sel, "cd")[f]
                lo, hi = ci(st["S-B"][1])
                good = hi < 0 and st["share_f"][0] >= 0.30
                ok &= good
                det.append(f"{f}: {100 * st['share_f'][0]:.0f}%, S-B {st['S-B'][0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            out.append((f"works on a new trace (LOFO, all 23 rows), {sel}: CI of S - best fixed below 0 on every fold and >= 30% of the per-frame gap", ok, "; ".join(det)))
        for sel in ("S-ii", "S-iii"):
            n, det = 0, []
            for g in CONDS:
                st = self.stats("loco", self.sets[g], sel, "cd")["mean"]
                lo, hi = ci(st["S-B"][1])
                good = hi < 0 and st["share_f"][0] >= 0.30
                n += good
                det.append(f"{g}: {100 * st['share_f'][0]:.0f}% ({'yes' if good else 'no'})")
            out.append((f"works in unseen weather (LOCO, group by group), {sel}: same criteria, at least 4 of 5 weather groups", n >= 4, f"{n} of 5; " + ", ".join(det)))
        return out

    def aids_section(self) -> None:
        self.w("## 7. Reading aids of the design (3.7), evaluated\n", "These are reading aids fixed before scoring, not tests; no verdict is attached.\n", "| aid | met | numbers |", "|---|---|---|")
        for a, ok, d in self.aids():
            self.w(f"| {a} | **{'yes' if ok else 'no'}** | {d} |")
        self.w("")

    def realworld_section(self) -> None:
        f = OUT / "realworld_result.json"
        rw = Path(str(OUT).replace("data_s4/explore", "data_s4/realworld_v4/explore")) / "realworld_result.json"
        if not rw.exists():
            return
        r = json.load(open(rw))
        self.w("## 8. Real-world sanity check (descriptive; red-rover captures, primary windows)\n",
               "The final selectors (fitted on the three development folds, all 23 rows) applied unchanged to Po-Lin's captures: day (3 captures), dusk, night. Same cue code on the captures' own I/Q, CFAR meta, GRT map, "
               "camera frames and `_radar/pose.npz`; the noise-floor and peak-power references are each capture's own medians (every real frame is \"clean\"). Frames and windows as `docs/v4-realworld-results.md`. "
               "Chamfer (m) / F@0.5 on the same frames. `GRT choice` = share of frames sent to C+R-GRT. One night capture, one dusk capture: descriptive only.\n",
               "| condition (frames / blocks) | C+R-GRT | C+R-CFAR | per-frame oracle | y rate (GRT better) | " + " | ".join(f"{s} (GRT choice)" for s in PRIMARY) + " |", "|---|---:|---:|---:|---:|" + "---:|" * len(PRIMARY))
        for cond, v in r.items():
            self.w(f"| {cond} ({v['frames']} / {v['blocks']}) | {v['G'][0]:.3f} / {v['G'][1]:.3f} | {v['C'][0]:.3f} / {v['C'][1]:.3f} | {v['Of'][0]:.3f} / {v['Of'][1]:.3f} | {v['y_rate']:.2f} | "
                   + " | ".join(f"{v['sel'][s]['cd']:.3f} / {v['sel'][s]['f']:.3f} ({100 * v['sel'][s]['to_grt']:.0f}%)" for s in PRIMARY) + " |")
        self.w("", "Selector minus the better fixed column (Chamfer m, paired 10 s block bootstrap CI; negative = better) and share of the per-frame gap recovered:\n",
               "| condition | better fixed | " + " | ".join(PRIMARY) + " |", "|---|---|" + "---:|" * len(PRIMARY))
        for cond, v in r.items():
            self.w(f"| {cond} | {'C+R-GRT' if v['sel']['S-i']['best_fixed'] == 'G' else 'C+R-CFAR'} | " + " | ".join(
                f"{v['sel'][s]['d_best'][0]:+.3f} [{v['sel'][s]['d_best'][1]:+.3f}, {v['sel'][s]['d_best'][2]:+.3f}], {100 * v['sel'][s]['share']:.0f}%" for s in PRIMARY) + " |")
        self.w("", "Cue AUC for \"GRT better\" on the real frames (pooled over the captures of a condition):\n", "| cue | " + " | ".join(r) + " |", "|---|" + "---:|" * len(r))
        for c in r[next(iter(r))]["auc"]:
            self.w(f"| {c} | " + " | ".join(f"{r[k]['auc'][c]:.3f}" for k in r) + " |")
        self.w("")

    def percell_section(self) -> None:
        f = OUT / "percell.json"
        if not f.exists():
            return
        r = json.load(open(f))
        rows = sorted({k.split("/")[1] for k in r}, key=lambda x: self.rows.index(x))
        self.w("## 9. Per-cell oracle (optional; subset of rows, every 4th scored frame)\n",
               "From the stored logits (`scoreboard_v4/logits`), recomputed at each column's `cd_min` threshold: the map that equals the two columns' shared value where they agree and the GT where they differ "
               "(right wherever either column is right). It bounds a per-cell gate between the two columns; it is a heuristic bound for Chamfer, not a strict one (removing a false positive can raise the distance to the GT). "
               f"Cost: about {0.2:.1f} CPU-h. Mean over the folds; the G and C columns are recomputed from the logits on the subset, so they differ slightly from the full-row means above.\n",
               "| row | C+R-GRT | C+R-CFAR | per-cell oracle | reduction vs the better column |", "|---|---:|---:|---:|---:|")
        for row in rows:
            v = {k: np.mean([r[f"{fo}/{row}"][k] for fo in FOLDS]) for k in ("G", "C", "O")}
            b = min(v["G"], v["C"])
            self.w(f"| {row} | {v['G']:.3f} | {v['C']:.3f} | {v['O']:.3f} | {100 * (1 - v['O'] / b):.0f}% |")
        self.w("")

    def summary(self) -> list:
        L = ["## 0. Summary\n"]
        def line(scheme, rows, sel, tag):
            st = self.stats(scheme, rows, sel, "cd")["mean"]
            lo, hi = ci(st["S-B"][1])
            sf, sr = st["share_f"][0], st["share_r"][0]
            return (f"{tag}: {sel} {st['S'][0]:.3f} against best fixed {st['B'][0]:.3f} ({st['S-B'][0]:+.3f} [{lo:+.3f}, {hi:+.3f}]), per-row oracle {st['Or'][0]:.3f}, per-frame oracle {st['Of'][0]:.3f}; "
                    f"recovers {100 * sf:.0f}% of the per-frame gap and {100 * sr:.0f}% of the per-row gap")
        w20 = self.stats("lofo", self.weather, None, "cd")["mean"]
        a23 = self.stats("lofo", list(self.rows), None, "cd")["mean"]
        f23 = self.stats("lofo", list(self.rows), None, "f")["mean"]
        L += ["Exploratory, development folds only (fifth, central, ptbreeze), simulated weather, stored per-frame records, no model run, CPU. Mean over the three folds unless a fold is named; Chamfer in m; brackets are 95% CIs of the paired 10 s block bootstrap.\n",
              "**Oracle bounds.** Choosing the better of C+R-GRT and C+R-CFAR would help a lot, but mostly by knowing the *condition*:",
              f"- 20 weather rows: best fixed column {w20['B'][0]:.3f}; per-row oracle {w20['Or'][0]:.3f} ({100 * (1 - w20['Or'][0] / w20['B'][0]):.0f}% lower); per-frame oracle {w20['Of'][0]:.3f} ({100 * (1 - w20['Of'][0] / w20['B'][0]):.0f}% lower).",
              f"- all 23 rows: best fixed {a23['B'][0]:.3f}; per-row oracle {a23['Or'][0]:.3f}; per-frame oracle {a23['Of'][0]:.3f}. F@0.5: best fixed {f23['B'][0]:.3f}; per-row oracle {f23['Or'][0]:.3f}; per-frame oracle {f23['Of'][0]:.3f}.",
              "- The per-frame oracle takes the minimum of two noisy per-frame scores, so part of its gain is luck no cue can predict: on the clean row, where the two columns tie, it is still about 21% below either column.\n",
              "**Selectors** (target: C+R-GRT better than C+R-CFAR on the frame):"]
        for scheme, tag, rows in (("lofo", "leave-one-fold-out, 23 rows", list(self.rows)), ("lofo", "leave-one-fold-out, 20 weather rows", self.weather),
                                  ("loco", "leave-one-condition-out, 20 weather rows (weather never seen)", self.weather), ("strict", "fold and condition both held out, 20 weather rows", self.weather)):
            L.append(f"- {line(scheme, rows, 'S-iii', tag)}.")
        for scheme, tag, rows in (("loco", "leave-one-condition-out, 20 weather rows", self.weather),):
            L.append(f"- {line(scheme, rows, 'S-ii', tag)}.")
        sh = lambda sch, rows, sel: 100 * self.stats(sch, rows, sel, "cd")["mean"]["share_f"][0]
        L.append(f"- Share of the per-frame gap, LOFO / LOCO / strict (weather rows): S-i {sh('lofo', self.weather, 'S-i'):.0f} / {sh('loco', self.weather, 'S-i'):.0f} / {sh('strict', self.weather, 'S-i'):.0f}%, "
                 f"S-ii {sh('lofo', self.weather, 'S-ii'):.0f} / {sh('loco', self.weather, 'S-ii'):.0f} / {sh('strict', self.weather, 'S-ii'):.0f}%, S-iii {sh('lofo', self.weather, 'S-iii'):.0f} / {sh('loco', self.weather, 'S-iii'):.0f} / {sh('strict', self.weather, 'S-iii'):.0f}%, "
                 f"S-iv (camera cues only) {sh('lofo', self.weather, 'S-iv'):.0f} / {sh('loco', self.weather, 'S-iv'):.0f} / {sh('strict', self.weather, 'S-iv'):.0f}%.\n")
        a = self.res["auc"]["all"]
        best_pooled = sorted(((a["pooled"][c], c) for c in a["pooled"]), key=lambda x: -abs(x[0] - 0.5))[:3]
        wr = max(abs(v[0] - 0.5) for v in a["within_row"].values())
        L += ["**What the selector actually does.** Pooled over rows, the best cues are " + ", ".join(f"`{c}` (AUC {v:.3f})" for v, c in best_pooled) + "; inside a single row every cue is at chance "
              f"(largest within-row distance from 0.5: {wr:.3f}). The selector therefore works as a *condition detector*: it sends rain and heavy mud to CFAR and night, snow, smoke and camera-absent to GRT, "
              "which captures most of the per-row gap, but within a group it is worse than the right fixed column (section 6), and it adds nothing at frame level. None of the reading aids in 3.7 for "
              "\"unseen weather, group by group\" is met (section 7). Camera cues add little: nothing under LOFO, a few points under LOCO and the strict split (S-iii against S-ii).\n",
              "**Real-world** (section 8): on the red-rover captures S-i and S-ii send 99-100% of the frames to C+R-GRT: equal to the better column at night and dusk, 0.20 m behind it in the day, where C+R-CFAR is better on the primary windows. "
              "Nothing in the cues marks the day captures as a CFAR case; S-iii and S-iv drift at dusk (+0.19 and +0.35 m, CI includes 0).\n",
              "**Per-cell oracle** (section 9, subset of rows): a gate between the two columns per BEV cell could in principle cut Chamfer by about 23-30% on clean, night, rain, snow and camera-absent rows: the headroom is at cell level, not at frame level.\n"]
        return L

    def tail_sections(self) -> list:
        return ["## 10. Detection follow-up (F@0.5 now, AP later)\n",
                "F@0.5 is reported beside Chamfer in every table above; the `-F` selectors are fitted on F@0.5 and give about the same share as the Chamfer-fitted ones. To re-score on box-head AP once Amendment A's B2 heads exist: "
                "`decisions_lofo.npz` (in the data root, `explore/classical-learned/`) stores each selector's choice bit per fold, row and frame, keyed by the radar timestamp; the cue builder takes any list of (trace, row), "
                "so it runs on the det-v1 rows; the detector for a row takes the GRT head's boxes where the bit says GRT and the CFAR head's boxes otherwise, and AP comes from `eval/det_score.py`. "
                "A detection-fitted selector uses the same `selector.py` with a per-frame detection quality as the target. Design section 3.8.\n",
                "## 11. Deviations from the design, caveats\n",
                "- One pre-score amendment (peak echo and noise-floor cues clipped below at -30 dB; committed in the design before the fit). Nothing else in 3.3-3.6 changed.",
                "- The logistic regression is `0.5 |beta|^2 + C sum w logloss` with C = 1 (scikit-learn's convention); with about 200,000 training frames the penalty is negligible, so it is close to unregularised.",
                "- The bootstrap covers test-frame variability only; the selector is fitted once per split. Intervals are optimistic about fit variance. The LOCO and strict folds share clean-fold scenes with their training data (strict removes the fold).",
                "- Weather is simulated (radar protocol v3.2), the radome film is ASSUMED, and night radar = clean by construction, so the night rows test only the camera cues' ability to say \"camera is dark\" and the radar cues have nothing to see. "
                "The noise-floor and peak-power references are per-trace clean medians (a start-up calibration).",
                "- `radar_absent` and `camera_absent` are one-row groups with trivially extreme cues (zero input); the `radar_absent` row is easy for any selector (GRT map mass and CFAR count are 0) and should not be read as evidence of generalisation.",
                "- Seed 0 only; the C+R-GRT and C+R-CFAR columns are the clean-trained Track A models. Hindsight best-fixed is favourable to the baselines.",
                "- The per-cell oracle covers 8 rows, every 4th scored frame, and is a heuristic bound.\n",
                "## 12. Reproduce\n",
                "`explore/gate/run_cues_radar.sh` and `run_cues_other.sh` (cue caches; about 6 CPU-h and 1 CPU-h), `python -m explore.gate.table`, `python -m explore.gate.analysis` (2 min), `python -m explore.gate.realworld cues|score`, "
                "`python -m explore.gate.percell --rows ... --every 4`, `python -m explore.gate.report_a`. Environment: `IQ1M_DATA=<root>/data_s4 SCOREBOARD_PROFILE=v31 SCOREBOARD_ROOT=$IQ1M_DATA/scoreboard_v4`, "
                "GRT env python, `nice -n 19`, no GPU. Tests: `tests/test_explore_gate.py`.\n"]

    def figure(self, path: Path) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        col = {"G": "#0072B2", "C": "#D55E00", "S": "#009E73", "Or": "#7f7f7f", "Of": "#222222"}
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw={"width_ratios": [2.3, 1.3, 1.5]})
        groups = ["clean"] + list(CONDS) + ["camera_absent", "radar_absent"]
        x = np.arange(len(groups))
        wd = 0.14
        for i, (name, lab) in enumerate((("G", "C+R-GRT"), ("C", "C+R-CFAR"), ("S", "S-iii, LOFO"), ("S2", "S-iii, LOCO"), ("Or", "per-row oracle"), ("Of", "per-frame oracle"))):
            vals = []
            for g in groups:
                rows = self.sets[g]
                if name == "S":
                    vals.append(self.A.get("lofo", FOLDS, lambda f: rows, "S:S-iii", "cd")[0])
                elif name == "S2":
                    vals.append(self.A.get("loco", FOLDS, lambda f: rows, "S:S-iii", "cd")[0] if g != "clean" else np.nan)
                else:
                    vals.append(self.A.get("lofo", FOLDS, lambda f: rows, name, "cd")[0])
            c = {"G": col["G"], "C": col["C"], "S": col["S"], "S2": "#66c2a5", "Or": col["Or"], "Of": col["Of"]}[name]
            ax[0].bar(x + (i - 2.5) * wd, np.minimum(vals, 4.0), wd, label=lab, color=c, hatch="//" if name == "S2" else None, edgecolor="white" if name != "S2" else col["S"])
        ax[0].set_xticks(x, [g.replace("_", "\n") for g in groups], fontsize=8)
        ax[0].set_ylabel("mean Chamfer (m), mean over folds (bars cut at 4)")
        ax[0].set_title("a  Chamfer by group")
        ax[0].legend(fontsize=7, ncol=2, frameon=False)
        # b: share recovered
        labs, vals, errs = [], [], []
        for scheme, nm in (("lofo", "LOFO"), ("loco", "LOCO"), ("strict", "fold+cond")):
            rows = list(self.rows) if scheme == "lofo" else self.sets_agg["23 rows minus clean (22)"]
            for sel in ("S-ii", "S-iii"):
                st = self.stats(scheme, rows, sel, "cd")["mean"]
                for k, lab2 in (("share_f", "per-frame"), ("share_r", "per-row")):
                    labs.append((nm, sel, lab2))
                    vals.append(100 * st[k][0])
                    lo, hi = np.nanpercentile(st[k][1], [2.5, 97.5])
                    errs.append((100 * (st[k][0] - lo), 100 * (hi - st[k][0])))
        xi = np.arange(len(labs))
        ax[1].barh(xi, vals, xerr=np.array(errs).T, color=[col["S"] if l[2] == "per-frame" else "#66c2a5" for l in labs], height=0.7)
        ax[1].set_yticks(xi, [f"{l[0]} {l[1]} / {l[2]}" for l in labs], fontsize=7)
        ax[1].axvline(0, color="k", lw=0.6)
        ax[1].invert_yaxis()
        ax[1].set_xlabel("share of oracle gap recovered (%)")
        ax[1].set_title("b  gap recovered (23 / 22 rows)")
        # c: AUC
        a = self.res["auc"]["all"]
        from explore.gate.table import CAM, RADAR
        cues = RADAR + CAM
        yy = np.arange(len(cues))
        ax[2].barh(yy - 0.18, [a["pooled"][c] - 0.5 for c in cues], 0.34, left=0.5, color=col["G"], label="pooled over rows")
        ax[2].barh(yy + 0.18, [a["within_row"][c][0] - 0.5 for c in cues], 0.34, left=0.5, color=col["C"], label="within a row (mean)")
        ax[2].set_yticks(yy, cues, fontsize=8)
        ax[2].invert_yaxis()
        ax[2].axvline(0.5, color="k", lw=0.6)
        ax[2].set_xlim(0.3, 0.75)
        ax[2].set_xlabel("AUC for \"GRT better\" (0.5 = chance)")
        ax[2].set_title("c  cue AUC")
        ax[2].legend(fontsize=7, frameon=False, loc="lower right")
        for a_ in ax:
            for sp in ("top", "right"):
                a_.spines[sp].set_visible(False)
        fig.suptitle("Explore A (exploratory, dev folds, simulated weather): oracle bounds and no-training selectors between C+R-GRT and C+R-CFAR", fontsize=10)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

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
    R.per_row_table()
    R.aids_section()
    R.realworld_section()
    R.percell_section()
    body = R.L
    R.L = []
    R.L += ["# Explore: classical vs learned radar, experiment A (oracle bound and no-training selector)\n",
            "**EXPLORATORY: not a claim.** Development folds only (fifth, shadyside.central, ptbreeze), simulated weather (radar protocol v3.2, ASSUMED radome film), seed 0, CPU only, 0 GPU-h, stored per-frame records and cues only. "
            "Final folds and Tartan/AOP data never read. Design (committed before any selector score): `docs/designs/explore-classical-learned.md`. Branch `explore/classical-learned`. "
            "Figure: `docs/results/explore-classical-learned-A.png`.\n"]
    R.L += R.summary()
    R.L += ["![Explore A](explore-classical-learned-A.png)\n"]
    R.L += body
    R.L += R.tail_sections()
    out = REPO / "docs/results/explore-classical-learned-A.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    R.write(out)
    R.figure(out.with_suffix(".png"))
    print("written", out, len(R.L), "blocks")


if __name__ == "__main__":
    main()
