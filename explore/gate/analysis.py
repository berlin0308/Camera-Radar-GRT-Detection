"""Experiment A: oracle bounds and the no-training selectors, from the stored per-frame records and the cue table (design: docs/designs/explore-classical-learned.md).

Needs SCOREBOARD_PROFILE=v31, SCOREBOARD_ROOT = the v4 store and IQ1M_DATA = the stride-4 data root (see sbev.report). CPU only; no model.

  python -m explore.gate.analysis            # writes <OUT>/analysis.pkl (all numbers, with bootstrap draws) for explore.gate.report_a
"""
import pickle
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from explore.gate import oracle, selector  # noqa: E402
from explore.gate.paths import OUT  # noqa: E402
from explore.gate.table import CAM, CUES, RADAR  # noqa: E402

FOLDS = ["fifth", "central", "ptbreeze"]
A, B = "sbev_grt", "sbev_cfar"          # A = C+R-GRT (chosen when y = 1), B = C+R-CFAR
CONDS = ("night", "rain", "snow", "smoke", "mud")
GROUPS = list(CONDS) + ["camera_absent", "radar_absent"]       # held out in leave-one-condition-out; the clean row is never held out
IDX = {n: i for i, n in enumerate(CUES)}

# selector name -> (cue set, kind, target metric, weighting)
SELECTORS = {
    "S-i": (RADAR, "thr", "cd", "plain"), "S-ii": (RADAR, "lr", "cd", "plain"), "S-iii": (CUES, "lr", "cd", "plain"), "S-iv": (CAM, "lr", "cd", "plain"),
    "S-i-w": (RADAR, "thr", "cd", "regret"), "S-ii-w": (RADAR, "lr", "cd", "regret"), "S-iii-w": (CUES, "lr", "cd", "regret"), "S-iv-w": (CAM, "lr", "cd", "regret"),
    "S-ii-F": (RADAR, "lr", "f", "plain"), "S-iii-F": (CUES, "lr", "f", "plain"),
}
PRIMARY = ["S-i", "S-ii", "S-iii", "S-iv"]


def group_of(row: str) -> str:
    return "clean" if row == "clean" else row if row in GROUPS else row.rsplit("_s", 1)[0]


class Data:
    """Per-frame series of A and B (Chamfer cd, F@0.5 f), the cue matrix and the bootstrap tools, per fold and row."""

    def __init__(self) -> None:
        from sbev.common import FAILURE_ROWS, ROWS21
        from sbev.report import load_folds
        _, folds, self.Fs = load_folds()
        assert folds == FOLDS, folds
        self.rows = list(ROWS21) + list(FAILURE_ROWS)
        z = np.load(OUT / "cue_table.npz")
        self.X, self.cd, self.f = {}, {}, {}
        for fo in FOLDS:
            F = self.Fs[fo]
            for r in self.rows:
                da, db = F.data[(A, r)], F.data[(B, r)]
                rows = np.concatenate([np.asarray(x) for x in [da["rows"]]])
                assert np.array_equal(rows, z[f"{fo}/{r}/rows"]), (fo, r, "cue rows differ from the records' rows")
                ts = np.concatenate(da["ts"])
                assert np.allclose(ts, z[f"{fo}/{r}/ts"]), (fo, r, "timestamps differ")
                self.X[(fo, r)] = z[f"{fo}/{r}"].astype(np.float64)
                self.cd[(fo, r)] = (da["cd"].astype(np.float64), db["cd"].astype(np.float64))
                self.f[(fo, r)] = (da["f"].astype(np.float64), db["f"].astype(np.float64))

    def stack(self, keys: list, cols: list) -> np.ndarray:
        j = [IDX[c] for c in cols]
        return np.concatenate([self.X[k][:, j] for k in keys])

    def train_set(self, keys: list, spec: tuple) -> tuple:
        cols, kind, tgt, wt = spec
        X = self.stack(keys, cols)
        a = np.concatenate([(self.cd if tgt == "cd" else self.f)[k][0] for k in keys])
        b = np.concatenate([(self.cd if tgt == "cd" else self.f)[k][1] for k in keys])
        y, w = selector.target(a, b, higher_better=(tgt == "f"))
        if wt == "regret":
            w = selector.regret_weights(a, b, w)
        return X, y, w


class Fitted:
    """A selector fitted on a training set: preprocessing + model."""

    def __init__(self, name: str, D: Data, train_keys: list) -> None:
        self.name, spec = name, SELECTORS[name]
        self.cols, self.kind = spec[0], spec[1]
        X, y, w = D.train_set(train_keys, spec)
        self.pre = selector.Preproc().fit(X)
        Z = self.pre(X)
        self.n_train = int((w > 0).sum())
        if self.kind == "thr":
            self.m = selector.ThresholdRule(self.cols).fit(Z, y, w)
            self.info = self.m.describe() + f" (train acc {self.m.train_acc:.3f})"
        else:
            self.m = selector.Logistic().fit(Z, y, w)
            self.info = "beta " + ", ".join(f"{c}:{b:+.2f}" for c, b in zip(self.cols, self.m.beta[:-1])) + f", b0 {self.m.beta[-1]:+.2f}" + ("" if self.m.converged else " (NOT CONVERGED)")

    def choose(self, D: Data, key: tuple) -> np.ndarray:
        X = D.X[key][:, [IDX[c] for c in self.cols]]
        return self.m.choose(self.pre(X))


def splits(D: Data) -> dict:
    """{scheme: {split id: (train keys, test keys)}} for LOFO, LOCO and the strict LOFO x LOCO split."""
    allk = [(f, r) for f in FOLDS for r in D.rows]
    out = {"lofo": {}, "loco": {}, "strict": {}}
    for k in FOLDS:
        out["lofo"][k] = ([x for x in allk if x[0] != k], [x for x in allk if x[0] == k])
    for g in GROUPS:
        out["loco"][g] = ([x for x in allk if group_of(x[1]) != g], [x for x in allk if group_of(x[1]) == g])
        for k in FOLDS:
            out["strict"][(k, g)] = ([x for x in allk if x[0] != k and group_of(x[1]) != g], [x for x in allk if x[0] == k and group_of(x[1]) == g])
    return out


def run_splits(D: Data, sp: dict) -> tuple:
    """Fit every selector on every split. Returns (choices {scheme: {(fold, row): {sel: bool array}}}, models {scheme: {split id: {sel: info}}})."""
    choices = {s: {} for s in sp}
    models = {s: {} for s in sp}
    for scheme, d in sp.items():
        for sid, (train, test) in d.items():
            t0 = time.perf_counter()
            fits = {n: Fitted(n, D, train) for n in SELECTORS}
            models[scheme][sid] = {n: {"info": f.info, "n_train": f.n_train} for n, f in fits.items()}
            for key in test:
                choices[scheme][key] = {n: f.choose(D, key) for n, f in fits.items()}
            print(f"{scheme} {sid}: fitted {len(fits)} selectors on {len(train)} fold-rows in {time.perf_counter() - t0:.1f} s", flush=True)
    return choices, models


def series(D: Data, key: tuple, ch: dict | None) -> dict:
    """Per-frame value series of one fold-row: for both metrics (cost form: Chamfer as is, F negated so lower is better): A, B, per-frame oracle, and every selector's pick."""
    out = {}
    for m, src, sgn in (("cd", D.cd, 1.0), ("f", D.f, -1.0)):
        a, b = sgn * src[key][0], sgn * src[key][1]
        d = {"G": a, "C": b, "Of": np.minimum(a, b)}
        if ch is not None:
            for n, c in ch.items():
                # an F-target selector picks on F; every selector is scored on both metrics
                d["S:" + n] = np.where(c, a, b)
        out[m] = d
    return out


def fold_draws(D: Data, fold: str, scheme_choices: dict) -> tuple:
    """(means {(row, name, metric)}, draws {(row, name, metric): [NB]}) for the rows of `fold` that have choices (cost form for F)."""
    keys = [k for k in scheme_choices if k[0] == fold]
    vecs, labels = [], []
    for k in keys:
        s = series(D, k, scheme_choices[k])
        for m, d in s.items():
            for n, v in d.items():
                vecs.append(v)
                labels.append((k[1], n, m))
    dr = D.Fs[fold].boot(vecs)
    means = {l: float(v.mean()) for l, v in zip(labels, vecs)}
    return means, {l: dr[:, i] for i, l in enumerate(labels)}


def baseline_choices(D: Data) -> dict:
    return {(f, r): {} for f in FOLDS for r in D.rows}


def main() -> None:
    t0 = time.perf_counter()
    D = Data()
    print("data loaded", {f: len(D.cd[(f, "clean")][0]) for f in FOLDS}, f"{time.perf_counter() - t0:.0f} s", flush=True)
    sp = splits(D)
    choices, models = run_splits(D, sp)
    res = {"folds": FOLDS, "rows": D.rows, "groups": GROUPS, "selectors": list(SELECTORS), "models": models, "cues": CUES}
    # bootstrap draws per scheme: LOCO / strict choices are per fold-row from the split that held its group out
    res["draws"], res["means"] = {}, {}
    for scheme in ("lofo", "loco", "strict"):
        res["draws"][scheme], res["means"][scheme] = {}, {}
        for fo in FOLDS:
            m, d = fold_draws(D, fo, choices[scheme])
            res["means"][scheme][fo], res["draws"][scheme][fo] = m, d
            print(f"bootstrap {scheme} {fo}: {len(d)} series", flush=True)
    # reference columns and oracles on all fold-rows (no selector needed), used for the oracle table
    res["ref_means"], res["ref_draws"] = {}, {}
    for fo in FOLDS:
        m, d = fold_draws(D, fo, baseline_choices(D))
        res["ref_means"][fo], res["ref_draws"][fo] = m, d
    # choice rates and confusion on y (A better) per fold-row for the LOFO choices
    res["choice_rate"] = {s: {k: {n: float(v.mean()) for n, v in c.items()} for k, c in choices[s].items()} for s in choices}
    res["y_rate"] = {}
    res["confusion"] = {}
    for k in choices["lofo"]:
        y, w = selector.target(D.cd[k][0], D.cd[k][1])
        res["y_rate"][k] = float((y * w).sum() / max(w.sum(), 1))
        res["confusion"][k] = {n: {"acc": float((((c.astype(float)) == y) * w).sum() / max(w.sum(), 1))} for n, c in choices["lofo"][k].items()}
    # cue AUC for y: pooled per fold, mean of within-row AUCs, pooled within a group
    auc = {}
    for scope in FOLDS + ["all"]:
        keys = [(f, r) for f in FOLDS for r in D.rows if scope in (f, "all")]
        pooled, within, bygroup = {}, {}, {}
        yy, ww = [], []
        for k in keys:
            y, w = selector.target(D.cd[k][0], D.cd[k][1])
            yy.append(y)
            ww.append(w)
        y, w = np.concatenate(yy), np.concatenate(ww)
        for c in CUES:
            x = np.concatenate([D.X[k][:, IDX[c]] for k in keys])
            pooled[c] = selector.auc(x, y, w)
            wr = []
            for k, yk, wk in zip(keys, yy, ww):
                a = selector.auc(D.X[k][:, IDX[c]], yk, wk)
                if not np.isnan(a) and (yk[wk > 0] == 1).sum() >= 30 and (yk[wk > 0] == 0).sum() >= 30:
                    wr.append(a)
            within[c] = (float(np.mean(wr)), len(wr)) if wr else (float("nan"), 0)
            for g in GROUPS + ["clean"]:
                sel = [i for i, k in enumerate(keys) if group_of(k[1]) == g]
                xs = np.concatenate([D.X[keys[i]][:, IDX[c]] for i in sel])
                bygroup.setdefault(g, {})[c] = selector.auc(xs, np.concatenate([yy[i] for i in sel]), np.concatenate([ww[i] for i in sel]))
        auc[scope] = {"pooled": pooled, "within_row": within, "by_group": bygroup}
    res["auc"] = auc
    # final selectors fitted on all three folds, all rows (for the real-world check): models only
    allk = [(f, r) for f in FOLDS for r in D.rows]
    final = {n: Fitted(n, D, allk) for n in SELECTORS}
    res["final_info"] = {n: f.info for n, f in final.items()}
    with open(OUT / "final_selectors.pkl", "wb") as fh:
        pickle.dump({n: {"cols": f.cols, "kind": f.kind, "pre": f.pre, "m": f.m, "info": f.info} for n, f in final.items()}, fh)
    with open(OUT / "analysis.pkl", "wb") as fh:
        pickle.dump(res, fh)
    # decision files (design 3.8): the LOFO choice bit per (fold, row, trace-pooled frame) keyed by the radar timestamp
    z = np.load(OUT / "cue_table.npz")
    np.savez(OUT / "decisions_lofo.npz", **{f"{k[0]}/{k[1]}/{n}": c.astype(np.uint8) for k, d in choices["lofo"].items() for n, c in d.items()},
             **{f"{k[0]}/{k[1]}/ts": z[f"{k[0]}/{k[1]}/ts"] for k in choices["lofo"]})
    print(f"analysis done in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
