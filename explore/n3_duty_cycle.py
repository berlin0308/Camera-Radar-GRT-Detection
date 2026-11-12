"""Explore N3 (EXPLORATORY): the duty-cycle curve of a camera-triggered radar path.

Pre-registration: docs/results/explore-n3-duty-cycle.md, section 1 (committed before any policy score). CPU only, stored records only, development
folds only. Policy: use the raw path (C+R-GRT) on a frame when the image's mean grey level is below a threshold, else the on-chip path (C+R-CFAR).

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4 nice -n 19 python explore/n3_duty_cycle.py run      # prints markdown, writes report.json and the figure

Reads: $IQ1M_DATA/scoreboard_v4/records/test (Track A per-frame records), $IQ1M_DATA/explore/classical-learned (Explore A's cue table, C-lite records),
$IQ1M_DATA/realworld_v4 (real-capture records and cues), $CAPSTONE_ROOT/data/results/realworld_v4/segments/captures (window labels).
Writes: $IQ1M_DATA/explore/n3-duty-cycle/report.json and docs/results/explore-n3-duty-cycle.png. Nothing else.
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
import numpy as np  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from iq1m_paths import DATA, ROOT  # noqa: E402
from scripts.protocol_v3_report import blocks, boot_means, resample_weights  # noqa: E402

FOLD_TRACES = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}
FINAL = ("bike/edgewood", "outdoor/shadyside.west")
FAMILIES = ("night", "rain", "snow", "smoke", "mud")
ROWS = ["clean"] + [f"{f}_s{i}" for f in FAMILIES for i in range(1, 5)]
PCT, PCT_SENS = 1.0, (0.1, 5.0)             # registered threshold percentile of clean brightness, and its sensitivities
P_NIGHT, P_NIGHT_SENS = 0.25, (0.10, 0.50)
HOLD_S = 2.0
L_CHIP_MS, L_RAW_MS = 29.8, 30.6 + 14.9     # docs/v4-amend-progress.md
BR_CHIP, BR_RAW = 0.92, 126.0               # Mbit/s
V4 = DATA / "scoreboard_v4"
EXA = DATA / "explore/classical-learned"
RW = DATA / "realworld_v4"
OUT = DATA / "explore/n3-duty-cycle"
CUE_B, CUE_C = 8, 9                          # cam_bright, cam_contrast in Explore A's cue order


def refuse_final(trace: str) -> str:
    if any(trace.startswith(f) for f in FINAL):
        raise ValueError(f"final-fold trace {trace} must not be read")
    return trace


def rec_name(row: str, trace: str) -> str:
    radar = "clean" if row.startswith("night") or row == "clean" else row
    return f"c-{row}__r-{radar}__{trace.replace('/', '_')}.npz"


def read_rec(root: Path, split: str, fold: str, col: str, op: str, name: str, field: str) -> dict:
    z = np.load(root / "records" / split / fold / "s0" / f"{col}_CR__{op}" / name, allow_pickle=True)
    cols = [str(c) for c in z["columns"]]
    return {"v": z["rec"][:, cols.index(field)].astype(np.float64), "row": z["row"], "ts": z["ts"]}


def load_fold(fold: str, cues) -> dict:
    """Per row: Chamfer and F@0.5 of both columns and the two image cues, on the fold's test frames (traces concatenated in FOLD_TRACES order)."""
    out = {"ts": {}, "rows": {}}
    for row in ROWS:
        parts = {k: [] for k in ("cd_g", "cd_c", "f_g", "f_c")}
        rr, tt = [], []
        for t in FOLD_TRACES[fold]:
            refuse_final(t)
            n = rec_name(row, t)
            g, c = read_rec(V4, "test", fold, "sbev_grt", "cdmin", n, "chamfer_m"), read_rec(V4, "test", fold, "sbev_cfar", "cdmin", n, "chamfer_m")
            fg, fc = read_rec(V4, "test", fold, "sbev_grt", "fmax", n, "f05"), read_rec(V4, "test", fold, "sbev_cfar", "fmax", n, "f05")
            for o in (c, fg, fc):
                assert np.array_equal(o["row"], g["row"]) and np.allclose(o["ts"], g["ts"]), f"{fold} {row} {t}: records differ in rows"
            for k, o in zip(parts, (g, c, fg, fc)):
                parts[k].append(o["v"])
            rr.append(g["row"]), tt.append(g["ts"])
            if row == "clean":
                out["ts"][t] = g["ts"]
        X, xr, xt = cues[f"{fold}/{row}"], cues[f"{fold}/{row}/rows"], cues[f"{fold}/{row}/ts"]
        assert np.array_equal(xr, np.concatenate(rr)) and np.allclose(xt, np.concatenate(tt)), f"{fold} {row}: cue table and records differ in rows"
        out["rows"][row] = {**{k: np.concatenate(v) for k, v in parts.items()}, "bright": X[:, CUE_B].astype(np.float64), "contrast": X[:, CUE_C].astype(np.float64)}
    out["bid"], out["nb"] = blocks(out["ts"])
    out["W"] = resample_weights(out["nb"], 0)
    out["trace_len"] = [len(v) for v in out["ts"].values()]
    return out


def populations(p: float = P_NIGHT) -> dict:
    night = [f"night_s{i}" for i in range(1, 5)]
    smoke = [f"smoke_s{i}" for i in range(1, 5)]
    return {"P-DN": {"clean": 1 - p, **{r: p / 4 for r in night}},
            "P-CAM": {r: 1 / 9 for r in ["clean"] + night + smoke},
            "P-ALL": {r: 1 / len(ROWS) for r in ROWS}}


def ci(x) -> list:
    return [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]


def frame_oracle(F: dict, w: dict, duty: float, a: str, b: str, sign: float) -> dict:
    """Per row, the selection that sends the `duty` share (by weight) of (frame, row) pairs with the largest gain to the raw path. sign = +1 for Chamfer."""
    n = len(F["bid"])
    gain = np.concatenate([sign * (F["rows"][r][b] - F["rows"][r][a]) for r in w])
    wt = np.concatenate([np.full(n, w[r] / n) for r in w])
    order = np.argsort(-gain, kind="stable")
    take = np.zeros(len(gain), bool)
    take[order[np.cumsum(wt[order]) <= duty + 1e-12]] = True
    return {r: take[i * n:(i + 1) * n] for i, r in enumerate(w)}


def evaluate(F: dict, w: dict, sel: dict, metric: str = "cd") -> dict:
    """Statistics of a selection (row -> bool [n], True = raw path) on a population (row -> weight), with the block bootstrap."""
    a, b = f"{metric}_g", f"{metric}_c"
    sign = 1.0 if metric == "cd" else -1.0          # Chamfer: lower is better; F: higher is better
    rows = list(w)
    series = []
    for r in rows:
        g, c = F["rows"][r][a], F["rows"][r][b]
        series += [g, c, np.where(sel[r], g, c), sel[r].astype(np.float64)]
    S = np.stack(series)
    wv = np.array([w[r] for r in rows])

    def reduce(M):                                  # M [..., 4 * rows] -> y_G, y_C, y, d
        M = M.reshape(*M.shape[:-1], len(rows), 4)
        return [(M[..., k] * wv).sum(-1) for k in range(4)]

    yg, yc, y, d = reduce(S.mean(1))
    bg, bc, by, bd = reduce(boot_means(S, F["bid"], F["W"]))
    orc = frame_oracle(F, w, float(d), a, b, sign)
    So = np.stack([np.where(orc[r], F["rows"][r][a], F["rows"][r][b]) for r in rows])
    yo = float((So.mean(1) * wv).sum())
    bo = (boot_means(So, F["bid"], F["W"]) * wv).sum(-1)
    rand, brand = (1 - d) * yc + d * yg, (1 - bd) * bc + bd * bg
    G, bG = sign * (rand - y), sign * (brand - by)
    adv, badv = sign * (yc - yg), sign * (bc - bg)
    out = {"duty": float(d), "duty_ci": ci(bd), "y": float(y), "y_ci": ci(by), "y_chip": float(yc), "y_raw": float(yg), "y_rand": float(rand), "y_oracle": yo,
           "G": float(G), "G_ci": ci(bG), "adv": float(adv), "adv_ci": ci(badv),
           "oracle_share": float(G / (sign * (rand - yo))) if abs(rand - yo) > 1e-9 else None}
    out["_bG"], out["_by"], out["_bd"] = bG, by, bd
    if out["adv_ci"][0] > 0:
        out["R"], out["R_ci"] = float(sign * (yc - y) / adv), ci(sign * (bc - by) / np.where(badv > 1e-9, badv, np.nan))
    return out


def curve(F: dict, w: dict, npts: int = 201) -> dict:
    rows = list(w)
    allb = np.concatenate([F["rows"][r]["bright"] for r in rows])
    taus = np.unique(np.concatenate([[allb.min() - 1], np.quantile(allb, np.linspace(0, 1, npts)), [allb.max() + 1]]))
    d, y = [], []
    for tau in taus:
        dd = yy = 0.0
        for r in rows:
            s = F["rows"][r]["bright"] < tau
            dd += w[r] * s.mean()
            yy += w[r] * np.where(s, F["rows"][r]["cd_g"], F["rows"][r]["cd_c"]).mean()
        d.append(dd), y.append(yy)
    od = np.linspace(0, 1, 51)
    oy = []
    for dd in od:
        o = frame_oracle(F, w, float(dd), "cd_g", "cd_c", 1.0)
        oy.append(sum(w[r] * np.where(o[r], F["rows"][r]["cd_g"], F["rows"][r]["cd_c"]).mean() for r in rows))
    gain = {r: float((F["rows"][r]["cd_c"] - F["rows"][r]["cd_g"]).mean()) for r in rows}     # row oracle: rows by mean gain per frame
    rd, ry, cur_d = [0.0], [sum(w[r] * F["rows"][r]["cd_c"].mean() for r in rows)], 0.0
    for r in sorted(rows, key=lambda r: -gain[r]):
        cur_d += w[r]
        rd.append(cur_d), ry.append(ry[-1] - w[r] * gain[r])
    return {"tau": [float(t) for t in taus], "d": d, "y": y, "oracle_d": od.tolist(), "oracle_y": oy, "row_d": rd, "row_y": ry}


def hold(sel: np.ndarray, ts: np.ndarray, lens: list, hold_s: float = HOLD_S) -> np.ndarray:
    """Once triggered, the raw path stays on for hold_s: frame i is on when any trigger fell in (t_i - hold_s, t_i], within its trace."""
    out, o = np.zeros_like(sel), 0
    for n in lens:
        s, t = sel[o:o + n], ts[o:o + n]
        last = np.where(s, t, -np.inf)
        out[o:o + n] = (t - np.maximum.accumulate(last)) < hold_s
        o += n
    return out


def switching(sel: np.ndarray, ts: np.ndarray, lens: list) -> dict:
    changes, minutes, runs, o = 0, 0.0, [], 0
    for n in lens:
        s, t = sel[o:o + n], ts[o:o + n]
        changes += int(np.count_nonzero(s[1:] != s[:-1]))
        minutes += (t[-1] - t[0]) / 60.0
        edges = np.flatnonzero(np.diff(np.concatenate([[0], s.astype(int), [0]])))
        runs += list(edges[1::2] - edges[::2])
        o += n
    return {"changes_per_min": changes / minutes, "on_share": float(sel.mean()), "median_run_frames": float(np.median(runs)) if runs else None, "runs": len(runs)}


def auc_lower(x_pos: np.ndarray, x_neg: np.ndarray) -> float:
    """P(a positive is darker than a negative), ties half."""
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([x_pos, x_neg]))
    u = r[:len(x_pos)].sum() - len(x_pos) * (len(x_pos) + 1) / 2
    return float(1 - u / (len(x_pos) * len(x_neg)))


def realworld(tau: float) -> dict:
    from realworld.v4_score import primary_mask
    cfg = yaml.safe_load(open(REPO / "configs/realworld_v4.yaml"))
    cues = pickle.load(open(RW / "explore/classical-learned/realworld_cues.pkl", "rb"))
    seg_dir = ROOT / "data/results/realworld_v4/segments/captures"
    by = {}
    for cap, cond in cfg["captures"].items():
        n = f"c-clean__r-clean__realworld_{cap}.npz"
        g = read_rec(RW / "scoreboard_v4", "realworld", "fifth", "sbev_grt", "cdmin", n, "chamfer_m")
        c = read_rec(RW / "scoreboard_v4", "realworld", "fifth", "sbev_cfar", "cdmin", n, "chamfer_m")
        assert np.array_equal(g["row"], c["row"])
        q = cues[cap]
        idx = {int(r): i for i, r in enumerate(q["rows"])}
        assert all(int(r) in idx for r in g["row"]), f"{cap}: record rows missing from the cue file"
        b = q["X"][[idx[int(r)] for r in g["row"]], CUE_B].astype(np.float64)
        keep = primary_mask(g["ts"], json.load(open(seg_dir / f"{cap}.json")), "primary")
        e = by.setdefault(cond, {"g": [], "c": [], "b": [], "ts": {}})
        e["g"].append(g["v"][keep]), e["c"].append(c["v"][keep]), e["b"].append(b[keep])
        if keep.any():
            e["ts"][cap] = g["ts"][keep]
    out = {}
    for cond, e in by.items():
        g, c, b = (np.concatenate(e[k]) for k in ("g", "c", "b"))
        bid, nb = blocks(e["ts"])
        W = resample_weights(nb, 0)
        s = b < tau
        m = boot_means(np.stack([g, c, np.where(s, g, c), s.astype(float)]), bid, W)
        out[cond] = {"frames": len(g), "blocks": int(nb), "bright_p5_p50_p95": [float(v) for v in np.percentile(b, [5, 50, 95])], "trigger_share": float(s.mean()),
                     "y_raw": float(g.mean()), "y_chip": float(c.mean()), "y": float(np.where(s, g, c).mean()), "y_ci": ci(m[:, 2]),
                     "y_minus_best_fixed": float(np.where(s, g, c).mean() - min(g.mean(), c.mean())), "_b": b}
    out["auc_night_vs_day"] = auc_lower(out["night"]["_b"], out["day"]["_b"])
    out["auc_dusk_vs_day"] = auc_lower(out["dusk"]["_b"], out["day"]["_b"])
    for cond in ("day", "dusk", "night"):
        out[cond].pop("_b")
    return out


def run() -> None:
    cues = np.load(EXA / "cue_table.npz")
    folds = {f: load_fold(f, cues) for f in FOLD_TRACES}
    clean_b = {f: folds[f]["rows"]["clean"]["bright"] for f in folds}
    clean_c = {f: folds[f]["rows"]["clean"]["contrast"] for f in folds}

    def tau_for(fold, pct, src=clean_b):
        return float(np.percentile(np.concatenate([v for f, v in src.items() if f != fold]), pct))

    rep = {"tau": {f: tau_for(f, PCT) for f in folds}, "tau_real": tau_for(None, PCT), "folds": {}, "frames": {f: len(folds[f]["bid"]) for f in folds},
           "blocks": {f: int(folds[f]["nb"]) for f in folds}}
    rep["bright_by_row"] = {f: {r: [float(v) for v in np.percentile(folds[f]["rows"][r]["bright"], [5, 50, 95])] for r in ROWS} for f in folds}
    rep["trigger_by_row"] = {f: {r: float((folds[f]["rows"][r]["bright"] < rep["tau"][f]).mean()) for r in ROWS} for f in folds}
    for f, F in folds.items():
        tau = rep["tau"][f]
        ts = np.concatenate(list(F["ts"].values()))
        sel = {r: F["rows"][r]["bright"] < tau for r in ROWS}
        tb, tc = tau_for(f, PCT), tau_for(f, PCT, clean_c)
        sel2 = {r: (F["rows"][r]["bright"] < tb) | (F["rows"][r]["contrast"] < tc) for r in ROWS}
        e = {"tau": tau, "tau_contrast": tc, "pop": {}, "curve": {}}
        for name, w in populations().items():
            e["pop"][name] = {"cd": evaluate(F, w, sel), "f05": evaluate(F, w, sel, "f"), "two_cue_cd": evaluate(F, w, sel2), "two_cue_f05": evaluate(F, w, sel2, "f"),
                              "hold_cd": evaluate(F, w, {r: hold(sel[r], ts, F["trace_len"]) for r in ROWS})}
            e["curve"][name] = curve(F, w)
        e["sens_pct"] = {str(p): evaluate(F, populations()["P-DN"], {r: F["rows"][r]["bright"] < tau_for(f, p) for r in ROWS}) for p in PCT_SENS}
        e["sens_pnight"] = {str(p): evaluate(F, populations(p)["P-DN"], sel) for p in P_NIGHT_SENS}
        e["switching"] = {r: switching(sel[r], ts, F["trace_len"]) for r in ["clean"] + [f"night_s{i}" for i in range(1, 5)]}
        rep["folds"][f] = e
    # fold mean (Track A's rule): the mean of the three folds' statistics; interval = percentiles of the mean of the folds' draws, folds resampled independently
    rep["fold_mean"] = {}
    for name in populations():
        for key in ("cd", "f05", "two_cue_cd"):
            ss = [rep["folds"][f]["pop"][name][key] for f in folds]
            rep["fold_mean"][f"{name}/{key}"] = {k: float(np.mean([s[k] for s in ss])) for k in ("duty", "y", "y_chip", "y_raw", "y_rand", "y_oracle", "G")}
            rep["fold_mean"][f"{name}/{key}"]["G_ci"] = ci(np.mean([s["_bG"] for s in ss], axis=0))
    for f in folds:                                  # the draws are not stored
        for e in rep["folds"][f]["pop"].values():
            for s in e.values():
                for k in ("_bG", "_by", "_bd"):
                    s.pop(k, None)
        for kind in ("sens_pct", "sens_pnight"):
            for s in rep["folds"][f][kind].values():
                for k in ("_bG", "_by", "_bd"):
                    s.pop(k, None)
    rep["realworld"] = realworld(rep["tau_real"])
    # C-lite, fifth: both radars on every frame (duty 1)
    cl = {}
    for name, w in populations().items():
        cl[name] = float(sum(w[r] * read_rec(EXA / "clite/v4", "test", "fifth", "clite", "cdmin", rec_name(r, "outdoor/fifth"), "chamfer_m")["v"].mean() for r in w))
    rep["clite_fifth"] = cl
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)
    figure(rep)
    markdown(rep)


def figure(rep: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 3, figsize=(13, 10.5), sharex=True)
    for i, f in enumerate(rep["folds"]):
        for j, name in enumerate(("P-DN", "P-CAM", "P-ALL")):
            a, c, s = ax[i, j], rep["folds"][f]["curve"][name], rep["folds"][f]["pop"][name]["cd"]
            a.plot([0, 1], [c["y"][0], c["y"][-1]], color="0.6", ls="--", lw=1, label="random duty cycling")
            a.plot(c["oracle_d"], c["oracle_y"], color="0.3", ls=":", lw=1.2, label="frame oracle")
            a.plot(c["row_d"], c["row_y"], color="tab:green", lw=1, marker=".", ms=4, label="row oracle")
            a.plot(c["d"], c["y"], color="tab:blue", lw=1.8, label="brightness trigger")
            a.plot([s["duty"]], [s["y"]], "o", color="tab:red", ms=7, label="registered threshold")
            a.set_title(f"{f}, {name}", fontsize=10)
            a.grid(alpha=0.3)
            if i == 2:
                a.set_xlabel("share of frames on the raw path (duty)")
            if j == 0:
                a.set_ylabel("mean Chamfer (m)")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("Explore N3 (EXPLORATORY): error against the share of frames on the raw-I/Q path; simulated conditions, development folds", fontsize=11)
    fig.tight_layout()
    fig.savefig(REPO / "docs/results/explore-n3-duty-cycle.png", dpi=110)


def _iv(v, c, nd=3):
    return f"{v:+.{nd}f} [{c[0]:+.{nd}f}, {c[1]:+.{nd}f}]"


def markdown(rep: dict) -> None:
    P = print
    P("tau*:", {f: round(v, 1) for f, v in rep["tau"].items()}, "real:", round(rep["tau_real"], 1), "frames", rep["frames"], "blocks", rep["blocks"])
    P("\n### brightness by row (p5 / p50 / p95) and trigger share at tau*\n")
    P("| row | " + " | ".join(rep["folds"]) + " |\n|---|" + "---|" * len(rep["folds"]))
    for r in ROWS:
        P(f"| {r} | " + " | ".join("{:.0f} / {:.0f} / {:.0f}; {:.3f}".format(*rep["bright_by_row"][f][r], rep["trigger_by_row"][f][r]) for f in rep["folds"]) + " |")
    for key, title in (("cd", "Chamfer, brightness trigger"), ("f05", "F@0.5, brightness trigger"), ("two_cue_cd", "Chamfer, two-cue trigger"), ("hold_cd", "Chamfer, brightness trigger with 2 s hold")):
        P(f"\n### {title}\n")
        P("| population | fold | duty | always on-chip | always raw | policy | random at equal duty | frame oracle | G [95 % CI] | R [95 % CI] | share of oracle gain |")
        P("|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|")
        for name in ("P-DN", "P-CAM", "P-ALL"):
            for f in rep["folds"]:
                s = rep["folds"][f]["pop"][name][key]
                R = "{:.2f} [{:.2f}, {:.2f}]".format(s["R"], *s["R_ci"]) if "R" in s else "n/a (no raw-path advantage)"
                osh = "n/a" if s["oracle_share"] is None else f"{s['oracle_share']:.2f}"
                P(f"| {name} | {f} | {s['duty']:.3f} | {s['y_chip']:.3f} | {s['y_raw']:.3f} | {s['y']:.3f} | {s['y_rand']:.3f} | {s['y_oracle']:.3f} | {_iv(s['G'], s['G_ci'])} | {R} | {osh} |")
    P("\n### fold mean\n")
    for k, s in rep["fold_mean"].items():
        P(f"| {k} | duty {s['duty']:.3f} | chip {s['y_chip']:.3f} | raw {s['y_raw']:.3f} | policy {s['y']:.3f} | random {s['y_rand']:.3f} | oracle {s['y_oracle']:.3f} | G {_iv(s['G'], s['G_ci'])} |")
    P("\n### sensitivities on P-DN (Chamfer)\n")
    P("| setting | fold | duty | policy | G [95 % CI] | R [95 % CI] |\n|---|---|---:|---:|---|---|")
    for kind, lab in (("sens_pct", "threshold percentile"), ("sens_pnight", "night share p")):
        for f in rep["folds"]:
            for k, s in rep["folds"][f][kind].items():
                R = "{:.2f} [{:.2f}, {:.2f}]".format(s["R"], *s["R_ci"]) if "R" in s else "n/a"
                P(f"| {lab} {k} | {f} | {s['duty']:.3f} | {s['y']:.3f} | {_iv(s['G'], s['G_ci'])} | {R} |")
    P("\n### switching at tau*\n")
    P("| fold | row | on share | changes per minute | median on-run (frames) | runs |\n|---|---|---:|---:|---:|---:|")
    for f in rep["folds"]:
        for r, s in rep["folds"][f]["switching"].items():
            P(f"| {f} | {r} | {s['on_share']:.3f} | {s['changes_per_min']:.2f} | {s['median_run_frames']} | {s['runs']} |")
    P("\n### real captures (primary windows), tau =", round(rep["tau_real"], 1), "\n")
    rw = rep["realworld"]
    P("AUC night vs day:", round(rw["auc_night_vs_day"], 4), " dusk vs day:", round(rw["auc_dusk_vs_day"], 4))
    P("| condition | frames / blocks | brightness p5 / p50 / p95 | trigger share | always on-chip | always raw | policy [95 % CI] | policy minus best fixed |\n|---|---|---|---:|---:|---:|---|---:|")
    for c in ("day", "dusk", "night"):
        s = rw[c]
        P("| {} | {} / {} | {:.0f} / {:.0f} / {:.0f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} [{:.3f}, {:.3f}] | {:+.3f} |".format(
            c, s["frames"], s["blocks"], *s["bright_p5_p50_p95"], s["trigger_share"], s["y_chip"], s["y_raw"], s["y"], *s["y_ci"], s["y_minus_best_fixed"]))
    P("\nC-lite fifth (duty 1):", {k: round(v, 3) for k, v in rep["clite_fifth"].items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.parse_args()
    run()
