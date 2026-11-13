"""Figures of the Protocol v4 catch-up deck (for Po-Lin). CPU only; no model is run and no final-fold trace is read.

Table figures parse the merged result docs through docparse.py (docs/v4-trackA-results.md, docs/results/*). The few numbers that live only on
Notion explore pages or in data_s4 reports are typed below in NOTION / DATA_S4 with their source page, and the deck cites it.

  envs/grt/bin/python presentation/v4-catchup/make_figs.py --font-dir <Fira Sans ttf folder> [--only c2 spread ...]
Writes presentation/v4-catchup/figs/*.png (1:1 with the slides) and figs/numbers.json (every parsed value drawn).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import docparse as D  # noqa: E402
from eval import style as ST  # noqa: E402

OUT = HERE / "figs"
INK, MUT, GRID = ST.INK["light"], ST.MUTED["light"], ST.GRID["light"]
TP, FPC, GOOD, UNRES = ST.TP["light"], ST.FP["light"], ST.GOOD["light"], ST.UNRESOLVED["light"]
SEVC = ST.SEVERITY["light"]
COND = ST.CONDITION["light"]
RC, CC, MC = ST.SENSORS["R"], ST.SENSORS["C"], ST.SENSORS["R+C"]
NUM = {}

# Typed from Notion pages (cited on the slides). Page ids in the comments.
NOTION = {
    # 414503add8a681e29af4fca34c87fdd3: radar-only GRT - CFAR5, before -> after the normaliser (m)
    "rain_norm": {"rain_s3": {"fifth": (0.20, -0.18), "central": (-0.087, -0.089), "ptbreeze": (1.408, -0.372)},
                  "rain_s4": {"fifth": (0.85, 0.13), "central": (0.243, 0.088), "ptbreeze": (2.441, 0.236)}},
    # 413503add8a6817d8a85e4d885974e68: selector v2, mCE vs C+R-CFAR = 1
    "selector": {"C+R-GRT": (0.872, 1.010, 0.904), "selector": (0.858, 0.812, 0.800), "radar rule only": (0.837, 0.829, 0.823),
                 "camera rule only": (0.925, 1.075, 0.876), "per-row oracle": (0.771, 0.785, 0.729)},
    # 413503add8a681838e0ada7e85c3e3ff: pedestrian TPR at 1 % FPR, probes trained on fifth, tested on central + ptbreeze
    "probe": [("position prior", 0.020, None), ("occupancy, max cell", 0.179, (0.150, 0.210)), ("occupancy, MLP", 0.225, (0.191, 0.254)),
              ("decoder token, linear", 0.473, (0.434, 0.511)), ("token part the occupancy cannot see", 0.458, (0.419, 0.498)),
              ("decoder token, MLP", 0.438, (0.391, 0.467))],
}
# docs/v4-amend-progress.md section 4 (merged, PR #22): median / p95 ms per frame
LAT = [("Camera only (C)", 30.4, 34.4, "gpu"), ("C+R-GRT / C+R-RA", 30.6, 34.7, "gpu"), ("C+R-CFAR", 29.8, 32.3, "gpu"),
       ("GRT occ2d-small (raw I/Q to map)", 14.9, 15.5, "gpu"), ("CFAR-CASO detections, one CPU core", 652.6, 676.6, "cpu"),
       ("Range-azimuth FFT map, one CPU core", 262.3, 275.1, "cpu")]


def setup(font_dir):
    for f in ("fira_1.ttf", "fira_bold.ttf"):
        p = Path(font_dir) / f
        if p.exists():
            font_manager.fontManager.addfont(str(p))
    ST.apply("light")
    plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "axes.edgecolor": MUT, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.facecolor": "white"})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ---------------------------------------------------------------- Test 1: which C2 rows fail
def fig_c2():
    c2 = D.c2_rows()
    fig, ax = plt.subplots(figsize=(17.0, 4.3))
    rows = D.ROWS21
    for i, f in enumerate(D.FOLDS):
        for j, r in enumerate(rows):
            ok, tol, *_ = c2[f][r]
            if ok:
                fc, mk, tc = "#E3EFF1", "✓", GOOD
            elif tol:
                fc, mk, tc = "#E4E6E8", "?", MUT
            else:
                fc, mk, tc = "#FBE3D3", "×", ST.FP_TEXT["light"]
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=fc, edgecolor="white", lw=3))
            ax.text(j, i, mk, ha="center", va="center", fontsize=24, fontweight="bold", color=tc)
    ax.set_xlim(-0.5, len(rows) - 0.5), ax.set_ylim(2.5, -0.5)
    ax.set_clip_on(False)
    ax.set_yticks(range(3))
    cnt = {f: (sum(v[0] for v in c2[f].values()), sum(v[1] for v in c2[f].values())) for f in D.FOLDS}
    ax.set_yticklabels([f"{f}\n{cnt[f][0]} / 21" for f in D.FOLDS], fontsize=17)
    labels = ["clean"] + [f"S{k}" for _ in D.CONDS for k in range(1, 5)]
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labels, fontsize=15)
    ax.xaxis.tick_top()
    for k, c in enumerate(D.CONDS):
        ax.text(1 + 4 * k + 1.5, -1.25, c, ha="center", va="center", fontsize=19, fontweight="bold", color=COND[c])
    ax.set_xticks(np.arange(-0.5, 21, 1), minor=True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    h = [Patch(color="#E3EFF1", label="✓ C+R-GRT no worse than the best single sensor"),
         Patch(color="#FBE3D3", label="× worse, CI of the difference excludes 0"),
         Patch(color="#E4E6E8", label="? worse on the mean, CI includes 0")]
    fig.legend(handles=h, ncol=3, loc="lower center", frameon=False, fontsize=15, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.1, right=0.995, top=0.8, bottom=0.2)
    NUM["c2"] = {f: {"no_worse": cnt[f][0], "ci_tolerant": cnt[f][1]} for f in D.FOLDS}
    assert cnt == {"fifth": (12, 14), "central": (13, 14), "ptbreeze": (9, 10)}, cnt  # equals the doc's verdict row
    save(fig, "c2grid")


# ---------------------------------------------------------------- Test 3: per-fold spread of the paired difference
def fig_spread():
    pc = D.paired_cd()
    fig, axs = plt.subplots(1, 2, figsize=(15.0, 5.4), sharey=True)
    fc = {"fifth": "#7F8E9C", "central": "#A9B4BF", "ptbreeze": "#223040"}
    for ax, s in zip(axs, ("s2", "s4")):
        for i, c in enumerate(D.CONDS):
            r = pc[f"{c}_{s}"]
            for k, f in enumerate(D.FOLDS):
                v, lo, hi, ex = r[f]
                y = i + (k - 1) * 0.2
                ax.plot([lo, hi], [y, y], color=fc[f], lw=3, solid_capstyle="butt")
                ax.plot(v, y, "o", ms=9, color=fc[f] if ex else "white", mec=fc[f], mew=2.2)
            v, lo, hi, ex = r["mean"]
            ax.plot(v, i, "D", ms=12, color=MC, mec="white", mew=1.5, zorder=4)
        ax.axvline(0, color=INK, lw=1.4)
        ax.set_yticks(range(5))
        ax.set_yticklabels([c.capitalize() for c in D.CONDS], fontsize=17)
        ax.set_ylim(4.6, -0.6)
        ax.set_title(f"Severity {s.upper()}", fontsize=19, loc="left")
        ax.set_xlabel("C+R-GRT − C+R-CFAR, Chamfer (m)", fontsize=16)
        ax.tick_params(labelsize=15)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
    axs[0].annotate("GRT better ←", (0, -0.55), xytext=(-0.05, -0.55), fontsize=14, color=GOOD, ha="right", va="center")
    axs[0].annotate("→ CFAR better", (0, -0.55), xytext=(0.05, -0.55), fontsize=14, color=ST.FP_TEXT["light"], ha="left", va="center")
    h = [Line2D([], [], marker="o", ls="", color=fc[f], ms=10, label=f) for f in D.FOLDS]
    h += [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=10, mew=2, label="hollow: fold CI includes 0"),
          Line2D([], [], marker="D", ls="", color=MC, ms=11, label="mean of the three folds")]
    fig.legend(handles=h, ncol=5, loc="lower center", frameon=False, fontsize=15, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.2, wspace=0.08)
    NUM["spread"] = {f"{c}_{s}": {k: list(pc[f"{c}_{s}"][k]) for k in D.FOLDS + ("mean",)} for c in D.CONDS for s in ("s2", "s4")}
    save(fig, "spread")


# ---------------------------------------------------------------- Test 4: MetaBEV trade-off
def fig_metabev():
    mt = D.mean_table()
    rows = [("clean", "clean"), ("camera_absent", "camera absent"), ("radar_absent", "radar absent")]
    cols = [("C+R-GRT", "Camera + radar, GRT input", MC, "-", True, None), ("C+R-CFAR", "Camera + radar, CFAR input", MC, (0, (5, 2)), False, None),
            ("MetaBEV", "GRT input, MetaBEV training (secondary)", MC, "-", False, "//")]
    fig, ax = plt.subplots(figsize=(10.0, 5.4))
    w = 0.26
    NUM["metabev"] = {}
    for k, (key, lab, col, ls, filled, hatch) in enumerate(cols):
        xs, ys, lo, hi = [], [], [], []
        for i, (rk, _) in enumerate(rows):
            v = mt[rk][key]
            xs.append(i + (k - 1) * w), ys.append(v[0]), lo.append(v[0] - v[1]), hi.append(v[2] - v[0])
            NUM["metabev"][f"{rk}/{key}"] = list(v)
        ax.bar(xs, ys, width=w * 0.92, color=col if filled else "white", edgecolor=col, linewidth=2.2, linestyle=ls, hatch=hatch,
               yerr=[lo, hi], error_kw=dict(ecolor=INK, lw=1.4, capsize=4), label=lab, zorder=3)
        for x, y, h_ in zip(xs, ys, hi):
            ax.text(x, y + h_ + 0.05, f"{y:.2f}", ha="center", fontsize=14, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels([r[1] for r in rows], fontsize=17)
    ax.set_ylabel("Chamfer, metres (mean of 3 folds)", fontsize=16)
    ax.tick_params(axis="y", labelsize=14)
    ax.grid(axis="y", color=GRID), ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="lower center", frameon=False, fontsize=13, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.97, bottom=0.2)
    save(fig, "metabev")


# ---------------------------------------------------------------- Test 6: rain normaliser (EXPLORATORY)
def fig_rain():
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.6), sharey=True)
    for ax, s in zip(axs, ("rain_s3", "rain_s4")):
        for i, f in enumerate(D.FOLDS):
            a, b = NOTION["rain_norm"][s][f]
            ax.annotate("", xy=(i, b), xytext=(i, a), arrowprops=dict(arrowstyle="-|>", color=RC, lw=3))
            ax.plot(i, a, "o", color="white", mec=RC, mew=2.4, ms=11)
            ax.plot(i, b, "o", color=RC, ms=11)
            ax.text(i + 0.12, a, f"{a:+.2f}", va="center", fontsize=14, color=MUT)
            ax.text(i + 0.12, b, f"{b:+.2f}", va="center", fontsize=14, fontweight="bold")
        ax.axhline(0, color=INK, lw=1.4)
        ax.set_xticks(range(3)), ax.set_xticklabels(D.FOLDS, fontsize=16)
        ax.set_xlim(-0.5, 2.8)
        ax.set_title(s.replace("_", " ").replace("s", "S", 1) if False else s.replace("rain_s", "Rain S"), fontsize=19, loc="left")
        ax.tick_params(axis="y", labelsize=14)
        ax.grid(axis="y", color=GRID), ax.set_axisbelow(True)
    axs[0].set_ylabel("radar-only GRT − CFAR (5 sweeps), m", fontsize=15)
    axs[0].text(-0.45, 1.9, "GRT behind", fontsize=14, color=ST.FP_TEXT["light"], va="center")
    axs[0].text(-0.45, -0.3, "GRT ahead", fontsize=14, color=GOOD, va="center")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=RC, mew=2.4, ms=11, label="before the normaliser"),
                        Line2D([], [], marker="o", ls="", color=RC, ms=11, label="after (form and reference frozen on fifth)")],
               ncol=2, loc="lower center", frameon=False, fontsize=14, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.92, bottom=0.2, wspace=0.06)
    save(fig, "rainnorm")


# ---------------------------------------------------------------- Test 7a: sensor selection
def fig_selector():
    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    mk = {"C+R-GRT": ("o", MC, "white"), "selector": ("D", GOOD, GOOD), "radar rule only": ("s", RC, "white"),
          "camera rule only": ("^", CC, "white"), "per-row oracle": ("*", INK, INK)}
    for k, (name, vals) in enumerate(NOTION["selector"].items()):
        m, c, f = mk[name]
        ax.plot(range(3), vals, m, ms=15 if m != "*" else 20, mfc=f, mec=c, mew=2.4, ls="", label=name)
    ax.axhline(1.0, color=INK, lw=1.4, ls=(0, (4, 3)))
    ax.text(2.4, 1.0, "C+R-CFAR = 1", fontsize=14, va="bottom", ha="right")
    ax.set_xticks(range(3)), ax.set_xticklabels(D.FOLDS, fontsize=17)
    ax.set_xlim(-0.4, 2.45), ax.set_ylim(0.68, 1.12)
    ax.set_ylabel("mCE against C+R-CFAR (lower is better)", fontsize=15)
    ax.tick_params(axis="y", labelsize=14)
    ax.grid(axis="y", color=GRID), ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="lower center", frameon=False, fontsize=14, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.97, bottom=0.24)
    save(fig, "selector")


# ---------------------------------------------------------------- Test 7b: radar representation probes
def fig_probe():
    P = NOTION["probe"]
    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    y = np.arange(len(P))[::-1]
    for yy, (lab, v, ci) in zip(y, P):
        tok = lab.startswith("decoder token") or lab.startswith("token part")
        ax.barh(yy, v, color=RC if tok else "white", edgecolor=RC, linewidth=2.2, height=0.62, zorder=3)
        if ci:
            ax.plot(ci, [yy, yy], color=INK, lw=1.6, zorder=4)
        ax.text(max(v, ci[1] if ci else v) + 0.012, yy, f"{v:.2f}", va="center", fontsize=15, fontweight="bold")
    ax.set_yticks(y), ax.set_yticklabels([p[0] for p in P], fontsize=15)
    ax.set_xlim(0, 0.62)
    ax.set_xlabel("pedestrian TPR at 1 % FPR (higher is better)", fontsize=15)
    ax.tick_params(axis="x", labelsize=14)
    ax.grid(axis="x", color=GRID), ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.36, right=0.99, top=0.97, bottom=0.2)
    save(fig, "probe")


# ---------------------------------------------------------------- Test 8: latency
def fig_latency():
    fig, ax = plt.subplots(figsize=(10.0, 4.4))
    y = np.arange(len(LAT))[::-1]
    for yy, (lab, med, p95, dev) in zip(y, LAT):
        ax.barh(yy, med, color=RC if lab.startswith("GRT") else (MC if lab.startswith("C+R") else (CC if lab.startswith("Camera") else "#8A9099")),
                height=0.62, hatch="//" if dev == "cpu" else None, edgecolor="white", zorder=3)
        ax.plot([med, p95], [yy, yy], color=INK, lw=2, zorder=4)
        ax.text(p95 * 1.08, yy, f"{med:.1f} ms", va="center", fontsize=15, fontweight="bold")
    ax.set_xscale("log"), ax.set_xlim(8, 2500)
    ax.set_yticks(y), ax.set_yticklabels([l[0] for l in LAT], fontsize=14)
    ax.set_xlabel("median ms per frame, batch 1 (line: p95); hatched = one CPU core", fontsize=14)
    ax.tick_params(axis="x", labelsize=13)
    ax.grid(axis="x", color=GRID), ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.37, right=0.97, top=0.97, bottom=0.2)
    save(fig, "latency")


# ---------------------------------------------------------------- Test 10: metric agreement
def fig_agree():
    fc, mc = D.agreement_counts_trackA()
    rp, rs = D.real_pairs(), D.real_pairs("sensitivity")

    def count(pairs):
        c = {}
        for r in pairs:
            k = r[-1].split(" (")[0]
            c[k] = c.get(k, 0) + 1
        return c

    sets = [("Track A fold cells (3 folds × 23 rows)", fc), ("Track A fold means (23 rows)", mc), ("Real world, primary windows", count(rp)),
            ("Real world, sensitivity set", count(rs))]
    cats = [("agree", GOOD, None), ("Chamfer only", "#8A9099", None), ("F only", "#C9CED3", None), ("neither", "white", None), ("disagree", FPC, None)]
    fig, ax = plt.subplots(figsize=(13.0, 4.6))
    for i, (lab, c) in enumerate(sets[::-1]):
        tot = sum(c.values())
        left = 0
        for k, col, _ in cats:
            n = c.get(k, 0)
            if n:
                ax.barh(i, n / tot, left=left, color=col, edgecolor="#8A9099" if col == "white" else "white", linewidth=2, height=0.62)
                if n / tot > 0.045:
                    ax.text(left + n / tot / 2, i, str(n), ha="center", va="center", fontsize=17, fontweight="bold",
                            color="white" if col in (GOOD, "#8A9099", FPC) else INK)
            left += n / tot
        ax.text(1.01, i, f"of {tot}", va="center", fontsize=15, color=MUT)
    ax.set_yticks(range(4)), ax.set_yticklabels([s[0] for s in sets[::-1]], fontsize=16)
    ax.set_xlim(0, 1.09), ax.set_xticks([])
    for s in ("bottom", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    h = [Patch(color=GOOD, label="agree"), Patch(color="#8A9099", label="Chamfer only"), Patch(color="#C9CED3", label="F@0.5 only"),
         Patch(facecolor="white", edgecolor="#8A9099", label="neither"), Patch(color=FPC, label="disagree")]
    fig.legend(handles=h, ncol=5, loc="lower center", frameon=False, fontsize=15, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.3, right=0.99, top=0.97, bottom=0.17)
    NUM["agree"] = {"trackA_fold": fc, "trackA_mean": mc, "real_primary": count(rp), "real_sensitivity": count(rs)}
    assert fc == {"agree": 54, "Chamfer only": 8, "F only": 4, "neither": 3}, fc
    save(fig, "agree")


# ---------------------------------------------------------------- Patterns: who fails decides who wins
def fig_whofails():
    t, p = D.fold_chamfer_f(), D.paired_cd()
    pts = []
    for f in D.FOLDS:
        for r in D.ROWS21:
            x = t[f]["cd"][r]["C"] - t[f]["cd"][r]["R-GRT"]
            y = p[r][f][0]
            pts.append((f, r, x, y))
    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    for f, r, x, y in pts:
        c = r.split("_")[0]
        ax.scatter(x, y, s=70, color=COND.get(c, COND["clean"]), marker=ST.CONDITION_MARKER[c], edgecolor="white", linewidth=0.6, zorder=3)
    ax.axhline(0, color=INK, lw=1.2), ax.axvline(0, color=INK, lw=1.2)
    ax.set_xlim(-5.6, 3.6)
    ax.set_xlabel("camera-only error minus radar-only error (GRT map), per fold and row, m\n← radar is the weaker sensor        camera is the weaker sensor →", fontsize=14)
    ax.set_ylabel("C+R-GRT − C+R-CFAR, m", fontsize=15)
    ax.text(3.4, -1.7, "GRT input\nbetter", fontsize=15, color=GOOD, ha="right", va="center", fontweight="bold")
    ax.text(-5.3, 2.2, "CFAR input\nbetter", fontsize=15, color=ST.FP_TEXT["light"], ha="left", va="center", fontweight="bold")
    ax.tick_params(labelsize=14)
    ax.grid(color=GRID), ax.set_axisbelow(True)
    h = [Line2D([], [], marker=ST.CONDITION_MARKER[c], ls="", color=COND[c], ms=9, label=c) for c in ("clean",) + D.CONDS]
    fig.legend(handles=h, ncol=6, loc="lower center", frameon=False, fontsize=14, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.97, bottom=0.25)
    from scipy.stats import spearmanr
    xs, ys = [q[2] for q in pts], [q[3] for q in pts]
    pos = [(a, b) for a, b in zip(xs, ys) if a > 0]
    neg = [(a, b) for a, b in zip(xs, ys) if a <= 0]
    NUM["whofails"] = {"n": len(pts), "spearman": float(spearmanr(xs, ys)[0]), "camera_weaker": [len(pos), sum(b < 0 for a, b in pos)],
                       "radar_weaker_or_tie": [len(neg), sum(b < 0 for a, b in neg)]}
    save(fig, "whofails")


FIGS = {"c2": fig_c2, "spread": fig_spread, "metabev": fig_metabev, "rain": fig_rain, "selector": fig_selector, "probe": fig_probe,
        "latency": fig_latency, "agree": fig_agree, "whofails": fig_whofails}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--font-dir", required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    setup(a.font_dir)
    for k, fn in FIGS.items():
        if not a.only or k in a.only:
            fn()
    OUT.mkdir(exist_ok=True)
    nj = OUT / "numbers.json"
    old = json.loads(nj.read_text()) if nj.exists() else {}
    old.update(NUM)
    nj.write_text(json.dumps(old, indent=1, default=float))
