"""EXPLORATORY: Notebook figures of the camera-semantics detection pilot, from scripts/detsem_extract.py's folder.

  python -m eval.deck_detsem --extract <folder with detsem.json> --out <new folder>

One figure per example frame (BEV close-up within 10 m + the camera crop at the marked box) and one figure of the numbers. Every value is
read from detsem.json, which the extractor took from the pilot's stored boxes and committed result files. Writes only under --out.
Light background, design-system colours: GT LiDAR cells light grey, teacher boxes in ink (ignored short ones dashed, vehicles muted),
H0 (map only) muted hollow circles, H2 (map + camera rays) filled diamonds, H3 (H2 with camnet fine-tuned) hollow squares.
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
from matplotlib.patches import Circle, Patch, Polygon, Rectangle  # noqa: E402

from eval.deck_figures import AZ_LIM, MODE, save, xy  # noqa: E402
from eval.style import GRID, MUTED, SENSORS, SURFACE, apply, ink, mix_patches  # noqa: E402
from scoreboard.defs import gt_frame  # noqa: E402

HALF_W, HALF_H = 6.0, 3.8      # metres of the close-up around the marked box (the whole frame's candidates are counted in detsem_shown.json)
RUNS = {"h0x_s0": ("H0: map only", dict(marker="o", s=70, facecolors="none", edgecolors=MUTED[MODE], linewidths=1.6)),
        "h2x_s0": ("H2: map + camera rays", dict(marker="D", s=58, c=SENSORS["R+C"], edgecolors="none")),
        "h3x_s0": ("H3: H2 + camnet fine-tuned", dict(marker="s", s=120, facecolors="none", edgecolors=SENSORS["R+C"], linewidths=2.0))}
H0_GREY = "#C9CDD3"     # H0 reads the same R+C map without the camera rays: a light reference bar, not the no-sensor muted
TITLE = {"gain": "H2 finds a pedestrian H0 misses (test, fifth)", "miss": "Both H0 and H2 miss it (test, fifth)",
         "copy": "H3 fires on a known teacher mistake (validation)", "wrong": "One of H2's wrong gains (validation)"}


def plot_xy(x, y):
    """LiDAR frame (x forward, y left) -> fan plot (x right, y forward)."""
    return -np.asarray(y), np.asarray(x)


def box_corners(b: dict) -> np.ndarray:
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    pts = [(b["x"] + c * dl - s * dw, b["y"] + s * dl + c * dw) for dl, dw in ((b["l"] / 2, b["w"] / 2), (b["l"] / 2, -b["w"] / 2), (-b["l"] / 2, -b["w"] / 2), (-b["l"] / 2, b["w"] / 2))]
    px, py = plot_xy([p[0] for p in pts], [p[1] for p in pts])
    return np.c_[px, py]


def bev(ax, ex: dict, runs: list) -> dict:
    ax.set_facecolor(SURFACE[MODE])
    t = np.radians(np.linspace(-AZ_LIM, AZ_LIM, 80))
    ax.plot(np.r_[0, 12 * np.sin(t), 0], np.r_[0, 12 * np.cos(t), 0], color=GRID[MODE], lw=1)
    ax.plot(10 * np.sin(t), 10 * np.cos(t), color=GRID[MODE], lw=1, ls=(0, (3, 3)))
    ax.text(10 * np.sin(t[-1]) + 0.2, 10 * np.cos(t[-1]), "10 m", color=MUTED[MODE], fontsize=10, va="center", clip_on=True)
    gx, gy = xy(gt_frame(ex["trace"], ex["row"]))
    ax.scatter(gx, gy, s=6, c=H0_GREY, linewidths=0, rasterized=True, zorder=1)
    for b in ex["teacher"]:
        ped = b["group"] == "vru"
        ax.add_patch(Polygon(box_corners(b), closed=True, fill=False, lw=1.6 if ped else 1.0, zorder=3,
                             edgecolor=ink(MODE) if ped else MUTED[MODE], ls=(0, (2, 2)) if b["ignored"] else "-"))
    shown = {}
    for run in runs:
        c = ex["top_k"].get(run, [])
        if c:
            px, py = plot_xy([p["x"] for p in c], [p["y"] for p in c])
            ax.scatter(px, py, zorder=6 if run == "h0x_s0" else 4, **RUNS[run][1])      # H0's ring on top, so a shared position shows both
        shown[run] = len(c)
    tx, ty = plot_xy(ex["target"]["x"], ex["target"]["y"])
    ax.add_patch(Circle((float(tx), float(ty)), 1.0, fill=False, lw=2.2, edgecolor=ink(MODE), zorder=5))
    ax.annotate("this box", (float(tx), float(ty) + 1.0), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=12, fontweight="bold", color=ink(MODE))
    cy = max(float(ty), HALF_H - 0.6)            # keep the sensor in view when the box is close
    ax.plot([0], [0], marker="^", ms=10, color=ink(MODE), zorder=5)
    ax.set_xlim(float(tx) - HALF_W, float(tx) + HALF_W), ax.set_ylim(cy - HALF_H, cy + HALF_H), ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
    ax.plot([float(tx) - HALF_W + 0.4, float(tx) - HALF_W + 2.4], [cy - HALF_H + 0.4] * 2, color=ink(MODE), lw=2)
    ax.text(float(tx) - HALF_W + 1.4, cy - HALF_H + 0.6, "2 m", ha="center", fontsize=10, color=ink(MODE))
    for sp in ax.spines.values():
        sp.set_visible(False)
    return shown


def legend(fig, runs: list) -> None:
    h = [Line2D([], [], color=ink(MODE), lw=1.6, label="teacher pedestrian box"), Line2D([], [], color=ink(MODE), lw=1.6, ls=(0, (2, 2)), label="ignored (h < 0.5 m)"),
         Line2D([], [], color=MUTED[MODE], lw=1.0, label="teacher vehicle box"), Line2D([], [], marker="o", color=H0_GREY, ls="", ms=5, label="LiDAR cells (GT)")]
    for run in runs:
        k = RUNS[run][1]
        h.append(Line2D([], [], marker=k["marker"], ls="", ms=8, label=RUNS[run][0], markerfacecolor=k.get("c", "none") if k.get("facecolors") != "none" else "none",
                        markeredgecolor=k.get("edgecolors", "none") if k.get("edgecolors") != "none" else k.get("c"), markeredgewidth=k.get("linewidths", 0)))
    fig.legend(handles=h, ncol=4, loc="lower center", frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, -0.07))


def fig_example(out: Path, folder: Path, name: str, ex: dict) -> Path:
    import cv2
    runs = ["h0x_s0", "h2x_s0"] + (["h3x_s0"] if name == "copy" else [])
    fig, ax = plt.subplots(1, 2, figsize=(12.0, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.05})
    shown = bev(ax[0], ex, runs)
    ax[0].set_title(f"{ex['trace']} row {ex['row']} · BEV close-up, sensor = ▲ · pilot's top-K candidates", fontsize=12)
    img = cv2.cvtColor(cv2.imread(str(folder / ex["crop"]["file"])), cv2.COLOR_BGR2RGB)
    ax[1].imshow(img)
    u0, v0, u1, v1 = ex["crop"]["rect"]
    for lw, col in ((4.5, "#111111"), (2.0, "#FFFFFF")):
        ax[1].add_patch(Rectangle((u0, v0), u1 - u0, v1 - v0, fill=False, lw=lw, edgecolor=col))
    ax[1].axis("off")
    ax[1].set_title("camera crop at this box (position only)", fontsize=12)
    legend(fig, runs)
    fig.suptitle(TITLE[name], fontsize=14, fontweight="bold", y=1.0)
    ex["shown_candidates"] = shown
    return save(fig, out, f"detsem_{name}")


def ci_bar(ax, y, d, colour_kw, label=None):
    p, (lo, hi) = d["point"], d["ci95"]
    for kw in colour_kw:
        ax.barh(y, p, height=0.62, **kw)
    ax.errorbar(p, y, xerr=[[p - lo], [hi - p]], fmt="none", ecolor=ink(MODE), elinewidth=1.4, capsize=4)
    ax.text(hi + 0.012, y, f"+{p:.3f} [{lo:.3f}, {hi:.3f}]", va="center", fontsize=10.5, color=ink(MODE))


def fig_numbers(out: Path, n: dict) -> Path:
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [1.6, 1.0, 1.0], "wspace": 0.55})
    a = ax[0]
    rows = [("H1 · validation", n["gain"]["h1|xval|stored"], n["gain"]["h1|xval|v31"]), ("H1 · test (fifth)", n["gain"]["h1|test|stored"], n["gain"]["h1|test|v31"]),
            ("H2 · validation", n["gain"]["h2|xval|stored"], n["gain"]["h2|xval|v31"]), ("H2 · test (fifth)", n["gain"]["h2|test|stored"], n["gain"]["h2|test|v31"]),
            ("H3 − H2 · validation", n["h3_vs_h2"]["xval"], None), ("H3 − H2 · test", n["h3_vs_h2"]["test"], None)]
    stripes = mix_patches("R+C", MODE)
    for i, (lab, d, d31) in enumerate(rows):
        y = len(rows) - 1 - i
        ci_bar(a, y, d, stripes)
        if d31:
            a.plot([d31["point"]], [y], marker="D", ms=7, mfc="none", mec=ink(MODE), mew=1.5, ls="")
    a.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=11)
    a.set_xlim(0, 0.52), a.axvline(0, color=ink(MODE), lw=0.8)
    a.set_xlabel("pedestrian AP gain within 10 m, truth 'ignore' (H1, H2 vs H0; H3 vs H2)", fontsize=10.5)
    a.set_title("AP gain, 95% CI · ◇ = same on the v3.1 map", fontsize=12)
    a.grid(False)
    b = ax[1]
    ps = n["person_share"]
    share = [("H0 matched", ps["h0_matched"]), ("H1 gained", ps["h1_gained"]), ("H2 gained", ps["h2_gained"]), ("H3 gained\nover H2", ps["h3_gained_over_h2"])]
    for i, (lab, d) in enumerate(share):
        y = len(share) - 1 - i
        for kw in (stripes if i else [dict(color=H0_GREY)]):
            b.barh(y, d["p"], height=0.62, **kw)
        b.text(d["p"] + 0.02, y, f"{d['p']:.2f} (n={d['n']})", va="center", fontsize=10.5)
    b.set_yticks(range(len(share)), [s[0] for s in reversed(share)], fontsize=11)
    b.set_xlim(0, 1.25), b.set_xticks([0, 0.5, 1])
    b.set_title("person share, Claude-rated", fontsize=12)
    c = ax[2]
    kw = n["known_wrong_recall"]
    arms = [("H0", "h0x_s0"), ("H2", "h2x_s0"), ("H3", "h3x_s0")]
    for i, (lab, run) in enumerate(arms):
        y = len(arms) - 1 - i
        v = kw[run]["not"]
        for kw_ in (stripes if lab != "H0" else [dict(color=H0_GREY)]):
            c.barh(y, v["recall"], height=0.62, **kw_)
        c.text(v["recall"] + 0.01, y, f"{v['recall']:.2f}", va="center", fontsize=10.5)
    c.set_yticks(range(len(arms)), [a_[0] for a_ in reversed(arms)], fontsize=11)
    c.set_xlim(0, 0.4)
    c.set_title(f"recall on teacher boxes rated 'not'\n(n={kw['h0x_s0']['not']['n']}; lower is better)", fontsize=12)
    for x_ in ax[1:]:
        x_.grid(False)
    return save(fig, out, "detsem_numbers")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--extract", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    folder, out = Path(a.extract), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    apply(MODE)
    d = json.load(open(folder / "detsem.json"))
    for name, ex in d["examples"].items():
        print(name, fig_example(out, folder, name, ex))
    print(fig_numbers(out, d["numbers"]))
    (out / "detsem_shown.json").write_text(json.dumps({k: v.get("shown_candidates") for k, v in d["examples"].items()}, indent=1))


if __name__ == "__main__":
    main()
