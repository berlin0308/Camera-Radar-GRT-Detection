"""Sensor comparison radar charts (deck `dt-sensors`, video shot03) as PNGs for slides, with no title, legend or caption.

Scores are the deck's, copied from video/shots/shot03_radar_chart.py (design scores out of 10, ASSUMED, not measured).
Change of 2026-11-18 (Po-Lin): the "Frame rate" axis becomes "Already on the car" (installed base), and a "Low cost" axis
is added to the right chart. The two new scores per sensor are ASSUMED too:
  - Already on the car: camera 9 (US rear-view cameras mandatory since 2018, forward ADAS cameras common),
    radar 8 (front radar on most new cars for AEB / ACC), LiDAR 1 (a few premium models).
  - Low cost: camera 10 (a few tens of USD), radar 8 (tens of USD per unit), LiDAR 2 (hundreds of USD or more).

  python eval/demo_clips/sensor_radar.py --out <dir>      # writes sensor_radar_{bare,axes}.png (transparent)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.style import SENSORS  # noqa: E402

SERIES = (("Camera", SENSORS["C"], "s"), ("LiDAR", SENSORS["L"], "^"), ("Radar", SENSORS["R"], "o"))
# axis, camera, LiDAR, radar
LEFT = [("Metric range\naccuracy", 3, 10, 8), ("Angular\nresolution", 10, 8, 3), ("Spatial\nresolution", 9, 8, 3),
        ("Semantic\nrichness", 10, 5, 2), ("Radial velocity\nobservability", 2, 3, 10), ("Already on\nthe car", 9, 1, 8),
        ("Ego-speed\ninvariance", 9, 10, 5), ("Maximum\nrange", 7, 8, 8)]
RIGHT = [("Low light", 2, 10, 10), ("Rain", 5, 6, 7), ("Snowfall", 4, 5, 8), ("Fog / smoke", 2, 3, 9), ("Dust", 3, 4, 9),
         ("Sun glare", 3, 7, 10), ("Ecosystem\nmaturity", 10, 8, 3), ("Privacy\npreservation", 3, 7, 9), ("Low cost", 10, 2, 8)]
INK, GRID = "#1B2430", "#C9C3B6"


def chart(ax, axes, labels):
    n = len(axes)
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n          # first axis at the top, clockwise, as in the deck
    ax.set_xlim(-1.0, 1.0); ax.set_ylim(-1.0, 1.0); ax.set_aspect("equal"); ax.axis("off")
    for lv in (2, 4, 6, 8, 10):
        r = lv / 10 * 0.62
        ax.plot(*np.c_[r * np.cos(ang), r * np.sin(ang)][np.r_[0:n, 0]].T, color=GRID, lw=2.0 if lv == 10 else 1.0, zorder=1)
    for a, row in zip(ang, axes):
        ax.plot([0, 0.62 * np.cos(a)], [0, 0.62 * np.sin(a)], color=GRID, lw=1.0, zorder=1)
        if labels:
            c, s = np.cos(a), np.sin(a)
            ha = "center" if abs(c) < 0.2 else ("left" if c > 0 else "right")
            ax.text(0.68 * c, 0.68 * s, row[0], ha=ha, va="center", fontsize=15, color=INK, linespacing=1.05)
    for k, (_, col, mk) in enumerate(SERIES):
        v = np.array([row[1 + k] for row in axes]) / 10 * 0.62
        xy = np.c_[v * np.cos(ang), v * np.sin(ang)]
        ring = xy[np.r_[0:n, 0]]
        ax.fill(ring[:, 0], ring[:, 1], color=col, alpha=0.12, zorder=2)
        ax.plot(ring[:, 0], ring[:, 1], color=col, lw=3.5, solid_joinstyle="round", zorder=3)
        ax.scatter(xy[:, 0], xy[:, 1], s=55, marker=mk, color=col, zorder=4, linewidths=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, labels in (("bare", False), ("axes", True)):
        fig, axs = plt.subplots(1, 2, figsize=(16, 7.6), dpi=150)
        chart(axs[0], LEFT, labels); chart(axs[1], RIGHT, labels)
        fig.subplots_adjust(0, 0, 1, 1, wspace=0.02)
        fig.savefig(out / f"sensor_radar_{name}.png", transparent=True)
        for i, (axes, side) in enumerate(((LEFT, "left"), (RIGHT, "right"))):   # each chart on its own too
            ext = axs[i].get_window_extent().transformed(fig.dpi_scale_trans.inverted())
            fig.savefig(out / f"sensor_radar_{side}_{name}.png", transparent=True, bbox_inches=ext)
        plt.close(fig)
    print("wrote", sorted(x.name for x in out.glob("sensor_radar_*.png")))


if __name__ == "__main__":
    main()
