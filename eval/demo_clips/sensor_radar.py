"""Sensor comparison radar chart for slides: one chart, Po-Lin's 8 axes (2026-11-18), transparent PNGs.

Scores are design scores out of 10 (ASSUMED, not measured). They come from the deck's `dt-sensors` charts
(video/shots/shot03_radar_chart.py) except:
  - environmental robustness = the mean of the deck's six weather axes (low light, rain, snowfall, fog / smoke, dust,
    sun glare), rounded: camera 3.2 -> 3, LiDAR 5.8 -> 6, radar 8.8 -> 9. Camera is the worst.
  - deployment cost (higher = cheaper and already on more cars) replaces the deck's frame rate:
    camera 9 (rear-view cameras mandatory in the US since 2018, forward ADAS cameras common, tens of USD),
    radar 8 (front radar on most new cars for AEB / ACC, tens of USD per unit),
    LiDAR 2 (a few premium models, hundreds of USD or more).
  - spatial resolution is dropped.

Second chart, `sensor_conditions_*.png` (2026-11-18): how much of its own clear-weather performance each sensor keeps,
per condition (7 axes; Clear daytime = the reference, 10 for every sensor by definition; Po-Lin 2026-11-18). Deck scores where the deck has the axis; fog / smoke / dust = the deck's fog / smoke and dust axes
(camera 2 / 3, LiDAR 3 / 4, radar 9 / 9 -> 2, 3, 9). Soiling (mud or dirt on the sensor) is new, ASSUMED:
camera 2 (a covered lens is blind), LiDAR 3 (a covered window blanks that sector), radar 4 (Po-Lin 2026-11-18; behind the
bumper, a thin film costs little, but thick wet mud or ice blocks it and cars report "radar blocked").

  python eval/demo_clips/sensor_radar.py --out <dir>      # writes sensor_{radar,conditions}_{labels,bare}.png (transparent)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.style import SENSORS  # noqa: E402

SERIES = (("Camera", SENSORS["C"], "s"), ("LiDAR", SENSORS["L"], "^"), ("Radar", SENSORS["R"], "o"))
# axis (clockwise from the top), camera, LiDAR, radar
AXES = [("range resolution", 3, 10, 8), ("angular\nresolution", 10, 8, 3), ("environmental\nrobustness", 3, 6, 9),
        ("semantic", 10, 5, 2), ("velocity", 2, 3, 10), ("deployment\ncost", 9, 2, 8),
        ("ego-speed\ninvariance", 9, 10, 5), ("max.\nrange", 7, 8, 8)]
CONDITIONS = [("Clear daytime", 10, 10, 10), ("Sun glare", 3, 7, 10), ("Rain", 5, 6, 7), ("Snow", 4, 5, 8),
              ("Fog / smoke /\ndust", 2, 3, 9), ("Soiling\n(mud on sensor)", 2, 3, 4), ("Low light", 2, 10, 10)]
INK, GRID, R0 = "#1B2430", "#C9C3B6", 0.62


def chart(ax, labels, AXES=AXES):
    n = len(AXES)
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    ax.set_xlim(-1.0, 1.0); ax.set_ylim(-1.0, 1.0); ax.set_aspect("equal"); ax.axis("off")
    for lv in (2, 4, 6, 8, 10):
        r = lv / 10 * R0
        ax.plot(*np.c_[r * np.cos(ang), r * np.sin(ang)][np.r_[0:n, 0]].T, color=GRID, lw=2.0 if lv == 10 else 1.0, zorder=1)
    for a, row in zip(ang, AXES):
        ax.plot([0, R0 * np.cos(a)], [0, R0 * np.sin(a)], color=GRID, lw=1.0, zorder=1)
        if labels:
            c, s = np.cos(a), np.sin(a)
            ha = "center" if abs(c) < 0.2 else ("left" if c > 0 else "right")
            ax.text(0.68 * c, 0.68 * s + (0.03 * np.sign(s) if abs(c) < 0.2 else 0), row[0], ha=ha, va="center",
                    fontsize=19, color=INK, linespacing=1.05)
    for k, (_, col, mk) in enumerate(SERIES):
        v = np.array([row[1 + k] for row in AXES]) / 10 * R0
        xy = np.c_[v * np.cos(ang), v * np.sin(ang)]
        ring = xy[np.r_[0:n, 0]]
        ax.fill(ring[:, 0], ring[:, 1], color=col, alpha=0.12, zorder=2)
        ax.plot(ring[:, 0], ring[:, 1], color=col, lw=3.5, solid_joinstyle="round", zorder=3)
        ax.scatter(xy[:, 0], xy[:, 1], s=70, marker=mk, color=col, zorder=4, linewidths=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("sensor_*.png"):      # the earlier two-chart exports
        old.unlink()
    for (stem, axes), (name, labels) in [(c, v) for c in (("sensor_radar", AXES), ("sensor_conditions", CONDITIONS))
                                         for v in (("labels", True), ("bare", False))]:
        fig, ax = plt.subplots(figsize=(9, 9), dpi=150)
        fig.subplots_adjust(0, 0, 1, 1)
        chart(ax, labels, axes)
        if labels:
            hs = [Line2D([], [], color=c, marker=m, lw=3.5, ms=10) for _, c, m in SERIES]
            ax.legend(hs, [s[0] for s in SERIES], loc="upper left", bbox_to_anchor=(-0.02, 1.0), frameon=False,
                      prop=dict(size=19, weight="bold"), labelcolor=INK, handlelength=2.2)
        fig.savefig(out / f"{stem}_{name}.png", transparent=True, bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)
    print("wrote", sorted(x.name for x in out.glob("sensor_*.png")))


if __name__ == "__main__":
    main()
