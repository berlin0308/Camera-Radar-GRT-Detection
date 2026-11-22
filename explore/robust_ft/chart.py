"""EXPLORATORY chart of the C+R-GRT robust finetune on fifth (docs/explore/cr-grt-robust-ft.md): VRU near AP per row, four columns.

  python -m explore.robust_ft.chart [results json] [out png]
Top panel: camera and radar degraded rows; bottom panel: the same rows with clean radar (`_rc`). clean and night are the reference
block in both panels (their radar is clean by construction). 1920 px wide, light style of eval/style.py; the finetuned column is radar red.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eval import style  # noqa: E402
from explore.robust_ft.cr_grt_ft import GROUPS, exp_root  # noqa: E402

COLS = (  # column, label, colour, marker, filled, size
    ("c", "C (clean trained)", style.SENSORS["C"], "o", False, 70),
    ("cr_cfar", "C+R-CFAR (clean trained)", "#5C6470", "s", False, 70),
    ("cr_grt", "C+R-GRT (clean trained)", style.SENSORS["R+C"], "D", False, 80),
    ("cr_grt_rft", "C+R-GRT robust finetune (5k steps)", "#F0505A", "D", True, 110),
)
GROUP_LABEL = {"seen": "seen in finetune\nrain, snow S1 and S2", "held-out severity": "held-out severity\nrain, snow S3 and S4",
               "smoke": "held out\nsmoke", "mud": "held out\nmud", "reference": "reference\nclean, night"}


def short(row: str) -> str:
    return row.replace("_rc", "").replace("_s", "\nS")


def panel(ax, rows: dict, rc: bool) -> None:
    x, ticks, labels, spans = 0, [], [], []
    for g, members in GROUPS:
        x0 = x
        for r in members:
            key = r + "_rc" if (rc and g != "reference") else r
            rec = rows.get(key)
            if rec is None:
                continue
            for col, _, colour, marker, filled, size in COLS:
                v = rec["ap"].get(col)
                if v is None:
                    continue
                ax.scatter([x], [v], s=size, marker=marker, color=colour if filled else "white", edgecolors=colour, linewidths=1.8, zorder=3)
            ft, base = rec["ap"].get("cr_grt_rft"), rec["ap"].get("cr_grt")
            if ft is not None and base is not None:
                ax.plot([x, x], [base, ft], color="#F0505A", lw=1.6, alpha=0.6, zorder=2)
            ticks.append(x)
            labels.append(short(key))
            x += 1
        spans.append((g, x0, x - 1))
        x += 0.8
    for i, (g, a, b) in enumerate(spans):
        if i % 2 == 0:
            ax.axvspan(a - 0.5, b + 0.5, color=style.GRID["light"], alpha=0.45, zorder=0)
        ax.text((a + b) / 2, 1.02, GROUP_LABEL[g], ha="center", va="bottom", fontsize=12, color=style.MUTED["light"], transform=ax.get_xaxis_transform())
    ax.set_xticks(ticks, labels, fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.7, x - 0.5)
    ax.set_ylabel("VRU near AP", fontsize=13)
    ax.grid(axis="y", color=style.GRID["light"], zorder=1)
    ax.text(0.0, 1.17, "camera degraded, radar clean (rows marked _rc)" if rc else "camera and radar degraded together",
            transform=ax.transAxes, fontsize=14, fontweight="bold", color=style.INK["light"])


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else exp_root() / "results" / "cr_grt_rft_fifth_s0.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else exp_root() / "results" / "cr_grt_robust_ft_fifth_s0.png"
    res = json.loads(src.read_text())
    style.apply("light")
    fig, axes = plt.subplots(2, 1, figsize=(19.2, 10.8), dpi=100)
    panel(axes[0], res["rows"], rc=False)
    panel(axes[1], res["rows"], rc=True)
    handles = [plt.Line2D([], [], ls="", marker=m, markersize=10 if not f else 12, markerfacecolor=c if f else "white", markeredgecolor=c,
                          markeredgewidth=1.8, label=lab) for _, lab, c, m, f, _ in COLS]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=13, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"C+R-GRT after a 5k step finetune on degraded camera and radar (fifth, seed 0, exploratory). Pre-registered verdict on rain S3 and S4: "
                 f"{res['verdict']}.\nThe gain is as large with clean radar (bottom): on rain the cost of degraded radar is unchanged; "
                 f"only mud S3 narrows. Clean holds; night S4 drops.", fontsize=15, x=0.01, ha="left", y=0.99, color=style.INK["light"])
    fig.tight_layout(rect=(0, 0.05, 1, 0.93), h_pad=4.0)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
