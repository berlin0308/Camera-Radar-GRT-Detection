"""Summary chart of the robust C+R pair (docs/designs/v5-robust-train.md section 0a; docs/results/v5r-cr-fifth-s0.md): VRU near, fold fifth, seed 0.

  python eval/v5r_cr_chart.py <results json of scripts/v5r_cr_contrast.py> <out png>
Top: C+R-GRT minus C+R-CFAR per row, robust-trained pair (filled, radar red) and clean-trained pair (hollow), S0 point and 95 % interval, the 0.05 margin.
Bottom: radar cost AP(row) minus AP(row with clean radar) per column on the weather rows. 1920 x 1080, the light style of eval/style.py; detection AP only.
"""
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import style  # noqa: E402

RED, GREY = style.SENSORS["R"], style.MUTED["light"]
GROUPS = (("reference", ["clean", "night_s1", "night_s2", "night_s3", "night_s4"]),
          ("seen", ["rain_s1", "rain_s2", "snow_s1", "snow_s2"]),
          ("held-out severity", ["rain_s3", "rain_s4", "snow_s3", "snow_s4"]),
          ("held out (weak)", ["smoke_s1", "smoke_s2", "smoke_s3", "smoke_s4"]),
          ("held out", ["mud_s1", "mud_s2", "mud_s3", "mud_s4"]))
GROUP_LABEL = {"reference": "not trained\nclean, night", "seen": "seen in training\nrain, snow S1 and S2", "held-out severity": "held-out severity\nrain, snow S3 and S4",
               "held out (weak)": "held out (weak)\nsmoke", "held out": "held out\nmud"}
COST_COLS = (("cr_grt_v5r", "C+R-GRT robust", RED, "D", True), ("cr_cfar_v5r", "C+R-CFAR robust", GREY, "s", True),
             ("cr_grt", "C+R-GRT clean trained", RED, "D", False), ("cr_cfar", "C+R-CFAR clean trained", GREY, "s", False))


def label(row: str) -> str:
    return row.replace("_s", "\nS")


def layout(groups) -> tuple:
    x, pos, spans = 0.0, {}, []
    for g, rows in groups:
        x0 = x
        for r in rows:
            pos[r] = x
            x += 1
        spans.append((g, x0, x - 1))
        x += 0.8
    return pos, spans, x


def shade(ax, spans) -> None:
    for i, (g, a, b) in enumerate(spans):
        if i % 2 == 0:
            ax.axvspan(a - 0.5, b + 0.5, color=style.GRID["light"], alpha=0.45, zorder=0)
        ax.text((a + b) / 2, 1.02, GROUP_LABEL[g], ha="center", va="bottom", fontsize=12, color=GREY, transform=ax.get_xaxis_transform())


def errbar(ax, x, cell_or_iv, colour, marker, filled, size=9) -> None:
    if "scorings" in cell_or_iv:
        v, (lo, hi) = cell_or_iv["scorings"]["S0"]["diff"], cell_or_iv["scorings"]["S0"]["ci"]
    else:
        v, (lo, hi) = cell_or_iv["value"], cell_or_iv["ci"]
    ax.plot([x, x], [lo, hi], color=colour, lw=2.0, alpha=0.8 if filled else 0.55, zorder=2)
    ax.plot([x], [v], ls="", marker=marker, markersize=size, markerfacecolor=colour if filled else "white", markeredgecolor=colour, markeredgewidth=1.8, zorder=3)


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    d = json.loads(src.read_text())
    R, C = d["rows"]["vru"], d["radar_cost"]["vru"]
    style.apply("light")
    fig, (top, bot) = plt.subplots(2, 1, figsize=(19.2, 10.8), dpi=100)
    pos, spans, xmax = layout(GROUPS)
    for row, x in pos.items():
        errbar(top, x - 0.14, R[row]["clean_trained"]["cell"], GREY, "D", False)
        errbar(top, x + 0.14, R[row]["primary"]["cell"], RED, "D", True, 10)
    for y, ls in ((0.0, "-"), (0.05, "--"), (-0.05, "--")):
        top.axhline(y, color=style.INK["light"] if y == 0 else GREY, lw=1.0 if y == 0 else 0.9, ls=ls, zorder=1)
    shade(top, spans)
    top.set_xticks(list(pos.values()), [label(r) for r in pos], fontsize=12)
    top.set_xlim(-0.7, xmax - 0.5)
    top.set_ylabel("C+R-GRT minus C+R-CFAR\n(VRU near AP)", fontsize=13)
    top.grid(axis="y", color=style.GRID["light"], zorder=1)
    top.text(0.0, 1.22, "GRT map against CFAR points: robust-trained pair (filled) and clean-trained pair (hollow); dashed lines at the 0.05 margin",
             transform=top.transAxes, fontsize=14, fontweight="bold", color=style.INK["light"])
    cpos, cspans, cmax = layout(GROUPS[1:])
    for row, x in cpos.items():
        for k, (col, _, colour, marker, filled) in enumerate(COST_COLS):
            errbar(bot, x + (k - 1.5) * 0.17, C[row][col], colour, marker, filled, 9 if filled else 8)
    bot.axhline(0.0, color=style.INK["light"], lw=1.0, zorder=1)
    shade(bot, cspans)
    bot.set_xticks(list(cpos.values()), [label(r) for r in cpos], fontsize=12)
    bot.set_xlim(-0.7, cmax - 0.5)
    bot.set_ylabel("radar cost\nAP(row) minus AP(clean radar)", fontsize=13)
    bot.grid(axis="y", color=style.GRID["light"], zorder=1)
    bot.text(0.0, 1.22, "What degraded radar costs each column (same frames and camera; radar degraded or clean); below 0 = the degraded radar hurts",
             transform=bot.transAxes, fontsize=14, fontweight="bold", color=style.INK["light"])
    handles = [plt.Line2D([], [], ls="", marker=m, markersize=11, markerfacecolor=c if f else "white", markeredgecolor=c, markeredgewidth=1.8, label=lab)
               for _, lab, c, m, f in COST_COLS]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=13, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fam = d["families"]["vru"]
    words = "; ".join(f"{f} {fam[f]['robust']}" for f in ("rain", "snow", "smoke", "mud"))
    head = textwrap.wrap(f"Held-out rows, GRT minus CFAR after robust training: {words}.", 140)
    fig.suptitle("\n".join(["Robust-trained C+R-GRT and C+R-CFAR on fifth (seed 0, one fold, exploratory), detection AP, VRU near.", *head]),
                 fontsize=15, x=0.01, ha="left", y=0.99, color=style.INK["light"])
    fig.tight_layout(rect=(0, 0.05, 1, 0.95 - 0.025 * len(head)), h_pad=5.0)
    text = " ".join(t.get_text() for t in fig.findobj(matplotlib.text.Text))
    assert "–" not in text and "—" not in text, "no en or em dashes in figure text"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
