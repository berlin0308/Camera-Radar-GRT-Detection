"""Sensor weights of the gated fusion head: curves vs severity and example maps.

  python eval/weights_figure.py --run sweep_gated_v1 --fold fifth
Reads  <root>/results/fusion/<run>/fold_<fold>/{test_summary.json, weights/*.npz}
Writes <root>/figures/sweep/weights_curves_<run>.png   mean weight of R / L / C over the occupied GT
                                                        cells inside the FOV, per condition and level,
                                                        for C+L+R and for C+R (LiDAR removed)
       <root>/figures/sweep/weights_maps_<run>.png     one frame per condition (level 3): fused
                                                        prediction and the weight map as RGB
                                                        (red = radar, green = LiDAR, blue = camera)
       <root>/results/sweep/weights_<run>.md           the same numbers as a table
       <root>/figures/sweep/trust_<run>.png            weight vs range, inside / outside a locally failed
                                                        sector, one map per sensor (availability runs)
How to read it: weights sum to 1 in every cell. In clean conditions LiDAR takes almost everything
(it is the ground truth's sensor). The claim is supported if, as a sensor degrades, its weight
falls and the weight of the sensors that still work rises.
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
import yaml  # noqa: E402

from eval.figures import RMAX, fan_lookup  # noqa: E402
from eval.style import SENSORS  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

CFG = yaml.safe_load(open(REPO / "configs/degradation.yaml"))
NAMES, COLORS = ["radar", "LiDAR", "camera"], [SENSORS[k] for k in "RLC"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="sweep_gated_v1")
    p.add_argument("--fold", default="fifth")
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--cells", default="gt", choices=["gt", "fov", "pred"])
    args = p.parse_args()
    run_dir = DATA / "results/fusion" / args.run / f"fold_{args.fold}"
    test = json.load(open(run_dir / "test_summary.json"))["test"]
    conds = list(CFG["conditions"]) + ["lsector"]

    def weights(scen: str, mode: str):
        r = test.get(f"{scen}/{mode}")
        return None if r is None else r["traces"][args.trace].get("weights_R_L_C", {}).get(args.cells)

    lines = [f"# Sensor weights of the gated head, run `{args.run}`, fold `{args.fold}`\n",
             f"Mean weight over the {args.cells} cells inside the FOV (R / L / C; they sum to 1).\n"]
    fig, ax = plt.subplots(2, len(conds), figsize=(4.0 * len(conds), 6.6), sharey=True)
    for c, cond in enumerate(conds):
        for r, mode in enumerate(("CLR", "CR")):
            rows = []
            for level in [0] + CFG["levels"]:
                scen = "clean" if level == 0 else f"{cond}_s{level}"
                rows.append(weights(scen, mode) or weights(scen, mode.replace("C", "")))
            a = ax[r, c]
            for m in range(3):
                ys = [row[m] if row else np.nan for row in rows]
                a.plot(range(5), ys, color=COLORS[m], marker="o", ms=3.5, lw=1.8, label=NAMES[m])
            a.axvspan(min(CFG["train_levels"]) - 0.5, max(CFG["train_levels"]) + 0.5, color="0.92", zorder=0)
            a.set_xticks(range(5), ["clean", "S1", "S2", "S3", "S4"])
            a.set_ylim(0, 1)
            a.grid(alpha=0.3)
            a.set_title(f"{cond}, {'all three sensors' if mode == 'CLR' else 'LiDAR removed (C+R)'}", fontsize=10)
            lines.append(f"\n### {cond}, mode {mode}\n\n| level | radar | LiDAR | camera |\n|---|---|---|---|")
            for level, row in zip(["clean", "S1", "S2", "S3", "S4"], rows):
                lines.append(f"| {level} | " + " | ".join("—" if row is None else f"{v:.3f}" for v in (row or [0] * 3)) + " |")
    ax[0, 0].set_ylabel("mean sensor weight")
    ax[1, 0].set_ylabel("mean sensor weight")
    ax[0, -1].legend(fontsize=9)
    fig.suptitle("Gated fusion: where the weight goes as the sensors degrade (grey band = levels seen in training)")
    fig.tight_layout()
    (DATA / "figures/sweep").mkdir(parents=True, exist_ok=True)
    fig.savefig(DATA / "figures/sweep" / f"weights_curves_{args.run}.png", dpi=110)
    (DATA / "results/sweep" / f"weights_{args.run}.md").write_text("\n".join(lines) + "\n")

    j, ir, valid = fan_lookup()
    scens = ["clean"] + [f"{c}_s3" for c in conds]
    fig, ax = plt.subplots(2, len(scens), figsize=(3.6 * len(scens), 4.6))
    tag = args.trace.replace("/", "_")
    for c, scen in enumerate(scens):
        f = run_dir / "weights" / f"{scen}_CLR_{tag}.npz"
        for a in ax[:, c]:
            a.axis("off")
        if not f.exists():
            continue
        d = np.load(f)
        k = len(d["rows"]) // 2
        w = d["w"][k].astype(np.float32) / 255.0  # [3, az, rng]
        zf = (w * d["z"][k].astype(np.float32) / 255.0).sum(0)  # weighted expert probabilities
        rgb = np.ones((*valid.shape, 3), np.float32)
        rgb[valid] = np.moveaxis(w, 0, -1)[j, ir][valid]
        ax[0, c].imshow(rgb, extent=(-RMAX, RMAX, 0, RMAX))
        ax[0, c].set_title(f"{scen}: weights", fontsize=9)
        img = np.ones(valid.shape, np.float32)
        img[valid] = 1 - zf[j, ir][valid]
        ax[1, c].imshow(img, cmap="gray", vmin=0, vmax=1, extent=(-RMAX, RMAX, 0, RMAX))
        ax[1, c].set_title("weighted expert occupancy", fontsize=9)
    fig.suptitle("Weight maps, one frame (red = radar, green = LiDAR, blue = camera)")
    fig.tight_layout()
    fig.savefig(DATA / "figures/sweep" / f"weights_maps_{args.run}.png", dpi=100)
    print(DATA / "figures/sweep" / f"weights_curves_{args.run}.png")
    trust_figure(args, run_dir, test, (j, ir, valid))


def trust_figure(args, run_dir: Path, test: dict, fan) -> None:
    """trust_<run>.png (runs predicted after 2026-10-03): (a) weight vs range, (b) weight inside /
    outside the locally failed sector, (c) one weight map per sensor for local and global failures."""
    def stats(scen: str, mode: str = "CLR"):
        r = test.get(f"{scen}/{mode}")
        return None if r is None else r["traces"][args.trace].get("weights_R_L_C")

    if not (stats("clean") or {}).get("by_range"):
        return
    res = RMAX / 256
    rng = (np.arange(256) + 0.5) * res
    curves = [("clean", "CLR"), ("smoke_s3", "CLR"), ("smoke_s4", "CLR"), ("smokeplume_s4", "CLR"),
              ("night_s4", "CR"), ("rain_s4", "CR"), ("smoke_s4", "CR")]
    curves = [c for c in curves if stats(*c)]
    local = [s for s in ("lsector_s1", "lsector_s2", "lsector_s3", "lsector_s4", "smokeplume_s4", "night4_lsector3")
             if (stats(s) or {}).get("region")]
    maps = [s for s in ("clean", "lsector_s3", "smokeplume_s4", "smoke_s4", "night_s4")
            if (run_dir / "weights" / f"{s}_CLR_{args.trace.replace('/', '_')}.npz").exists()]
    fig = plt.figure(figsize=(3.4 * max(len(curves), len(maps), 4), 10.5))
    gs = fig.add_gridspec(5, max(len(curves), len(maps), 4), height_ratios=[1.25, 1.1, 1, 1, 1])
    for c, (scen, mode) in enumerate(curves):
        a = fig.add_subplot(gs[0, c])
        w = np.array(stats(scen, mode)["by_range"])
        region = stats(scen, mode).get("region")
        for m in range(3):
            a.plot(rng, w[m], color=COLORS[m], lw=1.8, label=NAMES[m])
            if region:
                a.plot(rng, np.array(region["inside_by_range"])[m], color=COLORS[m], lw=1.2, ls="--")
        a.set_ylim(0, 1), a.set_xlim(0, RMAX), a.grid(alpha=0.3)
        a.set_title(f"{scen}, {'all three' if mode == 'CLR' else 'C+R'}" + (" (dashed: inside the plume)" if region else ""), fontsize=9)
        a.set_xlabel("range (m)")
    fig.axes[0].set_ylabel("mean weight over FOV cells")
    fig.axes[0].legend(fontsize=8)
    a = fig.add_subplot(gs[1, :])
    for k, scen in enumerate(local):
        reg = stats(scen)["region"]
        for m in range(3):
            a.bar(k * 2.6 + m * 0.36, reg["inside"][m], 0.34, color=COLORS[m])
            a.bar(k * 2.6 + 1.2 + m * 0.36, reg["outside"][m], 0.34, color=COLORS[m], alpha=0.45)
    a.set_xticks([k * 2.6 + 0.95 for k in range(len(local))], [f"{s}\ninside | outside" for s in local], fontsize=9)
    a.set_ylim(0, 1), a.grid(alpha=0.3, axis="y")
    a.set_ylabel("mean weight, C+L+R")
    a.set_title("Weights inside (solid) and outside (pale) the locally failed LiDAR sector", fontsize=10)
    j, ir, valid = fan
    for c, scen in enumerate(maps):
        d = np.load(run_dir / "weights" / f"{scen}_CLR_{args.trace.replace('/', '_')}.npz")
        w = d["w"][len(d["rows"]) // 2].astype(np.float32) / 255.0
        for m in range(3):
            a = fig.add_subplot(gs[2 + m, c])
            img = np.full(valid.shape, np.nan, np.float32)
            img[valid] = w[m][j, ir][valid]
            a.imshow(img, cmap="viridis", vmin=0, vmax=1, extent=(-RMAX, RMAX, 0, RMAX))
            a.set_title(f"{scen}: {NAMES[m]} weight", fontsize=9)
            a.axis("off")
    fig.suptitle(f"Trust maps of the gated head, run {args.run} (weights sum to 1 in every cell)")
    fig.tight_layout()
    fig.savefig(DATA / "figures/sweep" / f"trust_{args.run}.png", dpi=105)
    print(DATA / "figures/sweep" / f"trust_{args.run}.png")


if __name__ == "__main__":
    main()
