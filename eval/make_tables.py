"""Tables and curves of the degradation sweep (one fold): Chamfer and object recall vs severity.

  python eval/make_tables.py --run sweep_v1 --fold fifth
Reads  <root>/results/sweep/{single,boxes}_<trace>.json and <root>/results/fusion/<run>/fold_<fold>/
       test_summary.json
Writes <root>/results/sweep/tables_<run>.md and <root>/figures/sweep/{chamfer,recall}_<run>.png
Columns: C, R, L = the sensor alone (its own BEV); C+R, L+R, C+L+R = the fusion head with the other
modalities removed. Level 0 = clean. Levels the head was trained on are marked in the table header.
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
import yaml  # noqa: E402

from eval.style import MUTED, SENSORS, apply  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

CFG = yaml.safe_load(open(REPO / "configs/degradation.yaml"))
COLS = ["C", "R", "L", "C+R", "L+R", "C+L+R"]
MODE = {"C+R": "CR", "L+R": "LR", "C+L+R": "CLR"}
STYLE = {"C": (SENSORS["C"], ":"), "R": (SENSORS["R"], ":"), "L": (SENSORS["L"], ":"),
         "C+R": (SENSORS["R+C"], "-"), "L+R": (MUTED["light"], "-"), "C+L+R": (SENSORS["R+C+L"], "-")}   # L+R has no token (docs/design-system.md): grey


def variant(cond: str, sensor: str, level: int) -> str:
    if level == 0 or CFG["conditions"].get(cond, {}).get(sensor, "clean") == "clean":
        return "clean"
    return f"{cond}_s{level}"


def main() -> None:
    apply("light")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="sweep_v1")
    p.add_argument("--fold", default="fifth")
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--camera", default="", help="prefix of the camera variants, e.g. tc_ (trained model)")
    p.add_argument("--radar", default="", help="prefix of the radar variants, e.g. t_ (threshold chosen on validation)")
    p.add_argument("--lidar", default="", help="prefix of the LiDAR variants, e.g. f_ (weather returns filtered)")
    args = p.parse_args()
    tag = args.trace.replace("/", "_")
    single = json.load(open(DATA / "results/sweep" / f"single_{tag}.json"))
    fus = json.load(open(DATA / "results/fusion" / args.run / f"fold_{args.fold}/test_summary.json"))["test"]
    bpath = DATA / "results/sweep" / f"boxes_{tag}.json"  # single sensors + every fusion run
    boxes = json.load(open(bpath)) if bpath.exists() else {}
    sensor_of = {"C": "camera", "R": "radar", "L": "lidar"}
    conds = list(CFG["conditions"]) + ["lsector"]

    def chamfer(cond, level, col):
        scen = "clean" if level == 0 else f"{cond}_s{level}"
        if col in sensor_of:
            c = "mud" if cond == "lsector" else cond
            if cond == "lsector" and col != "L":
                v = "clean"
            else:
                v = variant(c, sensor_of[col], level)
            v = {"C": args.camera, "R": args.radar, "L": args.lidar}.get(col, "") + v
            return single.get(f"{col}/{v}", {}).get("mean_m")
        return fus.get(f"{scen}/{MODE[col]}", {}).get("mean_m")

    def recall(cond, level, col, group="vru"):
        scen = "clean" if level == 0 else f"{cond}_s{level}"
        if col in sensor_of:
            c = "mud" if cond == "lsector" else cond
            v = "clean" if (cond == "lsector" and col != "L") else variant(c, sensor_of[col], level)
            r = boxes.get(f"{col}/{ {'C': args.camera, 'R': args.radar, 'L': args.lidar}.get(col, '') + v}")
        else:
            r = boxes.get(f"F:{args.run}/{scen}/{MODE[col]}")
        return r[group]["recall@1.0"] if r else None

    fmt = lambda v, n=3: "—" if v is None else f"{v:.{n}f}"  # noqa: E731
    lines = [f"# Degradation sweep, run `{args.run}`, held-out location `{args.fold}` (every 4th frame)\n",
             f"Fusion head trained on levels {CFG['train_levels']} of every condition; levels 1 and 4 are unseen.\n"]
    for title, fn, n in (("BEV Chamfer, mean (m); lower is better", chamfer, 3),
                         ("Pedestrian / cyclist recall @ 1 m vs pseudo-GT boxes; higher is better", recall, 2)):
        lines.append(f"\n## {title}\n")
        for cond in conds:
            lines.append(f"\n### {cond}\n\n| level | " + " | ".join(COLS) + " |\n|---|" + "---|" * len(COLS))
            for level in [0] + CFG["levels"]:
                lines.append(f"| {'clean' if level == 0 else 'S' + str(level)} | "
                             + " | ".join(fmt(fn(cond, level, c), n) for c in COLS) + " |")
    lines.append("\n## Extra scenarios\n\n| scenario / mode | Chamfer mean (m) | median (m) |\n|---|---|---|")
    for k, v in fus.items():
        if k.split("/")[0] in ("lidar_dropout", "smokeplume_s4", "night4_lsector3"):
            lines.append(f"| {k} | {v['mean_m']:.3f} | {v['median_m']:.3f} |")
    out = DATA / "results/sweep" / f"tables_{args.run}.md"
    out.write_text("\n".join(lines) + "\n")
    print(out)

    (DATA / "figures/sweep").mkdir(parents=True, exist_ok=True)
    for name, fn, ylabel in (("chamfer", chamfer, "BEV Chamfer, mean (m)"),
                             ("recall", recall, "pedestrian recall @ 1 m")):
        fig, ax = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 3.9), sharey=True)
        for a, cond in zip(ax, conds):
            for col in COLS:
                ys = [fn(cond, l, col) for l in [0] + CFG["levels"]]
                if all(y is None for y in ys):
                    continue
                xs = [x for x, y in zip(range(5), ys) if y is not None]
                a.plot(xs, [y for y in ys if y is not None], color=STYLE[col][0], ls=STYLE[col][1],
                       marker="o", ms=3.5, lw=1.6, label=col)
            a.axvspan(min(CFG["train_levels"]) - 0.5, max(CFG["train_levels"]) + 0.5, color="0.92", zorder=0)
            a.set_title({"lsector": "LiDAR-only sector block"}.get(cond, cond), fontsize=11)
            a.set_xticks(range(5), ["clean", "S1", "S2", "S3", "S4"])
            a.grid(alpha=0.3)
        ax[0].set_ylabel(ylabel)
        ax[-1].legend(fontsize=8)
        fig.suptitle(f"{ylabel} vs severity on {args.trace} (grey band = levels seen in training)", fontsize=11)
        fig.tight_layout()
        fig.savefig(DATA / "figures/sweep" / f"{name}_{args.run}.png", dpi=110)
        print(DATA / "figures/sweep" / f"{name}_{args.run}.png")


if __name__ == "__main__":
    main()
