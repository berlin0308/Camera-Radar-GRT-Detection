"""Contact sheets: predictions against GT and the fixed map on sampled test frames, per row and fold, so a person can look at them.
PNG under sheets/<fold>/<row>.png; a Hahner row's name and title are marked (rule 11).

  python -m scoreboard.sheets [--jobs 12]
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from eval.style import MUTED, bev_colours, ink, stripe_period_m
from scoreboard import store
from scoreboard.defs import DATA, FOLDS, FOV_COLS, N_RNG, ROOT, SCEN, dev_only, input_key, nc_derived, threshold_level, to_full, unpack
from scoreboard.metrics import COL, frame_record, points
from scoreboard.store import LogitReader

FRAMES = 6
AXIS_PX = 190   # a panel is about 190 px wide at the sheet's dpi; stripes get the period that draws 8 px there (small panels need a fine period)
SEED = 0
# (label, method, mode, sensors the panel uses: None = no sensor, drawn muted)
PANELS = [("GT", None, None, None), ("fixed_cd", None, None, None), ("R (prob >= 3)", "R", None, "R"), ("GRLF R+C", "ralf", "CR", "R+C"), ("CAPRA R+C", "raa_rc", "CR", "R+C"), ("GRLF R+C+L", "ralf", "CLR", "R+C+L"), ("CAPRA R+C+L", "raa_rcl", "CLR", "R+C+L"), ("CAPRA R+C F-max", "raa_rc", "CR", "R+C")]


def sheet(args) -> str:
    fold, row, op, out_dir = args
    tag = "__NOT-FOR-OSHKOSH" if nc_derived(row) else ""
    out = Path(out_dir) / fold / f"{row}{tag}.png"
    if out.exists():
        return str(out)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scoreboard.baselines import map_of
    from scoreboard.tier1 import SingleSource
    sel = json.load(open(ROOT / "baselines" / fold / "selection.json"))
    order = np.load(ROOT / "baselines" / fold / "orders" / "fixed.npy")
    fixed = map_of(order, sel["fixed"]["n_cd"])
    t = dev_only(FOLDS[fold])[0]
    t2 = t.replace("/", "_")
    gt = np.load(DATA / "cache/lidar_bev/clean" / t / "occ.npy", mmap_mode="r")
    readers = {}
    for lab, m, mode, _ in PANELS:
        if m and m != "R":
            readers[lab] = LogitReader(ROOT / "logits/test" / fold / f"s{SEED}" / f"{m}_{mode}" / input_key(row, mode) / t2)
    r0 = next(iter(readers.values()))
    idx = np.linspace(0, len(r0) - 1, FRAMES + 2).astype(int)[1:-1]
    src = SingleSource("R", SCEN[row], t)
    fig, axes = plt.subplots(FRAMES, len(PANELS), figsize=(2.1 * len(PANELS), 2.0 * FRAMES), dpi=100, squeeze=False)
    for a, i in zip(axes, idx):
        rw = int(r0.rows[i])
        g = unpack(gt[rw]) & to_full(np.ones((len(FOV_COLS), N_RNG), bool))
        for ax, (lab, m, mode, sensors) in zip(a, PANELS):
            if lab == "GT":
                p = g
            elif lab == "fixed_cd":
                p = fixed
            elif m == "R":
                p = src.frame(rw)
            else:
                col = f"{m}_{mode}"
                which = "fmax" if lab.endswith("F-max") else "r1"
                p = to_full(readers[lab].frame(i) >= threshold_level(op[fold][f"s{SEED}"][col][which]))
            x, _ = points(p)
            gx, _ = points(g)
            if lab != "GT" and sensors:
                px, py, col = bev_colours(p, sensors, "light", period_m=stripe_period_m(AXIS_PX, period_px=8))   # mixes: recipe stripes, never the mix colour
                ax.scatter(px, py, s=0.8, c=list(col), linewidths=0)
            elif lab != "GT":
                ax.scatter(x[:, 1] * 0.0874, x[:, 0] * 0.0874, s=0.8, c=MUTED["light"], linewidths=0)
            ax.scatter(gx[:, 1] * 0.0874, gx[:, 0] * 0.0874, s=0.2 if lab != "GT" else 0.4, c=ink("light"), linewidths=0, zorder=3)   # GT on top, black; smaller than the prediction cell so an exact match still shows its colour
            rec = frame_record(p, g)
            ax.set_title(f"{lab}\nCD {rec[COL['chamfer_m']]:.2f} F {rec[COL['f05']]:.2f}" if lab != "GT" else f"GT row {rw}", fontsize=7)
            ax.set_xlim(-20, 20), ax.set_ylim(-1, 22.4), ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"{fold} / {row} / seed {SEED}: GT black, prediction coloured by the sensors it uses (design system), ±56° and ≤ 22.4 m. Exploratory. {'Hahner LiDAR row: not for the Oshkosh deliverable.' if tag else ''}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.tmp.png")
    fig.savefig(tmp)
    plt.close(fig)
    tmp.replace(out)
    if Path(out_dir) == ROOT / "sheets":    # a copy written elsewhere (--out) never enters the formal manifest
        store.manifest_add(out, "sheet", {"fold": fold, "row": row, "seed": SEED, "nc_derived": nc_derived(row)}, FRAMES)
    for r in readers.values():
        r.close()
    return str(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default=str(ROOT / "sheets"), help="folder for the PNGs; the default is the formal store, where an existing PNG is never overwritten (so old sheets keep the old colours)")
    ap.add_argument("--folds", nargs="*", choices=list(FOLDS), default=list(FOLDS))
    ap.add_argument("--rows", nargs="*", choices=list(SCEN), default=list(SCEN))
    a = ap.parse_args()
    op = json.load(open(ROOT / "opoints.json"))
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        for k, o in enumerate(pool.imap_unordered(sheet, [(f, r, op, a.out) for f in a.folds for r in a.rows])):
            print(k + 1, o, flush=True)
    print("SHEETS DONE", flush=True)
