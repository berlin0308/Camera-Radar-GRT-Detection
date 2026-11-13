"""One REAL frame per condition for the deck: camera | LiDAR GT | R-GRT | C+R-CFAR | C+R-GRT BEV maps at the formal thresholds, with each map's Chamfer.

Frame rule (fixed in this file before any map was rendered): among the condition's test rows in primary windows (realworld/segments.py labels,
docs/designs/v4-realworld.md section 2), take the row whose per-frame Chamfer difference C+R-GRT - C+R-CFAR is closest to the median of that difference
over the condition; ties go to the earliest (capture, row). A typical frame, not a best case. Reads only the stored logits and records of the capture
store (realworld/v4_forward.py, v4_score.py); no GPU, nothing re-scored. Maps: the stored uint8 logit levels at the column's fold-fifth `cd_min`
(the formal opoints.json), exactly what the records scored; R-GRT is GRT's own probability map at its threshold.

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 SCOREBOARD_PROFILE=v31 SCOREBOARD_ROOT=$CAPSTONE_ROOT/data_s4/realworld_v4/scoreboard_v4 \
    python realworld/v4_figure.py --segments <labels dir> --out <dir>          # <dir>/v4_realworld_{night,day}.png + frames.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from realworld.v4_score import FOLD, MODE, SEED, key_of, load, opoint, primary_mask  # noqa: E402



def pick(cands: list) -> tuple:
    """cands: [(trace, row index in the records, diff)] -> the entry closest to the median diff; ties: earliest (trace, row)."""
    d = np.array([c[2] for c in cands])
    med = float(np.median(d))
    best = min(cands, key=lambda c: (abs(c[2] - med), c[0], c[1]))
    return best, med


def choose(cond: str, traces: list, seg_dir: Path) -> dict:
    cands = []
    for t in traces:
        seg = json.load(open(seg_dir / f"{t.split('/')[-1]}.json"))
        g, c = load("sbev_grt", t), load("sbev_cfar", t)
        keep = primary_mask(g["ts"], seg)
        cands += [(t, int(i), float(g["cd"][i] - c["cd"][i])) for i in np.flatnonzero(keep)]
    (t, i, diff), med = pick(cands)
    return {"condition": cond, "trace": t, "record_index": i, "gt_row": int(load("sbev_grt", t)["row"][i]), "diff": diff, "median_diff": med, "candidates": len(cands)}


def bev_map(col: str, trace: str, i: int, thr: float) -> np.ndarray:
    from scoreboard.defs import ROOT, threshold_level, to_full
    from scoreboard.store import LogitReader
    f = ROOT / "logits/realworld" / FOLD / f"s{SEED}" / f"{col}_{MODE}" / key_of(col) / trace.replace("/", "_")
    r = LogitReader(f)
    m = to_full(r.frame(i) >= threshold_level(thr))
    r.close()
    return m


def camera_image(trace: str, row: int) -> np.ndarray:
    import cv2
    from camnet.data import TraceFrames
    from iq1m_paths import DATA
    tf = TraceFrames(trace, need_gt=False)
    cap = cv2.VideoCapture(str(DATA / "iq1m" / trace / "camera/video.avi"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(tf.cam_idx[row]))
    ok, img = cap.read()
    if not ok:
        raise SystemExit(f"{trace} row {row}: camera frame not readable")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def render(sel: dict, op: dict, out: Path) -> dict:
    """Deck palette (eval/style.py, docs/design-system.md), 1920 px wide, text >= 10 pt. Top row source mode (the deck default): GT ink, R-GRT in
    radar red, each fusion map cell by cell in the colour of the single sensors that also predict it (R-GRT for radar, C for camera; both = R+C
    stripes, neither = muted). Bottom row error mode: TP grey-teal, FP orange, FN = GT in ink. Helpers from eval/deck_figures.py."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from eval import deck_figures as DF
    from eval.style import FP, MUTED, TP, apply, ink, mix_patches
    from scoreboard.defs import gt_frame
    apply("light")
    t, i, row = sel["trace"], sel["record_index"], sel["gt_row"]
    gt = gt_frame(t, row)
    maps = {col: bev_map(col, t, i, opoint(op, col)) for col in ("rgrt", "sbev_c", "sbev_cfar", "sbev_grt")}
    cds = {col: float(load(col, t)["cd"][i]) for col in ("rgrt", "sbev_c", "sbev_cfar", "sbev_grt")}
    fig = plt.figure(figsize=(19.2, 8.4), dpi=100)
    g = fig.add_gridspec(2, 5, width_ratios=[1.75, 1, 1, 1, 1], hspace=0.22, wspace=0.08, left=0.01, right=0.995, top=0.95, bottom=0.22)
    DF.photo(fig.add_subplot(g[:, 0]), camera_image(t, row), f"REAL {sel['condition']}: camera ({t.split('/')[-1]}, row {row})")
    fig.axes[0].title.set_fontsize(13)
    panels = [("rgrt", "R-GRT"), ("sbev_cfar", "C+R-CFAR (5 sweeps)"), ("sbev_grt", "C+R-GRT")]
    a = fig.add_subplot(g[0, 1])
    DF.source_map(a, np.zeros_like(gt), gt, maps["rgrt"], maps["sbev_c"])
    a.set_title("LiDAR GT", fontsize=13)
    a = fig.add_subplot(g[1, 1])
    DF.source_map(a, maps["sbev_c"], np.zeros_like(gt), maps["rgrt"], maps["sbev_c"], own="C")
    a.set_title(f"C (camera only): {cds['sbev_c']:.2f} m", fontsize=13)
    for k, (col, name) in enumerate(panels, start=2):
        a = fig.add_subplot(g[0, k])
        if col == "rgrt":
            DF.source_map(a, maps[col], gt, maps["rgrt"], maps["sbev_c"], own="R")
        else:
            DF.source_map(a, maps[col], gt, maps["rgrt"], maps["sbev_c"])
        a.set_title(f"{name}: {cds[col]:.2f} m", fontsize=13)
        a = fig.add_subplot(g[1, k])
        DF.error_map(a, maps[col], gt)
        a.set_title(f"{name}, errors", fontsize=13)
    for a in fig.axes[1:]:
        a.tick_params(labelsize=10)
    src = [Patch(**mix_patches("R", "light")[0], label="radar (R-GRT also predicts it)"), Patch(**mix_patches("C", "light")[0], label="camera (C also predicts it)"),
           Patch(**mix_patches("R+C", "light")[0], label="both"), Patch(color=MUTED["light"], label="neither"),
           Line2D([], [], marker="s", color=ink("light"), ls="", ms=6, label="LiDAR GT")]
    err = [Patch(color=TP["light"], label="TP (GT within 0.5 m)"), Patch(color=FP["light"], label="FP (no GT within 0.5 m)"),
           Line2D([], [], marker="s", color=ink("light"), ls="", ms=6, label="GT (uncovered = FN)")]
    src = [Patch(color="none", label="Top row, source mode:")] + src
    err = [Patch(color="none", label="Bottom row, error mode:")] + err
    fig.legend(handles=src, ncol=6, loc="lower center", frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.115), handletextpad=0.5, columnspacing=1.6)
    fig.legend(handles=err, ncol=4, loc="lower center", frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.07), handletextpad=0.5, columnspacing=1.6)
    import textwrap
    fig.text(0.01, 0.008, textwrap.fill(f"REAL capture, protocol v4, fold-fifth models at their clean-validation thresholds; per-frame Chamfer in each title. Frame rule (fixed before rendering): "
             f"the primary-window test row whose C+R-GRT - C+R-CFAR Chamfer is closest to the {sel['condition']} median "
             f"({sel['median_diff']:+.2f} m over {sel['candidates']} rows; this row {sel['diff']:+.2f} m).", 215), fontsize=11, va="bottom")
    p = out / f"v4_realworld_{sel['condition']}.png"
    fig.savefig(p, dpi=100)
    plt.close(fig)
    return {**sel, "chamfer_m": cds, "png": str(p)}


def main() -> None:
    from iq1m_paths import SWEEP_DATA
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--segments", type=Path, required=True)
    ap.add_argument("--opoints", type=Path, default=SWEEP_DATA / "scoreboard_v4/opoints.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conditions", nargs="+", default=["night", "day"])
    a = ap.parse_args()
    caps = yaml.safe_load(open(REPO / "configs/realworld_v4.yaml"))["captures"]
    op = json.load(open(a.opoints))
    a.out.mkdir(parents=True, exist_ok=True)
    rep = [render(choose(c, [f"realworld/{k}" for k, v in caps.items() if v == c], a.segments), op, a.out) for c in a.conditions]
    json.dump(rep, open(a.out / "frames.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
