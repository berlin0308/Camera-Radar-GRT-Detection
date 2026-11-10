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

PANELS = (("rgrt", "R-GRT"), ("sbev_cfar", "C+R-CFAR (5 sweeps)"), ("sbev_grt", "C+R-GRT"))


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


def xy(mask: np.ndarray):
    from scoreboard.defs import RES
    az, r = np.nonzero(mask)
    a = np.radians(-90.0 + 180.0 * az / (mask.shape[0] - 1))
    return r * RES * np.sin(a), r * RES * np.cos(a)            # x right, y forward (BEV azimuth negative = left)


def render(sel: dict, op: dict, out: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scoreboard.defs import gt_frame
    t, i, row = sel["trace"], sel["record_index"], sel["gt_row"]
    gt = gt_frame(t, row)
    cds = {col: float(load(col, t)["cd"][i]) for col, _ in PANELS}
    fig, ax = plt.subplots(1, 5, figsize=(25, 5.2), gridspec_kw={"width_ratios": [1.9, 1, 1, 1, 1]})
    ax[0].imshow(camera_image(t, row))
    ax[0].set_title(f"REAL {sel['condition']}: camera ({t.split('/')[-1]}, row {row})", fontsize=11)
    ax[0].axis("off")
    gx, gy = xy(gt)
    for k, (col, name) in enumerate([(None, "LiDAR GT")] + list(PANELS), start=1):
        a = ax[k]
        if col is None:
            a.scatter(gx, gy, s=1.2, c="k", linewidths=0)
            a.set_title("LiDAR GT (clean single frame)", fontsize=11)
        else:
            px, py = xy(bev_map(col, t, i, opoint(op, col)))
            a.scatter(gx, gy, s=1.0, c="0.8", linewidths=0)
            a.scatter(px, py, s=1.2, c="tab:red" if col == "sbev_cfar" else "tab:blue", linewidths=0)
            a.set_title(f"{name}: Chamfer {cds[col]:.2f} m", fontsize=11)
        a.set_xlim(-19, 19)
        a.set_ylim(0, 22.4)
        a.set_aspect("equal")
        a.tick_params(labelsize=8)
        a.plot([0, 22.4 * np.sin(np.radians(-55.9))], [0, 22.4 * np.cos(np.radians(55.9))], c="0.6", lw=0.6)
        a.plot([0, 22.4 * np.sin(np.radians(56.3))], [0, 22.4 * np.cos(np.radians(56.3))], c="0.6", lw=0.6)
    fig.text(0.01, 0.01, f"REAL capture, protocol v4, fold-fifth models at their clean-validation thresholds; grey = LiDAR GT. Frame rule (fixed before rendering): "
             f"the primary-window test row whose C+R-GRT - C+R-CFAR Chamfer is closest to the {sel['condition']} median "
             f"({sel['median_diff']:+.2f} m over {sel['candidates']} rows; this row {sel['diff']:+.2f} m).", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    p = out / f"v4_realworld_{sel['condition']}.png"
    fig.savefig(p, dpi=110)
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
