"""Slide #161 B (10/21): is the low detection recall concentrated far away? An analysis of the protocol-v3 heads; it
changes no result.

  range    per fold / seed / method / detection row and class: teacher boxes, recall and precision by range band
           (<= 10 m, 10-22.4 m) at each head's validation-chosen settings -> results/sweep/det_range.md
  frames   50 random test frames (seed 0) rendered for a by-eye teacher check: the camera frame next to the BEV with
           the clean LiDAR, the OpenBox teacher boxes and RAA (R+C)'s head boxes (seed 0, clean row) ->
           video/render/det_teacher_check/frame_<k>_<trace>_<row>.png

  python detect/det_range_analysis.py range
  python detect/det_range_analysis.py frames
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from detect.bev_box_head import GROUPS, RADIUS  # noqa: E402
from detect.head_v3 import DET_ROWS, _unflat, nms, teacher  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

FOLDS = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}
METHODS = {"r": "R", "c": "C", "l": "L", "ralf_rc": "RALF (R+C)", "raa_rc": "RAA (R+C)", "ralf_rcl": "RALF (R+C+L)", "raa_rcl": "RAA (R+C+L)"}
BANDS = [(0.0, 10.0), (10.0, 22.4)]


def band(x, y) -> int:
    r = float(np.hypot(x, y))
    return 0 if r <= BANDS[0][1] else 1


def match_frame(preds, truth, g):
    """Greedy by score: -> per teacher box matched flag, per prediction tp flag (class g)."""
    ps = sorted((p for p in preds if p[0] == g), key=lambda p: -p[1])
    tb = [b for b in truth if b[0] == g]
    used, tp = np.zeros(len(tb), bool), []
    for p in ps:
        d = np.array([np.hypot(b[1] - p[2], b[2] - p[3]) for b in tb]) if tb else np.zeros(0)
        if len(d):
            d[used] = np.inf
            j = int(d.argmin())
            if d[j] < RADIUS[g]:
                used[j] = True; tp.append(True); continue
        tp.append(False)
    return tb, used, ps, tp


def range_table() -> None:
    out = ["# Detection recall / precision by range (slide #161 B; protocol-v3 heads at their validation-chosen settings)\n",
           "Bands: near ≤ 10 m, far 10–22.4 m (teacher box centre range for recall, predicted box range for precision). "
           "n = teacher boxes in the band over the fold's test frames.\n"]
    for fold, traces in FOLDS.items():
        for s in (0, 1):
            out += [f"## {fold}, seed {s}\n", "| row | method | VRU n near / far | VRU recall near / far | VRU precision near / far | "
                    "vehicle n near / far | vehicle recall near / far | vehicle precision near / far |", "|---|---|---|---|---|---|---|---|"]
            for row in DET_ROWS:
                for m, lab in METHODS.items():
                    run = f"head_{m}_{fold}_s{s}"
                    j = DATA / "results/det3d" / f"{run}.json"
                    if not j.exists():
                        continue
                    js = json.load(open(j))
                    if row not in js["test"]:
                        continue
                    sel = js["selection"]["head"]
                    st = {g: np.zeros((2, 4)) for g in GROUPS}   # per band: teacher, matched, pred, tp
                    for t in traces:
                        z = np.load(DATA / "results/det3d" / run / "raw" / f"{row}__{t.replace('/', '_')}.npz")
                        rows = z["rows"].tolist()
                        hb, tt = _unflat(z["head"], len(rows)), teacher(t)
                        for i, r in enumerate(rows):
                            if r not in tt:
                                continue
                            pr = [p for p in nms(hb[i], {h: sel[h]["nms"] for h in GROUPS}) if p[1] >= sel[p[0]]["thr"]]
                            for g in GROUPS:
                                tb, used, ps, tp = match_frame(pr, tt[r], g)
                                for b, u in zip(tb, used):
                                    k = band(b[1], b[2]); st[g][k, 0] += 1; st[g][k, 1] += u
                                for p, f in zip(ps, tp):
                                    k = band(p[2], p[3]); st[g][k, 2] += 1; st[g][k, 3] += f
                    f = lambda a, b: f"{a / b:.2f}" if b else "—"  # noqa: E731
                    cells = []
                    for g in GROUPS:
                        x = st[g]
                        cells += [f"{int(x[0, 0])} / {int(x[1, 0])}", f"{f(x[0, 1], x[0, 0])} / {f(x[1, 1], x[1, 0])}",
                                  f"{f(x[0, 3], x[0, 2])} / {f(x[1, 3], x[1, 2])}"]
                    ref = " †" if js["test"][row]["reference_only"] else ""
                    out.append(f"| {row} | {lab}{ref} | " + " | ".join(cells) + " |")
            out.append("")
    out.append("† LiDAR not degraded: reference only.\n")
    p = DATA / "results/sweep/det_range.md"
    p.write_text("\n".join(out) + "\n")
    print("\n".join(out[:30]))
    print("->", p)


def frames(n: int = 50) -> None:
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from detect.occ_to_boxes import cell_xy
    rng = np.random.default_rng(0)
    pool = [(t, r) for tr in FOLDS.values() for t in tr for r in sorted(teacher(t))]
    pick = [pool[k] for k in sorted(rng.choice(len(pool), n, replace=False))]
    out = REPO / "video/render/det_teacher_check"
    out.mkdir(parents=True, exist_ok=True)
    fold_of = {t: f for f, tr in FOLDS.items() for t in tr}
    raw_cache, sel_cache = {}, {}
    xy = cell_xy()

    def corners(x, y, l, w, yaw):
        c, s_ = np.cos(yaw), np.sin(yaw)
        d = np.array([[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2]])
        return d @ np.array([[c, s_], [-s_, c]]) + [x, y]

    for k, (t, r) in enumerate(pick):
        run = f"head_raa_rc_{fold_of[t]}_s0"
        if t not in raw_cache:
            z = np.load(DATA / "results/det3d" / run / "raw" / f"clean__{t.replace('/', '_')}.npz")
            raw_cache[t] = dict(zip(z["rows"].tolist(), _unflat(z["head"], len(z["rows"]))))
            sel_cache[t] = json.load(open(DATA / "results/det3d" / f"{run}.json"))["selection"]["head"]
        sel = sel_cache[t]
        pred = [p for p in nms(raw_cache[t].get(r, []), {h: sel[h]["nms"] for h in GROUPS}) if p[1] >= sel[p[0]]["thr"]]
        occ = np.unpackbits(np.asarray(np.load(DATA / "cache/lidar_bev/clean" / t / "occ.npy", mmap_mode="r")[r]), axis=-1, count=256).astype(bool)
        img = cv2.imread(str(DATA / "cache/det3d/openbox_pilot_in" / t / f"{r:05d}.jpg"))
        fig, ax = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [1.6, 1]})
        if img is not None:
            ax[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax[0].set_axis_off()
        ax[0].set_title(f"{t} row {r}")
        p = xy[occ]
        ax[1].scatter(p[:, 1], p[:, 0], s=1, c="0.6")
        for g, x, y, l, w, yaw in teacher(t)[r]:
            ax[1].add_patch(Polygon(corners(x, y, l, w, yaw)[:, ::-1], fill=False, ec="tab:orange" if g == "vru" else "tab:blue", lw=2))
        for g, sc, x, y, l, w, yaw in pred:
            ax[1].add_patch(Polygon(corners(x, y, l, w, yaw)[:, ::-1], fill=False, ec="tab:orange" if g == "vru" else "tab:blue", lw=1, ls="--"))
        ax[1].set_xlim(23, -23); ax[1].set_ylim(0, 23); ax[1].set_aspect("equal")
        ax[1].set_title("BEV (x forward, left = +y): solid = teacher, dashed = RAA (R+C) head; orange VRU, blue vehicle")
        fig.tight_layout()
        fig.savefig(out / f"frame_{k:02d}_{t.replace('/', '_')}_{r:05d}.png", dpi=80)
        plt.close(fig)
    print(f"{n} frames -> {out}")


if __name__ == "__main__":
    assert band(3.0, 4.0) == 0 and band(10.0, 6.0) == 1
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["range", "frames"])
    a = ap.parse_args()
    range_table() if a.stage == "range" else frames()
