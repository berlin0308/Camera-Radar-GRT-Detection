"""Hand-check sheets for two pseudo-GT teachers (10/16): one PNG per questioned box (fisheye frame with both teachers'
boxes projected, green = A, blue = B, yellow = the box in question; BEV panel of the staged above-ground LiDAR points
with the same boxes) and a CSV to fill in (answer column empty). Cases: A's far VRU boxes B does not confirm, B's
vehicles A does not confirm, B's VRU A does not confirm, and confirmed boxes as controls.

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 python detect/hand_check.py --a voxelnext_nusc_full:configs/det_teacher.yaml \
      --b openbox_fifth:configs/det_teacher_openbox.yaml --n 100 --out .../results/det3d/hand_check_fifth
"""
import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from bev.camera_geometry import Frames  # noqa: E402
from detect.camera_labels import LabelCamera, SegLabels, box_points  # noqa: E402
from detect.openbox_pilot import STAGE  # noqa: E402
from detect.run_lidar_detector import CLASSES  # noqa: E402
from detect.teacher_agreement import confirmed, load  # noqa: E402
from eval.figures import FOV, RMAX  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

QUOTA = {"A far VRU, B unconfirmed": 0.40, "B vehicle, A unconfirmed": 0.30, "B VRU, A unconfirmed": 0.15, "control (confirmed)": 0.15}
COL = {"A": (0, 200, 0), "B": (40, 90, 255), "Q": (255, 220, 0)}


def raw(det: str, cfg: str, trace: str):
    """Filtered 9-dim boxes, same rule as teacher_agreement.load (which keeps only xy)."""
    d = np.load(DATA / "cache/det" / det / trace / "det.npz")
    t = yaml.safe_load(open(REPO / cfg))
    th = np.array([t["classes"].get(c, {}).get("thresh", np.inf) for c in CLASSES])
    group = {c: g for g, cs in t["groups"].items() for c in cs}
    cls = np.array(CLASSES)[d["labels"] - 1]
    az = -np.degrees(np.arctan2(d["boxes"][:, 1], d["boxes"][:, 0])); r = np.hypot(d["boxes"][:, 0], d["boxes"][:, 1])
    keep = (d["scores"] >= th[d["labels"] - 1]) & (az > FOV[0]) & (az < FOV[1]) & (r < RMAX) & np.isin(cls, list(group))
    return d["boxes"][keep], np.array([group.get(c, "") for c in cls])[keep], d["frame"][keep], dict(zip(d["frames"].tolist(), d["frame_ts"].tolist()))


def corners(b):
    cx, cy, _, l, w, _, yaw = b[:7]
    c, s = np.cos(yaw), np.sin(yaw)
    d = np.array([[l, w], [l, -w], [-l, -w], [-l, w]]) / 2
    return np.c_[cx + d[:, 0] * c - d[:, 1] * s, cy + d[:, 0] * s + d[:, 1] * c]


def rect(cam, b):
    uv, ok = cam.pixels(box_points(b, n=2, shrink=1.0))
    if ok.sum() < 2:
        return None
    return int(uv[ok, 0].min()), int(uv[ok, 1].min()), int(uv[ok, 0].max()), int(uv[ok, 1].max())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--a", default="voxelnext_nusc_full:configs/det_teacher.yaml")
    p.add_argument("--b", default="openbox_fifth:configs/det_teacher_openbox.yaml")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (xa, ga, fa, ra, Fa), (xb, gb, fb, rb, Fb) = (load(*s.split(":"), args.trace) for s in (args.a, args.b))
    (Ba, Ga, Fra, ts_a), (Bb, Gb, Frb, _) = (raw(*s.split(":"), args.trace) for s in (args.a, args.b))
    common = Fa & Fb
    ma, mb = np.isin(fa, list(common)), np.isin(fb, list(common))
    xa, ga, fa, ra = xa[ma], ga[ma], fa[ma], ra[ma]; xb, gb, fb, rb = xb[mb], gb[mb], fb[mb], rb[mb]
    ca, cb = confirmed(xa, ga, fa, xb, gb, fb), confirmed(xb, gb, fb, xa, ga, fa)
    rng = np.random.default_rng(0)
    pools = {"A far VRU, B unconfirmed": [("A", k) for k in np.flatnonzero((ga == "vru") & (ra > 10) & ~ca)],
             "B vehicle, A unconfirmed": [("B", k) for k in np.flatnonzero((gb == "vehicle") & ~cb)],
             "B VRU, A unconfirmed": [("B", k) for k in np.flatnonzero((gb == "vru") & ~cb)],
             "control (confirmed)": [("A", k) for k in np.flatnonzero(ca)] + [("B", k) for k in np.flatnonzero(cb)]}
    cases = []
    for kind, pool in pools.items():
        n = min(len(pool), int(round(args.n * QUOTA[kind])))
        for j in rng.choice(len(pool), n, replace=False) if n else []:
            side, k = pool[j]
            x, g, f = (xa, ga, fa) if side == "A" else (xb, gb, fb)
            cases.append((kind, side, int(f[k]), x[k], g[k]))
    cases.sort(key=lambda c: c[2])  # the video reader only moves forward
    # staged rows: frame -> row (for the BEV points)
    sd = STAGE / args.trace
    frame_row = {}
    for f in sd.glob("*.npz"):
        frame_row[int(np.load(f)["frame"])] = int(f.stem)
    seg, cam, video = SegLabels(args.trace), LabelCamera(), Frames(DATA / "iq1m" / args.trace / "_camera/video.avi")
    rows = []
    for i, (kind, side, f, xy, g) in enumerate(cases):
        t = ts_a[f]
        img = cv2.cvtColor(video.get(seg.index(t)), cv2.COLOR_BGR2RGB)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.6, 1]})
        for B, G, Fr, key in ((Ba, Ga, Fra, "A"), (Bb, Gb, Frb, "B")):
            for b in B[Fr == f]:
                q = key == side and np.hypot(*(b[:2] - xy)) < 0.1
                rr = rect(cam, b)
                if rr:
                    cv2.rectangle(img, rr[:2], rr[2:], COL["Q"] if q else COL[key], 5 if q else 2)
                ax2.add_patch(Polygon(corners(b), closed=True, fill=False, lw=3 if q else 1.2, ec=np.array(COL["Q"] if q else COL[key]) / 255))
        ax1.imshow(img); ax1.axis("off")
        row = frame_row.get(f)
        if row is not None:
            z = np.load(sd / f"{row:05d}.npz"); pts = z["pts"]
            ax2.scatter(pts[:, 0], pts[:, 1], s=0.5, c="k", alpha=0.4)
        ax2.plot(0, 0, "r^"); ax2.set_xlim(-1, RMAX); ax2.set_ylim(-RMAX * 0.85, RMAX * 0.85); ax2.set_aspect("equal"); ax2.grid(alpha=0.3)
        ax2.set_xlabel("x forward (m)"); ax2.set_ylabel("y left (m)")
        q = {"A far VRU, B unconfirmed": "Is the yellow box a real pedestrian / cyclist?", "B vehicle, A unconfirmed": "Is the yellow box a real vehicle (not a reflection / wall / hedge)?",
             "B VRU, A unconfirmed": "Is the yellow box a real pedestrian / cyclist?", "control (confirmed)": "Control: is the yellow box a real object of its class?"}[kind]
        fig.suptitle(f"#{i:03d}  {kind}  |  {q}\nframe {f}, r = {np.hypot(*xy):.1f} m, group {g}; green = {args.a.split(':')[0]}, blue = {args.b.split(':')[0]}", fontsize=11)
        fig.tight_layout(); fig.savefig(out / f"{i:03d}.png", dpi=90); plt.close(fig)
        rows.append({"id": f"{i:03d}", "kind": kind, "side": side, "frame": f, "range_m": round(float(np.hypot(*xy)), 1), "group": g, "question": q, "answer (y/n/?)": ""})
    with open(out / "hand_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    from collections import Counter  # noqa: PLC0415
    print(Counter(c[0] for c in cases)); print("->", out, len(rows), "sheets")


if __name__ == "__main__":
    assert np.allclose(corners(np.array([0, 0, 0, 2, 1, 1, 0.0])), [[1, .5], [1, -.5], [-1, -.5], [-1, .5]])
    main()
