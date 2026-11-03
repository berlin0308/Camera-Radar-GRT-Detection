"""Eyeball the teacher disagreements (10/16): far VoxelNeXt pedestrians the lifted teacher does not confirm, shown as
image crops with the box projected (green) and the shipped person label (red), plus the lifted-only vehicles.

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 python detect/fig_disagreement.py --out .../disagreement_fifth.png
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from bev.camera_geometry import Frames  # noqa: E402
from detect.camera_labels import LabelCamera, SegLabels, box_points  # noqa: E402
from detect.teacher_agreement import confirmed, load  # noqa: E402
from iq1m_paths import DATA  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    (xa, ga, fa, ra, Fa), (xb, gb, fb, rb, Fb) = (load(*s.split(":"), args.trace) for s in
                                                  ("voxelnext_nusc_full:configs/det_teacher.yaml", "lifted_seg:configs/det_teacher_lifted.yaml"))
    da = np.load(DATA / "cache/det/voxelnext_nusc_full" / args.trace / "det.npz")
    db = np.load(DATA / "cache/det/lifted_seg" / args.trace / "det.npz")
    ca, cb = confirmed(xa, ga, fa, xb, gb, fb), confirmed(xb, gb, fb, xa, ga, fa)
    lf_ts = dict(zip(da["frames"].tolist(), da["frame_ts"].tolist()))
    seg, cam, video = SegLabels(args.trace), LabelCamera(), Frames(DATA / "iq1m" / args.trace / "_camera/video.avi")
    rng = np.random.default_rng(0)
    cases = []
    sel = np.flatnonzero((ga == "vru") & (ra > 10) & ~ca)
    for k in rng.choice(sel, args.n, replace=False):
        cases.append(("VoxelNeXt pedestrian, unconfirmed", da, int(fa[k]), xa[k], (0, 255, 0)))
    sel = np.flatnonzero((gb == "vehicle") & ~cb)
    for k in rng.choice(sel, args.n, replace=False):
        cases.append(("lifted vehicle, unconfirmed", db, int(fb[k]), xb[k], (255, 200, 0)))
    cases.sort(key=lambda c: c[2])  # the video reader only moves forward: read crops in frame order, plot after
    crops = []
    for title, d, f, xy, col in cases:
        m = (d["frame"] == f) & (np.hypot(*(d["boxes"][:, :2] - xy).T) < 0.1)
        b = d["boxes"][m][0]
        t = lf_ts[f]
        img = cv2.cvtColor(video.get(seg.index(t)), cv2.COLOR_BGR2RGB)
        s = cv2.resize(seg.at(t), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        img[s == 4] = (0.5 * img[s == 4] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        img[s == 7] = (0.6 * img[s == 7] + 0.4 * np.array([0, 90, 255])).astype(np.uint8)
        uv, ok = cam.pixels(box_points(b, n=2, shrink=1.0))
        if ok.sum() < 2:
            crops.append((title, f, xy, b, None)); continue
        u0, u1 = int(uv[ok, 0].min()), int(uv[ok, 0].max()); v0, v1 = int(uv[ok, 1].min()), int(uv[ok, 1].max())
        cv2.rectangle(img, (u0, v0), (u1, v1), col, 3)
        pad = max(120, (u1 - u0))
        crops.append((title, f, xy, b, img[max(0, v0 - pad):v1 + pad, max(0, u0 - pad):u1 + pad]))
    fig, axes = plt.subplots(2, args.n, figsize=(4.2 * args.n, 8))
    axes = axes.ravel()
    crops.sort(key=lambda c: (c[0], c[1]))
    for ax, (title, f, xy, b, crop) in zip(axes, crops):
        ax.axis("off")
        if crop is None:
            ax.set_title(f"{title}: box outside the image", fontsize=8); continue
        ax.imshow(crop)
        ax.set_title(f"{title}\nframe {f}, r = {np.hypot(*xy):.1f} m, size {b[3]:.1f}x{b[4]:.1f}x{b[5]:.1f}", fontsize=8)
    fig.suptitle("Green = VoxelNeXt pedestrian box (> 10 m) with no lifted counterpart; orange = lifted vehicle with no VoxelNeXt box. Red overlay = shipped person label, blue = vehicle label.", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print("->", args.out)


if __name__ == "__main__":
    main()
