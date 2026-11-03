"""Eyeball figure for the lifted teacher vs VoxelNeXt (10/16): per GT row, the camera frame with the shipped 2D labels
and the projected labelled LiDAR points, and the BEV with both teachers' boxes.

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 python detect/fig_lifted_teacher.py --rows 9858 2000 7300 5000 --out .../lifted_samples.png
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
import yaml  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from bev.camera_geometry import Frames  # noqa: E402
from detect.lifted_teacher import EPS, FOV, MIN_PTS, RMAX, LabelCamera, LidarFrames, SegLabels, above_ground, boxes_of, clusters, label_points  # noqa: E402
from detect.run_lidar_detector import CLASSES  # noqa: E402
from detect.vis_lidar_detector import corners_bev, sensor_to_fan  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

COL = {4: (255, 60, 60), 7: (60, 120, 255)}  # person red, vehicle blue (RGB)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--rows", type=int, nargs="+", default=[9858, 2000, 7300, 5000])
    p.add_argument("--out", required=True)
    args = p.parse_args()
    lf = LidarFrames(args.trace, with_rfl=False)
    gt_ts = np.load(DATA / "cache/lidar_bev/clean" / args.trace / "lidar_ts.npy")
    h = lf.ground_height()
    seg, cam = SegLabels(args.trace), LabelCamera()
    video = Frames(DATA / "iq1m" / args.trace / "_camera/video.avi")
    d = np.load(DATA / "cache/det/voxelnext_nusc_full" / args.trace / "det.npz")
    t = yaml.safe_load(open(REPO / "configs/det_teacher.yaml"))
    th = np.array([t["classes"].get(c, {}).get("thresh", np.inf) for c in CLASSES])
    fig, axes = plt.subplots(len(args.rows), 2, figsize=(20, 5.6 * len(args.rows)), gridspec_kw={"width_ratios": [1.6, 1]})
    for (ai, aj), row in zip(axes, sorted(args.rows)):
        tt = float(gt_ts[row])
        i = int(np.argmin(np.abs(lf.ts - tt)))
        pts = lf.points(i)[:, :3]
        az = -np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
        keep = (az > FOV[0]) & (az < FOV[1]) & (np.hypot(pts[:, 0], pts[:, 1]) < RMAX) & above_ground(pts, h)
        P = pts[keep]
        s = seg.at(tt)
        lab = label_points(P, s, cam)
        # camera panel: frame + label overlay + projected labelled points
        img = cv2.cvtColor(video.get(seg.index(tt)), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        over = img.copy()
        big = cv2.resize(s, (W, H), interpolation=cv2.INTER_NEAREST)
        for k, c in COL.items():
            over[big == k] = (0.55 * over[big == k] + 0.45 * np.array(c)).astype(np.uint8)
        uv, ok = cam.pixels(P)
        for k, c in COL.items():
            m = ok & (lab == k)
            for u, v in uv[m].astype(int):
                cv2.circle(over, (int(u), int(v)), 3, c, -1)
        ai.imshow(over)
        ai.set_title(f"row {row}: shipped 2D labels (red = person, blue = vehicle) + labelled LiDAR points ({int((lab == 4).sum())} person, {int((lab == 7).sum())} vehicle)", fontsize=10)
        ai.axis("off")
        # BEV panel
        xy = sensor_to_fan(P[:, :2])
        aj.scatter(xy[:, 0], xy[:, 1], s=1, c="lightgray", lw=0)
        for k, c in COL.items():
            m = lab == k
            aj.scatter(xy[m, 0], xy[m, 1], s=4, color=np.array(c) / 255, lw=0)
        vn = (d["frame"] == i) & (d["scores"] >= th[d["labels"] - 1])
        for b, c in zip(d["boxes"][vn], np.array(CLASSES)[d["labels"][vn] - 1]):
            aj.add_patch(Polygon(sensor_to_fan(corners_bev(b)), fill=False, lw=1.6, color="k"))
            aj.text(-b[1], b[0] + 0.6, c[:3], fontsize=8, ha="center")
        n_l = 0
        for g, ids in (("vru", [4]), ("vehicle", [7])):
            xyz = P[np.isin(lab, ids)]
            for m in clusters(xyz, EPS[g], MIN_PTS[g]):
                b, _, _ = boxes_of(xyz, m, 1.0, g)
                aj.add_patch(Polygon(sensor_to_fan(corners_bev(np.array(b))), fill=False, lw=1.6, ls="--", color=np.array(COL[ids[0]]) / 255))
                n_l += 1
        aj.set_xlim(-18, 18); aj.set_ylim(0, 22.4); aj.set_aspect("equal"); aj.grid(alpha=0.2)
        aj.set_title(f"BEV: VoxelNeXt boxes (black, {int(vn.sum())}) vs lifted boxes (dashed, {n_l})", fontsize=10)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print("->", args.out)


if __name__ == "__main__":
    main()
