"""Lifted teacher: camera 2D semantics projected onto the clean LiDAR points -> per-class 3D clusters -> boxes (10/16).

No model: every LiDAR point above the ground is projected into the fisheye image with the self-calibrated extrinsics
(detect/camera_labels.py::LabelCamera), reads I/Q-1M's shipped 2D label (`_camera/segment`, 160 x 160; id 4 person,
id 7 vehicle, verified 10/02), with a per-label-cell z-buffer so points more than OCCL_M behind the nearest point in
that cell get no label (occlusion). Points of one group within EPS metres are one object; its box is the min-area
rectangle of the points, its "score" the label purity of the cluster. Output in the VoxelNeXt teacher's det.npz
layout (`frame` = LiDAR frame index, labels in detect/run_lidar_detector.CLASSES order) so detect/occ_to_boxes.py
scores students against it unchanged: `--det lifted_seg --config configs/det_teacher_lifted.yaml`.

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 python detect/lifted_teacher.py --trace outdoor/fifth   (envs/pcdet)
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from detect.camera_labels import GRID, GROUP_OF_ID, LabelCamera, SegLabels  # noqa: E402
from detect.iq1m_lidar import DATA, LidarFrames  # noqa: E402
from detect.run_lidar_detector import CLASSES  # noqa: E402
from eval.figures import FOV, RMAX  # noqa: E402

CLASS_OF_GROUP = {"vru": CLASSES.index("pedestrian") + 1, "vehicle": CLASSES.index("car") + 1}  # det.npz label ids
EPS = {"vru": 0.4, "vehicle": 0.8}          # m, point-to-point link distance per group
MIN_PTS = {"vru": 12, "vehicle": 40}
OCCL_M = 1.0                               # a point this far behind the nearest point of its label cell is occluded
Z_MIN = 0.25                               # m above the *local* ground: drops the ground return
GROUND_CELL = (1.0, 5.0)                   # local ground = low percentile of z per (range m, azimuth deg) cell: handheld
                                           # pitch / road grade put the ground 1 m lower at 19 m than at 3 m (fifth row 9858)


def above_ground(pts: np.ndarray, h: float) -> np.ndarray:
    """bool per point: higher than the local ground (5th percentile of z in its 1 m x 5 deg cell, cells with >= 8
    points) by Z_MIN; cells without a ground estimate fall back to the global LiDAR height h."""
    r = np.hypot(pts[:, 0], pts[:, 1])
    az = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    cell = (r / GROUND_CELL[0]).astype(int) * 100 + ((az + 90) / GROUND_CELL[1]).astype(int)
    order = np.argsort(cell, kind="stable")
    uniq, start, count = np.unique(cell[order], return_index=True, return_counts=True)
    ground = np.full(len(pts), -h, np.float32)
    zs = pts[order, 2]
    for u, a, n in zip(uniq, start, count):
        if n >= 8:
            ground[order[a:a + n]] = np.percentile(zs[a:a + n], 5)
    return pts[:, 2] > ground + Z_MIN


def label_points(pts: np.ndarray, seg: np.ndarray, cam: LabelCamera) -> np.ndarray:
    """[N, 3] sensor-frame points -> label id per point (-1: outside the image or occluded)."""
    rc, ok = cam.cells(pts)
    lab = np.full(len(pts), -1, np.int16)
    if not ok.any():
        return lab
    cell = rc[ok, 0] * GRID + rc[ok, 1]
    r = np.linalg.norm(pts[ok, :2], axis=1)
    near = np.full(GRID * GRID, np.inf)
    np.minimum.at(near, cell, r)                                   # z-buffer per label cell
    vis = r <= near[cell] + OCCL_M
    idx = np.flatnonzero(ok)[vis]
    lab[idx] = seg[rc[idx, 0], rc[idx, 1]]
    return lab


def clusters(xyz: np.ndarray, eps: float, min_pts: int) -> list[np.ndarray]:
    if len(xyz) < min_pts:
        return []
    pairs = cKDTree(xyz[:, :2]).query_pairs(eps, output_type="ndarray")
    n = len(xyz)
    _, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)
    return [np.flatnonzero(lab == k) for k in np.unique(lab) if (lab == k).sum() >= min_pts]


def boxes_of(xyz: np.ndarray, members: np.ndarray, purity: float, group: str):
    (cx, cy), (a, b), ang = cv2.minAreaRect(xyz[members, :2].astype(np.float32))
    w, l = sorted((max(a, 0.1), max(b, 0.1)))
    yaw = np.radians(ang) + (np.pi / 2 if a < b else 0.0)
    z = xyz[members, 2]
    return [cx, cy, float((z.min() + z.max()) / 2), l, w, float(max(z.max() - z.min(), 0.2)), float(yaw), 0.0, 0.0], purity, CLASS_OF_GROUP[group]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--name", default="lifted_seg")
    p.add_argument("--limit", type=int, help="first N GT rows only (test)")
    args = p.parse_args()
    lf = LidarFrames(args.trace, with_rfl=False)
    gt_ts = np.load(DATA / "cache/lidar_bev/clean" / args.trace / "lidar_ts.npy")
    h = lf.ground_height()
    seg, cam = SegLabels(args.trace), LabelCamera()
    rows = range(len(gt_ts) if not args.limit else args.limit)
    out = {"boxes": [], "scores": [], "labels": [], "frame": [], "ts": []}
    frames, frame_ts, t0 = [], [], time.perf_counter()
    for k, row in enumerate(rows):
        i = int(np.argmin(np.abs(lf.ts - gt_ts[row])))
        if abs(lf.ts[i] - gt_ts[row]) > 1e-3 or i >= len(lf):
            continue
        pts = lf.points(i)[:, :3]
        az = -np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
        keep = (az > FOV[0]) & (az < FOV[1]) & (np.hypot(pts[:, 0], pts[:, 1]) < RMAX) & above_ground(pts, h)
        pts = pts[keep]
        lab = label_points(pts, seg.at(float(gt_ts[row])), cam)
        frames.append(i); frame_ts.append(float(lf.ts[i]))
        for group, ids in (("vru", [4]), ("vehicle", [7])):
            sel = np.isin(lab, ids)
            xyz = pts[sel]
            for m in clusters(xyz, EPS[group], MIN_PTS[group]):
                # purity: share of the cluster's neighbourhood (all labelled points within EPS) carrying the group's label
                near = cKDTree(pts[lab >= 0][:, :2]).query_ball_point(xyz[m, :2], EPS[group])
                nb = np.unique(np.concatenate([np.asarray(q, int) for q in near]))
                purity = float(np.isin(lab[lab >= 0][nb], ids).mean()) if len(nb) else 1.0
                b, s, c = boxes_of(xyz, m, purity, group)
                out["boxes"].append(b); out["scores"].append(s); out["labels"].append(c); out["frame"].append(i); out["ts"].append(float(lf.ts[i]))
        if k % 500 == 0:
            print(f"row {row}: {len(out['boxes'])} boxes so far, {time.perf_counter() - t0:.0f} s", flush=True)
    d = DATA / "cache/det" / args.name / args.trace
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "det.npz", frames=np.array(frames), frame_ts=np.array(frame_ts), boxes=np.array(out["boxes"], np.float32).reshape(-1, 9),
             scores=np.array(out["scores"], np.float32), labels=np.array(out["labels"], np.int16), frame=np.array(out["frame"], np.int32), ts=np.array(out["ts"]))
    json.dump({"trace": args.trace, "model": "lifted_seg (camera 2D labels -> LiDAR points -> clusters)", "frames_run": len(frames),
               "lidar_height_m": h, "eps": EPS, "min_pts": MIN_PTS, "occlusion_m": OCCL_M, "z_min": Z_MIN,
               "label_ids": {k: v for k, v in GROUP_OF_ID.items()}, "classes": CLASSES, "score": "label purity of the cluster neighbourhood"},
              open(d / "meta.json", "w"), indent=2)
    n = np.array(out["labels"])
    print(f"-> {d}: {len(frames)} frames, {len(n)} boxes (vru {(n == CLASS_OF_GROUP['vru']).sum()}, vehicle {(n == CLASS_OF_GROUP['vehicle']).sum()}), {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    assert len(clusters(np.array([[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [5, 5, 0]], float), 0.3, 3)) == 1
    main()
