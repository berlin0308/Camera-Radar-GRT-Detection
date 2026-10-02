"""Occupancy -> boxes ("student") and recall against the LiDAR-detector pseudo-GT ("teacher").

No off-the-shelf occupancy -> 3D-detection converter exists (see docs/experiments.md 2026-09-29), so
this is the training-free baseline: occupied BEV cells -> Cartesian points -> connected components
within `--eps` m (scipy KD-tree) -> minimum-area rectangle (cv2) -> class by footprint size.
Any BEV cache (`data/cache/<...>/<trace>/occ.npy`, packed bool [N, 1024 az, 256 rng]) can be the
student: clean L (upper bound), L with a blocked sector, R, C, fusion LR.

Scoring (no labels): a teacher box (configs/det_teacher.yaml thresholds, inside the eval region) is
*found* if a student box of the same group (vehicle / vru) has its centre within `match_radius_m`.
Recall = found / teacher boxes; precision = student boxes that touch any teacher box / student boxes.
`--sector` restricts the teacher boxes to those inside the persistent occluded sector of that frame
(augment/lidar_corrupt.py, v2) - the cells the LiDAR cannot see, which is the Oshkosh question.

Usage (env envs/pcdet):
  python detect/occ_to_boxes.py --trace outdoor/fifth --det voxelnext_nusc_dense \
      --student L_clean=lidar_bev/clean L_sector60=lidar_bev/sector60 R=radar_bev/clean \
                LR_sector60=fusion_bev/pilot_rl/sector60/LR C=camera_bev/depth_pro --sector 60
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from augment.lidar_corrupt import sector_mask  # noqa: E402
from detect.iq1m_lidar import DATA, LidarFrames  # noqa: E402
from detect.run_lidar_detector import CLASSES  # noqa: E402
from eval.figures import FOV, N_AZ, N_RNG, RES, RMAX  # noqa: E402

# size rules on the min-area rectangle (w <= l), metres
RULES = {"vru": lambda w, l: l <= 1.4 and w <= 1.0, "vehicle": lambda w, l: 2.0 <= l <= 8.0 and 0.8 <= w <= 3.2}

_AZ_BEV = np.linspace(-90, 90, N_AZ)  # BEV column -> degrees, index 0 = left
_XY = None


def cell_xy() -> np.ndarray:
    """[N_AZ, N_RNG, 2] sensor-frame (x fwd, y left) centre of every BEV cell."""
    global _XY
    if _XY is None:
        r = (np.arange(N_RNG) + 0.5) * RES
        az = np.radians(-_AZ_BEV)  # sensor azimuth: left positive
        _XY = np.stack([np.cos(az)[:, None] * r[None], np.sin(az)[:, None] * r[None]], -1)
    return _XY


def occ_to_boxes(occ: np.ndarray, eps: float = 0.5, min_cells: int = 3) -> list[dict]:
    """bool [N_AZ, N_RNG] -> [{x, y, w, l, yaw, cls, n}] in the sensor frame; cls in vru / vehicle / other."""
    fov_cols = (_AZ_BEV > FOV[0]) & (_AZ_BEV < FOV[1])
    pts = cell_xy()[occ & fov_cols[:, None]]
    if len(pts) < min_cells:
        return []
    pairs = cKDTree(pts).query_pairs(eps, output_type="ndarray")
    n = len(pts)
    adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(adj, directed=False)
    out = []
    for k in np.unique(lab):
        p = pts[lab == k].astype(np.float32)
        if len(p) < min_cells:
            continue
        (cx, cy), (a, b), ang = cv2.minAreaRect(p)
        w, l = sorted((max(a, RES), max(b, RES)))
        yaw = np.radians(ang) + (np.pi / 2 if a < b else 0.0)
        cls = next((c for c, ok in RULES.items() if ok(w, l)), "other")
        out.append({"x": float(cx), "y": float(cy), "w": float(w), "l": float(l), "yaw": float(yaw), "cls": cls, "n": int(len(p)),
                    "pts": p})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", required=True)
    p.add_argument("--det", default="voxelnext_nusc", help="teacher run name under data/cache/det/")
    p.add_argument("--student", nargs="+", required=True, help="name=cache/path (under data/cache)")
    p.add_argument("--sector", type=float, default=None, help="score only teacher boxes inside the blocked sector of this width")
    p.add_argument("--eps", type=float, default=0.5)
    p.add_argument("--min-cells", type=int, default=3)
    p.add_argument("--radius", type=float, nargs="+", default=[1.0, 2.0], help="match radii (m)")
    p.add_argument("--config", default="configs/det_teacher.yaml")
    p.add_argument("--out", default=None, help="json summary path (default data/results/occ_to_boxes/<det>/<trace>.json)")
    p.add_argument("--classifier", nargs="+", default=["size"],
                   help="how a cluster gets its class (detect/camera_labels.py); more than one = students named <name>@<classifier>")
    p.add_argument("--max-range", type=float, default=RMAX, help="score teacher boxes and clusters closer than this (m)")
    p.add_argument("--yaw-offset", type=float, default=0.0, help="null test: misalign the camera projection by this many degrees")
    args = p.parse_args()

    tcfg = yaml.safe_load(open(REPO / args.config))
    th = np.array([tcfg["classes"].get(c, {}).get("thresh", np.inf) for c in CLASSES])
    group = {c: g for g, cs in tcfg["groups"].items() for c in cs}

    d = np.load(DATA / "cache/det" / args.det / args.trace / "det.npz")
    boxes, scores, labels, frame = d["boxes"], d["scores"], d["labels"], d["frame"]
    cls = np.array(CLASSES)[labels - 1]
    az = -np.degrees(np.arctan2(boxes[:, 1], boxes[:, 0]))
    r = np.hypot(boxes[:, 0], boxes[:, 1])
    keep = (scores >= th[labels - 1]) & (az > FOV[0]) & (az < FOV[1]) & (r < args.max_range) & np.isin(cls, list(group))
    lf = LidarFrames(args.trace)
    gt_ts = np.load(DATA / "cache/lidar_bev/clean" / args.trace / "lidar_ts.npy")
    rows = {int(i): int(np.argmin(np.abs(gt_ts - lf.ts[i]))) for i in np.unique(frame[keep])}
    # a subset data root holds only some GT rows: keep the teacher frames it actually contains
    rows = {i: r for i, r in rows.items() if abs(gt_ts[r] - lf.ts[i]) < 1e-3}
    keep &= np.isin(frame, list(rows))
    if args.sector:  # teacher boxes inside the blocked sector (sector_mask is over BEV columns and is
        in_sector = np.zeros(len(boxes), bool)  # seeded with the LiDAR scan timestamp, as in bev/lidar_to_bev.py)
        for i, row in rows.items():
            m = sector_mask(float(gt_ts[row]), args.sector)
            j = np.clip(np.rint((az + 90) / 180 * (N_AZ - 1)).astype(int), 0, N_AZ - 1)
            in_sector[frame == i] = m[j[frame == i]]
        keep &= in_sector
    n_teacher = {g: int((keep & (np.vectorize(group.get)(cls) == g)).sum()) for g in tcfg["groups"]}
    print(f"teacher {args.det} on {args.trace}: {len(rows)} frames, {keep.sum()} boxes to find "
          f"{n_teacher}{f' (inside the {args.sector:.0f} deg blocked sector)' if args.sector else ''}", flush=True)

    use_camera = any(c != "size" for c in args.classifier)
    if use_camera:
        from detect.camera_labels import LabelCamera, SegLabels, camera_class, classify, label_clusters  # noqa: PLC0415
        seg, cam = SegLabels(args.trace), LabelCamera(args.yaw_offset)
        lidar_height = json.load(open(DATA / "cache/det" / args.det / args.trace / "meta.json"))["lidar_height_m"]
    groups = list(tcfg["groups"])
    results = {}
    for spec in args.student:
        name, path = spec.split("=")
        occ = np.load(DATA / "cache" / path / args.trace / "occ.npy", mmap_mode="r")
        zero = lambda: {rad: {g: 0 for g in groups} for rad in args.radius}  # noqa: E731
        found, hit_student = {c: zero() for c in args.classifier}, {c: zero() for c in args.classifier}
        n_student = {c: {g: 0 for g in groups} for c in args.classifier}
        located, n_clusters, n_unseen = zero(), 0, 0  # class-agnostic: any cluster within the radius
        for i, row in rows.items():
            sb = occ_to_boxes(np.unpackbits(occ[row], axis=-1, count=N_RNG).astype(bool), args.eps, args.min_cells)
            if args.max_range < RMAX:
                sb = [b for b in sb if np.hypot(b["x"], b["y"]) < args.max_range]
            if use_camera:
                label_clusters(sb, seg.at(float(gt_ts[row])), cam, lidar_height)
                n_unseen += sum(camera_class(b) is None for b in sb)
            n_clusters += len(sb)
            ks = np.where((frame == i) & keep)[0]
            every = np.array([[b["x"], b["y"]] for b in sb]).reshape(-1, 2)
            for g in groups:
                t = boxes[ks[np.array([group[c] == g for c in cls[ks]], bool)], :2]
                if len(t) and len(every):
                    dist = np.hypot(*(t[:, None, :] - every[None, :, :]).transpose(2, 0, 1))
                    for rad in args.radius:
                        located[rad][g] += int((dist.min(1) < rad).sum())
                for how in args.classifier:
                    s = np.array([[b["x"], b["y"]] for b in sb
                                  if (b["cls"] if how == "size" else classify(b, how)) == g]).reshape(-1, 2)
                    n_student[how][g] += len(s)
                    if len(s) == 0 or len(t) == 0:
                        continue
                    dist = np.hypot(*(t[:, None, :] - s[None, :, :]).transpose(2, 0, 1))  # [T, S]
                    for rad in args.radius:
                        found[how][rad][g] += int((dist.min(1) < rad).sum())
                        hit_student[how][rad][g] += int((dist.min(0) < rad).sum())
        for how in args.classifier:
            res = {g: {"teacher": n_teacher[g], "student": n_student[how][g],
                       **{f"recall@{rad}": found[how][rad][g] / max(n_teacher[g], 1) for rad in args.radius},
                       **{f"precision@{rad}": hit_student[how][rad][g] / max(n_student[how][g], 1) for rad in args.radius},
                       **{f"located@{rad}": located[rad][g] / max(n_teacher[g], 1) for rad in args.radius}}
                   for g in groups}
            if use_camera:
                res["_clusters"] = {"n": n_clusters, "unseen_by_camera": n_unseen}
            key = name if args.classifier == ["size"] else f"{name}@{how}"
            results[key] = res
            print(f"  {key:14s} " + "  ".join(
                f"{g}: R@1 {res[g]['recall@1.0']:.2f} R@2 {res[g]['recall@2.0']:.2f} P@2 {res[g]['precision@2.0']:.2f} (n_s {res[g]['student']})"
                for g in groups), flush=True)

    out = Path(args.out) if args.out else DATA / "results/occ_to_boxes" / args.det / f"{args.trace.replace('/', '_')}{f'_sector{args.sector:.0f}' if args.sector else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"trace": args.trace, "det": args.det, "frames": len(rows), "sector": args.sector, "eps": args.eps,
               "min_cells": args.min_cells, "teacher": n_teacher, "students": results}, open(out, "w"), indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
