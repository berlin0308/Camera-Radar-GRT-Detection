"""Real capture batch A: item ids and the three label views (docs/designs/realworld-det-labels.md §4.2, §5; det-v1 §3.2).

  items   detect/gt_views.py items, unchanged (every candidate but teacher VRU boxes in a vehicle, seeded ids and shuffle)
          -> labels/det_gt/work/items.json, key.json
  render  three JPEGs per item -> work/images/<id>_{close,wide,bev}.jpg, drawn by detect/gt_views.py's own functions (corners,
          box_polylines, rectangle, window, crop_view, drawn). Two inputs differ from det-v1, both display only (§5):
            camera  the staged frame (realworld/det_stage.py: the capture's raw camera, gamma-lifted per capture, D4)
            BEV     the staged points 0.8-1.7 m above this capture's own ground (det-v1 draws the fixed GT band, which sits at that
                    height only for a LiDAR 1.09 m up); same 10 m square, rings, box and sensor arrow as gt_views.bev_view
          Items whose box does not project get no views -> work/render_missing.json (as det-v1).

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 IQ1M_STRIDE=4 envs/grt/bin/python realworld/det_views.py items
  ... envs/grt/bin/python realworld/det_views.py render --jobs 5
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from collections import defaultdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from detect import gt_views as V  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

WORK = DATA / "labels/det_gt/work"
STAGE = DATA / "cache/det3d/openbox_pilot_in"


def bev_points(xy: np.ndarray, b: dict) -> np.ndarray:
    """gt_views.bev_view's drawing on a point set (x, y in the LiDAR frame) instead of the GT grid cells."""
    import cv2
    BEV, BEV_M = V.BEV, V.BEV_M
    th = np.arctan2(b["y"], b["x"])
    c, s = np.cos(th), np.sin(th)
    f = BEV / BEV_M

    def to_img(x, y):
        u_ = (x - b["x"]) * c + (y - b["y"]) * s
        v_ = -(x - b["x"]) * s + (y - b["y"]) * c
        return (BEV / 2 - v_ * f), (BEV / 2 - u_ * f)
    out = np.full((BEV, BEV, 3), 25, np.uint8)
    if len(xy):
        u, v = to_img(xy[:, 0].astype(np.float64), xy[:, 1].astype(np.float64))
        u, v = u.astype(int), v.astype(int)
        m = (u >= 0) & (u < BEV) & (v >= 0) & (v < BEV)
        out[v[m], u[m]] = (235, 235, 235)
    for k in range(1, int(BEV_M / 2) + 1):
        cv2.circle(out, (BEV // 2, BEV // 2), int(k * f), (60, 60, 60), 1, cv2.LINE_AA)
    cs = V.corners(b)[:4]
    pu, pv = to_img(cs[:, 0], cs[:, 1])
    cv2.polylines(out, [np.stack([pu, pv], 1).round().astype(np.int32)], True, V.YELLOW, 2, cv2.LINE_AA)
    cv2.arrowedLine(out, (BEV // 2, BEV - 8), (BEV // 2, BEV - 34), (80, 200, 80), 2, cv2.LINE_AA, tipLength=0.4)
    cv2.putText(out, f"sensor {np.hypot(b['x'], b['y']):.1f} m below", (6, BEV - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 200, 80), 1, cv2.LINE_AA)
    cv2.putText(out, "rings: 1 m", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)
    return out


def views(frame: np.ndarray, xy: np.ndarray, b: dict, cam, lidar_h: float):
    """(close, wide, bev) images of one box, exactly as gt_views.render_trace builds them; None if the box does not project."""
    b = V.drawn(b, lidar_h)
    lines = V.box_polylines(cam, b)
    rect = V.rectangle(cam, b["x"], b["y"], lidar_h)
    parts = [ln for ln in lines if len(ln)] + ([np.array([[rect[0], rect[1]], [rect[2], rect[3]]])] if rect else [])
    if not parts:
        return None
    pts = np.concatenate(parts)
    u0, v0 = pts.min(0)
    u1, v1 = pts.max(0)
    ctr = ((u0 + u1) / 2, (v0 + v1) / 2)
    side = max(1.6 * max(u1 - u0, v1 - v0), 160.0)
    cw = V.window(frame, ctr, side, side)
    ww = V.window(frame, ctr, max(3.0 * side, 560.0), max(3.0 * side, 560.0))
    if ww[3] < ww[2] * 0.5:
        ww = V.window(frame, ctr, 2 * ww[3], ww[3])
    return V.crop_view(frame, lines, cw, V.CLOSE, 2), V.crop_view(frame, lines, ww, V.WIDE, 1, outline=cw), bev_points(xy, b)


def render_trace(args) -> int:
    trace, ids = args
    import cv2
    from detect.camera_labels import LabelCamera
    os.nice(19)
    cv2.setNumThreads(1)
    key = json.load(open(WORK / "key.json"))["items"]
    d = WORK / "images"
    d.mkdir(parents=True, exist_ok=True)
    cam = LabelCamera()
    lh = json.load(open(STAGE / trace / "rows.json"))["lidar_height_m"]
    by_row = defaultdict(list)
    for i in ids:
        if not (d / f"{i}_bev.jpg").exists():
            by_row[key[i]["row"]].append(i)
    n = 0
    for row, its in sorted(by_row.items()):
        frame = cv2.imread(str(STAGE / trace / f"{row:05d}.jpg"))
        xy = np.load(STAGE / trace / f"{row:05d}.npz")["bev_xy"]
        for i in its:
            v = views(frame, xy, key[i], cam, lh)
            if v is None:
                continue
            for name, img, q in zip(("close", "wide", "bev"), v, (88, 85, 90)):
                cv2.imwrite(str(d / f"{i}_{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, q])
            n += 1
    return n


def cmd_render(a) -> None:
    items = json.load(open(WORK / "items.json"))
    by = defaultdict(list)
    for it in items:
        by[it["trace"]].append(it["id"])
    with Pool(max(1, min(a.jobs, len(by), 8))) as p:
        for t, n in zip(by, p.map(render_trace, list(by.items()))):
            print(t, n, "rendered", flush=True)
    missing = [it["id"] for it in items if not (WORK / "images" / f"{it['id']}_bev.jpg").exists()]
    json.dump(missing, open(WORK / "render_missing.json", "w"))
    print(len(missing), "items without views (box does not project)")


def main() -> None:
    from iq1m_paths import DATA as _DATA
    from realworld.rw_protocol import check_root, load as _load
    check_root(_load(), _DATA)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["items", "render"])
    p.add_argument("--jobs", type=int, default=5)
    a = p.parse_args()
    if a.cmd == "items":
        if (WORK / "items.json").exists():
            sys.exit(f"{WORK / 'items.json'} exists: item ids are fixed once made")
        V.cmd_items(argparse.Namespace(append=False))
    else:
        cmd_render(a)


if __name__ == "__main__":
    main()
