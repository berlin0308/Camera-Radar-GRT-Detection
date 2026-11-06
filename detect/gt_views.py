"""det-v1 item views for Claude and Po-Lin (docs/designs/detection-protocol.md §3.2). Ported from explore/claude-label-check
(detect/claude_label_sample.py: corners, box_polylines, window, crop_view, bev_view; detect/hand_items.py: rectangle), unchanged
except that a VoxelNeXt box is drawn standing on the ground (its z is unreliable under the domain shift) and videos are read in
order instead of seeking per item.

  items   assign opaque ids to every box that needs a label (all candidates but teacher VRU boxes in a vehicle), seeded shuffle
          -> data_s4/labels/det_gt/work/items.json (id, trace, row) and key.json (id -> box record)
  render  three JPEGs per item -> work/images/<id>_{close,wide,bev}.jpg

  IQ1M_DATA=.../data_s4 python detect/gt_views.py items
  IQ1M_DATA=.../data_s4 python detect/gt_views.py render --jobs 4
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

WORK = DATA / "labels/det_gt/work"
CLOSE, WIDE, BEV, BEV_M = 480, 640, 320, 10.0
YELLOW = (0, 230, 255)
HALF_W, TOP_M = 1.0, 1.7
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
ID_SEED = 47


def corners(b: dict) -> np.ndarray:
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    out = []
    for dz in (-0.5, 0.5):
        for dl, dw in ((0.5, 0.5), (0.5, -0.5), (-0.5, -0.5), (-0.5, 0.5)):
            lx, ly = dl * b["l"], dw * b["w"]
            out.append([b["x"] + lx * c - ly * s, b["y"] + lx * s + ly * c, b["z"] + dz * b["h"]])
    return np.array(out)


def box_polylines(cam, b: dict) -> list:
    """Fisheye-curved box edges in pixels: each edge sampled at 16 points."""
    cs = corners(b)
    lines = []
    for i, j in EDGES:
        pts = cs[i] + np.linspace(0, 1, 16)[:, None] * (cs[j] - cs[i])
        uv, ok = cam.pixels(pts)
        if ok.sum() >= 2:
            lines.append(uv[ok])
    return lines


def rectangle(cam, x: float, y: float, lidar_h: float):
    """A nominal person column at (x, y), projected -> pixel bounding box, or None if it does not project."""
    r = np.hypot(x, y)
    if r < 0.5:
        return None
    px, py = -y / r * HALF_W, x / r * HALF_W
    pts = np.array([[x + s * px, y + s * py, z] for s in (-1, 0, 1) for z in np.linspace(-lidar_h, TOP_M - lidar_h, 5)])
    uv, ok = cam.pixels(pts)
    if ok.sum() < 6:
        return None
    return float(uv[ok, 0].min()), float(uv[ok, 1].min()), float(uv[ok, 0].max()), float(uv[ok, 1].max())


def window(img: np.ndarray, centre: tuple, w: float, h: float) -> tuple:
    """A w x h window around centre, shrunk to the frame and shifted to lie inside it: (x0, y0, w, h) in pixels."""
    H_, W_ = img.shape[:2]
    w, h = int(round(min(w, W_))), int(round(min(h, H_)))
    x0 = int(round(min(max(centre[0] - w / 2, 0), W_ - w)))
    y0 = int(round(min(max(centre[1] - h / 2, 0), H_ - h)))
    return x0, y0, w, h


def crop_view(img: np.ndarray, lines: list, win: tuple, out_w: int, thick: int, outline: tuple | None = None) -> np.ndarray:
    import cv2
    x0, y0, w, h = win
    f = out_w / w
    view = cv2.resize(img[y0:y0 + h, x0:x0 + w], (out_w, int(round(h * f))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    for ln in lines:
        p = ((ln - [x0, y0]) * f).round().astype(np.int32)
        cv2.polylines(view, [p], False, YELLOW, thick, cv2.LINE_AA)
    if outline is not None:
        ox, oy, ow, oh = outline
        cv2.rectangle(view, (int((ox - x0) * f), int((oy - y0) * f)), (int((ox + ow - x0) * f), int((oy + oh - y0) * f)), (255, 255, 255), 1, cv2.LINE_AA)
    return view


def bev_view(trace: str, row: int, b: dict) -> np.ndarray:
    """BEV_M square of the frame's clean LiDAR cells (GT band, 0.8-1.7 m above ground) centred on the box, away from the sensor = up."""
    import cv2

    from eval.figures import N_AZ, RES
    from scoreboard.defs import gt_frame
    ia, ir = np.nonzero(gt_frame(trace, row))
    az = np.radians(-np.linspace(-90, 90, N_AZ)[ia])
    rr = (ir + 0.5) * RES
    px, py = rr * np.cos(az), rr * np.sin(az)
    th = np.arctan2(b["y"], b["x"])
    c, s = np.cos(th), np.sin(th)
    f = BEV / BEV_M

    def to_img(x, y):
        u_ = (x - b["x"]) * c + (y - b["y"]) * s
        v_ = -(x - b["x"]) * s + (y - b["y"]) * c
        return (BEV / 2 - v_ * f), (BEV / 2 - u_ * f)
    out = np.full((BEV, BEV, 3), 25, np.uint8)
    u, v = to_img(px, py)
    u, v = u.astype(int), v.astype(int)
    m = (u >= 0) & (u < BEV) & (v >= 0) & (v < BEV)
    out[v[m], u[m]] = (235, 235, 235)
    for k in range(1, int(BEV_M / 2) + 1):
        cv2.circle(out, (BEV // 2, BEV // 2), int(k * f), (60, 60, 60), 1, cv2.LINE_AA)
    cs = corners(b)[:4]
    pu, pv = to_img(cs[:, 0], cs[:, 1])
    cv2.polylines(out, [np.stack([pu, pv], 1).round().astype(np.int32)], True, YELLOW, 2, cv2.LINE_AA)
    cv2.arrowedLine(out, (BEV // 2, BEV - 8), (BEV // 2, BEV - 34), (80, 200, 80), 2, cv2.LINE_AA, tipLength=0.4)
    cv2.putText(out, f"sensor {np.hypot(b['x'], b['y']):.1f} m below", (6, BEV - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 200, 80), 1, cv2.LINE_AA)
    cv2.putText(out, "rings: 1 m", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)
    return out


def drawn(b: dict, lidar_h: float) -> dict:
    """The box as drawn: VoxelNeXt boxes stand on the ground (z = -lidar height + h / 2)."""
    return {**b, "z": -lidar_h + b["h"] / 2} if b["source"] == "voxelnext" else b


def needs_label(b: dict) -> bool:
    return not (b["source"] == "openbox" and b["group"] == "vru" and b["in_vehicle"])


def cmd_items(a) -> None:
    if a.append:
        return items_append()
    boxes = []
    for f in sorted(WORK.glob("candidates__*.json")):
        boxes += [b for b in json.load(open(f))["boxes"] if needs_label(b)]
    rng = np.random.default_rng(ID_SEED)
    order = rng.permutation(len(boxes))
    ids = [f"{v:06x}" for v in rng.choice(16 ** 6, len(boxes), replace=False)]
    key = {ids[j]: boxes[i] for j, i in enumerate(order)}
    json.dump([{"id": i, "trace": b["trace"], "row": b["row"]} for i, b in key.items()], open(WORK / "items.json", "w"))
    json.dump({"seed": ID_SEED, "items": key}, open(WORK / "key.json", "w"))
    print(len(key), "items ->", WORK)


def items_append() -> None:
    """New boxes only (decision (a): the val row set): fresh ids that collide with no existing one, appended to items.json and key.json.
    Existing ids never change."""
    key = json.load(open(WORK / "key.json"))
    items = json.load(open(WORK / "items.json"))
    have = {(b["trace"], b["row"], b["source"], b["src_idx"]) for b in key["items"].values()}
    new = []
    for f in sorted(WORK.glob("candidates_val__*.json")):
        new += [b for b in json.load(open(f))["boxes"] if needs_label(b) and (b["trace"], b["row"], b["source"], b["src_idx"]) not in have]
    rng = np.random.default_rng(ID_SEED + 1)
    used = set(key["items"])
    order = rng.permutation(len(new))
    for j in order:
        while True:
            i = f"{int(rng.integers(16 ** 6)):06x}"
            if i not in used:
                break
        used.add(i)
        key["items"][i] = new[j]
        items.append({"id": i, "trace": new[j]["trace"], "row": new[j]["row"]})
    json.dump(items, open(WORK / "items.json", "w"))
    json.dump(key, open(WORK / "key.json", "w"))
    print(len(new), "items appended ->", WORK)


def render_trace(args) -> int:
    trace, ids = args
    import cv2
    from roverd.sensors import Semseg

    from bev.camera_geometry import nearest_camera
    from detect.camera_labels import LabelCamera
    from detect.head_v3 import teacher_path
    os.nice(10)
    key = json.load(open(WORK / "key.json"))["items"]
    d = WORK / "images"
    d.mkdir(parents=True, exist_ok=True)
    cam = LabelCamera()
    cam_ts = np.asarray(Semseg(str(DATA / "iq1m" / trace / "_camera")).metadata.timestamps)
    lts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    lh = json.load(open(teacher_path(trace).parent / "meta.json"))["lidar_height_m"]
    todo = defaultdict(list)
    for i in ids:
        if not (d / f"{i}_bev.jpg").exists():
            todo[int(nearest_camera(cam_ts, np.array([lts[key[i]["row"]]]))[0])].append(i)
    cap = cv2.VideoCapture(str(DATA / "iq1m" / trace / "_camera/video.avi"))
    pos, n = 0, 0
    for fi in sorted(todo):
        if fi - pos > 300:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            pos = fi
        while pos < fi:
            cap.grab()
            pos += 1
        ok, frame = cap.read()
        pos += 1
        assert ok, (trace, fi)
        for i in todo[fi]:
            b = drawn(key[i], lh)
            lines = box_polylines(cam, b)
            rect = rectangle(cam, b["x"], b["y"], lh)
            parts = [ln for ln in lines if len(ln)] + ([np.array([[rect[0], rect[1]], [rect[2], rect[3]]])] if rect else [])
            if not parts:
                continue
            pts = np.concatenate(parts)
            u0, v0 = pts.min(0)
            u1, v1 = pts.max(0)
            ctr = ((u0 + u1) / 2, (v0 + v1) / 2)
            side = max(1.6 * max(u1 - u0, v1 - v0), 160.0)
            cw = window(frame, ctr, side, side)
            ww = window(frame, ctr, max(3.0 * side, 560.0), max(3.0 * side, 560.0))
            if ww[3] < ww[2] * 0.5:
                ww = window(frame, ctr, 2 * ww[3], ww[3])
            cv2.imwrite(str(d / f"{i}_close.jpg"), crop_view(frame, lines, cw, CLOSE, 2), [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(str(d / f"{i}_wide.jpg"), crop_view(frame, lines, ww, WIDE, 1, outline=cw), [cv2.IMWRITE_JPEG_QUALITY, 85])
            cv2.imwrite(str(d / f"{i}_bev.jpg"), bev_view(trace, b["row"], b), [cv2.IMWRITE_JPEG_QUALITY, 90])
            n += 1
    return n


def cmd_render(a) -> None:
    from fusion.dev_split import refuse_final
    items = json.load(open(WORK / "items.json"))
    by = defaultdict(list)
    for it in items:
        by[it["trace"]].append(it["id"])
    refuse_final(list(by))
    with Pool(min(a.jobs, len(by))) as p:
        for t, n in zip(by, p.map(render_trace, list(by.items()))):
            print(t, n, "rendered", flush=True)
    missing = [it["id"] for it in items if not (WORK / "images" / f"{it['id']}_bev.jpg").exists()]
    json.dump(missing, open(WORK / "render_missing.json", "w"))
    print(len(missing), "items without views (box does not project)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["items", "render"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--append", action="store_true", help="items: add the val row set's new boxes; keep every existing id")
    a = ap.parse_args()
    {"items": cmd_items, "render": cmd_render}[a.cmd](a)


if __name__ == "__main__":
    main()
