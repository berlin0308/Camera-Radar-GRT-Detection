"""Camera semantics for BEV clusters: the class-aware student of Table 5 (plan 2026-10-02).

Position comes from occupancy (detect/occ_to_boxes.py); the class comes from the camera: every
occupied cell of a cluster is lifted to GRT's BEV height band, projected into the fisheye image
(calib/self_calibrate.py::Projector, extrinsics configs/calibration/camera_lidar.yaml) and the 2D
semantic label at that pixel is read. Labels: I/Q-1M ships `_camera/segment` (uint8 [160, 160] per
camera frame = the 1920x1080 frame resized to 640x640, then 4x down; 8 classes, ids below verified
with `verify`: teacher pedestrian / car boxes projected into the label grid).

  python detect/camera_labels.py verify --trace outdoor/fifth      # id histogram inside teacher boxes + overlays
Run in envs/pcdet (roverd + cv2), IQ1M_DATA / IQ1M_STRIDE as for detect/occ_to_boxes.py.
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
from roverd.sensors import Semseg  # noqa: E402

from bev.camera_geometry import Frames, nearest_camera  # noqa: E402
from calib.self_calibrate import Projector  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

GRID = 160               # label map is GRID x GRID
IMAGE = (1920, 1080)     # fisheye frame (width, height) the label map was resized from
BAND = (0.8, 1.7)        # GRT's BEV height band above ground (m)
# label id -> group, from `verify` on outdoor/fifth (2026-10-02): id 4 covers 44% of the cells inside
# teacher pedestrian boxes (0.2% 3 m aside), id 7 covers 87% inside car boxes (17% aside). By eye
# (overlays): 1 flat, 2 nature, 3 object, 4 person, 5 sky, 6 structure, 7 vehicle. Not listed = other.
GROUP_OF_ID: dict[int, str] = {4: "vru", 7: "vehicle"}


class SegLabels:
    """Label map [GRID, GRID] of the camera frame nearest in time to a GT row."""

    def __init__(self, trace: str) -> None:
        self.sensor = Semseg(str(DATA / "iq1m" / trace / "_camera"))
        self.ts = np.asarray(self.sensor.metadata.timestamps)
        self.channel = self.sensor.channels["segment"]

    def index(self, t: float) -> int:
        return int(nearest_camera(self.ts, np.array([t]))[0])

    def at(self, t: float) -> np.ndarray:
        return np.asarray(self.channel.read(start=self.index(t), samples=1))[0]


class LabelCamera:
    """LiDAR-frame points -> (row, col) in the label grid, with the self-calibrated extrinsics."""

    def __init__(self, yaw_offset_deg: float = 0.0) -> None:
        self.proj = Projector(json.load(open(REPO / "configs/calibration/iq1m_camera.json")))
        ext = yaml.safe_load(open(REPO / "configs/calibration/camera_lidar.yaml"))
        # yaw_offset_deg: deliberate misalignment for the null test (verification step 3 of the plan)
        self.p = np.array([ext["yaw_deg"] + yaw_offset_deg, ext["pitch_deg"], ext["roll_deg"], *ext["t"]], dtype=np.float64)

    def pixels(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.proj(np.asarray(pts, dtype=np.float64), self.p)

    def cells(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        uv, ok = self.pixels(pts)
        col = np.clip((uv[:, 0] * GRID / IMAGE[0]).astype(int), 0, GRID - 1)
        row = np.clip((uv[:, 1] * GRID / IMAGE[1]).astype(int), 0, GRID - 1)
        return np.stack([row, col], 1), ok


def label_clusters(clusters: list[dict], seg: np.ndarray, cam: LabelCamera, lidar_height: float,
                   n_heights: int = 5) -> None:
    """Adds to every cluster (dicts with `pts` [K, 2] = xy of its occupied cells, LiDAR frame):
    `seg_n` = label cells it covers that no nearer cluster covers, `seg_frac` = {label id: fraction}.
    Near clusters are handled first and claim their label cells (occlusion)."""
    if not clusters:
        return
    claimed = np.zeros((GRID, GRID), bool)
    zs = np.linspace(BAND[0] - lidar_height, BAND[1] - lidar_height, n_heights)
    order = sorted(clusters, key=lambda c: c["x"] ** 2 + c["y"] ** 2)
    pts = np.concatenate([np.c_[c["pts"], np.full(len(c["pts"]), z)] for c in order for z in zs])
    rc_all, ok_all = cam.cells(pts)  # one projection call per frame
    start = 0
    for c in order:
        n = len(c["pts"]) * n_heights
        rc = np.unique(rc_all[start:start + n][ok_all[start:start + n]], axis=0)
        start += n
        free = rc[~claimed[rc[:, 0], rc[:, 1]]] if len(rc) else rc
        claimed[rc[:, 0], rc[:, 1]] = True
        ids, k = np.unique(seg[free[:, 0], free[:, 1]], return_counts=True) if len(free) else ([], [])
        c["seg_n"] = int(len(free))
        c["seg_frac"] = {int(i): float(j / len(free)) for i, j in zip(ids, k)}


def camera_class(c: dict, min_cells: int = 5) -> str | None:
    """Group of the cluster's most frequent label; None if it is not visible enough to tell."""
    if c.get("seg_n", 0) < min_cells:
        return None
    return GROUP_OF_ID.get(max(c["seg_frac"], key=c["seg_frac"].get), "other")


CLASSIFIERS = ("size", "camera", "size+camera")


def classify(c: dict, how: str) -> str:
    """size = footprint rule (c["cls"]); camera = most frequent label; size+camera = both agree;
    camera>=<tau> = the person / vehicle labels cover at least tau of the cluster's cells.
    A cluster the camera cannot see (< 5 free label cells) keeps its size class in every variant."""
    cam = camera_class(c) if how != "size" else None
    if how == "size" or cam is None:
        return c["cls"]
    if how == "camera":
        return cam
    if how.startswith("camera>="):  # precision-recall sweep only: a group's label covers >= tau of the cells
        tau = float(how.split(">=")[1])
        frac = {g: sum(f for i, f in c["seg_frac"].items() if GROUP_OF_ID.get(i) == g) for g in set(GROUP_OF_ID.values())}
        g = max(frac, key=frac.get)
        return g if frac[g] >= tau else "other"
    return c["cls"] if cam == c["cls"] else "other"


def box_points(b: np.ndarray, n: int = 3, shrink: float = 0.6) -> np.ndarray:
    """Points inside a teacher box [x, y, z, dx, dy, dz, yaw, ...]: n^3 grid over the shrunk box."""
    g = np.linspace(-0.5, 0.5, n) * shrink
    local = np.stack(np.meshgrid(g * b[3], g * b[4], g * b[5], indexing="ij"), -1).reshape(-1, 3)
    c, s = np.cos(b[6]), np.sin(b[6])
    return local @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + b[:3]


def cmd_verify(args) -> None:
    from detect.run_lidar_detector import CLASSES  # noqa: PLC0415
    from eval.figures import FOV, RMAX  # noqa: PLC0415
    tcfg = yaml.safe_load(open(REPO / "configs/det_teacher.yaml"))
    d = np.load(DATA / "cache/det" / args.det / args.trace / "det.npz")
    boxes, scores, labels, ts = d["boxes"], d["scores"], d["labels"], d["ts"]
    cls = np.array(CLASSES)[labels - 1]
    az = -np.degrees(np.arctan2(boxes[:, 1], boxes[:, 0]))
    r = np.hypot(boxes[:, 0], boxes[:, 1])
    th = np.array([tcfg["classes"].get(c, {}).get("thresh", np.inf) for c in CLASSES])
    keep = (scores >= th[labels - 1]) & (az > FOV[0]) & (az < FOV[1]) & (r < min(RMAX, args.max_range)) & (r > 2.0)
    seg, cam = SegLabels(args.trace), LabelCamera()
    rng = np.random.default_rng(0)
    out = {}
    for name in ("pedestrian", "car", "truck", "bicycle"):
        idx = np.nonzero(keep & (cls == name))[0]
        idx = rng.choice(idx, min(args.n, len(idx)), replace=False)
        hist, ctrl, seen = np.zeros(256), np.zeros(256), 0
        for i in idx:
            m = seg.at(float(ts[i]))
            rc, ok = cam.cells(box_points(boxes[i]))
            if ok.sum() < 5:
                continue
            seen += 1
            ids, n = np.unique(m[rc[ok, 0], rc[ok, 1]], return_counts=True)
            hist[ids] += n / n.sum()
            b = boxes[i].copy()  # control: same box moved 3 m sideways
            b[1] += 3.0 if b[1] < 0 else -3.0
            rc, ok = cam.cells(box_points(b))
            if ok.any():
                ids, n = np.unique(m[rc[ok, 0], rc[ok, 1]], return_counts=True)
                ctrl[ids] += n / n.sum()
        out[name] = {"boxes": int(seen), "inside": {int(k): round(float(hist[k] / max(seen, 1)), 3) for k in np.nonzero(hist)[0]},
                     "control_3m_aside": {int(k): round(float(ctrl[k] / max(seen, 1)), 3) for k in np.nonzero(ctrl)[0]}}
        print(name, json.dumps(out[name]), flush=True)
    fig_dir = DATA / "figures/table5_class"
    fig_dir.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(fig_dir / f"verify_{args.trace.replace('/', '_')}.json", "w"), indent=1)
    # overlays: frame | label map; teacher boxes (pedestrian = red, vehicle = yellow) projected on both
    video = Frames(DATA / "iq1m" / args.trace / "_camera/video.avi")
    ped = np.nonzero(keep & (cls == "pedestrian"))[0]
    frames_with_ped = np.unique(d["frame"][ped])
    palette = (np.array([[0, 0, 0], [128, 64, 128], [107, 142, 35], [220, 220, 0], [220, 20, 60], [70, 130, 180],
                         [70, 70, 70], [0, 0, 142]], np.uint8))[:, ::-1]
    for k, f in enumerate(frames_with_ped[np.linspace(0, len(frames_with_ped) - 1, args.overlays).astype(int)]):
        sel = np.nonzero(keep & (d["frame"] == f))[0]
        t = float(ts[sel[0]])
        img = video.get(seg.index(t)).copy()
        lab = cv2.resize(palette[np.minimum(seg.at(t), 7)], IMAGE, interpolation=cv2.INTER_NEAREST)
        for i in sel:
            uv, ok = cam.pixels(box_points(boxes[i], n=4, shrink=1.0))
            if ok.sum() < 4:
                continue
            x0, y0, x1, y1 = *uv[ok].min(0).astype(int), *uv[ok].max(0).astype(int)
            color = (0, 0, 255) if cls[i] in ("pedestrian", "bicycle") else (0, 255, 255)
            for im in (img, lab):
                cv2.rectangle(im, (x0, y0), (x1, y1), color, 3)
        both = np.concatenate([img, lab], 1)
        cv2.imwrite(str(fig_dir / f"overlay_{args.trace.replace('/', '_')}_{k}.jpg"), cv2.resize(both, (1920, 540)))
    print("->", fig_dir)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="what", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--trace", default="outdoor/fifth")
    v.add_argument("--det", default="voxelnext_nusc_full")
    v.add_argument("--n", type=int, default=400, help="teacher boxes per class")
    v.add_argument("--max-range", type=float, default=15.0)
    v.add_argument("--overlays", type=int, default=6)
    v.set_defaults(fn=cmd_verify)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
