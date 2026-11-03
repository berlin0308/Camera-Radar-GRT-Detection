"""OpenBox pilot on I/Q-1M (10/16): OpenBox's stage-2 idea on our data — Grounding DINO 2D boxes + SAM2 instance masks on
the raw fisheye frame, lifted onto the clean LiDAR points with our calibrated projection, one 3D cluster per 2D
instance. Replaces the shipped 160 x 160 labels of detect/lifted_teacher.py with full-resolution instance masks.

Not the full OpenBox: no cross-camera merge (one camera), no Patchwork++ / HDBSCAN refinement, no SDF box extension,
no tracking; those need OpenBox's mmdetection fork, its gated finetuned detector and a Waymo-layout port.
Models: `IDEA-Research/grounding-dino-base` (public) via transformers; SAM2 hiera-large from OpenBox's vendored sam2.
Output: det.npz in the VoxelNeXt teacher layout (`cache/det/<name>/<trace>/`) for the rows run, plus per-row mask
previews under results/det3d/openbox_pilot/.

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 envs/openbox/bin/python detect/openbox_pilot.py run --device cuda:1
  # OpenBox's own finetuned detector (mmdet swin-b, nuScenes classes; envs/openbox_mmdet, torch 2.1 cu121):
  IQ1M_DATA=.../data_s4 envs/openbox_mmdet/bin/python detect/openbox_pilot.py run --detector mmdet --name openbox_pilot_ft
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OPENBOX = Path("/home/nas/Personal/Berlin/third_party/OpenBox/Grounded-SAM-2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
CLASS_OF_GROUP = {"vru": CLASSES.index("pedestrian") + 1, "vehicle": CLASSES.index("car") + 1}
OCCL_M = 1.0
STAGE = DATA / "cache/det3d/openbox_pilot_in"

PROMPT = "person . car . truck . bus . bicycle . motorcycle ."
GROUP = {"person": "vru", "bicycle": "vru", "motorcycle": "vru", "car": "vehicle", "truck": "vehicle", "bus": "vehicle"}
MIN_PTS = {"vru": 8, "vehicle": 25}
NUS = ["car", "truck", "trailer", "bus", "construction_vehicle", "bicycle", "motorcycle", "pedestrian", "traffic_cone", "barrier"]
GROUP.update({"pedestrian": "vru"})   # the finetuned detector's nuScenes names; cone / barrier / trailer / construction stay ungrouped
MMDET_CFG = Path("/home/nas/Personal/Berlin/third_party/mmdetection-openbox/configs/grounding_dino/grounding_dino_swin-b_finetune_8xb4_1x_nus.py")
MMDET_CKPT = OPENBOX / "checkpoints/groundingdinofintune.pth"


def load_models(device: str, detector: str = "hf"):
    from sam2.build_sam import build_sam2  # noqa: PLC0415
    from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: PLC0415
    if detector == "mmdet":
        from mmdet.apis import DetInferencer  # noqa: PLC0415
        proc, gd = "mmdet", DetInferencer(model=str(MMDET_CFG), weights=str(MMDET_CKPT), device=device, show_progress=False)
    else:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor  # noqa: PLC0415
        proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
        gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base").to(device).eval()
    os.chdir(OPENBOX)  # hydra resolves sam2_configs relative to the package root
    sam = SAM2ImagePredictor(build_sam2("sam2_hiera_l.yaml", str(OPENBOX / "checkpoints/sam2_hiera_large.pt"), device=device))
    return proc, gd, sam


def detect(proc, gd, sam, img_rgb: np.ndarray, device: str, box_thr: float = 0.35, text_thr: float = 0.25):
    """-> list of (label, score, mask bool [H, W], box xyxy)."""
    if proc == "mmdet":   # custom_entities: split on " . " ourselves; mmdet's NLTK chunker drops "pedestrian"
        pr = gd(np.ascontiguousarray(img_rgb[:, :, ::-1]), texts=" . ".join(NUS) + " .", custom_entities=True, pred_score_thr=box_thr,
                return_datasamples=False, no_save_vis=True, no_save_pred=True)["predictions"][0]
        scores, boxes = np.array(pr["scores"], np.float32), np.array(pr["bboxes"], np.float32).reshape(-1, 4)
        keep = scores >= box_thr   # the inferencer returns all 900 queries; pred_score_thr only affects its drawing
        scores, boxes, labels = scores[keep], boxes[keep], [NUS[i] for i, k in zip(pr["labels"], keep) if k]
    else:
        from PIL import Image  # noqa: PLC0415
        pil = Image.fromarray(img_rgb)
        inputs = proc(images=pil, text=PROMPT, return_tensors="pt").to(device)
        with torch.no_grad():
            out = gd(**inputs)
        res = proc.post_process_grounded_object_detection(out, inputs.input_ids, threshold=box_thr, text_threshold=text_thr,
                                                          target_sizes=[pil.size[::-1]])[0]
        labels, scores, boxes = res.get("text_labels", res.get("labels")), res["scores"].cpu().numpy(), res["boxes"].cpu().numpy()
    if len(boxes) == 0:
        return []
    sam.set_image(img_rgb)
    masks, _, _ = sam.predict(box=boxes, multimask_output=False)   # keep the detector scores; SAM2 returns mask-quality scores here
    masks = masks.reshape(len(boxes), *img_rgb.shape[:2]).astype(bool)
    return [(str(l).strip(), float(s), m, b) for l, s, m, b in zip(labels, scores, masks, boxes)]


def planarity(xyz: np.ndarray) -> float:
    """RMS distance (m) of the points to their best-fit plane: ~0 for a reflection painted on a wall."""
    c = xyz - xyz.mean(0)
    return float(np.sqrt(np.linalg.eigvalsh(c.T @ c / len(c))[0]))


def boxes_of(xyz: np.ndarray, score: float, group: str):
    (cx, cy), (a, b), ang = cv2.minAreaRect(xyz[:, :2].astype(np.float32))
    w, l = sorted((max(a, 0.1), max(b, 0.1)))
    yaw = np.radians(ang) + (np.pi / 2 if a < b else 0.0)
    z = xyz[:, 2]
    return [cx, cy, float((z.min() + z.max()) / 2), l, w, float(max(z.max() - z.min(), 0.2)), float(yaw), 0.0, 0.0], score, CLASS_OF_GROUP[group]


def stage(args) -> None:
    """pcdet env: per pilot row, the above-ground FOV LiDAR points with their fisheye pixel, and the camera frame."""
    from bev.camera_geometry import Frames  # noqa: PLC0415
    from detect.camera_labels import LabelCamera, SegLabels  # noqa: PLC0415
    from detect.iq1m_lidar import LidarFrames  # noqa: PLC0415
    from detect.lifted_teacher import above_ground  # noqa: PLC0415
    from eval.figures import FOV, RMAX  # noqa: PLC0415
    lf = LidarFrames(args.trace, with_rfl=False)
    gt_ts = np.load(DATA / "cache/lidar_bev/clean" / args.trace / "lidar_ts.npy")
    h = lf.ground_height()
    seg, cam = SegLabels(args.trace), LabelCamera()
    video = Frames(DATA / "iq1m" / args.trace / "_camera/video.avi")
    rows = sorted(set(range(0, len(gt_ts), args.rows_every)) | set(args.rows))
    if args.rows_from_assign:   # protocol v3 item 11: only the item-3 frames of this trace (train + val split)
        rows = sorted(int(r) for r in np.load(DATA / "cache/t2_scale/assign" / f"{args.trace}.npz")["rows"])
    if args.rows_from_teacher:   # only the frames that teacher scored: what the agreement / Table 5 can use
        want = set(np.load(DATA / "cache/det" / args.rows_from_teacher / args.trace / "det.npz")["frames"].tolist())
        near = np.abs(lf.ts[None, :] - gt_ts[:, None]).argmin(1) if len(gt_ts) * len(lf.ts) < 2e8 else np.array([int(np.argmin(np.abs(lf.ts - t))) for t in gt_ts])
        rows = [r for r in range(len(gt_ts)) if int(near[r]) in want and abs(lf.ts[near[r]] - gt_ts[r]) <= 1e-3]
    d = STAGE / args.trace
    d.mkdir(parents=True, exist_ok=True)
    for row in rows:
        t = float(gt_ts[row])
        i = int(np.argmin(np.abs(lf.ts - t)))
        if abs(lf.ts[i] - t) > 1e-3 or i >= len(lf):
            continue
        img = video.get(seg.index(t))
        pts = lf.points(i)[:, :3]
        az = -np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
        pts = pts[(az > FOV[0]) & (az < FOV[1]) & (np.hypot(pts[:, 0], pts[:, 1]) < RMAX) & above_ground(pts, h)]
        uv, ok = cam.pixels(pts)
        np.savez(d / f"{row:05d}.npz", pts=pts.astype(np.float32), uv=uv.astype(np.float32), ok=ok, frame=i, ts=float(lf.ts[i]))
        cv2.imwrite(str(d / f"{row:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    json.dump({"rows": rows, "lidar_height_m": h}, open(d / "rows.json", "w"))
    print(f"staged {len(rows)} rows -> {d}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["stage", "run"])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--name", default="openbox_pilot")
    p.add_argument("--rows-every", type=int, default=50)
    p.add_argument("--rows", type=int, nargs="*", default=[2000, 5000, 7300, 9858])
    p.add_argument("--rows-from-assign", action="store_true", help="stage only the rows of cache/t2_scale/assign/<trace>.npz")
    p.add_argument("--rows-from-teacher", default=None, help="stage only the rows whose LiDAR frame this teacher scored, e.g. voxelnext_nusc_full")
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--previews", type=int, default=12)
    p.add_argument("--detector", choices=["hf", "mmdet"], default="hf")
    args = p.parse_args()
    if args.mode == "stage":
        return stage(args)
    sd = STAGE / args.trace
    meta = json.load(open(sd / "rows.json"))
    rows, h = meta["rows"], meta["lidar_height_m"]
    proc, gd, sam = load_models(args.device, args.detector)
    prev_dir = DATA / "results/det3d" / args.name
    prev_dir.mkdir(parents=True, exist_ok=True)
    out = {"boxes": [], "scores": [], "labels": [], "frame": [], "ts": [], "planar": []}
    frames, frame_ts, n_prev, t0 = [], [], 0, time.perf_counter()
    for k, row in enumerate(rows):
        f = sd / f"{row:05d}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        pts, uv, ok, i = z["pts"], z["uv"], z["ok"], int(z["frame"])
        img = cv2.cvtColor(cv2.imread(str(sd / f"{row:05d}.jpg")), cv2.COLOR_BGR2RGB)
        dets = detect(proc, gd, sam, img, args.device)
        u, v = uv[:, 0].astype(int), uv[:, 1].astype(int)
        inside = ok & (u >= 0) & (u < img.shape[1]) & (v >= 0) & (v < img.shape[0])
        r = np.hypot(pts[:, 0], pts[:, 1])
        frames.append(i); frame_ts.append(float(z["ts"]))
        for lab, score, mask, box in dets:
            g = GROUP.get(lab)
            if g is None:
                continue
            sel = inside.copy()
            sel[inside] = mask[v[inside], u[inside]]
            if sel.sum() < MIN_PTS[g]:
                continue
            rr = r[sel]
            keep = sel.copy()
            keep[sel] = rr <= np.percentile(rr, 10) + OCCL_M   # the instance's visible surface; drops background behind it
            if keep.sum() < MIN_PTS[g]:
                continue
            b, _, c = boxes_of(pts[keep], score, g)
            out["boxes"].append(b); out["scores"].append(score); out["labels"].append(c); out["frame"].append(i); out["ts"].append(float(z["ts"]))
            out["planar"].append(planarity(pts[keep]))
        if n_prev < args.previews and dets:
            vis = img.copy()
            for lab, score, mask, box in dets:
                col = (255, 60, 60) if GROUP.get(lab) == "vru" else (60, 120, 255)
                vis[mask] = (0.5 * vis[mask] + 0.5 * np.array(col)).astype(np.uint8)
                x0, y0, x1, y1 = box.astype(int)
                cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
                cv2.putText(vis, f"{lab} {score:.2f}", (x0, max(15, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            cv2.imwrite(str(prev_dir / f"row{row:05d}.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
            n_prev += 1
        if k % 20 == 0:
            print(f"{k}/{len(rows)} row {row}: {len(dets)} 2D instances, {len(out['boxes'])} boxes so far, {time.perf_counter() - t0:.0f} s", flush=True)
    d = DATA / "cache/det" / args.name / args.trace
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "det.npz", frames=np.array(frames), frame_ts=np.array(frame_ts), boxes=np.array(out["boxes"], np.float32).reshape(-1, 9),
             scores=np.array(out["scores"], np.float32), labels=np.array(out["labels"], np.int16), frame=np.array(out["frame"], np.int32), ts=np.array(out["ts"]),
             planar=np.array(out["planar"], np.float32))
    json.dump({"trace": args.trace, "model": "OpenBox stage-2 pilot: Grounding DINO " + ("swin-b finetuned on nuImages (OpenBox, oliver0922/GroundingDINOfintune)" if args.detector == "mmdet" else "base (public)") + " + SAM2 hiera-large on the raw fisheye frame, lifted to LiDAR",
               "prompt": " . ".join(NUS) + " ." if args.detector == "mmdet" else PROMPT, "frames_run": len(frames), "rows": rows, "lidar_height_m": h, "min_pts": MIN_PTS, "classes": CLASSES,
               "score": "Grounding DINO box score"}, open(d / "meta.json", "w"), indent=2)
    n = np.array(out["labels"])
    print(f"-> {d}: {len(frames)} frames, {len(n)} boxes (vru {(n == CLASS_OF_GROUP['vru']).sum()}, vehicle {(n == CLASS_OF_GROUP['vehicle']).sum()}), {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
