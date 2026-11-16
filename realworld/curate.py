"""Keep / drop each 10 s window of a red-rover capture, and add the capture to the curated set (docs/designs/realworld-det-labels.md §1a).

Po-Lin, 2026-11-15: keep only what is useful for detection labels. A window is KEPT when it is
  outdoor        not in the capture's indoor ranges (visual audit; configs/realworld_curate.yaml `indoor_windows`),
  level          window-mean IMU pitch / roll inside v4's envelope,
  synced         at most `sync.bad_share` of its radar frames have no LiDAR or camera frame within `sync.max_gap_s`,
  long enough    at least `min_window_s` of radar time (only the last window can be short),
  not empty      at least one person or vehicle within `objects.max_range_m` inside the FOV: a CPU COCO detector on 3 camera frames, each
                 2D box ranged by the LiDAR points of the nearest scan inside its core. In windows darker than `objects.dark_luma` the
                 VoxelNeXt boxes of an existing cache count too (the camera misses people at night).
Every other window is DROPPED with its first failing reason: indoor_unreviewed, indoor, tilted, sync, short, empty. A manual flip in
`overrides` (after looking at the sheet) wins; the rule's reason stays in `auto_reason`. `static` (rig set down,
from the KISS-ICP pose when one exists) is recorded as a flag and does not drop a window.

Every capture belongs to a real capture batch (`batches` in the yaml; A = the five captures of 10/29-11/05); each batch gets its own label set.
Raw captures are only read. Output, one folder per capture, next to the raw ones:
  data/iq1m/realworld_curated/<capture>/  keep.csv, keep.json (what label / scoring code reads: `kept_windows`, `keep_mask`),
                                          detections.json (camera boxes, reused on a rerun), keep_drop.jpg (contact sheet),
                                          camera, lidar, radar, imu, config.yaml -> relative symlinks to the raw capture
  data/iq1m/realworld_curated/index.csv   every curated capture's keep.csv, rebuilt on every run
A new capture: copy it to data/iq1m/realworld/<capture>, add `<capture>: <batch>` under `batches`, run this, look at keep_drop.jpg, add its indoor ranges to
configs/realworld_curate.yaml (`[]` if outdoor throughout), run again (detections are reused). CPU only, nice 19, <= 8 threads.

  envs/grt/bin/python realworld/curate.py data/iq1m/realworld/<capture> [--vxn <det.npz>] [--pose <pose.npz>] [--redetect]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):     # CPU rule: <= 8 threads
    os.environ[_v] = str(min(int(os.environ.get(_v, "8")), 8))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from iq1m_paths import FULL_DATA, SWEEP_DATA, THIRD_PARTY  # noqa: E402

RAW = FULL_DATA / "iq1m/realworld"
CURATED = FULL_DATA / "iq1m/realworld_curated"
LINKS = ("camera", "lidar", "radar", "imu", "config.yaml")
COLUMNS = ["batch", "capture", "window", "t0", "t1", "n_person", "n_vehicle", "condition", "keep", "reason", "static", "n_person_cam", "n_vehicle_cam",
           "n_vru_vxn", "n_vehicle_vxn", "luma", "pitch", "roll", "unsynced_share", "auto_reason"]
REASONS = ("indoor_unreviewed", "indoor", "tilted", "sync", "short", "empty")
# Defaults for the five captures of protocol v4 (caches that already exist; a new capture has neither until they are made)
VXN_DEFAULT = SWEEP_DATA / "realworld_v4/cache/det/voxelnext_rw_detqual/realworld"
POSE_DEFAULT = FULL_DATA / "results/realworld_v4/pose"
POSE_LATER = FULL_DATA / "results/realworld/pose"     # KISS-ICP poses of later batches (B on): realworld/kiss_pose.py --out <here>/<capture>/pose.npz


def cfg() -> dict:
    return yaml.safe_load(open(REPO / "configs/realworld_curate.yaml"))


def batch_cfg(c: dict, batch: str) -> dict:
    """The config as one batch sees it: `tilt_by_batch[batch]` keys replace `tilt`'s (batch A has none, so it reads v4's envelope)."""
    over = (c.get("tilt_by_batch") or {}).get(batch)
    return {**c, "tilt": {**c["tilt"], **over}} if over else c


# ----- pure rules (tests/test_curate.py) -----

def decide(w: dict, c: dict, indoor_reviewed: bool) -> str:
    """One window's covariates -> "" (keep) or the first failing reason, in REASONS order."""
    (p0, p1), (r0, r1) = c["tilt"]["pitch_range_deg"], c["tilt"]["roll_range_deg"]
    if not indoor_reviewed:
        return "indoor_unreviewed"
    if w["indoor"]:
        return "indoor"
    if not (math.isnan(w["pitch"]) or p0 <= w["pitch"] <= p1) or not (math.isnan(w["roll"]) or r0 <= w["roll"] <= r1):
        return "tilted"
    if w["unsynced_share"] > c["sync"]["bad_share"]:
        return "sync"
    if w["duration_s"] < c["min_window_s"]:
        return "short"
    if w["n_person"] + w["n_vehicle"] < 1:
        return "empty"
    return ""


def override(reason: str, ov: dict | None) -> tuple:
    """(keep, reason) after a manual flip from configs/realworld_curate.yaml `overrides` (None: the rule stands)."""
    if not ov:
        return reason == "", reason
    return bool(ov["keep"]), f"override: {ov['why']}"


def evidence(n_cam: tuple, n_vxn: tuple | None, luma: float, c: dict) -> tuple:
    """(n_person, n_vehicle) for the keep rule: the camera count; in a dark window the larger of camera and VoxelNeXt per class."""
    if n_vxn is None or not (luma < c["objects"]["dark_luma"]):
        return n_cam
    return max(n_cam[0], n_vxn[0]), max(n_cam[1], n_vxn[1])


def unsynced_share(rts: np.ndarray, other: np.ndarray, max_gap: float) -> np.ndarray:
    """bool per radar frame: no frame of `other` (sorted timestamps) within max_gap seconds."""
    i = np.searchsorted(other, rts).clip(1, len(other) - 1)
    gap = np.minimum(np.abs(other[i] - rts), np.abs(other[i - 1] - rts))
    return gap > max_gap


def indoor_mask(ranges: list, nwin: int) -> np.ndarray:
    m = np.zeros(nwin, bool)
    for a, b in ranges:
        m[a:b + 1] = True
    return m


def ranged(uv: np.ndarray, ok: np.ndarray, xy: np.ndarray, box, c: dict):
    """2D box -> (range m, azimuth deg in the BEV convention) from the LiDAR points projecting into its core, or None."""
    o = c["objects"]
    x0, y0, x1, y1 = box
    cx, w, h = (x0 + x1) / 2, x1 - x0, y1 - y0
    fw, ft, fb = o["box_core"]
    m = ok & (np.abs(uv[:, 0] - cx) <= fw * w) & (uv[:, 1] >= y0 + ft * h) & (uv[:, 1] <= y0 + fb * h)
    if m.sum() < o["min_points"]:
        return None
    r = np.hypot(xy[m, 0], xy[m, 1])
    rr = float(np.percentile(r, o["range_percentile"]))
    near = m.copy()
    near[m] = r <= rr + 1.0                     # the object's visible surface, not the background behind it
    az = float(np.median(-np.degrees(np.arctan2(xy[near, 1], xy[near, 0]))))
    return rr, az


def lift(img: np.ndarray, c: dict) -> tuple:
    """Gamma-lift a dark frame so its central crop reads ~lift_target_luma; -> (image, lifted?)."""
    import cv2
    o = c["objects"]
    g = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[200:880, 300:1620].mean())
    if g >= o["lift_below_luma"] or g < 1:
        return img, False
    gamma = math.log(o["lift_target_luma"] / 255) / math.log(g / 255)
    lut = (255 * (np.arange(256) / 255) ** gamma).clip(0, 255).astype(np.uint8)
    return cv2.LUT(img, lut), True


# ----- what other code reads -----

def load(capture: str) -> dict:
    return json.load(open(CURATED / capture / "keep.json"))


def captures_of(batch: str) -> list:
    """Curated captures of one real capture batch, in name order."""
    return sorted(cap for cap, b in (cfg().get("batches") or {}).items() if b == batch and (CURATED / cap / "keep.json").exists())


def kept_windows(capture: str) -> list:
    return [int(w["window"]) for w in load(capture)["windows"] if w["keep"]]


def keep_mask(capture: str, ts: np.ndarray) -> np.ndarray:
    """bool per timestamp (unix s, radar time): inside a kept window."""
    k = load(capture)
    keep = np.array([w["keep"] for w in k["windows"]], bool)
    win = np.floor((np.asarray(ts) - k["t0_unix"]) / k["window_s"]).astype(int)
    ok = (win >= 0) & (win < len(keep))
    out = np.zeros(len(win), bool)
    out[ok] = keep[win[ok]]
    return out


# ----- stages -----

def detect_windows(trace: str, t0: float, nwin: int, c: dict) -> dict:
    """Camera boxes per window (COCO detector, CPU), ranged with the nearest LiDAR scan, plus one thumbnail per window."""
    import cv2
    import torch
    os.environ.setdefault("TORCH_HOME", str(THIRD_PARTY / "torch_hub"))
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights as W, fasterrcnn_mobilenet_v3_large_fpn
    from detect.camera_labels import LabelCamera
    from detect.iq1m_lidar import LidarFrames
    torch.set_num_threads(8)
    cv2.setNumThreads(4)
    o = c["objects"]
    cats = W.COCO_V1.meta["categories"]
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=W.COCO_V1).eval()
    cam = LabelCamera()
    d = RAW / trace.split("/")[-1]
    cts = np.fromfile(d / "camera/ts", "f8")
    lf = LidarFrames(trace, with_rfl=False)
    cap = cv2.VideoCapture(str(d / "camera/video.avi"))
    offs = np.linspace(0, c["window_s"], o["frames_per_window"] + 2)[1:-1]
    out, thumbs = {}, {}
    for k in range(nwin):
        frames = []
        for j, dt in enumerate(offs):
            t = t0 + k * c["window_s"] + dt
            ci = int(np.argmin(np.abs(cts - t)))
            li = int(np.argmin(np.abs(lf.ts[:len(lf)] - cts[ci])))
            if abs(cts[ci] - t) > 0.1 or abs(lf.ts[li] - cts[ci]) > 0.1:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, ci)
            ok, img = cap.read()
            if not ok:
                continue
            luma = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[200:880, 300:1620].mean())
            img, lifted = lift(img, c)
            x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
            with torch.no_grad():
                p = model([x])[0]
            pts = lf.points(li)[:, :3]
            uv, okp = cam.pixels(pts)
            boxes = []
            for b, lab, s in zip(p["boxes"].numpy(), p["labels"].numpy(), p["scores"].numpy()):
                name = cats[int(lab)]
                g = "person" if name in o["person_classes"] else "vehicle" if name in o["vehicle_classes"] else None
                if g is None or s < o["score_min"]:
                    continue
                rz = ranged(uv, okp, pts[:, :2], b, c)
                boxes.append({"group": g, "cls": name, "score": round(float(s), 3), "box": [round(float(v), 1) for v in b],
                              "range": None if rz is None else round(rz[0], 2), "az": None if rz is None else round(rz[1], 1)})
            frames.append({"t": float(cts[ci]), "luma": round(luma, 1), "lifted": lifted, "boxes": boxes})
            if k not in thumbs or j <= len(offs) // 2:      # the middle frame, else the nearest one before it, else the first after it
                thumbs[k] = (img, boxes)
        out[k] = frames
        if k % 20 == 0:
            print(f"{trace}: window {k}/{nwin}", flush=True)
    return out, thumbs


def count_cam(frames: list, c: dict) -> tuple:
    """Max over the window's frames of ranged persons / vehicles within max_range_m inside the FOV."""
    from eval.figures import FOV
    best = [0, 0]
    for f in frames:
        n = [0, 0]
        for b in f["boxes"]:
            if b["range"] is not None and b["range"] < c["objects"]["max_range_m"] and FOV[0] < b["az"] < FOV[1]:
                n[b["group"] == "vehicle"] += 1
        best = [max(best[0], n[0]), max(best[1], n[1])]
    return tuple(best)


def count_vxn(det: Path, t0: float, nwin: int, c: dict) -> dict:
    """window -> (VRU, vehicle): max over the cache's scans in the window of VoxelNeXt boxes (det-v1 thresholds, NMS) within range and FOV."""
    from detect.gt_candidates import group_nms
    from detect.run_lidar_detector import CLASSES
    from eval.figures import FOV
    z = dict(np.load(det))
    th = c["objects"]["vxn_thresh"]
    group = {"pedestrian": "vru", "bicycle": "vru", "car": "vehicle", "truck": "vehicle"}
    per = {}
    for k in range(len(z["scores"])):
        name = CLASSES[int(z["labels"][k]) - 1]
        if name not in th or z["scores"][k] < th[name]:
            continue
        x, y = map(float, z["boxes"][k, :2])
        az = -math.degrees(math.atan2(y, x))
        if math.hypot(x, y) < c["objects"]["max_range_m"] and FOV[0] < az < FOV[1]:
            per.setdefault(float(z["ts"][k]), []).append({"group": group[name], "score": float(z["scores"][k]), "x": x, "y": y})
    out = {}
    for t, bs in per.items():
        k = int((t - t0) // c["window_s"])
        if 0 <= k < nwin:
            kept = group_nms(bs)
            n = (sum(b["group"] == "vru" for b in kept), sum(b["group"] == "vehicle" for b in kept))
            o = out.get(k, (0, 0))
            out[k] = (max(o[0], n[0]), max(o[1], n[1]))
    covered = {int((float(t) - t0) // c["window_s"]) for t in z["frame_ts"]}
    return {k: out.get(k, (0, 0)) for k in covered if 0 <= k < nwin}


def sheet(path: Path, thumbs: dict, rows: list, cols: int = 10) -> None:
    import cv2
    tiles = []
    for r in rows:
        k = r["window"]
        img, boxes = thumbs.get(k, (np.zeros((1080, 1920, 3), np.uint8), []))
        img = img.copy()
        for b in boxes:
            col = (0, 255, 0) if b["group"] == "person" else (255, 160, 0)
            x0, y0, x1, y1 = map(int, b["box"])
            cv2.rectangle(img, (x0, y0), (x1, y1), col, 6 if b["range"] is not None else 2)
        im = cv2.resize(img, (192, 108))
        cv2.rectangle(im, (0, 0), (191, 107), (0, 200, 0) if r["keep"] else (0, 0, 255), 4)
        cv2.putText(im, f"{k} {'KEEP' if r['keep'] else 'DROP ' + r['reason']}", (5, 16), 0, 0.42, (0, 255, 255), 1)
        cv2.putText(im, f"p{r['n_person']} v{r['n_vehicle']}{' static' if r['static'] == 'yes' else ''}", (5, 100), 0, 0.42, (255, 255, 0), 1)
        tiles.append(im)
    while len(tiles) % cols:
        tiles.append(np.zeros((108, 192, 3), np.uint8))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 82])


def link(out: Path, capture: str) -> None:
    """Relative symlinks to the raw capture (survive a rename of the project root)."""
    for n in LINKS:
        p = out / n
        if (RAW / capture / n).exists() and not p.is_symlink():
            p.symlink_to(Path("../../realworld") / capture / n)


def write_index() -> Path:
    rows = []
    for f in sorted(CURATED.glob("*/keep.csv")):
        rows += list(csv.DictReader(open(f)))
    rows.sort(key=lambda r: (r.get("batch", ""), r["capture"], int(r["window"])))
    p = CURATED / "index.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return p


def curate(capture_dir: Path, vxn: Path | None, pose: Path | None, redetect: bool) -> dict:
    from realworld.segments import condition_of, imu_stats, speed_stats, sun_elevation
    c = cfg()
    capture = capture_dir.resolve().name
    if capture_dir.resolve() != (RAW / capture).resolve():
        raise SystemExit(f"{capture_dir}: a capture must live in {RAW} (raw, read only)")
    batch = (c.get("batches") or {}).get(capture)
    if batch is None:
        raise SystemExit(f"{capture}: no batch. Add `{capture}: <batch>` under `batches:` in configs/realworld_curate.yaml first")
    c = batch_cfg(c, batch)
    trace = f"realworld/{capture}"
    rts = np.fromfile(RAW / capture / "radar/ts", "f8")
    t0 = float(rts[0])
    W = c["window_s"]
    nwin = int((rts[-1] - t0) // W) + 1
    out = CURATED / capture
    out.mkdir(parents=True, exist_ok=True)
    link(out, capture)
    pitch, roll = imu_stats(trace, t0, nwin)
    for root in (POSE_DEFAULT, POSE_LATER):
        if pose is None and (root / capture / "pose.npz").exists():
            pose = root / capture / "pose.npz"
    speed = speed_stats(pose, t0, nwin)
    if vxn is None and (VXN_DEFAULT / capture / "det.npz").exists():
        vxn = VXN_DEFAULT / capture / "det.npz"
    nv = count_vxn(vxn, t0, nwin, c) if vxn else {}
    lts = np.fromfile(RAW / capture / "lidar/ts", "f8")
    cts = np.fromfile(RAW / capture / "camera/ts", "f8")
    uns = unsynced_share(rts, lts, c["sync"]["max_gap_s"]) | unsynced_share(rts, cts, c["sync"]["max_gap_s"])
    rw = np.floor((rts - t0) / W).astype(int)
    det_file = out / "detections.json"
    thumbs = {}
    if det_file.exists() and not redetect:
        dets = {int(k): v for k, v in json.load(open(det_file))["windows"].items()}
    else:
        dets, thumbs = detect_windows(trace, t0, nwin, c)
        json.dump({"capture": capture, "detector": c["objects"]["detector"], "score_min": c["objects"]["score_min"],
                   "windows": {str(k): v for k, v in dets.items()}}, open(det_file, "w"))
    if not thumbs:
        thumbs = rethumb(capture, dets, c)
    ranges = c["indoor_windows"].get(capture)
    indoor = indoor_mask(ranges or [], nwin)
    rows = []
    for k in range(nwin):
        fr = dets.get(k, [])
        luma = float(np.mean([f["luma"] for f in fr])) if fr else float("nan")
        ncam = count_cam(fr, c)
        n = evidence(ncam, nv.get(k), luma, c)
        sel = rw == k
        w = {"indoor": bool(indoor[k]), "pitch": pitch[k], "roll": roll[k], "unsynced_share": float(uns[sel].mean()) if sel.any() else 1.0,
             "duration_s": float(min(W, rts[-1] - (t0 + k * W))), "n_person": n[0], "n_vehicle": n[1]}
        auto = decide(w, c, ranges is not None)
        keep, reason = override(auto, (c.get("overrides") or {}).get(capture, {}).get(k))
        sp = speed[k]
        rows.append({"batch": batch, "capture": capture, "window": k, "t0": round(t0 + k * W, 3), "t1": round(t0 + (k + 1) * W, 3), "n_person": n[0], "n_vehicle": n[1],
                     "condition": condition_of(sun_elevation(t0 + (k + 0.5) * W), c["condition"]), "keep": keep, "reason": reason,
                     "static": "unknown" if math.isnan(sp) else ("yes" if sp < c["static_speed_max"] else "no"), "n_person_cam": ncam[0],
                     "n_vehicle_cam": ncam[1], "n_vru_vxn": "" if k not in nv else nv[k][0], "n_vehicle_vxn": "" if k not in nv else nv[k][1],
                     "luma": round(luma, 1), "pitch": round(pitch[k], 2), "roll": round(roll[k], 2), "unsynced_share": round(w["unsynced_share"], 3), "auto_reason": auto})
    with open(out / "keep.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, COLUMNS)
        wr.writeheader()
        wr.writerows(rows)
    summ = {"batch": batch, "capture": capture, "windows": nwin, "kept": sum(r["keep"] for r in rows), "minutes": round(float(rts[-1] - t0) / 60, 1),
            "minutes_kept": round(sum(min(W, rts[-1] - r["t0"]) for r in rows if r["keep"]) / 60, 1),
            "drop_reasons": {x: sum(r["reason"] == x for r in rows) for x in REASONS}, "overrides": sum(r["reason"].startswith("override") for r in rows),
            "persons_kept": sum(r["n_person"] for r in rows if r["keep"]), "vehicles_kept": sum(r["n_vehicle"] for r in rows if r["keep"])}
    json.dump({"batch": batch, "capture": capture, "trace": trace, "t0_unix": t0, "window_s": W, "config": "configs/realworld_curate.yaml", "tilt": c["tilt"], "vxn": str(vxn) if vxn else None,
               "pose": str(pose) if pose else None, "summary": summ, "windows": rows}, open(out / "keep.json", "w"), indent=1)
    sheet(out / "keep_drop.jpg", thumbs, rows)
    write_index()
    return summ


def rethumb(capture: str, dets: dict, c: dict) -> dict:
    """Thumbnails for the sheet on a rerun that reuses detections.json (the middle frame of each window, lifted as before)."""
    import cv2
    d = RAW / capture
    cts = np.fromfile(d / "camera/ts", "f8")
    cap = cv2.VideoCapture(str(d / "camera/video.avi"))
    out = {}
    for k, fr in dets.items():
        if not fr:
            continue
        f = fr[len(fr) // 2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(np.argmin(np.abs(cts - f["t"]))))
        ok, img = cap.read()
        if ok:
            out[k] = (lift(img, c)[0], f["boxes"])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("captures", nargs="+", type=Path, help="data/iq1m/realworld/<capture> folder(s)")
    p.add_argument("--vxn", type=Path, help="VoxelNeXt det.npz of this capture (default: the det-qual cache if it exists)")
    p.add_argument("--pose", type=Path, help="KISS-ICP pose.npz (default: the v4 pose, else results/realworld/pose, if it exists); without one `static` is unknown")
    p.add_argument("--redetect", action="store_true", help="run the camera detector again instead of reusing detections.json")
    a = p.parse_args()
    if (a.vxn or a.pose) and len(a.captures) > 1:
        raise SystemExit("--vxn / --pose belong to one capture: give a single capture with them")
    from iq1m_paths import DATA
    for cdir in a.captures:
        if not (DATA / "iq1m/realworld" / cdir.resolve().name).exists():
            raise SystemExit(f"{cdir.name} is not under {DATA}/iq1m/realworld: run without IQ1M_DATA (the LiDAR reader follows it)")
    os.nice(19)
    for cdir in a.captures:
        print(json.dumps(curate(cdir, a.vxn, a.pose, a.redetect)), flush=True)
    print(f"index: {CURATED / 'index.csv'}")


if __name__ == "__main__":
    main()
