"""Cosmos output (or the input clip itself) -> per-GT-row pinhole frames for bev/camera_depth.py --frames-from.

augment/cosmos_prep.py writes 1280x704 fisheye-mode clips (the 1920x1080 frame resized, or a centre
crop of it) and a meta.json with the GT row of every frame. This puts each output frame back on the
1920x1080 fisheye canvas, undistorts it with the official intrinsics to the 640x360 / 113 deg pinhole
image the real camera pipeline uses (bev/camera_geometry.py, same K as the clean depth cache) and
writes <out>/<GT row:06d>.png (BGR PNG, read back by camera_depth.py). The prepended duplicate and the
padding frames are dropped by index. Run it on the input clip too ("input control": the real frames
through the same encode / resize / undistort path) to separate compression from what Cosmos changes.

  python augment/cosmos_frames.py --video data/cosmos/out/church_hr_clean_B/church_hr_clean_B.mp4 \
      --meta data/cosmos/trial_hr/meta.json --clip church_hr \
      --out data_s4/cache/cosmos_frames/cosmos_clean_B_hr/outdoor/fifth
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from bev.camera_geometry import pinhole, undistort_maps  # noqa: E402


def restore_canvas(frame: np.ndarray, clip: dict) -> np.ndarray:
    """1280x704 clip frame -> the source fisheye canvas (crop put back at its place, rest black)."""
    w_src, h_src = clip["src_size"]
    x_c, w_c = clip["crop_x"], clip["crop_w"]
    canvas = np.zeros((h_src, w_src, 3), np.uint8)
    canvas[:, x_c:x_c + w_c] = cv2.resize(frame, (w_c, h_src), interpolation=cv2.INTER_CUBIC)
    return canvas


def clip_frames(video: str, clip: dict):
    """Yield (GT row, frame) for the real frames of a clip video, skipping the dup / pad frames."""
    rows, dup = clip["gt_rows"], clip.get("prepend_dup", 0)
    cap = cv2.VideoCapture(video)
    k, n = 0, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if dup <= k < dup + len(rows):
            yield rows[k - dup], fr
            n += 1
        k += 1
    if n != len(rows):
        raise IOError(f"{video}: {k} frames, expected at least {dup + len(rows)} (got {n} real frames)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", required=True, help="generated mp4 (or the input *_rgb.mp4 for the control)")
    ap.add_argument("--meta", required=True, help="meta.json written by augment/cosmos_prep.py")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True, help="dir for <row:06d>.png")
    ap.add_argument("--width", type=int, default=640, help="as bev/camera_depth.py --width")
    ap.add_argument("--hfov", type=float, default=113.0, help="as bev/camera_depth.py --hfov")
    args = ap.parse_args()
    meta = json.load(open(args.meta))
    clip = meta["clips"][args.clip]
    if meta["mode"] != "fisheye" or clip.get("gt_rows") is None:
        raise SystemExit("needs a fisheye-mode clip cut with --clip-rows (GT rows known)")
    if clip["src_size"] != [1920, 1080] or int(meta["tile"].split(",")[1]) + meta["crop_top"] != 0:
        raise SystemExit("the official intrinsics assume the full 1920x1080 frame (tile 0,0,1920,1080, crop-top 0)")
    w, h = args.width, round(args.width * 1080 / 1920)
    k_new = pinhole(w, h, args.hfov)
    calib = json.load(open(REPO / "configs/calibration/iq1m_camera.json"))
    maps = undistort_maps(calib, k_new, (w, h))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for row, fr in clip_frames(args.video, clip):
        cv2.imwrite(str(out / f"{row:06d}.png"), cv2.remap(restore_canvas(fr, clip), *maps, cv2.INTER_LINEAR))
        n += 1
    json.dump({"video": args.video, "meta": args.meta, "clip": args.clip, "frames": n,
               "rows": [clip["gt_rows"][0], clip["gt_rows"][-1] + 1], "size": [w, h], "hfov_deg": args.hfov,
               "K": k_new.tolist(), "gt_root": meta.get("gt_root")}, open(out / "meta.json", "w"), indent=2)
    print(f"{args.clip}: {n} frames -> {out}", flush=True)


if __name__ == "__main__":
    main()
