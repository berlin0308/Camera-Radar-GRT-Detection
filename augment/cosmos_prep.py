"""Prepare Cosmos / Wan trial clips: camera frames -> 1280x704 mp4 (+ canny control) + meta.json.

Cloud-session variant (2026-09-30): the only fifth footage reachable from the cloud is the 960 px
replay preview (eval/replay_page video.mp4, camera tile 480x270 at the top-left, 1 frame per 1/3 s
of walk, title bar over the top 18 px). This script cuts clips from that tile, undistorts them with
the official intrinsics scaled to the tile, and writes 1280x704 mp4s for Cosmos-Transfer2.5 (93
frames per chunk) and a canny control video for Wan VACE.

  python augment/cosmos_prep.py --video replay/video.mp4 --out data/cosmos/trial \
      --clip church:5600:93 --clip seams:1700:186

Server variant (2026-10-01): the raw 1920x1080 fisheye MJPEG (its AVI header says 10 fps while the
frames are 30 Hz, so frames are addressed by index), one camera frame per chosen GT row:

  IQ1M_DATA=/home/nas/Personal/Berlin/data_s4 python augment/cosmos_prep.py \
      --video data/iq1m/outdoor/fifth/camera/video.avi --mode fisheye --scale 1 --crop-top 0 \
      --tile 0,0,1920,1080 --out data/cosmos/trial_hr \
      --clip-rows church_hr:data_s4/cache/camera_depth/clean/outdoor/fifth/cam_idx.npy:9334:9487 \
      --prepend-dup --pad-to 93

--clip-rows NAME:CAM_IDX_NPY:START:STOP takes camera frames cam_idx[START:STOP], i.e. one per GT row
START..STOP-1 of the data root the cache was made from. --prepend-dup duplicates the first frame
(Cosmos' first output frame is an artefact; it is dropped afterwards), --pad-to N repeats the last
frame up to a multiple of N frames (93 = one Cosmos chunk). Per clip, meta.json records the camera
frames, GT rows, prepend / pad counts and the crop, so augment/cosmos_frames.py maps every output
frame back to its GT row exactly: output frame k <-> gt_rows[k - prepend_dup] for
prepend_dup <= k < prepend_dup + len(gt_rows); later frames are padding.
In fisheye mode on a full 1920x1080 frame nothing is cropped (crop_x 0, crop_w 1920): the frame is
resized to 1280x704 (2 % horizontal squeeze), which cosmos_frames.py inverts.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from bev.camera_geometry import Frames  # noqa: E402

HFOV = 113.0
OUT_W, OUT_H = 1280, 704


def write_mp4(frames, path: Path, fps: int) -> None:
    h, w = frames[0].shape[:2]
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "14", "-preset", "medium", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", action="append", default=[], help="name:start_frame:n_frames (consecutive)")
    ap.add_argument("--clip-rows", action="append", default=[],
                    help="name:cam_idx.npy:start_row:stop_row (one camera frame per GT row)")
    ap.add_argument("--prepend-dup", action="store_true", help="duplicate the first frame (first-frame artefact)")
    ap.add_argument("--pad-to", type=int, default=0, help="repeat the last frame up to a multiple of N frames")
    ap.add_argument("--tile", default="0,0,480,270", help="x,y,w,h of the camera tile in the video")
    ap.add_argument("--scale", type=float, default=0.25, help="tile size / native 1920x1080")
    ap.add_argument("--crop-top", type=int, default=20, help="rows to drop (title bar overlay)")
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--mode", default="fisheye", choices=["fisheye", "pinhole"],
                    help="fisheye: raw frame centre-cropped to 16:9 (no black borders, Fallback B "
                         "of the trial plan); pinhole: 113 deg undistorted (black corners)")
    args = ap.parse_args()
    specs = []  # (name, camera frame indices, GT rows or None)
    for spec in args.clip:
        name, start, n = spec.split(":")
        specs.append((name, list(range(int(start), int(start) + int(n))), None))
    for spec in args.clip_rows:
        name, path, a, b = spec.split(":")
        a, b = int(a), int(b)
        cam = np.load(path)[a:b].astype(int).tolist()
        specs.append((name, cam, list(range(a, b))))
    if not specs:
        ap.error("give --clip and/or --clip-rows")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    calib = json.load(open(REPO / "configs/calibration/iq1m_camera.json"))
    x0, y0, tw, th = map(int, args.tile.split(","))
    s = args.scale
    k = np.array([[calib["fx"] * s, 0, calib["cx"] * s - x0],
                  [0, calib["fy"] * s, calib["cy"] * s - y0 - args.crop_top], [0, 0, 1]])
    d = np.array(calib["k"], dtype=np.float64).reshape(4, 1)
    f_new = OUT_W / 2 / np.tan(np.radians(HFOV / 2))
    k_new = np.array([[f_new, 0, OUT_W / 2], [0, f_new, OUT_H / 2], [0, 0, 1]])
    maps = cv2.fisheye.initUndistortRectifyMap(k, d, np.eye(3), k_new, (OUT_W, OUT_H), cv2.CV_16SC2)
    meta = {"source": args.video, "mode": args.mode, "tile": args.tile, "scale": s, "crop_top": args.crop_top,
            "hfov_deg": HFOV, "size": [OUT_W, OUT_H], "fps": args.fps,
            "K_pinhole": k_new.tolist() if args.mode == "pinhole" else None,
            "gt_root": os.environ.get("IQ1M_DATA"), "clips": {}}
    for name, idx, rows in specs:
        frames = Frames(Path(args.video))  # one reader per clip: clips need not be in order
        rgb, canny = [], []
        x_c = w_c = 0
        for j in idx:
            fr = frames.get(int(j))
            tile = fr[y0 + args.crop_top:y0 + th, x0:x0 + tw]
            h_t, w_t = tile.shape[:2]
            if args.mode == "pinhole":
                pin = cv2.remap(tile, *maps, cv2.INTER_CUBIC)
            else:  # centre crop to the model's 16:9-ish aspect, then resize
                w_c = min(w_t, int(round(h_t * OUT_W / OUT_H)))
                x_c = (w_t - w_c) // 2
                pin = cv2.resize(tile[:, x_c:x_c + w_c], (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
            rgb.append(pin)
            g = cv2.GaussianBlur(cv2.cvtColor(pin, cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
            e = cv2.Canny(g, 60, 140)
            canny.append(cv2.cvtColor(e, cv2.COLOR_GRAY2BGR))
        n_real = len(rgb)
        dup = 1 if args.prepend_dup else 0
        if dup:
            rgb.insert(0, rgb[0].copy())
            canny.insert(0, canny[0].copy())
        pad = (-len(rgb)) % args.pad_to if args.pad_to else 0
        rgb += [rgb[-1]] * pad
        canny += [canny[-1]] * pad
        write_mp4(rgb, out / f"{name}_rgb.mp4", args.fps)
        write_mp4(canny, out / f"{name}_canny.mp4", args.fps)
        cv2.imwrite(str(out / f"{name}_frame0.png"), rgb[0])
        meta["clips"][name] = {"start_frame": idx[0], "cam_frames": idx, "gt_rows": rows, "real_frames": n_real,
                               "frames": len(rgb), "prepend_dup": dup, "pad": pad,
                               "crop_x": x_c, "crop_w": w_c, "src_size": [w_t, h_t]}
        print(f"{name}: {n_real} frames (+{dup} dup, +{pad} pad = {len(rgb)}) -> {out}", flush=True)
    json.dump(meta, open(out / "meta.json", "w"), indent=2)


if __name__ == "__main__":
    main()
