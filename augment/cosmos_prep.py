"""Prepare Cosmos / Wan trial clips: fisheye camera frames -> 113 deg pinhole mp4 (+ canny control).

Cloud-session variant (2026-09-30): the only fifth footage reachable from the cloud is the 960 px
replay preview (eval/replay_page video.mp4, camera tile 480x270 at the top-left, 1 frame per 1/3 s
of walk, title bar over the top 18 px). This script cuts clips from that tile, undistorts them with
the official intrinsics scaled to the tile, and writes 1280x704 mp4s for Cosmos-Transfer2.5 (93
frames per chunk) and a canny control video for Wan VACE. On the server the same script is meant to
be pointed at data/iq1m/<trace>/_camera/video.avi with --scale 1 --crop-top 0.

  python augment/cosmos_prep.py --video replay/video.mp4 --out data/cosmos/trial \
      --clip church:5600:93 --clip seams:1700:186
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

REPO = Path(__file__).resolve().parents[1]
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", action="append", required=True, help="name:start_frame:n_frames")
    ap.add_argument("--tile", default="0,0,480,270", help="x,y,w,h of the camera tile in the video")
    ap.add_argument("--scale", type=float, default=0.25, help="tile size / native 1920x1080")
    ap.add_argument("--crop-top", type=int, default=20, help="rows to drop (title bar overlay)")
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--mode", default="fisheye", choices=["fisheye", "pinhole"],
                    help="fisheye: raw frame centre-cropped to 16:9 (no black borders, Fallback B "
                         "of the trial plan); pinhole: 113 deg undistorted (black corners)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    calib = json.load(open(REPO / "configs/calibration/iq1m_camera.json"))
    x0, y0, tw, th = map(int, args.tile.split(","))
    s = args.scale
    k = np.array([[calib["fx"] * s, 0, calib["cx"] * s - x0 * 0],
                  [0, calib["fy"] * s, calib["cy"] * s - args.crop_top], [0, 0, 1]])
    d = np.array(calib["k"], dtype=np.float64).reshape(4, 1)
    f_new = OUT_W / 2 / np.tan(np.radians(HFOV / 2))
    k_new = np.array([[f_new, 0, OUT_W / 2], [0, f_new, OUT_H / 2], [0, 0, 1]])
    maps = cv2.fisheye.initUndistortRectifyMap(k, d, np.eye(3), k_new, (OUT_W, OUT_H), cv2.CV_16SC2)
    cap = cv2.VideoCapture(args.video)
    meta = {"source": args.video, "mode": args.mode, "tile": args.tile, "scale": s, "crop_top": args.crop_top,
            "hfov_deg": HFOV, "size": [OUT_W, OUT_H], "K_pinhole": k_new.tolist(), "clips": {}}
    for spec in args.clip:
        name, start, n = spec.split(":")
        start, n = int(start), int(n)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        rgb, canny = [], []
        for _ in range(n):
            ok, fr = cap.read()
            if not ok:
                break
            tile = fr[y0 + args.crop_top:y0 + th, x0:x0 + tw]
            if args.mode == "pinhole":
                pin = cv2.remap(tile, *maps, cv2.INTER_CUBIC)
            else:  # centre crop to the model's 16:9-ish aspect, then upscale
                h_t, w_t = tile.shape[:2]
                w_c = min(w_t, int(round(h_t * OUT_W / OUT_H)))
                x_c = (w_t - w_c) // 2
                pin = cv2.resize(tile[:, x_c:x_c + w_c], (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
            rgb.append(pin)
            g = cv2.GaussianBlur(cv2.cvtColor(pin, cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
            e = cv2.Canny(g, 60, 140)
            canny.append(cv2.cvtColor(e, cv2.COLOR_GRAY2BGR))
        write_mp4(rgb, out / f"{name}_rgb.mp4", args.fps)
        write_mp4(canny, out / f"{name}_canny.mp4", args.fps)
        cv2.imwrite(str(out / f"{name}_frame0.png"), rgb[0])
        meta["clips"][name] = {"start_frame": start, "frames": len(rgb)}
        print(name, len(rgb), "frames ->", out)
    json.dump(meta, open(out / "meta.json", "w"), indent=2)


if __name__ == "__main__":
    main()
