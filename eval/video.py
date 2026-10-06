"""Multi-sensor comparison video: camera + GT + every BEV modality, one trace, sped up.

Layout (1920 x 1224):
  row 1   camera (as recorded) | GT (clean LiDAR)
  row 2   R_CFAR (xwr CFAR)    | R_GRT (occ2d)       | L with sector blocked
  row 3   LR fusion (pilot)    | C (pending calib.)  | CLR fusion (pending)
Every BEV tile shows the prediction in colour over GT in light grey, the provisional camera FOV
(orange), the blocked LiDAR sector (shaded) and that frame's Chamfer from data/results/chamfer.
Tiles whose cache doesn't exist yet render as a labelled placeholder, so C / CLR drop in later.

Frames: every output frame shows the radar frame nearest to t0 + k * speed / fps (no picking).
Rendered with numpy + OpenCV (no matplotlib) and encoded to H.264 by the ffmpeg bundled in
imageio-ffmpeg. Runs in the cfar env (numpy, cv2, roverd, imageio-ffmpeg):
  /home/nas/Personal/Berlin/envs/cfar/bin/python eval/video.py --trace outdoor/fifth --speed 10
  ... --start 300 --duration 20      # quick test clip (seconds of trace time)
Rendering is split over --jobs low-priority worker processes (default 8) and joined losslessly.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from augment.lidar_corrupt import sector_mask  # noqa: E402

from iq1m_paths import DATA  # noqa: E402  (IQ1M_DATA selects the data root)
N_AZ, N_RNG = 1024, 256
RES = 0.0874
_FOV_CFG = yaml.safe_load(open(REPO / "configs/fov.yaml"))
FOV = (float(_FOV_CFG["az_min"]), float(_FOV_CFG["az_max"]))
W, H = 1920, 1224
GREY = (190, 190, 190)  # BGR
ORANGE = (0, 140, 255)

# name, cache dir (relative to data/cache), results name (data/results/chamfer), colour (BGR)
TILES = {
    "GT": ("lidar_bev/clean", None, (0, 0, 0)),
    "R_CFAR (xwr CFAR)": ("radar_bev/cfar", "R_cfar_fov56", (30, 30, 210)),
    "R_GRT (occ2d)": ("radar_bev/clean", "R_clean_fov56", (200, 90, 40)),
    "L, {w} deg sector blocked": ("lidar_bev/sector{w}", "L_sector{w}_fov56",
                                  (40, 140, 30)),
    "LR fusion (pilot, no camera)": ("fusion_bev/{run}/sector{w}/LR",
                                     "fusion_{run}_sector{w}_LR_fov56", (150, 40, 140)),
    "C (pending camera calibration)": ("camera_bev/clean", None, (0, 120, 200)),
    "CLR fusion (pending)": ("fusion_bev/{run}/sector{w}/CLR", None, (90, 30, 90)),
}
# tile rectangles (x, y, w, h) incl. a 36 px title bar
GRID = {
    "GT": (960, 0, 960, 540),
    "R_CFAR (xwr CFAR)": (0, 540, 640, 342),
    "R_GRT (occ2d)": (640, 540, 640, 342),
    "L, {w} deg sector blocked": (1280, 540, 640, 342),
    "LR fusion (pilot, no camera)": (0, 882, 640, 342),
    "C (pending camera calibration)": (640, 882, 640, 342),
    "CLR fusion (pending)": (1280, 882, 640, 342),
}
TITLE = 36


class Fan:
    """Pixel lookup for a top-down fan of the polar grid (index 0 = left, verified 9/25)."""

    def __init__(self, width: int) -> None:
        h = width // 2
        rmax = N_RNG * RES
        x = np.linspace(-rmax, rmax, width)
        y = np.linspace(rmax, 0, h)
        X, Y = np.meshgrid(x, y)
        r, a = np.hypot(X, Y), np.degrees(np.arctan2(X, Y))
        self.valid = (r < rmax) & (np.abs(a) <= 90)
        self.j = np.clip(np.rint((a + 90) / 180 * (N_AZ - 1)).astype(int), 0, N_AZ - 1)
        self.ir = np.clip(np.floor(r / RES).astype(int), 0, N_RNG - 1)
        self.shape = (h, width)
        base = np.full((h, width, 3), 245, np.uint8)
        base[self.valid] = 255
        c = (width // 2, h - 1)
        for rr in (5, 10, 15, 20):
            rad = int(rr / rmax * (width // 2))
            cv2.ellipse(base, c, (rad, rad), 0, 180, 360, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(base, f"{rr} m", (c[0] + 3, c[1] - rad - 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (150, 150, 150), 1, cv2.LINE_AA)
        for ang in FOV:
            t = np.radians(ang)
            end = (int(c[0] + (width // 2) * np.sin(t)), int(c[1] - (width // 2) * np.cos(t)))
            cv2.line(base, c, end, ORANGE, 1, cv2.LINE_AA)
        self.base = base

    def render(self, pred, gt, color, sector) -> np.ndarray:
        img = self.base.copy()
        if sector is not None:
            shade = sector[self.j] & self.valid
            img[shade] = (img[shade] * 0.85).astype(np.uint8)
        k = np.ones((2, 2), np.uint8)
        img[cv2.dilate((gt[self.j, self.ir] & self.valid).astype(np.uint8), k) > 0] = GREY
        if pred is not None:
            img[cv2.dilate((pred[self.j, self.ir] & self.valid).astype(np.uint8), k) > 0] = color
        return img


def text(img, s, org, scale=0.6, color=(30, 30, 30), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--run", default="pilot_rl")
    p.add_argument("--sector", type=int, default=60)
    p.add_argument("--speed", type=float, default=10.0)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--start", type=float, default=0.0, help="seconds into the trace")
    p.add_argument("--duration", type=float, help="seconds of trace time (default: all)")
    p.add_argument("--out", help="default data/figures/video_<trace>_<speed>x.mp4")
    p.add_argument("--jobs", type=int, default=8, help="render in N parallel parts, then join")
    p.add_argument("--part", help=argparse.SUPPRESS)  # internal: "lo:hi" output-frame range
    args = p.parse_args()
    trace, w = args.trace, args.sector

    cache, res_dir = DATA / "cache", DATA / "results/chamfer"
    gt_dir = cache / "lidar_bev/clean" / trace
    ts = np.load(gt_dir / "ts.npy")
    lidar_ts = np.load(gt_dir / "lidar_ts.npy")
    sources = {}
    for name, (cdir, rname, color) in TILES.items():
        label = name.format(w=w)
        d = cache / cdir.format(w=w, run=args.run) / trace
        # ts.npy is written last by every exporter, so it marks a finished cache
        arr = np.load(d / "occ.npy", mmap_mode="r") if (d / "ts.npy").exists() else None
        if arr is not None and not np.array_equal(np.load(d / "ts.npy"), ts[:len(arr)]):
            raise ValueError(f"{d}: frames not aligned with GT")
        cd = None
        if rname:
            m = res_dir / rname.format(w=w, run=args.run) / trace / "metrics.npz"
            cd = np.load(m)["chamfer_m"] if m.exists() else None
        sources[label] = (arr, cd, color, GRID[name])

    t_end = ts[-1] if args.duration is None else ts[0] + args.start + args.duration
    out_t = np.arange(ts[0] + args.start, t_end, args.speed / args.fps)
    frames = np.clip(np.searchsorted(ts, out_t), 0, len(ts) - 1)
    out = Path(args.out or DATA / f"figures/video_{trace.replace('/', '_')}_{args.speed:g}x.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.part is None and args.jobs > 1:
        render_parallel(args, len(frames), out)
        return
    if args.part is not None:
        lo, hi = map(int, args.part.split(":"))
        frames = frames[lo:hi]
        cv2.setNumThreads(1)

    cam_ts = np.fromfile(DATA / "iq1m" / trace / "camera/ts", dtype=np.float64)
    cap = cv2.VideoCapture(str(DATA / "iq1m" / trace / "camera/video.avi"))
    cam_pos = -1

    big, small = Fan(900), Fan(600)
    enc = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
         "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
         "-threads", "2", str(out)],
        stdin=subprocess.PIPE)
    start = time.perf_counter()
    last_seed, sector = None, None
    for k, f in enumerate(frames):
        canvas = np.full((H, W, 3), 255, np.uint8)
        # camera (sequential grab is much faster than seeking)
        ci = int(np.argmin(np.abs(cam_ts - lidar_ts[f])))
        if cam_pos < 0 and ci > 0:  # a part starts mid-trace: seek once, then read sequentially
            cap.set(cv2.CAP_PROP_POS_FRAMES, ci)
            cam_pos = ci - 1
        if ci > cam_pos:
            for _ in range(ci - cam_pos - 1):
                cap.grab()
            ok, cam = cap.read()
            cam_pos = ci
            if ok:
                cam_img = cv2.resize(cam, (960, 540), interpolation=cv2.INTER_AREA)
        canvas[0:540, 0:960] = cam_img
        cv2.rectangle(canvas, (0, 0), (430, 40), (30, 30, 30), -1)
        text(canvas, f"{trace}  t = {ts[f] - ts[0]:6.1f} s  ({args.speed:g}x)", (10, 28),
             0.7, (255, 255, 255), 2)
        seed = int(np.floor(lidar_ts[f] / 10.0))
        if seed != last_seed:
            sector, last_seed = sector_mask(float(lidar_ts[f]), float(w)), seed
        gt = np.unpackbits(np.asarray(sources["GT"][0][f]), axis=-1, count=N_RNG).astype(bool)
        for label, (arr, cd, color, (x, y, tw, th)) in sources.items():
            fan = big if label == "GT" else small
            fh, fw = fan.shape
            if arr is None or f >= len(arr):
                tile = fan.base.copy()
                tile[:] = (tile * 0.93).astype(np.uint8)
                title = f"{label}"
            else:
                pred = np.unpackbits(np.asarray(arr[f]), axis=-1, count=N_RNG).astype(bool)
                blocked = sector if ("sector" in label or "fusion" in label) else None
                if label == "GT":
                    tile = fan.render(pred, np.zeros_like(gt), color, None)
                    title = "GT: clean LiDAR (grey in other tiles)"
                else:
                    tile = fan.render(pred, gt, color, blocked)
                    title = label + (f"   Chamfer {cd[f]:.2f} m" if cd is not None else "")
            ox, oy = x + (tw - fw) // 2, y + TITLE
            canvas[oy:oy + fh, ox:ox + fw] = tile
            text(canvas, title, (x + 12, y + 25), 0.6)
        text(canvas, f"orange = camera FOV {FOV[0]:+.0f}..{FOV[1]:+.0f} deg   shaded = blocked LiDAR sector   "
             "Chamfer on frames inside the FOV", (972, 530), 0.45, (90, 90, 90))
        enc.stdin.write(canvas.tobytes())
        if k % 500 == 0:
            print(f"{k}/{len(frames)} frames ({time.perf_counter() - start:.0f}s)", flush=True)
    enc.stdin.close()
    enc.wait()
    print(f"wrote {out}: {len(frames)} frames, {len(frames) / args.fps:.1f} s video, "
          f"{time.perf_counter() - start:.0f}s to render")


def render_parallel(args, n_frames: int, out: Path) -> None:
    """Split output frames into `jobs` contiguous parts, render them in low-priority worker
    processes (1 OpenCV thread each), then join the parts losslessly with ffmpeg concat."""
    parts_dir = out.parent / f".parts_{out.stem}"
    parts_dir.mkdir(exist_ok=True)
    bounds = np.linspace(0, n_frames, args.jobs + 1).astype(int)
    start = time.perf_counter()
    workers, parts = [], []
    for k in range(args.jobs):
        part = parts_dir / f"part_{k:02d}.mp4"
        parts.append(part)
        cmd = [sys.executable, __file__, "--trace", args.trace, "--run", args.run,
               "--sector", str(args.sector), "--speed", str(args.speed), "--fps", str(args.fps),
               "--start", str(args.start), "--out", str(part), "--jobs", "1",
               "--part", f"{bounds[k]}:{bounds[k + 1]}"]
        if args.duration is not None:
            cmd += ["--duration", str(args.duration)]
        workers.append(subprocess.Popen(cmd, env=os.environ | {"OPENCV_NUM_THREADS": "1"},
                                        preexec_fn=lambda: os.nice(10)))
    if any(w.wait() for w in workers):
        raise RuntimeError("a render worker failed")
    listing = parts_dir / "parts.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat",
                    "-safe", "0", "-i", str(listing), "-c", "copy", str(out)], check=True)
    for p in parts + [listing]:
        p.unlink()
    parts_dir.rmdir()
    print(f"wrote {out}: {n_frames} frames, {n_frames / args.fps:.1f} s video, "
          f"{time.perf_counter() - start:.0f}s with {args.jobs} workers")


if __name__ == "__main__":
    main()
