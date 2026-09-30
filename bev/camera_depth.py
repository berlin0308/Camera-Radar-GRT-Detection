"""Camera baseline, part 1 (extrinsics-free): fisheye frame -> pinhole -> monocular metric depth.

For every radar frame of a trace (the GT timestamps), take the nearest camera frame, undistort
the fisheye image with the official red-rover intrinsics (`configs/calibration/iq1m_camera.json`)
to a pinhole image that keeps the full horizontal FOV, and predict depth (z-depth along the
pinhole optical axis). Default model: Depth Pro, given the true pinhole focal length. Its raw
metric scale is wrong on this camera (~4x too near, docs/experiments.md 2026-09-27); the scale is
fixed later from the ground plane by `bev/camera_to_bev.py`, which also applies the extrinsics.
So this cache depends on neither the extrinsics nor the camera height.

Runs in its own env (torch + transformers; not the GRT env), one worker per GPU:
  HF_HOME=/home/nas/Personal/Berlin/data/hf /home/nas/Personal/Berlin/envs/depth/bin/python \
      bev/camera_depth.py --traces outdoor/fifth --gpus 0 1 2 3
Output: data/cache/camera_depth/<name>/<trace>/{depth.npy (float16 [N, H, W], m, unscaled),
        ts.npy (radar ts, written last = finished), cam_idx.npy, cam_dt.npy, meta.json}
`--name` is the cache variant (default: the model name). `--degrade rain:3` applies
`augment.camera_physics.degrade` to the pinhole image before the depth model (it needs the clean
variant's depth + ground scale of the same trace for the distance-dependent effects).
`--valid-stride k` only computes every k-th frame (the rest stay 0 and `valid.npy` is False there).
A finished cache is skipped; an interrupted one resumes from each worker's last checkpoint.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import (AutoImageProcessor, AutoModelForDepthEstimation,
                          DepthProForDepthEstimation, DepthProImageProcessor)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from iq1m_paths import DATA  # noqa: E402  (IQ1M_DATA selects the data root)
MODELS = {
    "depth_pro": "apple/DepthPro-hf",
    "da2_metric_outdoor_large": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
    "da2_metric_outdoor_base": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
}


def pinhole(width: int, height: int, hfov_deg: float) -> np.ndarray:
    """Pinhole K whose image width spans +-hfov_deg/2 around the optical axis."""
    f = width / 2 / np.tan(np.radians(hfov_deg / 2))
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])


def undistort_maps(calib: dict, k_new: np.ndarray, size: tuple[int, int]):
    k = np.array([[calib["fx"], 0, calib["cx"]], [0, calib["fy"], calib["cy"]], [0, 0, 1]])
    d = np.array(calib["k"], dtype=np.float64).reshape(4, 1)
    return cv2.fisheye.initUndistortRectifyMap(k, d, np.eye(3), k_new, size, cv2.CV_16SC2)


def nearest_camera(cam_ts: np.ndarray, ts: np.ndarray) -> np.ndarray:
    i = np.clip(np.searchsorted(cam_ts, ts), 1, len(cam_ts) - 1)
    return np.where(ts - cam_ts[i - 1] < cam_ts[i] - ts, i - 1, i)


class Frames:
    """Sequential MJPEG reader that skips forward (camera indices must be non-decreasing)."""

    def __init__(self, path: Path) -> None:
        self.cap = cv2.VideoCapture(str(path))
        self.pos, self.frame = -1, None

    def get(self, i: int) -> np.ndarray:
        if i < self.pos:
            raise ValueError("camera indices must be non-decreasing")
        if i > self.pos + 30:  # far jump: seek (every MJPEG frame is a keyframe)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            self.pos = i - 1
        while self.pos < i:
            ok, self.frame = self.cap.read()
            if not ok:
                raise IOError(f"could not read camera frame {self.pos + 1}")
            self.pos += 1
        return self.frame


class Depth:
    """Model wrapper: list of RGB pinhole images -> [B, h, w] float32 depth (m)."""

    def __init__(self, name: str, dev: torch.device, focal: float, size: tuple[int, int]):
        self.name, self.dev, self.focal, self.size = name, dev, focal, size
        if name == "depth_pro":
            self.proc = DepthProImageProcessor.from_pretrained(MODELS[name])
            self.model = DepthProForDepthEstimation.from_pretrained(MODELS[name],
                                                                    dtype=torch.float16)
        else:
            self.proc = AutoImageProcessor.from_pretrained(MODELS[name])
            self.model = AutoModelForDepthEstimation.from_pretrained(MODELS[name],
                                                                     dtype=torch.float16)
        self.model = self.model.to(dev).eval()

    @torch.inference_mode()
    def __call__(self, imgs: list[np.ndarray]) -> np.ndarray:
        w, h = self.size
        x = self.proc(images=imgs, return_tensors="pt")["pixel_values"].to(self.dev, torch.float16)
        pred = self.model(pixel_values=x).predicted_depth[:, None].float()
        pred = torch.nn.functional.interpolate(pred, size=(h, w), mode="bilinear",
                                               align_corners=False)[:, 0]
        if self.name == "depth_pro":  # canonical inverse depth -> depth, with the true focal
            pred = 1.0 / torch.clamp(pred * w / self.focal, min=1e-4, max=1e4)
        return pred.clamp(min=0).cpu().numpy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--start", type=int, default=0, help="first radar (GT) frame")
    p.add_argument("--count", type=int, help="number of radar frames (default: to the end)")
    p.add_argument("--model", default="depth_pro", choices=list(MODELS))
    p.add_argument("--width", type=int, default=640, help="pinhole image / cached depth width")
    p.add_argument("--hfov", type=float, default=113.0, help="pinhole horizontal FOV (deg)")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--gpus", type=int, nargs="+", default=[0], help="one worker per GPU")
    p.add_argument("--out", default=str(DATA / "cache/camera_depth"))
    p.add_argument("--name", help="cache variant name (default: --model)")
    p.add_argument("--degrade", help="condition:level, e.g. night:2 (augment/camera_physics.py)")
    p.add_argument("--clean", default="clean", help="clean variant used by --degrade (depth, scale)")
    p.add_argument("--valid-stride", type=int, default=1, help="compute every k-th frame only")
    p.add_argument("--shard", type=int, help=argparse.SUPPRESS)  # internal: worker index
    args = p.parse_args()

    w, h = args.width, round(args.width * 1080 / 1920)
    k_new = pinhole(w, h, args.hfov)
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    for t in args.traces:
        gt_ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
        ts = gt_ts[args.start:None if args.count is None else args.start + args.count]
        cam_ts = np.fromfile(DATA / "iq1m" / t / "camera/ts", dtype="f8")
        cam_idx = nearest_camera(cam_ts, ts)
        out = Path(args.out) / (args.name or args.model) / t
        if args.shard is not None:
            run_shard(args, t, cam_idx, k_new, (w, h), out)
            continue
        out.mkdir(parents=True, exist_ok=True)
        if (out / "ts.npy").exists():  # ts.npy marks a finished cache
            print(f"{t}: {out} is finished, skipping", flush=True)
            continue
        if not (out / "depth.npy").exists() or np.load(
                out / "depth.npy", mmap_mode="r").shape != (len(ts), h, w):
            np.lib.format.open_memmap(out / "depth.npy", "w+", np.float16, (len(ts), h, w)).flush()
            for f in out.glob("progress_*.txt"):
                f.unlink()
        start = time.perf_counter()
        # shared server: CPU threads capped per worker, low priority
        env = os.environ | {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
        workers = [subprocess.Popen(
            [sys.executable, __file__, "--traces", t, "--start", str(args.start),
             *(["--count", str(args.count)] if args.count is not None else []),
             "--model", args.model, "--width", str(w), "--hfov", str(args.hfov),
             "--batch", str(args.batch), "--gpus", *map(str, args.gpus), "--out", args.out,
             "--name", args.name or args.model, "--clean", args.clean,
             "--valid-stride", str(args.valid_stride),
             *(["--degrade", args.degrade] if args.degrade else []),
             "--shard", str(k)], env=env, preexec_fn=lambda: os.nice(10))
            for k in range(len(args.gpus))]
        if any(wk.wait() for wk in workers):
            raise RuntimeError(f"{t}: a depth worker failed")
        valid = np.zeros(len(ts), dtype=bool)
        valid[::args.valid_stride] = True
        np.save(out / "valid.npy", valid)
        for f in out.glob("progress_*.txt"):
            f.unlink()
        np.save(out / "cam_idx.npy", cam_idx)
        np.save(out / "cam_dt.npy", cam_ts[cam_idx] - ts)
        json.dump({"trace": t, "model": MODELS[args.model], "frames": int(len(ts)),
                   "start": args.start, "K": k_new.tolist(), "size": [w, h],
                   "degrade": args.degrade, "valid_stride": args.valid_stride,
                   "hfov_deg": args.hfov,
                   "depth": "z-depth along the pinhole optical axis (m), raw model scale",
                   "intrinsics": "configs/calibration/iq1m_camera.json (OpenCV fisheye)",
                   "commit": commit}, open(out / "meta.json", "w"), indent=2)
        np.save(out / "ts.npy", ts)
        print(f"{t}: {len(ts)} frames in {time.perf_counter() - start:.0f}s on GPUs "
              f"{args.gpus} -> {out}; |camera - radar dt| median "
              f"{np.median(np.abs(cam_ts[cam_idx] - ts)) * 1e3:.1f} ms", flush=True)


def run_shard(args, trace: str, cam_idx: np.ndarray, k_new: np.ndarray,
              size: tuple[int, int], out: Path) -> None:
    bounds = np.linspace(0, len(cam_idx), len(args.gpus) + 1).astype(int)
    lo, hi = bounds[args.shard], bounds[args.shard + 1]
    calib = json.load(open(REPO / "configs/calibration/iq1m_camera.json"))
    maps = undistort_maps(calib, k_new, size)
    model = Depth(args.model, torch.device(f"cuda:{args.gpus[args.shard]}"), k_new[0, 0], size)
    depth = np.load(out / "depth.npy", mmap_mode="r+")
    frames = Frames(DATA / "iq1m" / trace / "camera/video.avi")
    degrade = None
    if args.degrade:
        from augment.camera_physics import Degrader
        cond, level = args.degrade.split(":")
        degrade = Degrader(cond, int(level), trace, args.clean, k_new)
    rows = np.arange(lo, hi)
    rows = rows[rows % args.valid_stride == 0]
    progress = out / f"progress_{args.shard}.txt"
    if progress.exists():  # resume: rows before this one are on disk
        rows = rows[rows >= int(progress.read_text())]
    start, total = time.perf_counter(), len(rows)
    for b0 in range(0, len(rows), args.batch):
        r = rows[b0:b0 + args.batch]
        imgs = [cv2.cvtColor(cv2.remap(frames.get(int(cam_idx[i])), *maps, cv2.INTER_LINEAR),
                             cv2.COLOR_BGR2RGB) for i in r]
        if degrade is not None:
            imgs = [degrade(im, int(i)) for im, i in zip(imgs, r)]
        depth[r] = model(imgs).astype(np.float16)
        if b0 % (args.batch * 100) == 0:
            depth.flush()
            progress.write_text(str(int(r[0])))
            if args.shard == 0 and b0:
                eta = (total - b0) / b0 * (time.perf_counter() - start)
                print(f"{trace} worker 0: {b0}/{total} frames, ETA {eta / 60:.0f} min", flush=True)
    depth.flush()


if __name__ == "__main__":
    main()
