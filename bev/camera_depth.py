"""Camera baseline, part 1 (extrinsics-free): fisheye frame -> pinhole -> Depth Anything V2 metric depth.

For every radar frame of a trace (the GT timestamps), take the nearest camera frame, undistort
the fisheye image with the official red-rover intrinsics (`configs/calibration/iq1m_camera.json`)
to a pinhole image that keeps the full horizontal FOV, and predict metric depth (z-depth along
the pinhole optical axis). The cache holds depth in the *camera* frame only; turning it into a
BEV needs the camera->LiDAR extrinsics and is done by `bev/camera_to_bev.py`.

Runs in its own env (torch + transformers; not the GRT env):
  HF_HOME=/home/nas/Personal/Berlin/data/hf /home/nas/Personal/Berlin/envs/depth/bin/python \
      bev/camera_depth.py --traces outdoor/fifth --start 24000 --count 1200
Output: data/cache/camera_depth/<model>/<trace>/{depth.npy (float16 [N, H, W], m),
        ts.npy (radar ts, written last = finished), cam_idx.npy, cam_dt.npy, meta.json}
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

REPO = Path(__file__).resolve().parents[1]
DATA = Path("/home/nas/Personal/Berlin/data")
MODELS = {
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--start", type=int, default=0, help="first radar (GT) frame")
    p.add_argument("--count", type=int, help="number of radar frames (default: to the end)")
    p.add_argument("--model", default="da2_metric_outdoor_large", choices=list(MODELS))
    p.add_argument("--width", type=int, default=640, help="pinhole image / cached depth width")
    p.add_argument("--hfov", type=float, default=113.0, help="pinhole horizontal FOV (deg)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", default=str(DATA / "cache/camera_depth"))
    args = p.parse_args()

    calib = json.load(open(REPO / "configs/calibration/iq1m_camera.json"))
    w, h = args.width, round(args.width * 1080 / 1920)
    k_new = pinhole(w, h, args.hfov)
    maps = undistort_maps(calib, k_new, (w, h))
    dev = torch.device(f"cuda:{args.gpu}")
    proc = AutoImageProcessor.from_pretrained(MODELS[args.model])
    model = AutoModelForDepthEstimation.from_pretrained(
        MODELS[args.model], torch_dtype=torch.float16).to(dev).eval()
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()

    for t in args.traces:
        gt_ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
        ts = gt_ts[args.start:None if args.count is None else args.start + args.count]
        cam_ts = np.fromfile(DATA / "iq1m" / t / "camera/ts", dtype="f8")
        cam_idx = nearest_camera(cam_ts, ts)
        out = Path(args.out) / args.model / t
        out.mkdir(parents=True, exist_ok=True)
        (out / "ts.npy").unlink(missing_ok=True)  # ts.npy marks a finished cache
        depth = np.lib.format.open_memmap(out / "depth.npy", "w+", np.float16, (len(ts), h, w))
        frames = Frames(DATA / "iq1m" / t / "camera/video.avi")
        start = time.perf_counter()
        for s0 in range(0, len(ts), args.batch):
            idx = cam_idx[s0:s0 + args.batch]
            imgs = [cv2.cvtColor(cv2.remap(frames.get(int(i)), *maps, cv2.INTER_LINEAR),
                                 cv2.COLOR_BGR2RGB) for i in idx]
            inputs = proc(images=imgs, return_tensors="pt").to(dev, torch.float16)
            with torch.inference_mode():
                pred = model(**inputs).predicted_depth  # [B, h', w'] metres
            pred = torch.nn.functional.interpolate(pred[:, None].float(), size=(h, w),
                                                   mode="bicubic", align_corners=False)[:, 0]
            depth[s0:s0 + len(idx)] = pred.clamp(min=0).cpu().numpy().astype(np.float16)
            if s0 % (args.batch * 100) == 0:
                done = s0 + len(idx)
                eta = (len(ts) - done) / done * (time.perf_counter() - start)
                print(f"{t}: {done}/{len(ts)} frames, ETA {eta / 60:.0f} min", flush=True)
        depth.flush()
        np.save(out / "cam_idx.npy", cam_idx)
        np.save(out / "cam_dt.npy", cam_ts[cam_idx] - ts)
        json.dump({"trace": t, "model": MODELS[args.model], "frames": int(len(ts)),
                   "start": args.start, "K": k_new.tolist(), "size": [w, h],
                   "hfov_deg": args.hfov, "depth": "z-depth along the pinhole optical axis (m)",
                   "intrinsics": "configs/calibration/iq1m_camera.json (OpenCV fisheye)",
                   "commit": commit}, open(out / "meta.json", "w"), indent=2)
        np.save(out / "ts.npy", ts)
        print(f"{t}: {len(ts)} frames in {time.perf_counter() - start:.0f}s -> {out}; "
              f"|camera - radar dt| median {np.median(np.abs(cam_ts[cam_idx] - ts)) * 1e3:.1f} ms")


if __name__ == "__main__":
    main()
