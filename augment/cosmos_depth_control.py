"""Depth control video for Cosmos-Transfer2.5 from our own Depth Pro, instead of the pipeline's
VideoDepthAnything (which it computes from the RGB clip and normalises per video to 0-255).

Runs Depth Pro (the same model as bev/camera_depth.py, env `envs/depth`) on every frame of a clip
video as it is (1280x704 fisheye-mode frames; the control must be in the clip's own frame), converts
to the pipeline's convention (per-video min-max normalised, 0-255, 3-channel) and writes an mp4 with
the same frame count and fps. Use with `"depth": {"control_path": ..., "control_weight": ...}`.

  HF_HOME=... python augment/cosmos_depth_control.py --video data/cosmos/trial_hr1/church1_hr_rgb.mp4 \
      --out data/cosmos/trial_hr1/church1_hr_depthpro.mp4 [--near-bright]
"""
import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import DepthProForDepthEstimation, DepthProImageProcessor  # noqa: E402

from iq1m_paths import ENVS  # noqa: E402

FFMPEG = str(ENVS / "cfar/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--near-bright", action="store_true", help="write inverse depth (near = 255) instead of depth")
    ap.add_argument("--gamma", type=float, default=1.0, help="value^gamma after normalisation (< 1 spreads the far field)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 16
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    h, w = frames[0].shape[:2]
    dev = torch.device(args.device)
    proc = DepthProImageProcessor.from_pretrained("apple/DepthPro-hf")
    model = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf", dtype=torch.float16).to(dev).eval()
    inv = []
    with torch.inference_mode():
        for i in range(0, len(frames), args.batch):
            x = proc(images=frames[i:i + args.batch], return_tensors="pt")["pixel_values"].to(dev, torch.float16)
            pred = model(pixel_values=x).predicted_depth[:, None].float()  # canonical inverse depth
            pred = torch.nn.functional.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)[:, 0]
            inv.append(pred.clamp(min=1e-4).cpu().numpy())
            print(f"{i + len(x)}/{len(frames)}", flush=True)
    inv = np.concatenate(inv)  # [T, H, W] inverse depth (relative scale is irrelevant: normalised below)
    d = inv if args.near_bright else 1.0 / inv
    lo, hi = np.percentile(d, 0.5), np.percentile(d, 99.5)  # per-video normalisation, robust to outliers
    u8 = (np.clip((d - lo) / (hi - lo + 1e-8), 0, 1) ** args.gamma * 255.0).astype(np.uint8)
    out = Path(args.out)
    cmd = [FFMPEG, "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", "-preset", "medium", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for f in u8:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()
    cv2.imwrite(str(out.with_suffix(".frame50.png")), u8[min(50, len(u8) - 1)])
    print(f"{len(u8)} frames {w}x{h} @ {fps} fps -> {out} (near {'bright' if args.near_bright else 'dark'})", flush=True)


if __name__ == "__main__":
    main()
