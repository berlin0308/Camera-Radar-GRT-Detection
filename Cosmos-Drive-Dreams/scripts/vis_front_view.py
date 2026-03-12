#!/usr/bin/env python3
"""
Front view + BEV LiDAR visualization from mp4 + lidar npz.

Modes:
  1. Single frame (default): show/save front view and BEV from one npz.
  2. BEV video (--bev-video): read all *_lidar.npz from --lidar-dir,
     render BEV for each frame, and write an mp4 video.

Lidar npz format (saved by imagetolidar_pipeline):
  - points: (N, 3) point cloud in lidar frame (X forward, Y left, Z up)
  - camera_intrinsics: (11,) FTheta params
  - camera_to_lidar: (4, 4) transform matrix
  - frame_index: int

Usage:
  # Single frame
  python scripts/vis_front_view.py --mp4 video.mp4 --lidar xxx_lidar.npz
  python scripts/vis_front_view.py --mp4 video.mp4 --lidar xxx_lidar.npz --save out.jpg

  # BEV video from directory of npz files
  python scripts/vis_front_view.py --lidar-dir outputs/lidargen_smoke/ --bev-video bev.mp4
  python scripts/vis_front_view.py --lidar-dir outputs/lidargen_smoke/ --bev-video bev.mp4 --fps 5
"""

import argparse
import glob
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
COSMOS_LIDARGEN = os.path.join(REPO_ROOT, "cosmos-transfer-lidargen")
if os.path.isdir(COSMOS_LIDARGEN) and COSMOS_LIDARGEN not in sys.path:
    sys.path.insert(0, COSMOS_LIDARGEN)

from cosmos_predict1.utils.lidar_rangemap import draw_lidar_points
from cosmos_predict1.utils.camera.ftheta import FThetaCamera


def load_frame(mp4_path: str, frame_index: int) -> np.ndarray:
    """Load a single frame from mp4 as RGB (H, W, 3) in [0, 255]."""
    cap = cv2.VideoCapture(mp4_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise ValueError(f"Failed to read frame {frame_index} from {mp4_path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def project_and_overlay(rgb: np.ndarray, points: np.ndarray, camera_intrinsics: np.ndarray, camera_to_lidar: np.ndarray) -> np.ndarray:
    """Project lidar points onto RGB and overlay. Returns (H, W, 3) in [0, 1]."""
    camera_model = FThetaCamera.from_numpy(camera_intrinsics, device="cpu")
    visual_lidar = draw_lidar_points(points, camera_model, camera_to_lidar)
    visual_lidar = visual_lidar.astype(np.float32) / 255.0

    h_cam, w_cam = int(camera_model._height), int(camera_model._width)
    if rgb.shape[0] != h_cam or rgb.shape[1] != w_cam:
        rgb = cv2.resize(rgb, (w_cam, h_cam), interpolation=cv2.INTER_LINEAR)
    rgb_01 = rgb.astype(np.float32) / 255.0

    overlaid = (visual_lidar * 0.6 + rgb_01).clip(0, 1)
    return overlaid


def render_bev(points: np.ndarray, range_m: float = 50.0, fov_deg: float = 120.0,
               fig_size: float = 5.0, dpi: int = 100, title: str = None) -> np.ndarray:
    """Render BEV of lidar points filtered to front_wide FOV.
    Returns uint8 RGB array (H, W, 3)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    empty = np.full((int(fig_size * dpi), int(fig_size * dpi), 3), 40, dtype=np.uint8)
    if points.size == 0:
        return empty

    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    half_fov = np.radians(fov_deg / 2.0)
    fov_mask = (x > 0) & (np.abs(np.arctan2(y, x)) <= half_fov)
    range_mask = (x <= range_m) & (np.abs(y) <= range_m)
    mask = fov_mask & range_mask
    x, y, z = x[mask], y[mask], z[mask]
    if x.size == 0:
        return empty

    fig = Figure(figsize=(fig_size, fig_size), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    # Negate y so that "left in world" maps to "left on screen"
    sc = ax.scatter(-y, x, c=z, s=0.3, cmap="rainbow", vmin=-2, vmax=4)
    ax.set_aspect("equal")
    y_max = range_m * np.sin(half_fov)
    ax.set_xlim(-y_max, y_max)
    ax.set_ylim(0, range_m)
    ax.plot([0, -y_max], [0, range_m * np.cos(half_fov)], "w--", lw=0.8, alpha=0.5)
    ax.plot([0, y_max], [0, range_m * np.cos(half_fov)], "w--", lw=0.8, alpha=0.5)
    ax.plot(0, 0, "rv", markersize=8)
    ax.set_facecolor("#1a1a1a")
    ax.set_xlabel("← Left     Right →")
    ax.set_ylabel("X (forward) [m]")
    if title:
        ax.set_title(title, color="white")
    else:
        ax.set_title(f"BEV LiDAR — {fov_deg:.0f}° FOV", color="white")
    fig.colorbar(sc, ax=ax, label="Z [m]")
    fig.patch.set_facecolor("#1a1a1a")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3]
    plt.close(fig)
    return buf


def load_npz(path: str):
    """Load lidar npz and return (points, camera_intrinsics, camera_to_lidar, frame_index)."""
    data = np.load(path, allow_pickle=True)
    points = np.asarray(data["points"], dtype=np.float32)
    cam_intr = np.atleast_1d(np.asarray(data["camera_intrinsics"])).flatten().astype(np.float32)
    cam_to_lid = np.asarray(data["camera_to_lidar"], dtype=np.float32)
    fidx = int(data["frame_index"]) if "frame_index" in data else 0
    return points, cam_intr, cam_to_lid, fidx


def make_bev_video(npz_dir: str, output_mp4: str, fps: int = 5, range_m: float = 50.0,
                   fig_size: float = 6.0, dpi: int = 120):
    """Read all *_lidar.npz from npz_dir, render BEV for each, write mp4."""
    npz_files = sorted(glob.glob(os.path.join(npz_dir, "*_lidar.npz")))
    if not npz_files:
        print(f"No *_lidar.npz files found in {npz_dir}")
        sys.exit(1)

    entries = []
    for f in npz_files:
        pts, _, _, fidx = load_npz(f)
        entries.append((fidx, pts, f))
    entries.sort(key=lambda e: e[0])

    print(f"Found {len(entries)} lidar frames, frame indices: {[e[0] for e in entries]}")

    writer = None
    for i, (fidx, pts, fpath) in enumerate(entries):
        bev = render_bev(pts, range_m=range_m, fig_size=fig_size, dpi=dpi,
                         title=f"BEV LiDAR — frame {fidx}")
        h, w = bev.shape[:2]
        if h % 2 != 0:
            bev = bev[:h - 1]
            h -= 1
        if w % 2 != 0:
            bev = bev[:, :w - 1]
            w -= 1

        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_mp4, fourcc, fps, (w, h))
            if not writer.isOpened():
                print(f"Failed to open video writer for {output_mp4}")
                sys.exit(1)

        bgr = cv2.cvtColor(bev, cv2.COLOR_RGB2BGR)
        writer.write(bgr)
        print(f"  [{i + 1}/{len(entries)}] frame_index={fidx}  points={pts.shape[0]}")

    writer.release()
    print(f"\nBEV video saved: {output_mp4}  ({len(entries)} frames, {fps} fps)")


def main_single(args):
    """Single-frame mode: show/save front view + BEV."""
    if not os.path.isfile(args.mp4):
        print(f"MP4 not found: {args.mp4}")
        sys.exit(1)
    if not os.path.isfile(args.lidar):
        print(f"Lidar npz not found: {args.lidar}")
        sys.exit(1)

    points, camera_intrinsics, camera_to_lidar, frame_index = load_npz(args.lidar)
    if args.frame is not None:
        frame_index = args.frame

    if camera_intrinsics.size != 11:
        front_view_jpg = args.lidar.replace("_lidar.npz", "_front_view.jpg")
        if os.path.isfile(front_view_jpg):
            print(f"Note: npz has invalid camera_intrinsics (size {camera_intrinsics.size}), using pre-rendered {os.path.basename(front_view_jpg)}")
            overlaid = np.array(Image.open(front_view_jpg).convert("RGB")).astype(np.float32) / 255.0
        else:
            raise ValueError(
                f"camera_intrinsics in npz has size {camera_intrinsics.size} (expected 11). "
                f"Re-run LidarGen to get a fixed npz, or place {os.path.basename(front_view_jpg)} next to the npz."
            )
    else:
        cap = cv2.VideoCapture(args.mp4)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if frame_index >= n_frames:
            frame_index = min(frame_index, n_frames - 1) if n_frames else 0
            print(f"Note: using frame {frame_index} (video has {n_frames} frames)")
        rgb = load_frame(args.mp4, frame_index)
        overlaid = project_and_overlay(rgb, points, camera_intrinsics, camera_to_lidar)

    bev_img = render_bev(points, range_m=50.0)

    save_base = args.save
    if save_base:
        base, ext = os.path.splitext(save_base)
        front_path = f"{base}_front{ext}"
        bev_path = f"{base}_bev{ext}"
    else:
        front_path = None
        bev_path = None

    fig1, ax1 = plt.subplots(1, 1, figsize=(10, 6))
    ax1.imshow(overlaid)
    ax1.set_title(f"Front View: Camera + LiDAR (frame {frame_index})")
    ax1.axis("off")
    fig1.tight_layout()
    if front_path:
        fig1.savefig(front_path, dpi=150, bbox_inches="tight")
        print(f"Saved front view to {front_path}")

    fig2, ax2 = plt.subplots(1, 1, figsize=(6, 6))
    ax2.imshow(bev_img)
    ax2.set_title("BEV LiDAR")
    ax2.axis("off")
    fig2.tight_layout()
    if bev_path:
        fig2.savefig(bev_path, dpi=150, bbox_inches="tight")
        print(f"Saved BEV to {bev_path}")

    if not save_base:
        plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Front view + BEV LiDAR visualization from mp4 + lidar npz"
    )
    # Single-frame mode
    parser.add_argument("--mp4", type=str, default=None, help="Path to front camera mp4")
    parser.add_argument("--lidar", type=str, default=None, help="Path to single *_lidar.npz")
    parser.add_argument("--frame", type=int, default=None, help="Frame index override")
    parser.add_argument("--save", type=str, default=None, help="Save image base path (produces *_front.jpg + *_bev.jpg)")

    # BEV video mode
    parser.add_argument("--lidar-dir", type=str, default=None,
                        help="Directory containing *_lidar.npz files (for --bev-video)")
    parser.add_argument("--bev-video", type=str, default=None,
                        help="Output BEV video path (e.g. bev.mp4). Requires --lidar-dir.")
    parser.add_argument("--fps", type=int, default=5, help="FPS for BEV video (default: 5)")
    parser.add_argument("--range", type=float, default=50.0, help="BEV range in meters (default: 50)")
    parser.add_argument("--dpi", type=int, default=120, help="DPI for BEV rendering (default: 120, use 200+ for high-res)")

    args = parser.parse_args()

    if args.bev_video:
        if not args.lidar_dir:
            parser.error("--bev-video requires --lidar-dir")
        make_bev_video(args.lidar_dir, args.bev_video, fps=args.fps, range_m=args.range,
                       dpi=args.dpi)
    else:
        if not args.mp4 or not args.lidar:
            parser.error("Single-frame mode requires --mp4 and --lidar")
        main_single(args)


if __name__ == "__main__":
    main()
