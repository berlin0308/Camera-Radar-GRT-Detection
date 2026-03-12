#!/usr/bin/env python3
"""
Visualize LidarGen merged output in 3 separate matplotlib windows.

Reads the combined JPG (3-view overlay + range map + BEV) and displays:
  Window 1: Front view only (center panel from 3-view overlay)
  Window 2: LiDAR range map (GT + generated)
  Window 3: LiDAR BEV point cloud (GT + generated)

Usage:
  python scripts/visualize_lidargen_separate.py outputs/smoke_pipeline/lidargen_smoke/DataParallelID0000_Sample_Iter000000000_*.jpg
  python scripts/visualize_lidargen_separate.py outputs/smoke_pipeline/lidargen_smoke/  # auto-detect first jpg
"""

import argparse
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def find_row_boundaries(img: np.ndarray, row_ratios: list[float] | None = None) -> list[int]:
    """Find row boundaries. LidarGen merges [overlay, range_map, bev] vertically."""
    h, _ = img.shape[:2]
    if row_ratios is None:
        row_ratios = [1.0 / 3, 1.0 / 3, 1.0 / 3]
    boundaries = [0]
    cum = 0
    for r in row_ratios:
        cum += int(h * r)
        boundaries.append(min(cum, h))
    boundaries[-1] = h
    return boundaries


def split_lidargen_image(
    img: np.ndarray, row_ratios: list[float] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split merged LidarGen output into 3 rows.
    Row 1: 3-view overlay (left | front | right)
    Row 2: Range map (GT top, generated bottom)
    Row 3: BEV point cloud (GT left, generated right)
    """
    h, w = img.shape[:2]
    boundaries = find_row_boundaries(img, row_ratios)
    row1 = img[boundaries[0]:boundaries[1], :]  # overlay
    row2 = img[boundaries[1]:boundaries[2], :]  # range map
    row3 = img[boundaries[2]:boundaries[3], :]  # BEV

    return row1, row2, row3


def extract_front_view(overlay_row: np.ndarray) -> np.ndarray:
    """Extract center (front) view from 3-view overlay. Views are [left | front | right]."""
    _, w = overlay_row.shape[:2]
    third = w // 3
    return overlay_row[:, third : 2 * third]


def main():
    parser = argparse.ArgumentParser(description="Visualize LidarGen output in separate windows")
    parser.add_argument(
        "path",
        type=str,
        help="Path to LidarGen JPG or directory containing it",
    )
    parser.add_argument(
        "--no-block",
        action="store_true",
        help="Close windows on key press instead of blocking",
    )
    parser.add_argument(
        "--row-ratios",
        type=str,
        default=None,
        help="Comma-separated row height ratios e.g. '0.3,0.35,0.35' (overlay, range, bev)",
    )
    args = parser.parse_args()

    row_ratios = None
    if args.row_ratios:
        row_ratios = [float(x) for x in args.row_ratios.split(",")]
        if len(row_ratios) != 3:
            print("--row-ratios must have 3 values")
            sys.exit(1)

    path = args.path
    if os.path.isdir(path):
        jpgs = glob.glob(os.path.join(path, "*.jpg"))
        jpgs = [f for f in jpgs if "_pointcloud" not in f and "_overlay" not in f]
        if not jpgs:
            print(f"No LidarGen JPG found in {path}")
            sys.exit(1)
        path = jpgs[0]
        print(f"Using: {path}")

    if not os.path.isfile(path):
        print(f"File not found: {path}")
        sys.exit(1)

    img = np.array(Image.open(path).convert("RGB"))
    overlay_row, range_row, bev_row = split_lidargen_image(img, row_ratios)
    front_view = extract_front_view(overlay_row)

    # Create 3 separate figure windows
    fig1, ax1 = plt.subplots(1, 1, figsize=(8, 5))
    ax1.imshow(front_view)
    ax1.set_title("(1) Front View (LiDAR on ego camera)")
    ax1.axis("off")
    fig1.canvas.manager.set_window_title("Front View")

    fig2, ax2 = plt.subplots(1, 1, figsize=(10, 4))
    ax2.imshow(range_row)
    ax2.set_title("(2) LiDAR Range Map (GT top, Generated bottom)")
    ax2.axis("off")
    fig2.canvas.manager.set_window_title("Range Map")

    fig3, ax3 = plt.subplots(1, 1, figsize=(10, 5))
    ax3.imshow(bev_row)
    ax3.set_title("(3) LiDAR BEV (GT left, Generated right)")
    ax3.axis("off")
    fig3.canvas.manager.set_window_title("BEV Point Cloud")

    plt.show(block=not args.no_block)


if __name__ == "__main__":
    main()
