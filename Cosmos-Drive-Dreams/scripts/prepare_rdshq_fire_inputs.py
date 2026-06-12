#!/usr/bin/env python3
"""
Generate depth + edge from rdshq_subset RGB, then write manifest.json and fire_scene_split.json.

Usage (from Cosmos-Drive-Dreams repo root):
  PYTHONPATH=cosmos-transfer1 python scripts/prepare_rdshq_fire_inputs.py /path/to/rdshq_subset

Example with MSCV-Capstone data:
  cd /path/to/MSCV-Capstone/Cosmos-Drive-Dreams
  PYTHONPATH=cosmos-transfer1 python scripts/prepare_rdshq_fire_inputs.py ../data/rdshq_subset

Requires: torch, transformers, opencv-python, imageio; Depth-Anything from HuggingFace.
Edge uses OpenCV Canny only (no omegaconf / full transfer1).
"""

from __future__ import annotations

import json
import os
import sys

import cv2
import imageio


def write_edge_video(rgb_path: str, edge_path: str, low=50, high=150):
    """Write Canny edge video from RGB (OpenCV only)."""
    cap = cv2.VideoCapture(rgb_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {rgb_path}")
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 24
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edge = cv2.Canny(gray, low, high)
        edge_bgr = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)
        frames.append(edge_bgr)
    cap.release()
    os.makedirs(os.path.dirname(edge_path), exist_ok=True)
    writer = imageio.get_writer(edge_path, fps=fps, macro_block_size=1)
    for f in frames:
        writer.append_data(f)
    writer.close()
    return edge_path


def main():
    if len(sys.argv) < 2:
        print("Usage: prepare_rdshq_fire_inputs.py <rdshq_subset_root>", file=sys.stderr)
        sys.exit(1)
    root = os.path.abspath(sys.argv[1])
    pairs_path = os.path.join(root, "pairs_manifest.json")
    if not os.path.isfile(pairs_path):
        print(f"Not found: {pairs_path}", file=sys.stderr)
        sys.exit(1)

    with open(pairs_path) as f:
        pairs = json.load(f)

    os.makedirs(os.path.join(root, "depth"), exist_ok=True)
    os.makedirs(os.path.join(root, "edge"), exist_ok=True)

    from cosmos_transfer1.auxiliary.depth_anything.model.depth_anything import DepthAnythingModel

    depth_model = DepthAnythingModel()

    manifest = []
    for i, p in enumerate(pairs):
        clip_id = p["clip_id"]
        sample_id = p.get("sample_id", clip_id)
        rgb_rel = p["rgb_path"]
        rgb_abs = os.path.join(root, rgb_rel)
        if not os.path.isfile(rgb_abs):
            print(f"Skip (missing rgb): {rgb_rel}")
            continue

        depth_rel = f"depth/{clip_id}_depth.mp4"
        edge_rel = f"edge/{clip_id}_edge.mp4"
        depth_abs = os.path.join(root, depth_rel)
        edge_abs = os.path.join(root, edge_rel)

        if not os.path.isfile(depth_abs):
            print(f"[{i+1}/{len(pairs)}] Depth: {clip_id[:24]}...")
            depth_model(rgb_abs, depth_abs)
        else:
            print(f"[{i+1}/{len(pairs)}] Depth exists: {clip_id[:24]}...")

        if not os.path.isfile(edge_abs):
            print(f"[{i+1}/{len(pairs)}] Edge: {clip_id[:24]}...")
            write_edge_video(rgb_abs, edge_abs)
        else:
            print(f"[{i+1}/{len(pairs)}] Edge exists: {clip_id[:24]}...")

        manifest.append({
            "sample_id": sample_id,
            "clip_id": clip_id,
            "video_path": rgb_rel,
            "depth_path": depth_rel,
            "edge_path": edge_rel,
            "lidar_path": p.get("lidar_path"),
        })

    manifest_path = os.path.join(root, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {manifest_path} ({len(manifest)} entries)")

    fire_split = {
        "description": "Fire-scene inputs from rdshq_subset",
        "dataset_root": ".",
        "manifest": "manifest.json",
        "sample_ids": [],
        "train": [m["sample_id"] for m in manifest],
        "val": [],
    }
    split_path = os.path.join(root, "fire_scene_split.json")
    with open(split_path, "w") as f:
        json.dump(fire_split, f, indent=2)
    print(f"Wrote {split_path}")


if __name__ == "__main__":
    main()
