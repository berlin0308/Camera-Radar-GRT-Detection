# Create or validate Section 2 dataset: pairs_manifest.json + rgb/ (+ optional lidar/).
# No inference. See docs/DATASET_SCHEMA.md Section 2.
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os


def create_manifest_from_dirs(
    pair_dataset_root: str,
    rgb_subdir: str = "rgb",
    lidar_subdir: str = "lidar",
    lidar_suffix: str = ".tar",
    clip_id_from_basename: bool = True,
) -> list:
    """
    Scan rgb/ and optional lidar/ under pair_dataset_root and build pairs_manifest entries.
    Paths in manifest are relative to pair_dataset_root.
    """
    rgb_dir = os.path.join(pair_dataset_root, rgb_subdir)
    lidar_dir = os.path.join(pair_dataset_root, lidar_subdir)
    if not os.path.isdir(rgb_dir):
        raise FileNotFoundError(f"RGB directory not found: {rgb_dir}")

    entries = []
    for f in sorted(os.listdir(rgb_dir)):
        if not f.lower().endswith(".mp4"):
            continue
        rgb_path = os.path.join(rgb_subdir, f)
        abs_rgb = os.path.join(pair_dataset_root, rgb_path)
        if not os.path.isfile(abs_rgb):
            continue
        if clip_id_from_basename:
            clip_id = os.path.splitext(f)[0]
        else:
            clip_id = os.path.splitext(f)[0]
        lidar_path = None
        if os.path.isdir(lidar_dir):
            lidar_name = clip_id + lidar_suffix
            lidar_candidate = os.path.join(lidar_subdir, lidar_name)
            if os.path.isfile(os.path.join(pair_dataset_root, lidar_candidate)):
                lidar_path = lidar_candidate
        entry = {"clip_id": clip_id, "sample_id": clip_id, "rgb_path": rgb_path}
        if lidar_path:
            entry["lidar_path"] = lidar_path
        entries.append(entry)
    return entries


def validate_manifest(pair_dataset_root: str, manifest: list) -> list[str]:
    """Check that every rgb_path and lidar_path exists. Return list of error messages."""
    errors = []
    for i, row in enumerate(manifest):
        if not isinstance(row, dict):
            errors.append(f"Row {i}: not an object")
            continue
        if "clip_id" not in row or "rgb_path" not in row:
            errors.append(f"Row {i}: missing clip_id or rgb_path")
            continue
        rgb = row["rgb_path"]
        abs_rgb = rgb if os.path.isabs(rgb) else os.path.join(pair_dataset_root, rgb)
        if not os.path.isfile(abs_rgb):
            errors.append(f"Row {i} clip_id={row['clip_id']}: rgb_path not found: {abs_rgb}")
        lidar = row.get("lidar_path")
        if lidar:
            abs_lidar = lidar if os.path.isabs(lidar) else os.path.join(pair_dataset_root, lidar)
            if not os.path.isfile(abs_lidar):
                errors.append(f"Row {i} clip_id={row['clip_id']}: lidar_path not found: {abs_lidar}")
    return errors


def main():
    parser = argparse.ArgumentParser(
        description="Create or validate Section 2 pairs_manifest.json (docs/DATASET_SCHEMA.md). No inference."
    )
    parser.add_argument(
        "pair_dataset_root",
        type=str,
        help="Root directory containing rgb/ (and optionally lidar/).",
    )
    parser.add_argument(
        "--rgb_subdir",
        type=str,
        default="rgb",
        help="Subdirectory name for RGB videos.",
    )
    parser.add_argument(
        "--lidar_subdir",
        type=str,
        default="lidar",
        help="Subdirectory name for lidar files.",
    )
    parser.add_argument(
        "--lidar_suffix",
        type=str,
        default=".tar",
        help="Lidar filename suffix per clip (e.g. .tar).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Write pairs_manifest.json to this path (default: <pair_dataset_root>/pairs_manifest.json).",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Only validate existing pairs_manifest.json; do not create.",
    )
    args = parser.parse_args()

    root = os.path.abspath(args.pair_dataset_root)
    manifest_path = os.path.join(root, "pairs_manifest.json")
    if args.out:
        out_path = os.path.abspath(args.out)
    else:
        out_path = manifest_path

    if args.validate:
        if not os.path.isfile(manifest_path):
            print(f"Error: {manifest_path} not found.")
            return 1
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        if not isinstance(manifest, list):
            print("Error: pairs_manifest.json root must be a JSON array.")
            return 1
        errors = validate_manifest(root, manifest)
        if errors:
            for e in errors:
                print(e)
            return 1
        print(f"Valid: {len(manifest)} entries, all paths exist.")
        return 0

    entries = create_manifest_from_dirs(
        root,
        rgb_subdir=args.rgb_subdir,
        lidar_subdir=args.lidar_subdir,
        lidar_suffix=args.lidar_suffix,
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(entries, f, indent=2)
    print(f"Wrote {len(entries)} entries to {out_path}")
    return 0


if __name__ == "__main__":
    exit(main())
