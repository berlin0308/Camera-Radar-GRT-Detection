# Populate data/rdshq_subset with up to N_SAMPLES that have BOTH rgb and lidar.
# Copies files (no symlinks). Run from repo root (MSCV-Capstone).
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
import shutil
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COSMOS_DATA = os.path.join(REPO_ROOT, "data", "cosmos_drive_dreams")
SUBSET_ROOT = os.path.join(REPO_ROOT, "data", "rdshq_subset")
RGB_SOURCE = os.path.join(COSMOS_DATA, "single_view_mp4", "generation")
LIDAR_SOURCE = os.path.join(COSMOS_DATA, "lidar_raw")
TARGET_RGB = os.path.join(SUBSET_ROOT, "rgb")
TARGET_LIDAR = os.path.join(SUBSET_ROOT, "lidar")
N_SAMPLES = 18  # use 18 (all clips with both rgb+lidar in current data); set 20 if more lidar added

# From filename like "0079aad7-..._570805200000_570825200000_0_Sunny.mp4" -> "0079aad7-..._570805200000_570825200000"
CLIP_ID_PATTERN = re.compile(r"^(.+)_[01]_[A-Za-z_]+\.mp4$")


def main():
    os.makedirs(TARGET_RGB, exist_ok=True)
    os.makedirs(TARGET_LIDAR, exist_ok=True)

    # clip_id -> one rgb path (first mp4 we see for that clip)
    clip_to_rgb = {}
    for f in sorted(os.listdir(RGB_SOURCE)):
        if not f.lower().endswith(".mp4"):
            continue
        m = CLIP_ID_PATTERN.match(f)
        if not m:
            continue
        clip_id = m.group(1)
        if clip_id not in clip_to_rgb:
            clip_to_rgb[clip_id] = os.path.join(RGB_SOURCE, f)

    # clip_id -> lidar tar path (must exist locally)
    lidar_tars = {}
    for f in os.listdir(LIDAR_SOURCE):
        if f.endswith(".tar"):
            clip_id = f[:-4]
            path = os.path.join(LIDAR_SOURCE, f)
            if os.path.isfile(path):
                lidar_tars[clip_id] = path

    # Only clips that have BOTH rgb and lidar
    clips_with_both = sorted(set(clip_to_rgb.keys()) & set(lidar_tars.keys()))
    selected = clips_with_both[:N_SAMPLES]

    if len(selected) < N_SAMPLES:
        print(
            f"Note: {len(selected)} clips have both rgb and lidar (requested {N_SAMPLES}). Using all {len(selected)}.",
            file=sys.stderr,
        )

    # Remove existing files/symlinks in target dirs that are not in selected (clean old subset)
    for d, suffix in [(TARGET_RGB, ".mp4"), (TARGET_LIDAR, ".tar")]:
        for f in os.listdir(d):
            if not f.endswith(suffix):
                continue
            clip_id = f[: -len(suffix)]
            if clip_id not in selected:
                path = os.path.join(d, f)
                if os.path.lexists(path):
                    os.remove(path)

    # Copy (no symlinks) rgb and lidar for selected clips
    for clip_id in selected:
        rgb_src = clip_to_rgb[clip_id]
        rgb_dst = os.path.join(TARGET_RGB, f"{clip_id}.mp4")
        if os.path.lexists(rgb_dst):
            os.remove(rgb_dst)
        shutil.copy2(rgb_src, rgb_dst)

        lidar_src = lidar_tars[clip_id]
        lidar_dst = os.path.join(TARGET_LIDAR, f"{clip_id}.tar")
        if os.path.lexists(lidar_dst):
            os.remove(lidar_dst)
        shutil.copy2(lidar_src, lidar_dst)

    # Write pairs_manifest.json
    manifest = []
    for clip_id in selected:
        entry = {
            "clip_id": clip_id,
            "sample_id": clip_id,
            "rgb_path": f"rgb/{clip_id}.mp4",
            "lidar_path": f"lidar/{clip_id}.tar",
        }
        manifest.append(entry)
    manifest_path = os.path.join(SUBSET_ROOT, "pairs_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Populated {len(selected)} samples (all with rgb + lidar) under {SUBSET_ROOT} (copies, no symlinks).")
    print(f"Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
