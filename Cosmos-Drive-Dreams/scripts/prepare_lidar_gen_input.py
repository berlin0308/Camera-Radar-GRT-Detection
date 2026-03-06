# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Prepare Cosmos-Transfer-LidarGen input layout from pipeline 4_multiview_rgb and RDS-HQ pose/intrinsics.
# Output: 5_lidar_gen_input with camera folders (ftheta_camera_*) and pose, ftheta_intrinsic
# so that cosmos-transfer-lidargen dataloader can find multi-view RGB and calibration.
# See: cosmos-transfer-lidargen/README.md dataset format.

import argparse
import os
import shutil


# Lidar-Gen uses 3 views: front_wide, rear_left, rear_right (view_indices [0, 3, 4])
LIDAR_GEN_VIEWS = [
    "ftheta_camera_front_wide_120fov",
    "ftheta_camera_rear_left_70fov",
    "ftheta_camera_rear_right_70fov",
]


def main():
    parser = argparse.ArgumentParser(
        description="Prepare lidar-gen input layout from multiview RGB and RDS-HQ."
    )
    parser.add_argument(
        "--multiview_dir",
        type=str,
        required=True,
        help="Pipeline 4_multiview_rgb directory (Transfer 2.5 output).",
    )
    parser.add_argument(
        "--rds_hq_root",
        type=str,
        required=True,
        help="RDS-HQ root containing pose/, ftheta_intrinsic/, etc.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Output directory (e.g. 5_lidar_gen_input).",
    )
    parser.add_argument(
        "--symlink",
        action="store_true",
        help="Use symlinks instead of copying where possible.",
    )
    args = parser.parse_args()

    multiview_dir = os.path.abspath(args.multiview_dir)
    rds_hq_root = os.path.abspath(args.rds_hq_root)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # Copy or symlink pose and ftheta_intrinsic from RDS-HQ so lidar-gen finds them
    for folder in ("pose", "ftheta_intrinsic", "vehicle_pose"):
        src = os.path.join(rds_hq_root, folder)
        dst = os.path.join(out_dir, folder)
        if os.path.isdir(src):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            if args.symlink:
                os.symlink(src, dst)
            else:
                shutil.copytree(src, dst)
            print(f"Linked/copied {folder} -> {dst}")

    # Create per-view camera folders and link/copy multiview RGB into them
    for view in LIDAR_GEN_VIEWS:
        view_dir = os.path.join(out_dir, view)
        os.makedirs(view_dir, exist_ok=True)

    if not os.path.isdir(multiview_dir):
        print(f"Multiview dir not found: {multiview_dir}. Create it by running Transfer 2.5 step.")
        return
    for item in sorted(os.listdir(multiview_dir)):
        sub = os.path.join(multiview_dir, item)
        if not os.path.isdir(sub):
            continue
        for view in LIDAR_GEN_VIEWS:
            view_dir = os.path.join(out_dir, view)
            candidates = [
                os.path.join(sub, f"{view}.mp4"),
                os.path.join(sub, "grid.mp4"),
                os.path.join(sub, f"{item}.mp4"),
                os.path.join(sub, "output.mp4"),
            ]
            src_mp4 = None
            for c in candidates:
                if os.path.isfile(c):
                    src_mp4 = c
                    break
            if src_mp4 is None:
                continue
            dst_mp4 = os.path.join(view_dir, f"{item}.mp4")
            if os.path.lexists(dst_mp4):
                os.remove(dst_mp4)
            if args.symlink:
                os.symlink(src_mp4, dst_mp4)
            else:
                shutil.copy2(src_mp4, dst_mp4)
            print(f"  {view}/{item}.mp4 <- {src_mp4}")

    print(f"Prepared lidar-gen input under {out_dir}")
