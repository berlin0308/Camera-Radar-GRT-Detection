# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Generate Cosmos-Transfer 2.5 multiview spec JSONs from pipeline 1_conditions and 2_captions.
# Output: one JSON per (clip_id, variation) for use with cosmos-transfer2.5 examples.multiview.
# See: https://github.com/nvidia-cosmos/cosmos-transfer2.5/blob/main/docs/inference_auto_multiview.md

import argparse
import json
import os
import re


# Camera folder names produced by render_from_rds_hq.py (must match dataset config)
VIEW_NAMES = [
    "ftheta_camera_front_wide_120fov",
    "ftheta_camera_cross_left_120fov",
    "ftheta_camera_cross_right_120fov",
    "ftheta_camera_rear_tele_30fov",
    "ftheta_camera_rear_left_70fov",
    "ftheta_camera_rear_right_70fov",
]


def sanitize_filename(s: str) -> str:
    """Replace spaces and unsafe chars for use in filenames."""
    return re.sub(r"[^\w\-]", "_", s).strip("_") or "variation"


def build_spec(
    conditions_dir: str,
    captions_path: str,
    clip_id: str,
    variation: str,
    prompt: str,
    out_path: str,
) -> bool:
    """
    Build one multiview spec JSON for Transfer 2.5.
    Uses absolute paths so Transfer 2.5 can be run from another repo.
    """
    world_dir = os.path.join(conditions_dir, "world_scenario")
    views = {}
    for vname in VIEW_NAMES:
        mp4 = os.path.join(world_dir, vname, f"{clip_id}_0.mp4")
        if not os.path.isfile(mp4):
            return False
        views[vname] = {"control_path": os.path.abspath(mp4)}

    # Spec structure compatible with Transfer 2.5 multiview (adjust keys if 2.5 expects different)
    spec = {
        "prompt": prompt,
        "prompt_path": None,
        "output_dir": os.path.dirname(out_path),
        "guidance": 3,
        "num_conditional_frames": 0,
        "views": views,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(spec, f, indent=2)
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Generate Transfer 2.5 multiview spec JSONs from pipeline conditions and captions."
    )
    parser.add_argument(
        "--conditions_dir",
        type=str,
        required=True,
        help="Pipeline 1_conditions directory (contains world_scenario/<camera>/<clip_id>_0.mp4)",
    )
    parser.add_argument(
        "--captions_dir",
        type=str,
        required=True,
        help="Pipeline 2_captions directory (contains <clip_id>.json)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Output directory for spec JSONs (e.g. 3_transfer25_specs)",
    )
    args = parser.parse_args()

    conditions_dir = os.path.abspath(args.conditions_dir)
    captions_dir = os.path.abspath(args.captions_dir)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    count = 0
    for name in sorted(os.listdir(captions_dir)):
        if not name.endswith(".json"):
            continue
        clip_id = name[:-5]
        captions_path = os.path.join(captions_dir, name)
        with open(captions_path) as f:
            data = json.load(f)
        for variation, prompt in data.items():
            safe_var = sanitize_filename(variation)
            out_path = os.path.join(out_dir, f"{clip_id}_{safe_var}.json")
            if build_spec(
                conditions_dir,
                captions_path,
                clip_id,
                variation,
                prompt,
                out_path,
            ):
                count += 1
                print(f"Wrote {out_path}")
            else:
                print(f"Skip {clip_id} / {variation}: missing world_scenario mp4s")

    print(f"Generated {count} spec(s) under {out_dir}")


if __name__ == "__main__":
    main()
