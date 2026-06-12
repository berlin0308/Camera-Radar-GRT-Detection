# Run env-inference (e.g. fire) from Section 1 dataset: manifest.json + videos/depth/edge.
# See docs/DATASET_SCHEMA.md. Each row: sample_id, video_path, depth_path, edge_path.
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os
import sys
from io import BytesIO

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_COSMOS_TRANSFER1 = os.path.join(_REPO_ROOT, "cosmos-transfer1")
if _COSMOS_TRANSFER1 not in sys.path:
    sys.path.insert(0, _COSMOS_TRANSFER1)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch

from cosmos_transfer1.checkpoints import BASE_7B_CHECKPOINT_PATH
from cosmos_transfer1.utils import log, misc
from cosmos_transfer1.utils.io import save_video
from cosmos_transfer1.diffusion.inference.inference_utils import validate_controlnet_specs
from cosmos_transfer1.diffusion.inference.world_generation_pipeline import (
    DiffusionControl2WorldGenerationPipeline,
)


def load_manifest(dataset_root: str) -> list:
    path = os.path.join(dataset_root, "manifest.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"manifest.json not found: {path}")
    with open(path, "r") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("manifest.json root must be a JSON array")
    return data


def resolve_path(dataset_root: str, path_str: str) -> str:
    if os.path.isabs(path_str):
        return path_str
    return os.path.normpath(os.path.join(dataset_root, path_str))


def main():
    parser = argparse.ArgumentParser(
        description="Run env-inference (e.g. fire) from Section 1 manifest (docs/DATASET_SCHEMA.md)."
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        required=True,
        help="Root directory containing manifest.json and paths to videos/depth/edge.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/env_inference",
        help="Directory to write generated videos (one per sample_id).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="The scene shows a street with fire and smoke. Buildings on the sides are on fire.",
        help="Text prompt for generation (e.g. fire scenario).",
    )
    parser.add_argument(
        "--controlnet_specs",
        type=str,
        default=None,
        help="Path to JSON with depth and edge controlnet config. Default: cosmos-transfer1/assets/sample_av_depth_edge_spec.json",
    )
    parser.add_argument("--negative_prompt", type=str, default="")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--num_steps", type=int, default=35)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--blur_strength", type=str, default="medium")
    parser.add_argument("--canny_threshold", type=str, default="medium")
    parser.add_argument("--skip_guardrail", action="store_true")
    parser.add_argument("--offload_network", action="store_true")
    parser.add_argument("--offload_text_encoder_model", action="store_true")
    parser.add_argument("--skip_existing", action="store_true", help="Skip samples that already have output file.")
    args = parser.parse_args()

    dataset_root = os.path.abspath(args.dataset_root)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    manifest = load_manifest(dataset_root)
    if not manifest:
        log.info("manifest.json is empty. Exiting.")
        return

    # Default spec: depth + edge (base 7B model, not AV sample)
    if args.controlnet_specs is None:
        args.controlnet_specs = os.path.join(_COSMOS_TRANSFER1, "assets", "sample_av_depth_edge_spec.json")
    args.controlnet_specs = os.path.abspath(args.controlnet_specs)
    args.checkpoint_dir = os.path.abspath(args.checkpoint_dir)
    args.input_video_path = "placeholder"
    args.sigma_max = 80.0
    args.num_input_frames = 1
    args.num_gpus = 1
    args.offload_diffusion_transformer = getattr(args, "offload_network", False)
    args.offload_guardrail_models = getattr(args, "offload_guardrail_models", False)
    args.upsample_prompt = False
    args.offload_prompt_upsampler = False
    args.is_av_sample = False

    # Build control_inputs from spec (paths overridden per sample)
    with open(args.controlnet_specs, "r") as f:
        control_inputs = json.load(f)
    control_inputs = validate_controlnet_specs(args, control_inputs)

    current_dir = os.getcwd()
    os.chdir(_COSMOS_TRANSFER1)
    torch.enable_grad(False)
    torch.serialization.add_safe_globals([BytesIO])
    misc.set_random_seed(args.seed)

    pipeline = DiffusionControl2WorldGenerationPipeline(
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_name=BASE_7B_CHECKPOINT_PATH,
        offload_network=args.offload_network,
        offload_text_encoder_model=args.offload_text_encoder_model,
        offload_guardrail_models=False,
        skip_guardrail=args.skip_guardrail,
        guidance=args.guidance,
        num_steps=args.num_steps,
        fps=args.fps,
        seed=args.seed,
        num_input_frames=args.num_input_frames,
        control_inputs=control_inputs,
        sigma_max=args.sigma_max,
        blur_strength=args.blur_strength,
        canny_threshold=args.canny_threshold,
        upsample_prompt=False,
        offload_prompt_upsampler=False,
        process_group=None,
        regional_prompts=[],
        num_gpus=1,
        device_rank=0,
    )

    for row in manifest:
        sample_id = row.get("sample_id")
        if not sample_id:
            log.warning("Row missing sample_id, skipping: %s", row)
            continue
        video_path = row.get("video_path")
        depth_path = row.get("depth_path")
        edge_path = row.get("edge_path")
        if not all([video_path, depth_path, edge_path]):
            log.warning("Row %s missing video_path/depth_path/edge_path, skipping.", sample_id)
            continue
        abs_video = resolve_path(dataset_root, video_path)
        abs_depth = resolve_path(dataset_root, depth_path)
        abs_edge = resolve_path(dataset_root, edge_path)
        for p in (abs_video, abs_depth, abs_edge):
            if not os.path.isfile(p):
                log.warning("File not found for %s: %s. Skipping.", sample_id, p)
                continue

        out_path = os.path.join(output_dir, f"{sample_id}.mp4")
        if args.skip_existing and os.path.isfile(out_path):
            log.info("Skipping %s (output exists).", sample_id)
            continue

        current_control = {
            "depth": {**control_inputs["depth"], "input_control": abs_depth},
            "edge": {**control_inputs["edge"], "input_control": abs_edge},
        }
        log.info("Generating %s -> %s", sample_id, out_path)
        result = pipeline.generate(
            prompt=args.prompt,
            video_path=abs_video,
            negative_prompt=args.negative_prompt or None,
            control_inputs=current_control,
            save_folder=output_dir,
            batch_size=1,
        )
        if result is None:
            log.warning("Guardrail or error for %s; no video saved.", sample_id)
            continue
        video, _ = result
        video = video[0]
        save_video(
            video=video,
            fps=args.fps,
            H=video.shape[1],
            W=video.shape[2],
            video_save_quality=8,
            video_save_path=out_path,
        )
        log.info("Saved %s", out_path)

    os.chdir(current_dir)


if __name__ == "__main__":
    main()
