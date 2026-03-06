# Generate RGB videos from one HDMap with fixed prompts: rain, smoke, sakura.
# Uses existing condition videos (no rewrite_caption). Output: RGB MP4 per prompt.
#
# Usage (run from Cosmos-Drive-Dreams repo root):
#   1. Render conditions once (use data/cosmos_drive_dreams for real .tar data; assets/example uses LFS and may have pointer-only files):
#      cd cosmos-drive-dreams-toolkits && python render_from_rds_hq.py -i ../../data/cosmos_drive_dreams -o ../pipeline_outputs/1_conditions -d rds_hq_mv --skip world_scenario
#      Optional: limit clips via --clip_id_json path/to/clip_list.json (JSON array of clip_id strings) to avoid processing the full dataset.
#   2. Generate rain/smoke/sakura RGB (single GPU; may OOM on 121-frame video with ~24GB):
#      python scripts/generate_rain_smoke_sakura.py --conditions_path pipeline_outputs/1_conditions --output_dir outputs/rain_smoke_sakura --is_av_sample --offload_text_encoder_model --skip_guardrail
#   3. For 3x 24GB GPUs (REQUIRED to avoid OOM: use torchrun + --num_gpus 3 so the model is spread across 3 cards):
#      torchrun --nproc_per_node=3 scripts/generate_rain_smoke_sakura.py --conditions_path pipeline_outputs/1_conditions --output_dir outputs/rain_smoke_sakura --is_av_sample --num_gpus 3 --offload_text_encoder_model --skip_guardrail --prompt rain
#      Without torchrun and --num_gpus 3, only GPU 0 is used and you will see OOM during VAE encode.
#
# GPU memory: 1x 24GB usually OOM for 121 frames (VAE + diffusion on one GPU). 3x 24GB: use torchrun + --num_gpus 3.
# Optional: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True may reduce fragmentation on single-GPU.
#
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os
import sys
from io import BytesIO

# Allow importing cosmos_transfer1 when run from repo root
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_COSMOS_TRANSFER1 = os.path.join(_REPO_ROOT, "cosmos-transfer1")
if _COSMOS_TRANSFER1 not in sys.path:
    sys.path.insert(0, _COSMOS_TRANSFER1)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch

from cosmos_transfer1.checkpoints import BASE_7B_CHECKPOINT_AV_SAMPLE_PATH, BASE_7B_CHECKPOINT_PATH
from cosmos_transfer1.utils import log, misc
from cosmos_transfer1.utils.io import save_video
from cosmos_transfer1.diffusion.inference.inference_utils import validate_controlnet_specs
from cosmos_transfer1.diffusion.inference.world_generation_pipeline import DiffusionControl2WorldGenerationPipeline

# Fixed prompts (no rewrite_caption): rain, smoke, sakura
PROMPTS = {
    "rain": (
        "The video captures a street scene during the day with a steady rain falling. "
        "The road is wet and reflective. Buildings and vehicles are visible through the rain. "
        "The atmosphere is overcast and grey."
    ),
    "smoke": (
        "The scene unfolds in a chaotic environment as a fire engulfs the houses on either side of the street. "
        "Thick dark grey and black smoke billows upwards. "
        "Cars are still visible on the street with traffic lights in the scene."
    ),
    "sakura": (
        "The scene is beautifully lined with blossoming sakura. "
        "Cherry blossom trees in full bloom with pink flowers line the street. "
        "The sky is clear and blue. The overall atmosphere is serene and picturesque."
    ),
}

VALID_HINT_KEYS = {"hdmap", "lidar"}
HDMAP_CAMERA = "ftheta_camera_front_wide_120fov"


def load_controlnet_specs(cfg):
    with open(cfg.controlnet_specs, "r") as f:
        controlnet_specs_in = json.load(f)
    controlnet_specs = {}
    args = {}
    for hint_key, config in controlnet_specs_in.items():
        if hint_key in VALID_HINT_KEYS:
            controlnet_specs[hint_key] = config.copy()
        elif isinstance(config, dict):
            raise ValueError(f"Invalid hint_key: {hint_key}. Must be one of {VALID_HINT_KEYS}")
        else:
            args[hint_key] = config
    return controlnet_specs, args


def find_first_hdmap_sample(conditions_path: str) -> str:
    """Return sample_name (stem of first *_0.mp4) from conditions_path/hdmap/.../."""
    hdmap_dir = os.path.join(conditions_path, "hdmap", HDMAP_CAMERA)
    if not os.path.isdir(hdmap_dir):
        raise FileNotFoundError(f"HDMap directory not found: {hdmap_dir}")
    for f in sorted(os.listdir(hdmap_dir)):
        if f.endswith(".mp4") and "_0.mp4" in f:
            return f.replace("_0.mp4", "")
    raise FileNotFoundError(f"No *_0.mp4 found in {hdmap_dir}")


def get_hdmap_path(conditions_path: str, sample_name: str) -> str:
    path = os.path.join(conditions_path, "hdmap", HDMAP_CAMERA, f"{sample_name}_0.mp4")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"HDMap video not found: {path}")
    return path


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Generate RGB videos from one HDMap with fixed prompts: rain, smoke, sakura."
    )
    parser.add_argument(
        "--conditions_path",
        type=str,
        required=True,
        help="Folder containing hdmap/ftheta_camera_front_wide_120fov/*.mp4 (e.g. pipeline 1_conditions or render_from_rds_hq output)",
    )
    parser.add_argument(
        "--sample_name",
        type=str,
        default=None,
        help="Sample name (clip_id). If not set, use first available HDMap video.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        choices=list(PROMPTS.keys()),
        help="Generate only this prompt (rain, smoke, or sakura). If not set, generate all three.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/rain_smoke_sakura",
        help="Output directory for RGB videos",
    )
    parser.add_argument(
        "--controlnet_specs",
        type=str,
        default=None,
        help="Path to controlnet JSON (default: repo assets/sample_av_hdmap_spec.json)",
    )
    parser.add_argument("--negative_prompt", type=str, default="", help="Optional negative prompt")
    parser.add_argument("--num_steps", type=int, default=35)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=1,
        help="Number of GPUs for context parallel. If >1, launch with: torchrun --nproc_per_node=N scripts/generate_rain_smoke_sakura.py ... --num_gpus N",
    )
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--is_av_sample", action="store_true", help="Use Cosmos-Transfer1-7B-Sample-AV")
    parser.add_argument("--offload_text_encoder_model", action="store_true")
    parser.add_argument("--skip_guardrail", action="store_true")
    parser.add_argument("--sigma_max", type=float, default=80.0)
    parser.add_argument("--blur_strength", type=str, default="medium")
    parser.add_argument("--canny_threshold", type=str, default="medium")

    cmd_args = parser.parse_args()
    cmd_args.conditions_path = os.path.abspath(cmd_args.conditions_path)
    cmd_args.output_dir = os.path.abspath(cmd_args.output_dir)
    cmd_args.checkpoint_dir = os.path.abspath(cmd_args.checkpoint_dir)

    if cmd_args.controlnet_specs is None:
        cmd_args.controlnet_specs = os.path.join(_REPO_ROOT, "assets", "sample_av_hdmap_spec.json")
    if not os.path.isfile(cmd_args.controlnet_specs):
        raise FileNotFoundError(f"Controlnet spec not found: {cmd_args.controlnet_specs}")

    # validate_controlnet_specs expects this; we use only HDMap input_control, no input video
    if not hasattr(cmd_args, "input_video_path"):
        cmd_args.input_video_path = ""

    control_inputs, _ = load_controlnet_specs(cmd_args)
    return cmd_args, control_inputs


def main():
    args, control_inputs = parse_arguments()

    if args.sample_name is None:
        args.sample_name = find_first_hdmap_sample(args.conditions_path)
        log.info(f"Using first available sample: {args.sample_name}")

    hdmap_path = get_hdmap_path(args.conditions_path, args.sample_name)
    log.info(f"HDMap condition: {hdmap_path}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Negative prompt default (same as generate_video_single_view)
    negative_prompt = args.negative_prompt or (
        "The video captures a game playing, with bad crappy graphics and cartoonish frames. "
        "The lighting looks very fake. The textures are very raw and basic. "
        "Overall, the video is unrealistic at all."
    )

    current_dir = os.getcwd()
    cosmos_transfer1_dir = _COSMOS_TRANSFER1
    if not os.path.isdir(cosmos_transfer1_dir):
        raise FileNotFoundError(f"cosmos-transfer1 not found: {cosmos_transfer1_dir}")

    os.chdir(cosmos_transfer1_dir)
    torch.enable_grad(False)
    torch.serialization.add_safe_globals([BytesIO])
    misc.set_random_seed(args.seed)

    device_rank = 0
    process_group = None
    if args.num_gpus > 1:
        from megatron.core import parallel_state
        from cosmos_transfer1.utils import distributed
        distributed.init()
        parallel_state.initialize_model_parallel(context_parallel_size=args.num_gpus)
        process_group = parallel_state.get_context_parallel_group()
        device_rank = distributed.get_rank(process_group)

    checkpoint = BASE_7B_CHECKPOINT_AV_SAMPLE_PATH if args.is_av_sample else BASE_7B_CHECKPOINT_PATH
    control_inputs = validate_controlnet_specs(args, control_inputs)

    pipeline = DiffusionControl2WorldGenerationPipeline(
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_name=checkpoint,
        offload_network=False,
        offload_text_encoder_model=args.offload_text_encoder_model,
        offload_guardrail_models=False,
        skip_guardrail=getattr(args, "skip_guardrail", False),
        guidance=args.guidance,
        num_steps=args.num_steps,
        fps=args.fps,
        seed=args.seed,
        num_input_frames=1,
        control_inputs=control_inputs,
        sigma_max=args.sigma_max,
        blur_strength=args.blur_strength,
        canny_threshold=args.canny_threshold,
        upsample_prompt=False,
        offload_prompt_upsampler=False,
        process_group=process_group,
        regional_prompts=[],
        num_gpus=args.num_gpus,
        device_rank=device_rank,
    )

    prompts_to_run = {args.prompt: PROMPTS[args.prompt]} if args.prompt else PROMPTS
    for name, prompt in prompts_to_run.items():
        current_control = {k: v.copy() for k, v in control_inputs.items()}
        if "hdmap" in current_control:
            current_control["hdmap"]["input_control"] = hdmap_path

        log.info(f"Generating RGB video: {name}")
        out = pipeline.generate(
            prompt=prompt,
            video_path="",
            negative_prompt=negative_prompt,
            control_inputs=current_control,
            save_folder=args.output_dir,
            batch_size=1,
        )
        if out is None:
            log.critical(f"Generation failed or blocked for {name}")
            continue
        video_frames, _ = out
        video_frames = video_frames[0]
        out_path = os.path.join(args.output_dir, f"{args.sample_name}_{name}.mp4")
        save_video(
            video=video_frames,
            fps=args.fps,
            H=video_frames.shape[1],
            W=video_frames.shape[2],
            video_save_quality=8,
            video_save_path=out_path,
        )
        log.info(f"Saved RGB video: {out_path}")

    os.chdir(current_dir)
    if args.num_gpus > 1:
        from megatron.core import parallel_state
        import torch.distributed as dist
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()

    log.info("Done. Outputs in %s", args.output_dir)


if __name__ == "__main__":
    main()
