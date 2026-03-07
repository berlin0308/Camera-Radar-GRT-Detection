# Generate RGB videos from one HDMap with fixed prompts: rain, smoke, sakura.
# Uses existing condition videos (no rewrite_caption). Output: RGB MP4 per prompt.
#
# Usage (run from Cosmos-Drive-Dreams repo root):
#   1. Render conditions once (use data/cosmos_drive_dreams for real .tar data; assets/example uses LFS and may have pointer-only files):
#      cd cosmos-drive-dreams-toolkits && python render_from_rds_hq.py -i ../../data/cosmos_drive_dreams -o ../pipeline_outputs/1_conditions -d rds_hq_mv --skip world_scenario
#      Optional: limit clips via --clip_id_json path/to/clip_list.json (JSON array of clip_id strings) to avoid processing the full dataset.
#   2. Single 24GB GPU with full offload (recommended if 3-GPU keeps failing; slower but fits in 24GB):
#      python scripts/generate_rain_smoke_sakura.py --conditions_path pipeline_outputs/1_conditions --output_dir outputs/rain_smoke_sakura --is_av_sample --single_gpu_offload --offload_text_encoder_model --skip_guardrail --prompt rain
#   3. If container RAM limit ~53 GB (cgroup OOM): use --height 352 --width 640 to reduce memory. AV sample uses 121 frames only (no --num_frames).
#   4. If T5 load still gets Killed: run T5 in a separate process, then pass precomputed embeddings:
#      python scripts/compute_t5_embeddings_rain_smoke_sakura.py --output embeddings/rain_smoke_sakura_t5.pt
#      python scripts/generate_rain_smoke_sakura.py ... --precomputed_embeddings embeddings/rain_smoke_sakura_t5.pt
#   5. For 2 GPUs: torchrun --nproc_per_node=2 ... --num_gpus 2 --precomputed_embeddings ...
#      With 2x 24GB: base is loaded to CPU per rank (checkpoint ~23.6 GB does not fit on one 24 GB GPU), so cgroup may still OOM.
#      With 2x 48GB: each rank loads base to its GPU. Model parallelism (split 7B across 2 GPUs) is not implemented.
#   6. For 3x 24GB GPUs: torchrun --nproc_per_node=3 ... --num_gpus 3 (may still OOM during load on some systems).
#
# GPU memory: 1x 48GB runs without offload. 1x 24GB: use --offload_network (model moved to CPU during VAE encode; slower).
# If GPU OOM during latent encode: use --height 256 --width 448 and/or PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
# If OOM during diffusion sampling (attention ~12GB): use --num_frames 57 first; then add --height 256 --width 448 if still OOM.
#   57 frames cuts sequence length ~half vs 121; 256x448 is the lowest resolution suggested in codebase for 24GB.
# If still OOM on 24GB: use --num_frames 17 or --num_frames 9 (fewer frames = less attention memory).
# Note: 25 frames can use more VRAM than 57 on some runs (different clip count); prefer 17 or 9 for 24GB.
# If OOM in diffusion sampling (Transformer Engine attention ~3GB): set COSMOS_USE_SDPA=1 to use PyTorch SDPA (lower peak VRAM), e.g.:
#   COSMOS_USE_SDPA=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/generate_rain_smoke_sakura.py ...
# If container/system has ~53 GB RAM limit (cgroup OOM): use --height 352 --width 640. AV sample checkpoint supports 121 or 57 frames.
#
# --- Quality vs memory (finetuned model expects these for good quality) ---
# Keep close to training for best quality:
#   --height 704 --width 1280  (720p; model/tokenizer are 720p). Half-res: 352x640.
#   --num_frames 57 or 121     (model trained for 57/121; 9/17 frames look much worse).
#   --num_steps 35             (default; fewer steps = faster but lower quality).
#   --guidance 7.0             (default in pipeline; higher = stronger text adherence).
# Safe to change (no quality impact): --offload_network, --offload_text_encoder_model,
#   --skip_guardrail, --cuda_device, --precomputed_embeddings, --seed, --fps (metadata only).
#
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os
import sys
from io import BytesIO

# Set CUDA device before any torch import (so cuda:0 uses the chosen physical GPU)
for i, arg in enumerate(sys.argv):
    if arg == "--cuda_device" and i + 1 < len(sys.argv):
        os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[i + 1]
        break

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

# Model requires (num_frames - 1) % 8 == 0; valid: 1, 9, 17, 25, 33, 41, 49, 57, ...
def round_num_frames_to_valid(n: int) -> int:
    if n <= 1:
        return n
    return max(9, ((n - 1) // 8) * 8 + 1)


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
    parser.add_argument("--num_steps", type=int, default=35, help="Diffusion steps; keep 35 for quality.")
    parser.add_argument("--guidance", type=float, default=7.0, help="Classifier-free guidance; 7.0 matches pipeline default for quality.")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument(
        "--num_frames",
        type=int,
        default=121,
        help="Number of video frames. Must be 1+8*k (9, 17, 25, 33, 57, 121). For 24GB GPU use 17 or 9 to avoid OOM (25 can use more VRAM than 57).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=704,
        help="Output height. Use 352 for lower memory (half resolution).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Output width. Use 640 for lower memory (half resolution).",
    )
    parser.add_argument(
        "--precomputed_embeddings",
        type=str,
        default=None,
        help="Path to .pt file from compute_t5_embeddings_rain_smoke_sakura.py. When set, T5 is never loaded (avoids OOM with ~52 GB RAM limit).",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=1,
        help="Number of GPUs for context parallel. If >1, launch with: torchrun --nproc_per_node=N scripts/generate_rain_smoke_sakura.py ... --num_gpus N",
    )
    parser.add_argument(
        "--cuda_device",
        type=str,
        default=None,
        help="Use a specific GPU, e.g. 2 for cuda:2. Sets CUDA_VISIBLE_DEVICES so the process sees only this device.",
    )
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--is_av_sample", action="store_true", help="Use Cosmos-Transfer1-7B-Sample-AV")
    parser.add_argument("--offload_text_encoder_model", action="store_true")
    parser.add_argument("--offload_network", action="store_true", help="Offload diffusion model to CPU when not in use (saves GPU memory, slower).")
    parser.add_argument("--skip_guardrail", action="store_true")
    parser.add_argument("--sigma_max", type=float, default=80.0)
    parser.add_argument("--blur_strength", type=str, default="medium")
    parser.add_argument("--canny_threshold", type=str, default="medium")

    cmd_args = parser.parse_args()
    cmd_args.conditions_path = os.path.abspath(cmd_args.conditions_path)
    cmd_args.output_dir = os.path.abspath(cmd_args.output_dir)
    cmd_args.checkpoint_dir = os.path.abspath(cmd_args.checkpoint_dir)
    if cmd_args.precomputed_embeddings:
        cmd_args.precomputed_embeddings = os.path.abspath(cmd_args.precomputed_embeddings)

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

    # Enforce valid num_frames: (n-1) % 8 == 0 (round down to save VRAM)
    num_frames = round_num_frames_to_valid(args.num_frames)
    if num_frames != args.num_frames:
        log.info(f"Adjusted num_frames to valid value: {args.num_frames} -> {num_frames}")

    # Round to multiples of 16 (VAE spatial compression) to avoid extra latent size and save VRAM
    height = (args.height // 16) * 16
    width = (args.width // 16) * 16
    if height != args.height or width != args.width:
        log.info(f"Adjusted resolution to multiple of 16: {args.height}x{args.width} -> {height}x{width}")

    pipeline = DiffusionControl2WorldGenerationPipeline(
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_name=checkpoint,
        offload_network=args.offload_network,
        offload_text_encoder_model=args.offload_text_encoder_model,
        offload_guardrail_models=False,
        skip_guardrail=getattr(args, "skip_guardrail", False),
        guidance=args.guidance,
        num_steps=args.num_steps,
        height=height,
        width=width,
        fps=args.fps,
        num_video_frames=num_frames,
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
    precomputed = None
    if args.precomputed_embeddings:
        precomputed = torch.load(args.precomputed_embeddings, map_location="cpu", weights_only=False)
        log.info(f"Loaded precomputed T5 embeddings from {args.precomputed_embeddings}")

    for name, prompt in prompts_to_run.items():
        current_control = {k: v.copy() for k, v in control_inputs.items()}
        if "hdmap" in current_control:
            current_control["hdmap"]["input_control"] = hdmap_path

        precomputed_pair = None
        if precomputed is not None:
            pos_emb, pos_mask = precomputed[name]
            neg_emb, neg_mask = precomputed["negative"] if negative_prompt else (None, None)
            precomputed_pair = (pos_emb, neg_emb)

        log.info(f"Generating RGB video: {name}")
        out_path = os.path.join(args.output_dir, f"{args.sample_name}_{name}.mp4")
        out = pipeline.generate(
            prompt=prompt,
            video_path="",
            negative_prompt=negative_prompt,
            control_inputs=current_control,
            save_folder=args.output_dir,
            batch_size=1,
            precomputed_embeddings=precomputed_pair,
            stream_save_path=out_path,
        )
        if out is None:
            log.critical(f"Generation failed or blocked for {name}")
            continue
        video_frames, _ = out
        video_frames = video_frames[0]
        if video_frames is None:
            log.info(f"Saved RGB video (streamed): {out_path}")
        else:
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
