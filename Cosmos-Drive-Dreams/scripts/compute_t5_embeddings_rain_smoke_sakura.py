# Precompute T5 embeddings for rain, smoke, sakura (and negative) in a separate process.
# Run this first; then run generate_rain_smoke_sakura.py with --precomputed_embeddings <path>.
# This way the main process never loads T5, avoiding OOM when cgroup RAM limit is ~52 GB.
#
# Usage (from Cosmos-Drive-Dreams repo root):
#   If T5 on CPU gets Killed (e.g. cgroup limit), run T5 on GPU instead (~22 GB GPU):
#   python scripts/compute_t5_embeddings_rain_smoke_sakura.py --checkpoint_dir checkpoints --output embeddings/rain_smoke_sakura_t5.pt --device cuda
#   CPU-only (needs ~22 GB free RAM): omit --device or use --device cpu
#
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_COSMOS_TRANSFER1 = os.path.join(_REPO_ROOT, "cosmos-transfer1")
if _COSMOS_TRANSFER1 not in sys.path:
    sys.path.insert(0, _COSMOS_TRANSFER1)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch

from cosmos_transfer1.checkpoints import T5_MODEL_CHECKPOINT
from cosmos_transfer1.utils.t5_text_encoder import CosmosT5TextEncoder

# Same prompts and negative as generate_rain_smoke_sakura.py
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
NEGATIVE_PROMPT = (
    "The video captures a game playing, with bad crappy graphics and cartoonish frames. "
    "The lighting looks very fake. The textures are very raw and basic. "
    "Overall, the video is unrealistic at all."
)


def main():
    parser = argparse.ArgumentParser(description="Precompute T5 embeddings for rain/smoke/sakura (separate process, no diffusion model).")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Checkpoint root (default: REPO/checkpoints).")
    parser.add_argument("--output", type=str, default="embeddings/rain_smoke_sakura_t5.pt", help="Output .pt file path.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=("cpu", "cuda"),
        help="Device for T5. Use cuda if CPU run gets Killed (needs ~22 GB GPU); then no T5 on CPU.",
    )
    args = parser.parse_args()

    checkpoint_dir = os.path.abspath(args.checkpoint_dir or os.path.join(_REPO_ROOT, "checkpoints"))
    cache_dir = os.path.join(checkpoint_dir, T5_MODEL_CHECKPOINT)

    # Load only T5. On CPU: ~22 GB RAM (bf16). On CUDA: ~22 GB GPU, minimal CPU.
    use_cpu = args.device == "cpu"
    encoder = CosmosT5TextEncoder(
        cache_dir=cache_dir,
        device=args.device,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=use_cpu,
    )

    out = {}
    for name, text in PROMPTS.items():
        emb, mask = encoder.encode_prompts([text])
        out[name] = (emb.cpu().clone(), mask.cpu().clone())
    neg_emb, neg_mask = encoder.encode_prompts([NEGATIVE_PROMPT])
    out["negative"] = (neg_emb.cpu().clone(), neg_mask.cpu().clone())

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    torch.save(out, args.output)
    print(f"Saved T5 embeddings to {args.output}")


if __name__ == "__main__":
    main()
