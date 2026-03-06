#!/usr/bin/env bash
# Run single-view video generation (after checkpoints are downloaded).
# Requires under checkpoints/ (repo root):
#   - checkpoints/nvidia/Cosmos-Transfer1-7B-Sample-AV/base_model.pt and hdmap_control.pt
#     If missing, run: bash scripts/download_base_model.sh  (or HF_TOKEN=xxx ... after HF login)
#   - checkpoints/nvidia/Cosmos-Tokenize1-CV8x8x8-720p/ (encoder.jit, decoder.jit, autoencoder.jit, mean_std.pt)
#     If missing, run: PYTHONPATH=cosmos-transfer1 python scripts/download_tokenizer.py --output_dir checkpoints

set -e
cd "$(dirname "$0")"

# Use conda env cosmos-drive-dreams
if command -v conda &>/dev/null; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate cosmos-drive-dreams
fi

# cudnn for transformer_engine
export LD_LIBRARY_PATH="${CONDA_PREFIX:?Set CONDA_PREFIX}/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
export CUDA_HOME="${CONDA_PREFIX}"
export PYTHONPATH=cosmos-transfer1

# Use 3 GPUs if available; set NUM_GPUS=1 for single-GPU (T5 on CPU to save VRAM)
# Default to 1 to avoid NCCL multi-GPU sync timeout issues
NUM_GPUS="${NUM_GPUS:-1}"
RUNNER="python"
RUNNER_ARGS=("scripts/generate_video_single_view.py")
if [ "$NUM_GPUS" -gt 1 ]; then
  RUNNER="torchrun"
  RUNNER_ARGS=("--nproc_per_node=$NUM_GPUS" "--nnodes=1" "--node_rank=0" "scripts/generate_video_single_view.py")
fi

"$RUNNER" "${RUNNER_ARGS[@]}" \
  --caption_path outputs/captions \
  --input_path outputs \
  --video_save_folder outputs/single_view \
  --checkpoint_dir checkpoints \
  --is_av_sample \
  --controlnet_specs assets/sample_av_hdmap_spec.json \
  --num_gpus "$NUM_GPUS" \
  --offload_diffusion_transformer \
  --offload_text_encoder_model \
  --skip_guardrail
