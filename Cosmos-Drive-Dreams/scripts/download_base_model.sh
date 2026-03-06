#!/usr/bin/env bash
# Download all checkpoints required by generate_video_single_view.py:
#   1. nvidia/Cosmos-Transfer1-7B-Sample-AV (base_model.pt, hdmap_control.pt)
#   2. google-t5/t5-11b (T5 text encoder; optional, falls back to HF if missing)
#   3. nvidia/Cosmos-Tokenize1-CV8x8x8-720p (tokenizer; via download_tokenizer.py)
# Gated repos: accept licenses at the HuggingFace model pages, then:
#   huggingface-cli login  OR  HF_TOKEN=your_token bash scripts/download_base_model.sh

set -e
cd "$(dirname "$0")/.."

if command -v conda &>/dev/null; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate cosmos-drive-dreams 2>/dev/null || true
fi

export CUDA_HOME="${CONDA_PREFIX:-}"

echo "=== 1/2 Downloading base model + T5 (single_view) ==="
PYTHONPATH=cosmos-transfer1 python cosmos-transfer1/scripts/download_checkpoints.py \
  --output_dir checkpoints \
  --model single_view

echo "=== 2/2 Downloading tokenizer (Cosmos-Tokenize1-CV8x8x8-720p) ==="
if [ ! -f "checkpoints/nvidia/Cosmos-Tokenize1-CV8x8x8-720p/mean_std.pt" ]; then
  PYTHONPATH=cosmos-transfer1 python scripts/download_tokenizer.py --output_dir checkpoints
else
  echo "Tokenizer already present, skipping."
fi

echo "Done. generate_video_single_view.py needs:"
echo "  - checkpoints/nvidia/Cosmos-Transfer1-7B-Sample-AV/base_model.pt"
echo "  - checkpoints/nvidia/Cosmos-Transfer1-7B-Sample-AV/hdmap_control.pt"
echo "  - checkpoints/nvidia/Cosmos-Tokenize1-CV8x8x8-720p/ (encoder.jit, decoder.jit, autoencoder.jit, mean_std.pt)"
echo "  - checkpoints/google-t5/t5-11b/ (optional; T5 loads from HF if missing)"
