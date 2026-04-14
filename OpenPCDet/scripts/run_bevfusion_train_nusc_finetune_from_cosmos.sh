#!/usr/bin/env bash
#
# Fine-tune BEVFusion on nuScenes train, starting from a Cosmos-trained checkpoint.
# Uses cfgs/nuscenes_models/bevfusion_front120_filter.yaml (same FOV120 settings as eval_nus).
#
# Usage (from OpenPCDet repo root):
#   conda activate 3dd
#   export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
#   bash scripts/run_bevfusion_train_nusc_finetune_from_cosmos.sh
#
# Example (nohup; EXTRA_TAG auto = nusc-ft-YYYYMMDD_HHMMSS; export GPU id so log name is correct):
#   export CUDA_DEVICE=0
#   nohup env CUDA_DEVICE="$CUDA_DEVICE" EPOCHS=6 NUM_EPOCHS_TO_EVAL=1 \
#     COSMOS_CKPT=/path/to/checkpoint_epoch_6.pth \
#     NUSCENES_DATA_ROOT=/path/to/OpenPCDet/data/nuscenes \
#     bash scripts/run_bevfusion_train_nusc_finetune_from_cosmos.sh \
#     > "logs/bevfusion_nusc_finetune_cuda${CUDA_DEVICE}_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
#
# Optional env:
#   CUDA_DEVICE (default 0), BATCH_SIZE (default 4), EPOCHS, WORKERS, EXTRA_TAG,
#   COSMOS_CKPT, NUSCENES_DATA_ROOT, SWIN_PRETRAINED, NUM_EPOCHS_TO_EVAL,
#   NUSCENES_TRAIN_INFO (optional basename, e.g. nuscenes_infos_10sweeps_train_10pct.pkl)
#   — if set, overrides DATA_CONFIG.INFO_PATH.train to ["$NUSCENES_TRAIN_INFO"].
#   USE_AMP (default 0): set to 1 to pass --use_amp to train.py.
#   PYTHON (default python): e.g. $CONDA_PREFIX/bin/python if conda is not on PATH.
#   EXTRA_TAG defaults to nusc-ft-YYYYMMDD_HHMMSS if unset (unique per run).
#
# Example (10% train pkl, cuda 2, batch 8; from OpenPCDet root):
#   nohup env CUDA_DEVICE=2 BATCH_SIZE=8 WORKERS=2 EPOCHS=6 \
#     EXTRA_TAG="berlin-nusc-ft-10pct-cuda2-$(date +%Y%m%d_%H%M%S)" \
#     COSMOS_CKPT=/path/to/checkpoint_epoch_6.pth \
#     NUSCENES_DATA_ROOT=/path/to/OpenPCDet/data/nuscenes \
#     NUSCENES_TRAIN_INFO=nuscenes_infos_10sweeps_train_10pct.pkl \
#     bash scripts/run_bevfusion_train_nusc_finetune_from_cosmos.sh \
#     > "logs/bevfusion_nusc_finetune_cuda2_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
#
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$(cd "$SCRIPT_DIR/../tools" && pwd)"
OPENPCDET_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

CUDA_DEVICE="${CUDA_DEVICE:-0}"
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"

BATCH_SIZE="${BATCH_SIZE:-4}"
EPOCHS="${EPOCHS:-6}"
WORKERS="${WORKERS:-4}"
EXTRA_TAG="${EXTRA_TAG:-nusc-ft-$(date +%Y%m%d_%H%M%S)}"
NUM_EPOCHS_TO_EVAL="${NUM_EPOCHS_TO_EVAL:-0}"

COSMOS_CKPT="${COSMOS_CKPT:-$OPENPCDET_ROOT/output/nuscenes_models/bevfusion_cosmos_front120_filter/cosmos-trainval-0327/ckpt/checkpoint_epoch_3.pth}"
NUSCENES_DATA_ROOT="${NUSCENES_DATA_ROOT:-$OPENPCDET_ROOT/data/nuscenes}"
SWIN_PRETRAINED="${SWIN_PRETRAINED:-$OPENPCDET_ROOT/checkpoints/swint-nuimages-pretrained.pth}"
# If set (e.g. nuscenes_infos_10sweeps_train_10pct.pkl), overrides train infos only.
NUSCENES_TRAIN_INFO="${NUSCENES_TRAIN_INFO:-}"
USE_AMP="${USE_AMP:-0}"
PYTHON="${PYTHON:-python}"

if [ ! -f "$COSMOS_CKPT" ]; then
  echo "Error: Cosmos checkpoint not found: $COSMOS_CKPT" >&2
  exit 1
fi
if [ ! -f "$SWIN_PRETRAINED" ]; then
  echo "Error: Swin pretrained not found: $SWIN_PRETRAINED" >&2
  exit 1
fi

cd "$TOOLS_DIR"

SET_ARGS=(
  MODEL.IMAGE_BACKBONE.INIT_CFG.checkpoint "$SWIN_PRETRAINED"
  DATA_CONFIG.DATA_PATH "$NUSCENES_DATA_ROOT"
)
if [ -n "$NUSCENES_TRAIN_INFO" ]; then
  SET_ARGS+=(DATA_CONFIG.INFO_PATH.train "[\"${NUSCENES_TRAIN_INFO}\"]")
fi

AMP_ARGS=()
if [ "$USE_AMP" = "1" ] || [ "$USE_AMP" = "true" ] || [ "$USE_AMP" = "yes" ]; then
  AMP_ARGS+=(--use_amp)
fi

"$PYTHON" train.py \
  --cfg_file cfgs/nuscenes_models/bevfusion_front120_filter.yaml \
  --extra_tag "$EXTRA_TAG" \
  --batch_size "$BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --workers "$WORKERS" \
  --pretrained_model "$COSMOS_CKPT" \
  --num_epochs_to_eval "$NUM_EPOCHS_TO_EVAL" \
  "${AMP_ARGS[@]}" \
  --set "${SET_ARGS[@]}"
