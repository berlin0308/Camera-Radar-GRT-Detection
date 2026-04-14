#!/usr/bin/env bash
#
# Run BEVFusion eval on Cosmos-Drive-Dreams: front RGB + lidar only.
# Default CFG: bevfusion_cosmos_front120_filter.yaml (FOV 120; same flags as NuScenes bevfusion_front120_filter.yaml).
# This script runs test.py only (inference + metrics). It does NOT train.
# The eval log path .../eval/epoch_N/... comes from the checkpoint filename (e.g. checkpoint_epoch_6.pth).
#
# Data path: /home/nas/polin/cmu-berlin/MSCV-Capstone/data/cosmos_drive_dreams
#
# Prerequisites:
#   - Generate cosmos_infos_val.pkl (and optionally cosmos_infos_train.pkl) by running:
#     cd OpenPCDet/tools && python create_cosmos_infos.py --data_path /path/to/cosmos_drive_dreams
#   - This extracts lidar from lidar_raw/*.tar to lidar_bin/ and creates the placeholder front image.
#
# Train first (writes ckpt under output/nuscenes_models/bevfusion_cosmos/<EXTRA_TAG>/ckpt/):
#   bash OpenPCDet/scripts/run_bevfusion_train_custom.sh
#
# Usage (from repo root, with conda env mls):
#   conda activate mls
#   BEVFUSION_CKPT=/path/to/checkpoint_epoch_6.pth bash scripts/run_bevfusion_eval_custom.sh
#
# Override data path:
#   COSMOS_DATA_PATH=/path/to/cosmos_drive_dreams bash scripts/run_bevfusion_eval_custom.sh
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$(cd "$SCRIPT_DIR/../tools" && pwd)"
COSMOS_DATA_PATH="${COSMOS_DATA_PATH:-/home/nas/polin/cmu-berlin/MSCV-Capstone/data/cosmos_drive_dreams}"
# Match run_bevfusion_train_custom.sh default EXTRA_TAG so eval picks up Cosmos-trained weights by default.
EVAL_EXTRA_TAG="${EVAL_EXTRA_TAG:-cosmos_trainval}"

SWIN_PRETRAINED="${SWIN_PRETRAINED:-$SCRIPT_DIR/../checkpoints/swint-nuimages-pretrained.pth}"
BEVFUSION_CKPT="${BEVFUSION_CKPT:-$SCRIPT_DIR/../output/nuscenes_models/bevfusion_cosmos/${EVAL_EXTRA_TAG}/ckpt/checkpoint_epoch_6.pth}"
BATCH_SIZE="${BATCH_SIZE:-1}"
WORKERS="${WORKERS:-4}"
NO_INFER_TIME="${NO_INFER_TIME:-0}"
CUDA_ID="${CUDA_ID:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-}"

if [ ! -f "$BEVFUSION_CKPT" ]; then
  echo "Error: BEVFusion checkpoint not found: $BEVFUSION_CKPT" >&2
  exit 1
fi
if [ ! -f "$SWIN_PRETRAINED" ]; then
  echo "Warning: Swin pretrained not found: $SWIN_PRETRAINED" >&2
fi
if [ ! -d "$COSMOS_DATA_PATH" ]; then
  echo "Warning: Cosmos data path not found: $COSMOS_DATA_PATH" >&2
fi

cd "$TOOLS_DIR"

EXTRA_ARGS=(
  --cfg_file "${CFG_FILE:-cfgs/nuscenes_models/bevfusion_cosmos_front120_filter.yaml}"
  --ckpt "$BEVFUSION_CKPT"
  --batch_size "$BATCH_SIZE"
  --workers "$WORKERS"
  --cuda_id "$CUDA_ID"
)
[ -n "$MAX_SAMPLES" ] && [ "$MAX_SAMPLES" -gt 0 ] && EXTRA_ARGS+=(--max_samples "$MAX_SAMPLES")
[ "$NO_INFER_TIME" = "1" ] && EXTRA_ARGS+=(--no_infer_time)
# Single --set with all key-value pairs (REMAINDER consumes everything after --set)
EXTRA_ARGS+=(--set MODEL.IMAGE_BACKBONE.INIT_CFG.checkpoint "$SWIN_PRETRAINED" DATA_CONFIG.DATA_PATH "$COSMOS_DATA_PATH")

python test.py "${EXTRA_ARGS[@]}"
