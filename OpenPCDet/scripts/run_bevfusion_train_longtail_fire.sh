#!/usr/bin/env bash
#
# Train BEVFusion on nuscenes_longtail_fire (CAM_FRONT + LiDAR).
# Regenerate pkls: OpenPCDet/tools/create_longtail_fire_infos_from_cosmos_gt.py
#
# Usage:
#   conda activate mls
#   bash OpenPCDet/scripts/run_bevfusion_train_longtail_fire.sh
#
# Optional env: LONGTAIL_ROOT, PRETRAINED_BEVFUSION, SWIN_PRETRAINED, BATCH_SIZE, EPOCHS,
#               CUDA_DEVICE, EXTRA_TAG, WORKERS
#
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$(cd "$SCRIPT_DIR/../tools" && pwd)"
LONGTAIL_ROOT="${LONGTAIL_ROOT:-/home/nas/polin/cmu-berlin/MSCV-Capstone/data/nuscenes_longtail_fire}"
PRETRAINED_BEVFUSION="${PRETRAINED_BEVFUSION:-$SCRIPT_DIR/../checkpoints/bevfusion_nuscenes.pth}"
SWIN_PRETRAINED="${SWIN_PRETRAINED:-$SCRIPT_DIR/../checkpoints/swint-nuimages-pretrained.pth}"
BATCH_SIZE="${BATCH_SIZE:-2}"
EPOCHS="${EPOCHS:-6}"
WORKERS="${WORKERS:-4}"
EXTRA_TAG="${EXTRA_TAG:-longtail_trainval}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"

export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"

if [ ! -f "$PRETRAINED_BEVFUSION" ]; then
  echo "Error: pretrained BEVFusion checkpoint not found: $PRETRAINED_BEVFUSION" >&2
  exit 1
fi
if [ ! -f "$LONGTAIL_ROOT/longtail_fire_infos_train.pkl" ]; then
  echo "Error: missing $LONGTAIL_ROOT/longtail_fire_infos_train.pkl" >&2
  exit 1
fi
if [ ! -f "$LONGTAIL_ROOT/longtail_fire_infos_val.pkl" ]; then
  echo "Error: missing $LONGTAIL_ROOT/longtail_fire_infos_val.pkl" >&2
  exit 1
fi

cd "$TOOLS_DIR"

python train.py \
  --cfg_file "${CFG_FILE:-cfgs/nuscenes_models/bevfusion_longtail_fire_front120_filter.yaml}" \
  --extra_tag "$EXTRA_TAG" \
  --batch_size "$BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --workers "$WORKERS" \
  --pretrained_model "$PRETRAINED_BEVFUSION" \
  --num_epochs_to_eval "${NUM_EPOCHS_TO_EVAL:-$EPOCHS}" \
  --set \
    MODEL.IMAGE_BACKBONE.INIT_CFG.checkpoint "$SWIN_PRETRAINED" \
    DATA_CONFIG.DATA_PATH "$LONGTAIL_ROOT"
