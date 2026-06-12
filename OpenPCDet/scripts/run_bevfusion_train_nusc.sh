#!/usr/bin/env bash
#
# Train BEVFusion on nuScenes from standard 2D+3D priors (no Cosmos full ckpt):
#   - Image: Swin-T weights (nuImages) via MODEL.IMAGE_BACKBONE.INIT_CFG.checkpoint
#   - LiDAR branch: CBGS TransFusion lidar checkpoint via --pretrained_model (partial load, strict=False)
#
# Uses cfgs/nuscenes_models/bevfusion_front120_filter.yaml (FOV120 front cam).
#
# Usage (from OpenPCDet repo root):
#   conda activate 3dd
#   export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
#   bash scripts/run_bevfusion_train_nusc.sh
#
# Example (match finetune-from-cosmos style; AMP on, 10% train pkl, cuda 2):
#   nohup env CUDA_DEVICE=2 BATCH_SIZE=8 WORKERS=2 EPOCHS=6 NUM_EPOCHS_TO_EVAL=2 USE_AMP=1 \
#     EXTRA_TAG="berlin-nusc-scratch-cuda2-amp-$(date +%Y%m%d_%H%M%S)" \
#     NUSCENES_DATA_ROOT=/path/to/OpenPCDet/data/nuscenes \
#     NUSCENES_TRAIN_INFO=nuscenes_infos_10sweeps_train_10pct.pkl \
#     SWIN_PRETRAINED=/path/to/OpenPCDet/checkpoints/swint-nuimages-pretrained.pth \
#     LIDAR_PRETRAINED=/path/to/OpenPCDet/checkpoints/cbgs_transfusion_lidar.pth \
#     bash scripts/run_bevfusion_train_nusc.sh \
#     > "logs/bevfusion_nusc_train_cuda2_amp_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
#
# Optional env:
#   CUDA_DEVICE (default 0), BATCH_SIZE (default 4), EPOCHS, WORKERS, EXTRA_TAG,
#   NUM_EPOCHS_TO_EVAL, NUSCENES_DATA_ROOT,
#   SWIN_PRETRAINED (default OpenPCDet/checkpoints/swint-nuimages-pretrained.pth),
#   LIDAR_PRETRAINED (default OpenPCDet/checkpoints/cbgs_transfusion_lidar.pth),
#   NUSCENES_TRAIN_INFO — if set, overrides DATA_CONFIG.INFO_PATH.train to ["basename"].
#   USE_AMP (default 0): set to 1 / true / yes for --use_amp.
#   PYTHON (default python).
#
# When NUM_EPOCHS_TO_EVAL > 0, train.py runs full nuScenes val at the end; this script then runs
# val_night and val_rain (same final checkpoint) so all metrics stream into the same stdout/stderr
# (e.g. one nohup log). Requires val_night / val_rain pkls (see create_nuscenes_val_weather_subsets.sh).
#
# Mixed-domain (nuScenes + Cosmos) via --set (no need to edit yaml if keys exist under MIXED_DOMAIN_TRAINING):
#   MIXED_TRAIN=1  COSMOS_DATA_PATH=/path/to/cosmos_drive_dreams  [COSMOS_INFO_TRAIN=cosmos_infos_train.pkl]
#   Optional overrides (comma-separated, same length as EPOCHS recommended):
#     COSMOS_BATCH_PROPORTION_BY_EPOCH=0.5,0.5,0.25,0.25,0.0,0.0
#     NU_SCENE_IMG_AUG_TIER_BY_EPOCH=strong,strong,medium,medium,weak,weak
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
EXTRA_TAG="${EXTRA_TAG:-nusc-bev-$(date +%Y%m%d_%H%M%S)}"
NUM_EPOCHS_TO_EVAL="${NUM_EPOCHS_TO_EVAL:-0}"

NUSCENES_DATA_ROOT="${NUSCENES_DATA_ROOT:-$OPENPCDET_ROOT/data/nuscenes}"
SWIN_PRETRAINED="${SWIN_PRETRAINED:-$OPENPCDET_ROOT/checkpoints/swint-nuimages-pretrained.pth}"
LIDAR_PRETRAINED="${LIDAR_PRETRAINED:-$OPENPCDET_ROOT/checkpoints/cbgs_transfusion_lidar.pth}"
NUSCENES_TRAIN_INFO="${NUSCENES_TRAIN_INFO:-}"
USE_AMP="${USE_AMP:-0}"
PYTHON="${PYTHON:-python}"

MIXED_TRAIN="${MIXED_TRAIN:-0}"
COSMOS_DATA_PATH="${COSMOS_DATA_PATH:-}"
COSMOS_INFO_TRAIN="${COSMOS_INFO_TRAIN:-cosmos_infos_train.pkl}"
COSMOS_BATCH_PROPORTION_BY_EPOCH="${COSMOS_BATCH_PROPORTION_BY_EPOCH:-}"
NU_SCENE_IMG_AUG_TIER_BY_EPOCH="${NU_SCENE_IMG_AUG_TIER_BY_EPOCH:-}"

if [ ! -f "$LIDAR_PRETRAINED" ]; then
  echo "Error: LiDAR pretrained not found: $LIDAR_PRETRAINED" >&2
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

if [ "$MIXED_TRAIN" = "1" ] || [ "$MIXED_TRAIN" = "true" ] || [ "$MIXED_TRAIN" = "yes" ]; then
  if [ -z "$COSMOS_DATA_PATH" ]; then
    echo "Error: set COSMOS_DATA_PATH when MIXED_TRAIN=1" >&2
    exit 1
  fi
  SET_ARGS+=(MIXED_DOMAIN_TRAINING.ENABLED True)
  SET_ARGS+=(MIXED_DOMAIN_TRAINING.COSMOS_DATA_PATH "$COSMOS_DATA_PATH")
  SET_ARGS+=(MIXED_DOMAIN_TRAINING.COSMOS_INFO_TRAIN "$COSMOS_INFO_TRAIN")
  if [ -n "$COSMOS_BATCH_PROPORTION_BY_EPOCH" ]; then
    SET_ARGS+=(MIXED_DOMAIN_TRAINING.COSMOS_BATCH_PROPORTION_BY_EPOCH "$COSMOS_BATCH_PROPORTION_BY_EPOCH")
  fi
  if [ -n "$NU_SCENE_IMG_AUG_TIER_BY_EPOCH" ]; then
    SET_ARGS+=(MIXED_DOMAIN_TRAINING.NU_SCENE_IMG_AUG_TIER_BY_EPOCH "$NU_SCENE_IMG_AUG_TIER_BY_EPOCH")
  fi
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
  --pretrained_model "$LIDAR_PRETRAINED" \
  --num_epochs_to_eval "$NUM_EPOCHS_TO_EVAL" \
  "${AMP_ARGS[@]}" \
  --set "${SET_ARGS[@]}"

# After built-in full val (when enabled), run weather val subsets on the latest saved epoch ckpt.
# test.py maps --cuda_id to CUDA_VISIBLE_DEVICES; unset the train-time mask so CUDA_ID is the physical GPU index.
if [ "${NUM_EPOCHS_TO_EVAL:-0}" -gt 0 ] 2>/dev/null; then
  CKPT_DIR="$OPENPCDET_ROOT/output/nuscenes_models/bevfusion_front120_filter/$EXTRA_TAG/ckpt"
  LATEST_CKPT="$(ls -1v "$CKPT_DIR"/checkpoint_epoch_*.pth 2>/dev/null | tail -n1 || true)"
  if [ -z "$LATEST_CKPT" ] || [ ! -f "$LATEST_CKPT" ]; then
    echo "Warning: no checkpoint_epoch_*.pth under $CKPT_DIR — skip val_night / val_rain" >&2
  else
    export BEVFUSION_CKPT="$LATEST_CKPT"
    export NUSCENES_DATA="${NUSCENES_DATA:-$NUSCENES_DATA_ROOT}"
    export SWIN_PRETRAINED
    unset CUDA_VISIBLE_DEVICES || true
    export CUDA_ID="${CUDA_DEVICE:-0}"
    echo ""
    echo "========== post-train val_night (nuScenes subset, ckpt=$LATEST_CKPT) =========="
    bash "$SCRIPT_DIR/run_bevfusion_eval_nus_val_night.sh"
    echo ""
    echo "========== post-train val_rain (nuScenes subset, ckpt=$LATEST_CKPT) =========="
    bash "$SCRIPT_DIR/run_bevfusion_eval_nus_val_rain.sh"
  fi
fi
