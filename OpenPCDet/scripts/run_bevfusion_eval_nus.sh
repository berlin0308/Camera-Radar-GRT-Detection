#!/usr/bin/env bash
#
# Run BEVFusion test on NuScenes (eval) from MSCV-Capstone OpenPCDet.
# Default CFG: bevfusion_front120_filter.yaml (front FOV 120 deg, filter GT/points + eval in FOV).
# Data path: prefer SSD — /data/openpcdet_nuscenes_val when present, else \$XDG_DATA_HOME/.../openpcdet_nuscenes_val (no sudo); if neither exists, OpenPCDet/data/nuscenes.
# Swin pretrained and BEVFusion ckpt configurable.
#
# Prerequisites: nuscenes_infos_10sweeps_val.pkl under <DATA_PATH>/v1.0-trainval/ (train pkl not required for eval).
# Override with NUSCENES_DATA=/path/to/nuscenes_root (parent of v1.0-trainval/).
# If val info pkl is missing but JSON tables exist, auto-generate (AUTO_GEN_NUSCENES_INFOS) or:
#   NUSCENES_ROOT=<root> bash scripts/ensure_nuscenes_infos.sh
# No /data? One-time link for default local cache path: bash scripts/setup_openpcdet_ssd_cache.sh
#
# Usage (from repo root):
#   SWIN_PRETRAINED=/path/to/swint-nuimages-pretrained.pth [BEVFUSION_CKPT=...] bash scripts/run_bevfusion_eval_nus.sh
#   NUSCENES_DATA=/path/to/nuscenes_root   # optional: overrides default SSD path
#   AUTO_GEN_NUSCENES_INFOS=0             # optional: disable auto create_nuscenes_infos when val pkl missing
#
# Val subsets (after scripts/create_nuscenes_val_weather_subsets.sh); inherit front-120 FOV from base:
#   CFG_FILE=cfgs/nuscenes_models/bevfusion_val_rain.yaml bash scripts/run_bevfusion_eval_nus.sh
#   CFG_FILE=cfgs/nuscenes_models/bevfusion_val_night.yaml bash scripts/run_bevfusion_eval_nus.sh
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$(cd "$SCRIPT_DIR/../tools" && pwd)"

SWIN_PRETRAINED="${SWIN_PRETRAINED:-/home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet/checkpoints/swint-nuimages-pretrained.pth}"
BEVFUSION_CKPT="${BEVFUSION_CKPT:-$SCRIPT_DIR/../output/nuscenes_models/bevfusion/default/ckpt/checkpoint_epoch_6.pth}"
BATCH_SIZE="${BATCH_SIZE:-1}"
WORKERS="${WORKERS:-4}"
NO_INFER_TIME="${NO_INFER_TIME:-0}"
CUDA_ID="${CUDA_ID:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
CFG_FILE="${CFG_FILE:-cfgs/nuscenes_models/bevfusion_front120_filter.yaml}"
if [ -z "${NUSCENES_VAL_SSD_ROOT:-}" ]; then
  if [ -d "/data/openpcdet_nuscenes_val/v1.0-trainval" ]; then
    NUSCENES_VAL_SSD_ROOT="/data/openpcdet_nuscenes_val"
  else
    NUSCENES_VAL_SSD_ROOT="${XDG_DATA_HOME:-$HOME/.local/share}/openpcdet_nuscenes_val"
  fi
fi
_REPO_NUS="$(cd "$SCRIPT_DIR/../data/nuscenes" && pwd)"
if [ -z "${NUSCENES_DATA:-}" ]; then
  if [ -d "$NUSCENES_VAL_SSD_ROOT/v1.0-trainval" ]; then
    NUSCENES_DATA="$NUSCENES_VAL_SSD_ROOT"
  else
    NUSCENES_DATA="$_REPO_NUS"
  fi
fi
AUTO_GEN_NUSCENES_INFOS="${AUTO_GEN_NUSCENES_INFOS:-1}"

if [ ! -f "$BEVFUSION_CKPT" ]; then
  echo "Error: BEVFusion checkpoint not found: $BEVFUSION_CKPT" >&2
  exit 1
fi
if [ ! -f "$SWIN_PRETRAINED" ]; then
  echo "Warning: Swin pretrained not found: $SWIN_PRETRAINED" >&2
fi
if [ ! -d "$NUSCENES_DATA/v1.0-trainval" ]; then
  echo "Error: nuScenes tree not found: $NUSCENES_DATA/v1.0-trainval" >&2
  echo "Point NUSCENES_DATA at the nuScenes root (parent of v1.0-trainval/), or create SSD mirror:" >&2
  echo "  NUSCENES_VAL_DEST=$NUSCENES_VAL_SSD_ROOT bash $SCRIPT_DIR/mirror_nuscenes_val_to_ssd.sh" >&2
  exit 1
fi

VAL_INFO_PKL="$NUSCENES_DATA/v1.0-trainval/nuscenes_infos_10sweeps_val.pkl"
if [ ! -f "$VAL_INFO_PKL" ] && [ "$AUTO_GEN_NUSCENES_INFOS" = "1" ]; then
  echo "Missing $VAL_INFO_PKL — generating infos (with_cam, skip_gt_database)..." >&2
  bash "$SCRIPT_DIR/ensure_nuscenes_infos.sh" "$NUSCENES_DATA"
fi
if [ ! -f "$VAL_INFO_PKL" ]; then
  echo "Error: missing val info pkl: $VAL_INFO_PKL" >&2
  echo "Run: NUSCENES_ROOT=$NUSCENES_DATA bash $SCRIPT_DIR/ensure_nuscenes_infos.sh" >&2
  exit 1
fi

cd "$TOOLS_DIR"

# Put --set last so argparse REMAINDER does not consume --batch_size / --cuda_id
EXTRA_ARGS=(
  --cfg_file "$CFG_FILE"
  --ckpt "$BEVFUSION_CKPT"
  --batch_size "$BATCH_SIZE"
  --workers "$WORKERS"
  --cuda_id "$CUDA_ID"
)
[ -n "$MAX_SAMPLES" ] && [ "$MAX_SAMPLES" -gt 0 ] && EXTRA_ARGS+=(--max_samples "$MAX_SAMPLES")
[ "$NO_INFER_TIME" = "1" ] && EXTRA_ARGS+=(--no_infer_time)

SET_PAIRS=(MODEL.IMAGE_BACKBONE.INIT_CFG.checkpoint "$SWIN_PRETRAINED")
if [ -n "$NUSCENES_DATA" ]; then
  SET_PAIRS+=(DATA_CONFIG.DATA_PATH "$NUSCENES_DATA")
fi
EXTRA_ARGS+=(--set "${SET_PAIRS[@]}")

python test.py "${EXTRA_ARGS[@]}"
