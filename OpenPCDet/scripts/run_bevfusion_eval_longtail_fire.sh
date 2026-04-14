#!/usr/bin/env bash
# BEVFusion eval on nuscenes_longtail_fire (requires longtail_fire_infos_val.pkl from
# OpenPCDet/tools/create_longtail_fire_infos_from_cosmos_gt.py).
#
# Usage (from repo root; use an env where OpenPCDet ops were built for your PyTorch):
#   conda activate mls
#   bash OpenPCDet/scripts/run_bevfusion_eval_longtail_fire.sh
# Optional: BEVFUSION_CKPT=... LONGTAIL_ROOT=... MAX_SAMPLES=5 NO_INFER_TIME=1 CUDA_ID=0
#
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$(cd "$SCRIPT_DIR/../tools" && pwd)"
LONGTAIL_ROOT="${LONGTAIL_ROOT:-/home/nas/polin/cmu-berlin/MSCV-Capstone/data/nuscenes_longtail_fire}"
SWIN_PRETRAINED="${SWIN_PRETRAINED:-$SCRIPT_DIR/../checkpoints/swint-nuimages-pretrained.pth}"
BEVFUSION_CKPT="${BEVFUSION_CKPT:-$SCRIPT_DIR/../checkpoints/bevfusion_nuscenes.pth}"
BATCH_SIZE="${BATCH_SIZE:-1}"
WORKERS="${WORKERS:-4}"
NO_INFER_TIME="${NO_INFER_TIME:-0}"
CUDA_ID="${CUDA_ID:-2}"
MAX_SAMPLES="${MAX_SAMPLES:-}"

if [ ! -f "$BEVFUSION_CKPT" ]; then
  echo "Error: BEVFusion checkpoint not found: $BEVFUSION_CKPT" >&2
  exit 1
fi
if [ ! -f "$SWIN_PRETRAINED" ]; then
  echo "Warning: Swin pretrained not found: $SWIN_PRETRAINED (model init may fail)" >&2
fi

cd "$TOOLS_DIR"
EXTRA_ARGS=(
  --cfg_file "${CFG_FILE:-cfgs/nuscenes_models/bevfusion_longtail_fire_front120_filter.yaml}"
  --ckpt "$BEVFUSION_CKPT"
  --batch_size "$BATCH_SIZE"
  --workers "$WORKERS"
  --cuda_id "$CUDA_ID"
)
[ -n "$MAX_SAMPLES" ] && [ "$MAX_SAMPLES" -gt 0 ] && EXTRA_ARGS+=(--max_samples "$MAX_SAMPLES")
[ "$NO_INFER_TIME" = "1" ] && EXTRA_ARGS+=(--no_infer_time)
EXTRA_ARGS+=(--set MODEL.IMAGE_BACKBONE.INIT_CFG.checkpoint "$SWIN_PRETRAINED" DATA_CONFIG.DATA_PATH "$LONGTAIL_ROOT")

python test.py "${EXTRA_ARGS[@]}"
