#!/usr/bin/env bash
# Run full nuScenes val + val_rain + val_night for one checkpoint (research protocol).
# From OpenPCDet root, after conda activate:
#   BEVFUSION_CKPT=/path/to/checkpoint_epoch_6.pth CUDA_ID=0 bash scripts/run_bevfusion_eval_protocol.sh
#
# Env (optional, defaults match run_bevfusion_eval_nus.sh):
#   NUSCENES_DATA, SWIN_PRETRAINED, BATCH_SIZE, WORKERS, NO_INFER_TIME, MAX_SAMPLES
# Logs: EVAL_PROTOCOL_LOG (default logs/eval_protocol_<ckpt_basename>_<timestamp>.log)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENPCDET_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG_DIR="${OPENPCDET_ROOT}/logs"
mkdir -p "$LOG_DIR"

BEVFUSION_CKPT="${BEVFUSION_CKPT:?Set BEVFUSION_CKPT to the .pth file}"
CKPT_BASE="$(basename "$BEVFUSION_CKPT" .pth)"
TS="$(date +%Y%m%d_%H%M%S)"
EVAL_PROTOCOL_LOG="${EVAL_PROTOCOL_LOG:-$LOG_DIR/eval_protocol_${CKPT_BASE}_$TS.log}"

export BEVFUSION_CKPT
export SWIN_PRETRAINED="${SWIN_PRETRAINED:-$OPENPCDET_ROOT/checkpoints/swint-nuimages-pretrained.pth}"
export CUDA_ID="${CUDA_ID:-0}"

{
  echo "========== eval_protocol $TS =========="
  echo "BEVFUSION_CKPT=$BEVFUSION_CKPT"
  echo "NUSCENES_DATA=${NUSCENES_DATA:-}"
  echo "SWIN_PRETRAINED=$SWIN_PRETRAINED"
  echo "CUDA_ID=$CUDA_ID"
  echo "========== full val (bevfusion_front120_filter) =========="
} | tee "$EVAL_PROTOCOL_LOG"

CFG_FILE=cfgs/nuscenes_models/bevfusion_front120_filter.yaml \
  bash "$SCRIPT_DIR/run_bevfusion_eval_nus.sh" 2>&1 | tee -a "$EVAL_PROTOCOL_LOG"

{
  echo "========== val_rain =========="
} | tee -a "$EVAL_PROTOCOL_LOG"
bash "$SCRIPT_DIR/run_bevfusion_eval_nus_val_rain.sh" 2>&1 | tee -a "$EVAL_PROTOCOL_LOG"

{
  echo "========== val_night =========="
} | tee -a "$EVAL_PROTOCOL_LOG"
bash "$SCRIPT_DIR/run_bevfusion_eval_nus_val_night.sh" 2>&1 | tee -a "$EVAL_PROTOCOL_LOG"

echo "Done. Log: $EVAL_PROTOCOL_LOG" | tee -a "$EVAL_PROTOCOL_LOG"
