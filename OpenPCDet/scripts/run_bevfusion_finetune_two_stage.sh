#!/usr/bin/env bash
#
# Fine-tune BEVFusion on nuScenes with optional two-stage schedule (freeze Swin N epochs).
# Multi-GPU via torchrun. Survives SSH disconnect best with RUN_MODE=tmux (default).
#
# Usage (from OpenPCDet repo root):
#   conda activate mls
#   export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
#   bash scripts/run_bevfusion_finetune_two_stage.sh
#
# Env overrides:
#   RUN_MODE=tmux|nohup_setsid|foreground  (default: tmux)
#   SESSION   tmux session name (tmux mode)
#   GPUS      number of GPUs (default 3)
#   BATCH_SIZE, EPOCHS, EPOCH_FRZ_SWIN, LR, LR_FRZ_SWIN, WORKERS, EXTRA_TAG
#   PRETRAINED_MODEL, NUSCENES_DATA_ROOT, SWIN_PRETRAINED, LOG_FILE
#   NUM_EPOCHS_TO_EVAL  default = EPOCHS; use 0 to skip post-train eval
#   POST_TRAIN_EVAL_ALL_EPOCHS  default 1: clamp NUM_EPOCHS_TO_EVAL >= EPOCHS so every saved checkpoint_epoch_*.pth is eligible (set 0 to only eval last N via NUM_EPOCHS_TO_EVAL)
#   EVAL_CKPTS_NEWEST_FIRST  default 1: eval from highest epoch downward (set 0 for legacy mtime order)
#   TRAIN_INFO_PKL      train-split pkl (~10% of train); val stays full via default val pkl
#   NUSCENES_VERSION    default v1.0-trainval
#   TRAIN_SAMPLE_RATIO / TRAIN_SUBSAMPLE_SEED  used only if auto-building missing TRAIN_INFO_PKL from full train pkl
#   FULL_TRAIN_INFO_PKL optional path to full train pkl (default: .../nuscenes_infos_10sweeps_train.pkl)
#   MAX_WAITING_MINS    when eval > 0, passed to train.py --max_waiting_mins (default 30)
#
# If TRAIN_INFO_PKL is missing but full train pkl exists, this script auto-runs tools/subsample_nuscenes_train_infos_pkl.py.
# Slow full re-scan from raw nuScenes: bash scripts/create_nuscenes_train_subset_infos.sh
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$(cd "$SCRIPT_DIR/../tools" && pwd)"
OPENPCDET_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

RUN_MODE="${RUN_MODE:-tmux}"
SESSION="${SESSION:-bevft_2stage}"
GPUS="${GPUS:-3}"

BATCH_SIZE="${BATCH_SIZE:-12}"
EPOCHS="${EPOCHS:-6}"
EPOCH_FRZ_SWIN="${EPOCH_FRZ_SWIN:-2}"
LR="${LR:-0.0001}"
LR_FRZ_SWIN="${LR_FRZ_SWIN:-0.00001}"
WORKERS="${WORKERS:-4}"
EXTRA_TAG="${EXTRA_TAG:-nusc-ft-2stage-$(date +%Y%m%d-%H%M%S)}"
TRAIN_INFO_PKL="${TRAIN_INFO_PKL:-nuscenes_infos_10sweeps_train_10pct.pkl}"
NUSCENES_VERSION="${NUSCENES_VERSION:-v1.0-trainval}"
TRAIN_SAMPLE_RATIO="${TRAIN_SAMPLE_RATIO:-0.1}"
TRAIN_SUBSAMPLE_SEED="${TRAIN_SUBSAMPLE_SEED:-42}"
MAX_WAITING_MINS="${MAX_WAITING_MINS:-30}"
NUM_EPOCHS_TO_EVAL="${NUM_EPOCHS_TO_EVAL:-$EPOCHS}"
POST_TRAIN_EVAL_ALL_EPOCHS="${POST_TRAIN_EVAL_ALL_EPOCHS:-1}"
if [ "${NUM_EPOCHS_TO_EVAL:-0}" != "0" ] && [ "${POST_TRAIN_EVAL_ALL_EPOCHS}" != "0" ]; then
  if [ "${NUM_EPOCHS_TO_EVAL}" -lt "${EPOCHS}" ] 2>/dev/null; then
    NUM_EPOCHS_TO_EVAL="$EPOCHS"
  fi
fi
EVAL_CKPTS_NEWEST_FIRST="${EVAL_CKPTS_NEWEST_FIRST:-1}"

PRETRAINED_MODEL="${PRETRAINED_MODEL:-/home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet/output/nuscenes_models/bevfusion_cosmos_front120_filter/cosmos-front120-3gpu-bs12-20260404-094416/ckpt/latest_model.pth}"
NUSCENES_DATA_ROOT="${NUSCENES_DATA_ROOT:-$OPENPCDET_ROOT/data/nuscenes}"
SWIN_PRETRAINED="${SWIN_PRETRAINED:-$OPENPCDET_ROOT/checkpoints/swint-nuimages-pretrained.pth}"
LOG_FILE="${LOG_FILE:-$OPENPCDET_ROOT/cosmos_bevfusion_finetune_two_stage.log}"

if [ ! -f "$PRETRAINED_MODEL" ]; then
  echo "Error: PRETRAINED_MODEL not found: $PRETRAINED_MODEL" >&2
  exit 1
fi
if [ ! -f "$SWIN_PRETRAINED" ]; then
  echo "Error: SWIN_PRETRAINED not found: $SWIN_PRETRAINED" >&2
  exit 1
fi
TRAIN_INFO_ABS="${NUSCENES_DATA_ROOT}/${NUSCENES_VERSION}/${TRAIN_INFO_PKL}"
if [ ! -f "$TRAIN_INFO_ABS" ]; then
  VERSION_DIR="${NUSCENES_DATA_ROOT}/${NUSCENES_VERSION}"
  FULL_TRAIN=""
  if [ -n "${FULL_TRAIN_INFO_PKL:-}" ] && [ -f "$FULL_TRAIN_INFO_PKL" ]; then
    FULL_TRAIN="$FULL_TRAIN_INFO_PKL"
  elif [ -f "${VERSION_DIR}/nuscenes_infos_10sweeps_train.pkl" ]; then
    FULL_TRAIN="${VERSION_DIR}/nuscenes_infos_10sweeps_train.pkl"
  else
    shopt -s nullglob
    for f in "${VERSION_DIR}"/nuscenes_infos_*sweeps_train.pkl; do
      FULL_TRAIN="$f"
      break
    done
    shopt -u nullglob
  fi
  if [ -n "$FULL_TRAIN" ] && [ -f "$FULL_TRAIN" ]; then
    echo "Missing train subset pkl; creating from full train list (fast):"
    echo "  $FULL_TRAIN -> $TRAIN_INFO_ABS"
    python "${OPENPCDET_ROOT}/tools/subsample_nuscenes_train_infos_pkl.py" \
      --in_pkl "$FULL_TRAIN" \
      --out_pkl "$TRAIN_INFO_ABS" \
      --ratio "$TRAIN_SAMPLE_RATIO" \
      --seed "$TRAIN_SUBSAMPLE_SEED"
  else
    echo "Error: train infos pkl not found: $TRAIN_INFO_ABS" >&2
    if [ -n "$FULL_TRAIN" ]; then
      echo "And full train pkl missing or unreadable: $FULL_TRAIN" >&2
    else
      echo "No full train pkl under $VERSION_DIR (look for nuscenes_infos_*sweeps_train.pkl)." >&2
    fi
    echo "Generate infos from raw nuScenes (slow), then re-run this script:" >&2
    echo "  cd \"$OPENPCDET_ROOT\" && export PYTHONPATH=\"\$PWD:\$PYTHONPATH\"" >&2
    echo "  python -m pcdet.datasets.nuscenes.nuscenes_dataset --func create_nuscenes_infos \\" >&2
    echo "    --cfg_file tools/cfgs/dataset_configs/nuscenes_dataset.yaml --version \"$NUSCENES_VERSION\" --with_cam \\" >&2
    echo "    --nuscenes_root \"$NUSCENES_DATA_ROOT\"" >&2
    exit 1
  fi
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((GPUS - 1)))}"

TORCHRUN_ARGS=(--standalone --nproc_per_node="${GPUS}")
TRAIN_ARGS=(
  train.py
  --launcher pytorch
  --cfg_file cfgs/nuscenes_models/bevfusion_finetune.yaml
  --extra_tag "$EXTRA_TAG"
  --batch_size "$BATCH_SIZE"
  --epochs "$EPOCHS"
  --epoch_frz_swin "$EPOCH_FRZ_SWIN"
  --lr "$LR"
  --lr_frz_swin "$LR_FRZ_SWIN"
  --workers "$WORKERS"
  --pretrained_model "$PRETRAINED_MODEL"
  --num_epochs_to_eval "$NUM_EPOCHS_TO_EVAL"
)
if [ "${EVAL_CKPTS_NEWEST_FIRST}" != "0" ]; then
  TRAIN_ARGS+=(--eval_saved_ckpts_newest_first)
fi
if [ "${GPUS}" -gt 1 ]; then
  TRAIN_ARGS+=(--sync_bn)
fi
if [ "${NUM_EPOCHS_TO_EVAL}" -gt 0 ] 2>/dev/null; then
  TRAIN_ARGS+=(--max_waiting_mins "$MAX_WAITING_MINS")
fi
# cfg_from_list needs a Python-literal list for INFO_PATH.train
INFO_TRAIN_LIST='["'"${TRAIN_INFO_PKL}"'"]'
TRAIN_ARGS+=(
  --set
    MODEL.IMAGE_BACKBONE.INIT_CFG.checkpoint "$SWIN_PRETRAINED"
    DATA_CONFIG.DATA_PATH "$NUSCENES_DATA_ROOT"
    DATA_CONFIG.INFO_PATH.train "$INFO_TRAIN_LIST"
)

run_foreground() {
  cd "$TOOLS_DIR"
  exec torchrun "${TORCHRUN_ARGS[@]}" "${TRAIN_ARGS[@]}"
}

run_nohup_setsid() {
  cd "$TOOLS_DIR"
  # Detach from terminal session to reduce SIGHUP killing torchrun workers on SSH disconnect.
  setsid nohup torchrun "${TORCHRUN_ARGS[@]}" "${TRAIN_ARGS[@]}" >>"$LOG_FILE" 2>&1 </dev/null &
  local pid=$!
  disown "$pid" 2>/dev/null || true
  echo "Started pid=$pid, log=$LOG_FILE"
}

run_tmux() {
  if ! command -v tmux >/dev/null 2>&1; then
    echo "tmux not found; install tmux or set RUN_MODE=nohup_setsid" >&2
    exit 1
  fi
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session '$SESSION' already exists. Attach: tmux attach -t $SESSION" >&2
    exit 1
  fi
  local inv="cd $(printf '%q' "$TOOLS_DIR") && exec torchrun"
  for a in "${TORCHRUN_ARGS[@]}"; do inv+=" $(printf '%q' "$a")"; done
  for a in "${TRAIN_ARGS[@]}"; do inv+=" $(printf '%q' "$a")"; done
  inv+=" 2>&1 | tee -a $(printf '%q' "$LOG_FILE")"
  tmux new-session -d -s "$SESSION" bash -lc "$inv"
  echo "tmux session: $SESSION  log: $LOG_FILE"
  echo "Attach: tmux attach -t $SESSION"
}

case "$RUN_MODE" in
  foreground) run_foreground ;;
  nohup_setsid) run_nohup_setsid ;;
  tmux) run_tmux ;;
  *)
    echo "Unknown RUN_MODE=$RUN_MODE (use tmux|nohup_setsid|foreground)" >&2
    exit 1
    ;;
esac
