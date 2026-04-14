
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$(cd "$SCRIPT_DIR/../tools" && pwd)"
OPENPCDET_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

CONDA_ENV="${CONDA_ENV:-3dd}"

_resolve_conda_sh() {
  if [ -n "${CONDA_SH:-}" ] && [ -f "$CONDA_SH" ]; then
    printf '%s' "$CONDA_SH"
    return 0
  fi
  for c in "${HOME}/miniconda3/etc/profile.d/conda.sh" "${HOME}/anaconda3/etc/profile.d/conda.sh"; do
    if [ -f "$c" ]; then
      printf '%s' "$c"
      return 0
    fi
  done
  return 1
}

# Activate conda env in the current shell (for foreground, subsample python, etc.).
activate_training_conda() {
  if [ -n "${CONDA_DEFAULT_ENV:-}" ] && [ "$CONDA_DEFAULT_ENV" = "$CONDA_ENV" ]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
    return 0
  fi
  local shfile
  shfile="$(_resolve_conda_sh)" || shfile=""
  if [ -n "$shfile" ]; then
    # shellcheck disable=SC1090
    source "$shfile"
  elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
  else
    echo "Error: conda not found. Install conda or set CONDA_SH to conda.sh" >&2
    return 1
  fi
  conda activate "$CONDA_ENV" || {
    echo "Error: conda activate $CONDA_ENV failed" >&2
    return 1
  }
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
}

# Shell prefix for tmux/nohup bash -lc (inner bash expands CONDA_PREFIX).
tmux_conda_prefix() {
  local shfile env="$CONDA_ENV"
  if shfile="$(_resolve_conda_sh)"; then
    printf 'source %q && conda activate %q && export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}" && ' "$shfile" "$env"
  else
    printf 'eval "$(conda shell.bash hook)" && conda activate %q && export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}" && ' "$env"
  fi
}

RUN_MODE="${RUN_MODE:-tmux}"
SESSION="${SESSION:-bev_scratch_nusc}"
GPUS="${GPUS:-3}"

BATCH_SIZE="${BATCH_SIZE:-12}"
EPOCHS="${EPOCHS:-6}"
# Random Swin: freezing early epochs is usually harmful; override only if you add Swin pretrain back.
EPOCH_FRZ_SWIN="${EPOCH_FRZ_SWIN:-0}"
LR="${LR:-0.0001}"
LR_FRZ_SWIN="${LR_FRZ_SWIN:-0.00001}"
WORKERS="${WORKERS:-4}"
EXTRA_TAG="${EXTRA_TAG:-nusc-scratch-$(date +%Y%m%d-%H%M%S)}"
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

NUSCENES_DATA_ROOT="${NUSCENES_DATA_ROOT:-$OPENPCDET_ROOT/data/nuscenes}"
LOG_FILE="${LOG_FILE:-$OPENPCDET_ROOT/nusc_bevfusion_scratch_train.log}"

activate_training_conda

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
    exit 1
  fi
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((GPUS - 1)))}"

TORCHRUN_ARGS=(--standalone --nproc_per_node="${GPUS}")
TRAIN_ARGS=(
  train.py
  --launcher pytorch
  --cfg_file cfgs/nuscenes_models/bevfusion_finetune_scratch.yaml
  --extra_tag "$EXTRA_TAG"
  --batch_size "$BATCH_SIZE"
  --epochs "$EPOCHS"
  --epoch_frz_swin "$EPOCH_FRZ_SWIN"
  --lr "$LR"
  --lr_frz_swin "$LR_FRZ_SWIN"
  --workers "$WORKERS"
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
INFO_TRAIN_LIST='["'"${TRAIN_INFO_PKL}"'"]'
TRAIN_ARGS+=(
  --set
    DATA_CONFIG.DATA_PATH "$NUSCENES_DATA_ROOT"
    DATA_CONFIG.INFO_PATH.train "$INFO_TRAIN_LIST"
)

run_foreground() {
  activate_training_conda
  cd "$TOOLS_DIR"
  exec torchrun "${TORCHRUN_ARGS[@]}" "${TRAIN_ARGS[@]}"
}

run_nohup_setsid() {
  local inv
  inv="$(tmux_conda_prefix)"
  inv+="cd $(printf '%q' "$TOOLS_DIR") && exec torchrun"
  for a in "${TORCHRUN_ARGS[@]}"; do inv+=" $(printf '%q' "$a")"; done
  for a in "${TRAIN_ARGS[@]}"; do inv+=" $(printf '%q' "$a")"; done
  inv+=" >>$(printf '%q' "$LOG_FILE") 2>&1"
  setsid nohup bash -lc "$inv" </dev/null &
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
  local inv
  inv="$(tmux_conda_prefix)"
  inv+="cd $(printf '%q' "$TOOLS_DIR") && exec torchrun"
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
