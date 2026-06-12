#!/usr/bin/env bash
# Train + eval a single Phase F lane on one GPU (for parallel execution).
#
# Usage:
#   GPU=3 LANE=R_CFAR_PC TAG=paper_p90_finetune_20260609_185442 \
#     bash GRT/scripts/run_phase_f_lane.sh

set -euo pipefail

GRT_ROOT="/home/nas/polin/cmu-berlin/MSCV-Capstone/GRT"
MODELS="${GRT_ROOT}/models/grt"
DATA="${GRT_ROOT}/data/iq1m"
OUT="${GRT_ROOT}/experiments/results"
LOGS="${GRT_ROOT}/experiments/logs"

LANE="${LANE:?Set LANE=R_GRT|R_CFAR_PC|L|RL_GRT|RL_CFAR_PC}"
TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
TAG="${TAG:-paper_p90_finetune_${TS}}"
EPOCHS="${EPOCHS:-100}"
SEED="${SEED:-3407}"
SPLIT_CFG="${SPLIT_CFG:-splits/p90}"
PATIENCE="${PATIENCE:-3}"
GPU="${GPU:-0}"
EBATCH="${EBATCH:-8}"
WORKERS="${WORKERS:-8}"

BASE_MODEL="${BASE_MODEL:-${OUT}/history/t4x1_base_small}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-epoch=3-step=82101.ckpt}"
LIDAR_CFG="${LIDAR_CFG:-grt/lidar_range_only}"
L_MODEL_DIR="${L_MODEL_DIR:-}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate grt
export PYTHONPATH="${MODELS}/format/src:${PYTHONPATH:-}"

case "${LANE}" in
  R_GRT)
    PREFIX="f1"
    NAME="f1_r_grt_e${EPOCHS}_${TAG}"
    CFG=(grt/grt)
    EXTRA=(--base_model "${BASE_MODEL}" --base_checkpoint "${BASE_CHECKPOINT}")
    ;;
  R_CFAR_PC)
    PREFIX="f1"
    NAME="f1_r_cfar_pc_e${EPOCHS}_${TAG}"
    CFG=(grt/r_cfar_pc repr/cfar_pc)
    EXTRA=()
    ;;
  L)
    PREFIX="f2"
    NAME="f2_l_e${EPOCHS}_${TAG}"
    CFG=("${LIDAR_CFG}")
    EXTRA=()
    ;;
  RL_GRT)
    PREFIX="f2"
    NAME="f2_rl_grt_e${EPOCHS}_${TAG}"
    CFG=(grt/fusion_rl)
    EXTRA=(
      --base_model "${BASE_MODEL}" --base_checkpoint "${BASE_CHECKPOINT}"
      --load_lidar_from_base --load_full_decoder --skip_encoder_load)
    ;;
  RL_CFAR_PC)
    PREFIX="f2"
    NAME="f2_rl_cfar_pc_e${EPOCHS}_${TAG}"
    if [[ -z "${L_MODEL_DIR}" ]]; then
      echo "RL_CFAR_PC requires L_MODEL_DIR" >&2
      exit 1
    fi
    CFG=(grt/fusion_rl_cfar_pc)
    EXTRA=(
      --base_model "${L_MODEL_DIR}" --load_lidar_from_base
      --load_full_decoder --skip_encoder_load)
    ;;
  *)
    echo "Unknown LANE=${LANE}" >&2
    exit 1
    ;;
esac

LOG="${LOGS}/${PREFIX}_${LANE}_${TAG}.log"
mkdir -p "${LOGS}"
exec >>"${LOG}" 2>&1

cd "${MODELS}"
RESUME_ARGS=()
if [[ -n "${RESUME_CHECKPOINT}" ]]; then
  RESUME_ARGS=(--checkpoint "${RESUME_CHECKPOINT}" -v version_0)
  # Do not re-apply base weights when resuming a lane checkpoint.
  EXTRA=()
fi
echo "=== [$(date)] LANE=${LANE} GPU=${GPU} name=${NAME} workers=${WORKERS} resume=${RESUME_CHECKPOINT:-none} ==="
CUDA_VISIBLE_DEVICES="${GPU}" python3 train.py \
  -c "${CFG[@]}" grt/small data/bike obj/segment "${SPLIT_CFG}" aug/full \
  -p "${DATA}" -o "${OUT}" -n "${NAME}" \
  --epochs "${EPOCHS}" --seed "${SEED}" \
  --metric seg_loss/val --patience "${PATIENCE}" --val_interval 0.5 \
  --log_interval 50 --num_checkpoints 3 --workers "${WORKERS}" \
  "${RESUME_ARGS[@]}" "${EXTRA[@]}"
version="$(ls -1d "${OUT}/${NAME}"/version_* | sort -V | tail -1 | xargs basename)"
model_dir="${OUT}/${NAME}/${version}"
echo "${model_dir}" > "${OUT}/${NAME}.model_dir.txt"
echo "=== [$(date)] EVAL ${LANE} dir=${model_dir} ==="
CUDA_VISIBLE_DEVICES="${GPU}" python3 evaluate.py \
  -m "${model_dir}" -p "${DATA}" -t eval/bike -b "${EBATCH}"
echo "=== [$(date)] DONE ${LANE} model_dir=${model_dir} ==="
