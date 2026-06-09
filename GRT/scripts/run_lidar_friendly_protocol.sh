#!/usr/bin/env bash
set -euo pipefail

GRT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${GRT_ROOT}/models/grt"
DATA="${GRT_ROOT}/data/iq1m"
OUT="${GRT_ROOT}/experiments/results"

TEMPLATE="${TEMPLATE:-edgewood}"      # edgewood | full-bike
MODALITY="${MODALITY:-RL}"            # R | L | RL | RLF | RLC
LIDAR_CFG="${LIDAR_CFG:-grt/lidar_range_only}"
EPOCHS="${EPOCHS:-}"
SPLIT_CFG="${SPLIT_CFG:-}"
SEED="${SEED:-3407}"
EXECUTE="${EXECUTE:-0}"               # 0 print-only, 1 run
BASE_MODEL="${BASE_MODEL:-${OUT}/history/t4x1_semseg_small}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-}"
TS="$(date +%Y%m%d_%H%M%S)"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate grt
export PYTHONPATH="${MODELS}/format/src:${PYTHONPATH:-}"

if [[ "${TEMPLATE}" == "edgewood" ]]; then
  DATA_CFG="data/edgewood"
  EVAL_CFG="eval/edgewood"
  TRACE_DIR="${DATA}/bike/edgewood.back"
  if [[ -z "${SPLIT_CFG}" ]]; then SPLIT_CFG="splits/p50"; fi
  if [[ -z "${EPOCHS}" ]]; then EPOCHS="10"; fi
elif [[ "${TEMPLATE}" == "full-bike" ]]; then
  DATA_CFG="data/bike"
  EVAL_CFG="eval/bike"
  TRACE_DIR="${DATA}/bike/edgewood.back"
  if [[ -z "${SPLIT_CFG}" ]]; then SPLIT_CFG="splits/p20"; fi
  if [[ -z "${EPOCHS}" ]]; then EPOCHS="20"; fi
else
  echo "Unsupported TEMPLATE=${TEMPLATE}" >&2
  exit 1
fi

if [[ -z "${BASE_CHECKPOINT}" && -d "${BASE_MODEL}/checkpoints" ]]; then
  BASE_CHECKPOINT="$(ls -1 "${BASE_MODEL}/checkpoints"/epoch=*-step=*.ckpt | sort -V | tail -1 | xargs basename)"
fi

run_train_eval() {
  local name="$1"
  local cfg="$2"
  cd "${MODELS}"
  python3 train.py \
    -c "${cfg}" grt/small "${DATA_CFG}" obj/segment "${SPLIT_CFG}" \
    -p "${DATA}" -o "${OUT}" -n "${name}" \
    --epochs "${EPOCHS}" --seed "${SEED}" \
    --metric seg_loss/val --patience 5 --val_interval 0.5 --log_interval 50 \
    --base_model "${BASE_MODEL}" --base_checkpoint "${BASE_CHECKPOINT}" \
    --load_full_decoder --skip_encoder_load

  local version
  version="$(ls -1d "${OUT}/${name}"/version_* | sort | tail -1 | xargs basename)"
  local model_dir="${OUT}/${name}/${version}"
  python3 evaluate.py -m "${model_dir}" -p "${DATA}" -t "${EVAL_CFG}" -r -b 8
  echo "${model_dir}"
}

print_templates() {
  cat <<EOF
Protocol template:
  TEMPLATE=${TEMPLATE} MODALITY=${MODALITY} EPOCHS=${EPOCHS} SPLIT_CFG=${SPLIT_CFG} SEED=${SEED}
  Init strategy: shared BASE_MODEL=${BASE_MODEL} BASE_CHECKPOINT=${BASE_CHECKPOINT:-latest}
  Metric strategy: seg_loss/val (early stop), report mIoU/Acc/Top2 from evaluate.py output.

Entry points:
  R      -> GRT radar baseline (grt/grt)
  L      -> GRT lidar baseline (${LIDAR_CFG})
  R+L    -> paired fair compare via two matched runs (R then L)
  RLF    -> true GRT fusion (grt/fusion_rl, radar+lidar token concat)
  R+L+C  -> external fusion reference in OpenPCDet (template command below)

OpenPCDet reference command:
  bash "${GRT_ROOT}/../OpenPCDet/scripts/run_bevfusion_eval_protocol.sh"
EOF
}

if [[ "${EXECUTE}" != "1" ]]; then
  print_templates
  exit 0
fi

python3 "${GRT_ROOT}/tools/ensure_camera_segment_meta.py" "${TRACE_DIR}"
python3 "${GRT_ROOT}/tools/prepare_trace.py" "${TRACE_DIR}"
python3 "${GRT_ROOT}/tools/audit_lidar_input.py" "${TRACE_DIR}" >/dev/null

case "${MODALITY}" in
  R)
    run_train_eval "protocol_r_${TEMPLATE}_${TS}" "grt/grt"
    ;;
  L)
    run_train_eval "protocol_l_${TEMPLATE}_${TS}" "${LIDAR_CFG}"
    ;;
  RL)
    run_train_eval "protocol_r_${TEMPLATE}_${TS}" "grt/grt"
    run_train_eval "protocol_l_${TEMPLATE}_${TS}" "${LIDAR_CFG}"
    ;;
  RLF)
    run_train_eval "protocol_rl_fusion_${TEMPLATE}_${TS}" "grt/fusion_rl"
    ;;
  RLC)
    echo "R+L+C is maintained as external fusion reference. Run:"
    echo "bash \"${GRT_ROOT}/../OpenPCDet/scripts/run_bevfusion_eval_protocol.sh\""
    ;;
  *)
    echo "Unsupported MODALITY=${MODALITY}" >&2
    exit 1
    ;;
esac
