#!/usr/bin/env bash
set -euo pipefail

GRT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${GRT_ROOT}/models/grt"
DATA="${GRT_ROOT}/data/iq1m"
OUT="${GRT_ROOT}/experiments/results"

TS="$(date +%Y%m%d_%H%M%S)"
NAME="${NAME:-grt_small_lidar_seg_edgewood_${TS}}"
EPOCHS="${EPOCHS:-10}"
SPLIT_CFG="${SPLIT_CFG:-splits/p50}"
BATCH="${BATCH:-8}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate grt
export PYTHONPATH="${MODELS}/format/src:${PYTHONPATH:-}"

TRACE_DIR="${DATA}/bike/edgewood.back"
python3 "${GRT_ROOT}/tools/ensure_camera_segment_meta.py" "${TRACE_DIR}"
python3 "${GRT_ROOT}/tools/prepare_trace.py" "${TRACE_DIR}"

cd "${MODELS}"
python3 train.py \
  -c grt/lidar grt/small data/edgewood obj/segment "${SPLIT_CFG}" \
  -p "${DATA}" -o "${OUT}" -n "${NAME}" \
  --epochs "${EPOCHS}" \
  --metric seg_loss/val \
  --patience 5 \
  --val_interval 0.5 \
  --log_interval 50

VERSION="$(ls -1d "${OUT}/${NAME}"/version_* | sort | tail -1 | xargs basename)"
MODEL_DIR="${OUT}/${NAME}/${VERSION}"

python3 evaluate.py \
  -m "${MODEL_DIR}" \
  -p "${DATA}" \
  -t eval/edgewood \
  -r \
  -b "${BATCH}"

echo "Done: ${MODEL_DIR}"
