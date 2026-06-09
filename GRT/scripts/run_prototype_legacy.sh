#!/usr/bin/env bash
# Legacy GRT prototype: 3 repr runs + evaluate --render on edgewood.back
set -euo pipefail
GRT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${GRT_ROOT}/models/grt"
DATA="${GRT_ROOT}/data/iq1m"
OUT="${GRT_ROOT}/experiments/results"
export PYTHONPATH="${MODELS}/format/src:${PYTHONPATH:-}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate grt
cd "${MODELS}"

COMMON=(grt/grt grt/tiny data/edgewood obj/depth splits/debug)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

run_train() {
  local name="$1"
  local repr="$2"
  echo "=== Training ${name} (${repr}) ==="
  python train.py -c "${COMMON[@]}" "${repr}" \
    -p "${DATA}" -o "${OUT}" -n "${name}" --epochs 1
}

run_eval() {
  local name="$1"
  local ver="${2:-version_0}"
  echo "=== Evaluate ${name}/${ver} ==="
  python evaluate.py -m "${OUT}/${name}/${ver}" \
    -p "${DATA}" -t eval[bike] -r --render -b 4
}

# Prepare trace once
python "${GRT_ROOT}/tools/prepare_trace.py" \
  "/home/nas/polin/cmu-berlin/MSCV-Capstone/data/iq1m/bike/edgewood.back"

run_train tiny_amp_edgewood repr/amplitude
run_train tiny_cfar_edgewood repr/cfar
run_train tiny_fourier_edgewood repr/fourier

for n in tiny_amp_edgewood tiny_cfar_edgewood tiny_fourier_edgewood; do
  ver=$(ls -1d "${OUT}/${n}"/version_* 2>/dev/null | head -1 | xargs basename)
  run_eval "${n}" "${ver}"
done

echo "Done. Results under ${OUT}"
