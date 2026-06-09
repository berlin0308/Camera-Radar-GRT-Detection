#!/usr/bin/env bash
set -euo pipefail

GRT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${GRT_ROOT}/models/grt"
DATA="${GRT_ROOT}/data/iq1m"
OUT="${GRT_ROOT}/experiments/results"

TS="$(date +%Y%m%d_%H%M%S)"
EPOCHS="${EPOCHS:-1}"
SPLIT_CFG="${SPLIT_CFG:-splits/p50}"
SEED="${SEED:-3407}"
LIDAR_CFG="${LIDAR_CFG:-grt/lidar_range_only}"
BASE_MODEL="${BASE_MODEL:-${OUT}/history/t4x1_semseg_small}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-}"
REPORT="${REPORT:-${OUT}/r_l_rl_compare_${TS}.json}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate grt
export PYTHONPATH="${MODELS}/format/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

TRACE_DIR="${DATA}/bike/edgewood.back"
python3 "${GRT_ROOT}/tools/ensure_camera_segment_meta.py" "${TRACE_DIR}"
python3 "${GRT_ROOT}/tools/prepare_trace.py" "${TRACE_DIR}"

cd "${MODELS}"
if [[ -z "${BASE_CHECKPOINT}" && -d "${BASE_MODEL}/checkpoints" ]]; then
  BASE_CHECKPOINT="$(ls -1 "${BASE_MODEL}/checkpoints"/epoch=*-step=*.ckpt | sort -V | tail -1 | xargs basename)"
fi

run_one() {
  local name="$1"
  local cfg="$2"
  python3 train.py \
    -c "${cfg}" grt/small data/edgewood obj/segment "${SPLIT_CFG}" \
    -p "${DATA}" -o "${OUT}" -n "${name}" \
    --epochs "${EPOCHS}" --seed "${SEED}" \
    --metric seg_loss/val --patience 5 --val_interval 0.5 --log_interval 50 \
    --base_model "${BASE_MODEL}" --base_checkpoint "${BASE_CHECKPOINT}" \
    --load_full_decoder --skip_encoder_load
  local version
  version="$(ls -1d "${OUT}/${name}"/version_* | sort | tail -1 | xargs basename)"
  local model_dir="${OUT}/${name}/${version}"
  python3 evaluate.py -m "${model_dir}" -p "${DATA}" -t eval/edgewood -b 8
  echo "${model_dir}"
}

R_NAME="compare_r_edgewood_e${EPOCHS}_${TS}"
L_NAME="compare_l_edgewood_e${EPOCHS}_${TS}"
RL_NAME="compare_rl_fusion_edgewood_e${EPOCHS}_${TS}"

echo "=== R (radar only) ==="
R_DIR="$(run_one "${R_NAME}" "grt/grt")"
echo "=== L (lidar only) ==="
L_DIR="$(run_one "${L_NAME}" "${LIDAR_CFG}")"
echo "=== R+L (fusion) ==="
RL_DIR="$(run_one "${RL_NAME}" "grt/fusion_rl")"

export OUT R_DIR L_DIR RL_DIR REPORT EPOCHS SPLIT_CFG SEED BASE_MODEL
python3 - <<'PY'
import json
import os
import numpy as np

def metrics_from_npz(path):
    d = np.load(path)
    return {
        "frames": int(d["seg_miou"].shape[0]),
        "miou": float(np.mean(d["seg_miou"])),
        "acc": float(np.mean(d["seg_acc"])),
        "top2": float(np.mean(d["seg_top2"])),
        "loss": float(np.mean(d["seg_loss"])),
    }

npz = os.path.join("bike", "edgewood.back.npz")
rows = {
    "R_radar": metrics_from_npz(os.path.join(os.environ["R_DIR"], "eval", npz)),
    "L_lidar": metrics_from_npz(os.path.join(os.environ["L_DIR"], "eval", npz)),
    "RL_fusion": metrics_from_npz(os.path.join(os.environ["RL_DIR"], "eval", npz)),
}

report = {
    "setup": {
        "trace": "bike/edgewood.back",
        "epochs": int(os.environ["EPOCHS"]),
        "split_cfg": os.environ["SPLIT_CFG"],
        "seed": int(os.environ["SEED"]),
        "pretrained_head": os.environ["BASE_MODEL"],
        "note": "Shared decoder init; encoders trained per modality config.",
    },
    "runs": {
        "R": {"model_dir": os.environ["R_DIR"], "metrics": rows["R_radar"]},
        "L": {"model_dir": os.environ["L_DIR"], "metrics": rows["L_lidar"]},
        "RL": {"model_dir": os.environ["RL_DIR"], "metrics": rows["RL_fusion"]},
    },
    "comparison": {
        "RL_minus_R_miou": rows["RL_fusion"]["miou"] - rows["R_radar"]["miou"],
        "RL_minus_L_miou": rows["RL_fusion"]["miou"] - rows["L_lidar"]["miou"],
        "RL_minus_R_acc": rows["RL_fusion"]["acc"] - rows["R_radar"]["acc"],
        "RL_minus_L_acc": rows["RL_fusion"]["acc"] - rows["L_lidar"]["acc"],
    },
}

out_path = os.environ["REPORT"]
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
print(out_path)
PY

echo "Report: ${REPORT}"
