#!/usr/bin/env bash
# Phase F2: RL_GRT + RL_CFAR_PC after F1 gate PASS.
# Requires L checkpoint or trains L first under the same paper protocol.
#
# Usage:
#   GPU=0 bash GRT/scripts/run_f2_paper_fusion_gate.sh
#   L_MODEL_DIR=... bash GRT/scripts/run_f2_paper_fusion_gate.sh  # skip L train

set -euo pipefail

GRT_ROOT="/home/nas/polin/cmu-berlin/MSCV-Capstone/GRT"
MODELS="${GRT_ROOT}/models/grt"
DATA="${GRT_ROOT}/data/iq1m"
OUT="${GRT_ROOT}/experiments/results"
LOGS="${GRT_ROOT}/experiments/logs"
SCRIPTS="${GRT_ROOT}/scripts"
mkdir -p "${LOGS}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
EPOCHS="${EPOCHS:-100}"
SEED="${SEED:-3407}"
SPLIT_CFG="${SPLIT_CFG:-splits/p90}"
PATIENCE="${PATIENCE:-3}"
GPU="${GPU:-0}"
TAG="paper_p90_finetune_${TS}"
REPORT="${OUT}/f2_paper_fusion_${TAG}.json"
MASTER_LOG="${LOGS}/f2_paper_fusion_${TAG}.log"

BASE_MODEL="${BASE_MODEL:-${OUT}/history/t4x1_base_small}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-epoch=3-step=82101.ckpt}"
LIDAR_CFG="${LIDAR_CFG:-grt/lidar_range_only}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate grt
export PYTHONPATH="${MODELS}/format/src:${PYTHONPATH:-}"

exec > >(tee -a "${MASTER_LOG}") 2>&1
echo "=== F2 paper fusion start ${TS} GPU=${GPU} ==="

train_and_eval() {
  local key="$1" name="$2" ebatch="$3"
  shift 3
  local -a cfg=()
  local -a extra=()
  while [[ $# -gt 0 ]]; do
    if [[ "$1" == --* ]]; then
      extra+=("$1")
      if [[ $# -gt 1 && "$2" != --* ]]; then
        extra+=("$2")
        shift
      fi
    else
      cfg+=("$1")
    fi
    shift
  done
  local log="${LOGS}/f2_${key}_${TAG}.log"
  {
    cd "${MODELS}"
    echo "=== [$(date)] TRAIN ${key} name=${name} cfg=${cfg[*]} extra=${extra[*]:-none} ==="
    CUDA_VISIBLE_DEVICES="${GPU}" python3 train.py \
      -c "${cfg[@]}" grt/small data/bike obj/segment "${SPLIT_CFG}" aug/full \
      -p "${DATA}" -o "${OUT}" -n "${name}" \
      --epochs "${EPOCHS}" --seed "${SEED}" \
      --metric seg_loss/val --patience "${PATIENCE}" --val_interval 0.5 \
      --log_interval 50 --num_checkpoints 3 \
      "${extra[@]}"
    local version model_dir
    version="$(ls -1d "${OUT}/${name}"/version_* | sort -V | tail -1 | xargs basename)"
    model_dir="${OUT}/${name}/${version}"
    echo "${model_dir}" > "${OUT}/${name}.model_dir.txt"
    CUDA_VISIBLE_DEVICES="${GPU}" python3 evaluate.py \
      -m "${model_dir}" -p "${DATA}" -t eval/bike -b "${ebatch}"
  } >> "${log}" 2>&1
  echo "${log}"
}

L_NAME="f2_l_e${EPOCHS}_${TAG}"
RL_GRT_NAME="f2_rl_grt_e${EPOCHS}_${TAG}"
RL_CFAR_NAME="f2_rl_cfar_pc_e${EPOCHS}_${TAG}"

if [[ -z "${L_MODEL_DIR:-}" ]]; then
  echo "=== Train L (scratch lidar encoder) ==="
  train_and_eval "L" "${L_NAME}" 8 "${LIDAR_CFG}"
  L_MODEL_DIR="$(cat "${OUT}/${L_NAME}.model_dir.txt")"
fi
echo "L model: ${L_MODEL_DIR}"

echo "=== RL_GRT (fusion, radar encoder from occupancy base) ==="
RL_GRT_LOG="$(train_and_eval "RL_GRT" "${RL_GRT_NAME}" 8 \
  grt/fusion_rl \
  --base_model "${BASE_MODEL}" --base_checkpoint "${BASE_CHECKPOINT}" \
  --load_lidar_from_base --load_full_decoder --skip_encoder_load)"

echo "=== RL_CFAR_PC (fusion, scratch radar + lidar from L) ==="
RL_CFAR_LOG="$(train_and_eval "RL_CFAR_PC" "${RL_CFAR_NAME}" 8 \
  grt/fusion_rl_cfar_pc \
  --base_model "${L_MODEL_DIR}" --load_lidar_from_base --load_full_decoder --skip_encoder_load)"

export OUT REPORT TAG L_MODEL_DIR
export RL_GRT_DIR="$(cat "${OUT}/${RL_GRT_NAME}.model_dir.txt")"
export RL_CFAR_DIR="$(cat "${OUT}/${RL_CFAR_NAME}.model_dir.txt")"
python3 - <<'PY'
import json, os, numpy as np
from pathlib import Path

EVAL_TRACES = [
    "bike/edgewood.back", "bike/edgewood.out",
    "bike/ptbreeze.back", "bike/ptbreeze.out",
]

def metrics_from_dir(model_dir: str) -> dict:
    per_trace = {}
    pooled = {k: [] for k in ("seg_miou", "seg_acc", "seg_top2", "seg_loss")}
    for trace in EVAL_TRACES:
        p = Path(model_dir) / "eval" / f"{trace}.npz"
        if not p.is_file():
            continue
        d = np.load(p)
        per_trace[trace] = {
            "miou": float(np.mean(d["seg_miou"])),
            "loss": float(np.mean(d["seg_loss"])),
        }
        for k in pooled:
            pooled[k].append(np.asarray(d[k]).reshape(-1))
    if not pooled["seg_miou"]:
        return {"status": "no_eval"}
    cat = {k: np.concatenate(v) for k, v in pooled.items()}
    return {
        "status": "ok",
        "miou": float(np.mean(cat["seg_miou"])),
        "acc": float(np.mean(cat["seg_acc"])),
        "top2": float(np.mean(cat["seg_top2"])),
        "loss": float(np.mean(cat["seg_loss"])),
        "frames": int(cat["seg_miou"].shape[0]),
        "per_trace": per_trace,
    }

l_m = metrics_from_dir(os.environ["L_MODEL_DIR"])
rl_grt = metrics_from_dir(os.environ["RL_GRT_DIR"])
rl_cfar = metrics_from_dir(os.environ["RL_CFAR_DIR"])
report = {
    "protocol": "paper_p90_finetune",
    "phase": "F2_fusion",
    "tag": os.environ["TAG"],
    "L": {"model_dir": os.environ["L_MODEL_DIR"], **l_m},
    "RL_GRT": {"model_dir": os.environ["RL_GRT_DIR"], **rl_grt},
    "RL_CFAR_PC": {"model_dir": os.environ["RL_CFAR_DIR"], **rl_cfar},
    "deltas": {
        "RL_GRT_minus_L_miou": rl_grt.get("miou", float("nan")) - l_m.get("miou", float("nan")),
        "RL_GRT_minus_R_placeholder": None,
        "RL_CFAR_PC_minus_RL_GRT_miou": rl_cfar.get("miou", float("nan")) - rl_grt.get("miou", float("nan")),
    },
}
out = Path(os.environ["REPORT"])
with open(out, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
    f.write("\n")
print(out)
PY

echo "F2 report: ${REPORT}"
