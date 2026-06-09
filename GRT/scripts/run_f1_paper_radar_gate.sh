#!/usr/bin/env bash
# Phase F1: Paper-aligned radar gate (R_GRT fine-tune + R_CFAR_PC scratch).
#
# Protocol: data/bike train, eval/bike eval, splits/p90, aug/full,
# epochs=100, patience=3, no --max_steps.
#
# Usage:
#   GPU=0 bash GRT/scripts/run_f1_paper_radar_gate.sh
#   F0_REPORT=... bash GRT/scripts/run_f1_paper_radar_gate.sh  # skip F0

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
REPORT="${OUT}/f1_paper_radar_${TAG}.json"
GATE_REPORT="${OUT}/f1_paper_radar_gate_${TAG}.json"
MASTER_LOG="${LOGS}/f1_paper_radar_${TAG}.log"

BASE_MODEL="${BASE_MODEL:-${OUT}/history/t4x1_base_small}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-epoch=3-step=82101.ckpt}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate grt
export PYTHONPATH="${MODELS}/format/src:${PYTHONPATH:-}"

exec > >(tee -a "${MASTER_LOG}") 2>&1
echo "=== F1 paper radar gate start ${TS} GPU=${GPU} ==="
echo "Master log: ${MASTER_LOG}"

if [[ -z "${F0_REPORT:-}" ]]; then
  echo "=== F0 calibration (inline) ==="
  F0_REPORT="$(bash "${SCRIPTS}/run_f0_paper_calib.sh" | tee /dev/stderr | grep '^REPORT=' | cut -d= -f2-)"
fi
echo "F0 report: ${F0_REPORT}"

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
  local log="${LOGS}/f1_${key}_${TAG}.log"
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
    echo "=== [$(date)] EVAL ${key} dir=${model_dir} (best from meta.json) ==="
    CUDA_VISIBLE_DEVICES="${GPU}" python3 evaluate.py \
      -m "${model_dir}" -p "${DATA}" -t eval/bike -b "${ebatch}"
  } >> "${log}" 2>&1
  echo "${log}"
}

R_GRT_NAME="f1_r_grt_e${EPOCHS}_${TAG}"
R_CFAR_NAME="f1_r_cfar_pc_e${EPOCHS}_${TAG}"

echo "=== [$(date)] R_GRT (occupancy encoder fine-tune) ==="
R_GRT_LOG="$(train_and_eval "R_GRT" "${R_GRT_NAME}" 8 \
  grt/grt \
  --base_model "${BASE_MODEL}" --base_checkpoint "${BASE_CHECKPOINT}")"

echo "=== [$(date)] R_CFAR_PC (protocol-only scratch) ==="
R_CFAR_LOG="$(train_and_eval "R_CFAR_PC" "${R_CFAR_NAME}" 8 \
  grt/r_cfar_pc repr/cfar_pc)"

R_GRT_DIR="$(cat "${OUT}/${R_GRT_NAME}.model_dir.txt")"
R_CFAR_DIR="$(cat "${OUT}/${R_CFAR_NAME}.model_dir.txt")"

export OUT REPORT TAG EPOCHS SEED SPLIT_CFG PATIENCE BASE_MODEL BASE_CHECKPOINT
export F0_REPORT R_GRT_DIR R_CFAR_DIR R_GRT_LOG R_CFAR_LOG R_GRT_NAME R_CFAR_NAME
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
            per_trace[trace] = {"status": "missing", "path": str(p)}
            continue
        d = np.load(p)
        per_trace[trace] = {
            "frames": int(d["seg_miou"].shape[0]),
            "miou": float(np.mean(d["seg_miou"])),
            "acc": float(np.mean(d["seg_acc"])),
            "top2": float(np.mean(d["seg_top2"])),
            "loss": float(np.mean(d["seg_loss"])),
        }
        for k in pooled:
            pooled[k].append(np.asarray(d[k]).reshape(-1))
    if not pooled["seg_miou"]:
        return {"status": "no_eval", "per_trace": per_trace}
    cat = {k: np.concatenate(v) for k, v in pooled.items()}
    return {
        "status": "ok",
        "frames": int(cat["seg_miou"].shape[0]),
        "miou": float(np.mean(cat["seg_miou"])),
        "acc": float(np.mean(cat["seg_acc"])),
        "top2": float(np.mean(cat["seg_top2"])),
        "loss": float(np.mean(cat["seg_loss"])),
        "per_trace": per_trace,
    }

r_grt = metrics_from_dir(os.environ["R_GRT_DIR"])
r_cfar = metrics_from_dir(os.environ["R_CFAR_DIR"])
report = {
    "protocol": "paper_p90_finetune",
    "phase": "F1_radar",
    "tag": os.environ["TAG"],
    "setup": {
        "train": "data/bike (16 traces)",
        "eval": "eval/bike (4 traces)",
        "split": os.environ["SPLIT_CFG"],
        "aug": "aug/full",
        "epochs": int(os.environ["EPOCHS"]),
        "patience": int(os.environ["PATIENCE"]),
        "seed": int(os.environ["SEED"]),
        "max_steps": None,
        "f0_report": os.environ["F0_REPORT"],
    },
    "R_GRT": {
        **{k: r_grt[k] for k in ("miou", "acc", "top2", "loss", "frames", "status")},
        "model_dir": os.environ["R_GRT_DIR"],
        "run_name": os.environ["R_GRT_NAME"],
        "log": os.environ["R_GRT_LOG"],
        "init": {
            "base_model": os.environ["BASE_MODEL"],
            "base_checkpoint": os.environ["BASE_CHECKPOINT"],
            "decoder": "reinit",
        },
        "per_trace": r_grt.get("per_trace", {}),
    },
    "R_CFAR_PC": {
        **{k: r_cfar[k] for k in ("miou", "acc", "top2", "loss", "frames", "status")},
        "model_dir": os.environ["R_CFAR_DIR"],
        "run_name": os.environ["R_CFAR_NAME"],
        "log": os.environ["R_CFAR_LOG"],
        "init": {"encoder": "scratch", "note": "protocol-only, no occupancy pretrain"},
        "per_trace": r_cfar.get("per_trace", {}),
    },
    "delta_R_CFAR_PC_minus_R_GRT_miou": r_cfar.get("miou", float("nan")) - r_grt.get("miou", float("nan")),
}
out = Path(os.environ["REPORT"])
with open(out, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
    f.write("\n")
print(out)
PY

echo "=== [$(date)] F1 gate check ==="
python3 "${SCRIPTS}/check_f1_gate.py" \
  --f0 "${F0_REPORT}" --f1 "${REPORT}" --out "${GATE_REPORT}"
GATE_RC=$?

echo "F1 report: ${REPORT}"
echo "Gate report: ${GATE_REPORT}"
echo "Gate exit: ${GATE_RC}"
if [[ "${GATE_RC}" -eq 0 ]]; then
  echo "F1 GATE PASS — eligible for F2 fusion."
else
  echo "F1 GATE FAIL — fix radar lanes before F2."
fi
exit "${GATE_RC}"
