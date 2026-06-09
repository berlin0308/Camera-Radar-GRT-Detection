#!/usr/bin/env bash
set -euo pipefail

GRT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${GRT_ROOT}/models/grt"
DATA="${GRT_ROOT}/data/iq1m"
OUT="${GRT_ROOT}/experiments/results"
LOGS="${GRT_ROOT}/experiments/logs"
TS="$(date +%Y%m%d_%H%M%S)"
LOG="${LOGS}/finish_r_l_rl_${TS}.log"

R_DIR="${R_DIR:-${OUT}/compare_r_edgewood_e1_20260603_153511/version_0}"
L_DIR="${L_DIR:-${OUT}/compare_l_edgewood_e1_20260603_151744/version_0}"
RL_NAME="${RL_NAME:-compare_rl_smoke_e1}"
REPORT="${REPORT:-${OUT}/r_l_rl_compare_${TS}.json}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate grt
export PYTHONPATH="${MODELS}/format/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

exec > >(tee -a "${LOG}") 2>&1
echo "=== finish_r_l_rl_compare started $(date -Is) ==="

run_eval() {
  local model_dir="$1"
  echo "=== evaluate ${model_dir} ==="
  if [[ ! -d "${model_dir}/checkpoints" ]]; then
    echo "WARN: missing checkpoints in ${model_dir}"
    return 1
  fi
  cd "${MODELS}"
  python3 evaluate.py -m "${model_dir}" -p "${DATA}" -t eval/edgewood -b 8
}

wait_rl_train() {
  local exp_dir="${OUT}/${RL_NAME}"
  echo "=== waiting for RL train: ${exp_dir} ==="
  for i in $(seq 1 360); do
    if [[ -f "${exp_dir}/version_0/meta.json" ]] \
      && ls "${exp_dir}/version_0/checkpoints"/*.ckpt >/dev/null 2>&1; then
      echo "RL train ready after poll ${i}"
      echo "${exp_dir}/version_0"
      return 0
    fi
    if pgrep -af "train.py.*${RL_NAME}" >/dev/null 2>&1; then
      echo "poll ${i}: RL training still running..."
    else
      echo "poll ${i}: no RL train process; checking artifacts..."
      if [[ -d "${exp_dir}/version_0" ]]; then
        ls -la "${exp_dir}/version_0" || true
        ls -la "${exp_dir}/version_0/checkpoints" 2>/dev/null || true
      fi
    fi
    sleep 30
  done
  echo "ERROR: RL train wait timeout"
  return 1
}

run_eval "${R_DIR}" || true
run_eval "${L_DIR}" || true

RL_DIR="$(wait_rl_train)" || RL_DIR=""
if [[ -n "${RL_DIR}" ]]; then
  run_eval "${RL_DIR}" || true
else
  echo "SKIP RL eval (train not ready)"
fi

export OUT R_DIR L_DIR RL_DIR REPORT
python3 - <<'PY'
import json
import os
from pathlib import Path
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

def try_metrics(model_dir):
    if not model_dir:
        return None
    npz = Path(model_dir) / "eval" / "bike" / "edgewood.back.npz"
    if not npz.exists():
        return {"status": "eval_missing", "model_dir": model_dir}
    return {"model_dir": model_dir, "metrics": metrics_from_npz(str(npz))}

report = {
    "runs": {
        "R": try_metrics(os.environ.get("R_DIR", "")),
        "L": try_metrics(os.environ.get("L_DIR", "")),
        "RL": try_metrics(os.environ.get("RL_DIR", "")),
    },
}
r_m = report["runs"]["R"]
l_m = report["runs"]["L"]
rl_m = report["runs"]["RL"]
if (
    r_m and l_m and rl_m
    and "metrics" in r_m and "metrics" in l_m and "metrics" in rl_m
):
    report["comparison"] = {
        "RL_minus_R_miou": rl_m["metrics"]["miou"] - r_m["metrics"]["miou"],
        "RL_minus_L_miou": rl_m["metrics"]["miou"] - l_m["metrics"]["miou"],
        "RL_minus_R_acc": rl_m["metrics"]["acc"] - r_m["metrics"]["acc"],
        "RL_minus_L_acc": rl_m["metrics"]["acc"] - l_m["metrics"]["acc"],
    }

out = os.environ["REPORT"]
with open(out, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
print(out)
PY

echo "=== done $(date -Is) ==="
echo "LOG=${LOG}"
echo "REPORT=${REPORT}"
