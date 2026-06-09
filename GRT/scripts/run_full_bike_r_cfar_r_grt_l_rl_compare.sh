#!/usr/bin/env bash
# Full-bike R_CFAR / R_GRT / L / R+L comparison (10 epochs, seed 3407).
# Phase 1: ensure CA-CFAR masks on all 20 bike traces.
# Phase 2: train four runs (parallel when GPUs free), eval on eval/bike, write report.
set -euo pipefail

GRT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${GRT_ROOT}/models/grt"
DATA="${GRT_ROOT}/data/iq1m"
DATA_ROOT="${DATA}"
OUT="${GRT_ROOT}/experiments/results"
LOG_DIR="${GRT_ROOT}/experiments/logs"
TOOLS="${GRT_ROOT}/tools"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
EPOCHS="${EPOCHS:-10}"
SEED="${SEED:-3407}"
SPLIT_CFG="${SPLIT_CFG:-splits/p50}"
LIDAR_CFG="${LIDAR_CFG:-grt/lidar_range_only}"
BASE_MODEL="${BASE_MODEL:-${OUT}/history/t4x1_semseg_small}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-}"
REPORT="${REPORT:-${OUT}/bike_full_r_cfar_r_grt_l_rl_compare_e10_${TS}.json}"
MASTER_LOG="${MASTER_LOG:-${LOG_DIR}/bike_full_orchestrator_${TS}.log}"

# Prefer GPUs 0, 2, 3 (GPU 1 often occupied on this host).
PARALLEL_GPUS=(${PARALLEL_GPUS:-0 2 3})

mkdir -p "${LOG_DIR}"

exec > >(tee -a "${MASTER_LOG}") 2>&1
echo "=== bike full orchestrator start ${TS} ==="
echo "Master log: ${MASTER_LOG}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate grt
export PYTHONPATH="${MODELS}/format/src:${PYTHONPATH:-}"

if [[ -z "${BASE_CHECKPOINT}" && -d "${BASE_MODEL}/checkpoints" ]]; then
  BASE_CHECKPOINT="$(ls -1 "${BASE_MODEL}/checkpoints"/epoch=*-step=*.ckpt | sort -V | tail -1 | xargs basename)"
fi
echo "Base model: ${BASE_MODEL}/${BASE_CHECKPOINT}"

BIKE_TRACES=(
  bloomfield.back bloomfield.out
  downtown.back downtown.out
  edgewood.back edgewood.out
  greenfield.back greenfield.out
  highland.back highland.out
  highland2.back highland2.out
  lawrenceville.back lawrenceville.out
  point.back point.out
  ptbreeze.back ptbreeze.out
  sqhill.back sqhill.out
)

wait_for_cfar_jobs() {
  echo "Waiting for in-flight generate_cfar_masks.py jobs..."
  while pgrep -f "generate_cfar_masks.py" >/dev/null 2>&1; do
    sleep 30
  done
}

generate_all_cfar() {
  echo "=== Phase 1: CA-CFAR masks for ${#BIKE_TRACES[@]} bike traces ==="
  wait_for_cfar_jobs
  local missing=()
  for t in "${BIKE_TRACES[@]}"; do
    cfar_path="${DATA_ROOT}/bike/${t}/_radar/cfar"
    if [[ ! -s "${cfar_path}" ]]; then
      missing+=("bike/${t}")
    fi
  done
  if [[ ${#missing[@]} -eq 0 ]]; then
    echo "All CFAR channels present."
    return 0
  fi
  echo "Generating CFAR for ${#missing[@]} traces..."
  # Batch remaining traces; script writes cfar_mask_reports.json.
  python3 "${TOOLS}/generate_cfar_masks.py" \
    --data-root "${DATA_ROOT}" \
    --traces "${missing[@]}"
}

verify_cfar() {
  echo "=== CFAR smoke verify (edgewood.back) ==="
  python3 "${TOOLS}/verify_cfar_input.py" \
    --data-root "${DATA_ROOT}" \
    --trace bike/edgewood.back \
    --frames 5
}

prepare_all_traces() {
  echo "=== prepare_trace for ${#BIKE_TRACES[@]} traces ==="
  for t in "${BIKE_TRACES[@]}"; do
    trace_dir="${DATA}/bike/${t}"
    python3 "${TOOLS}/ensure_camera_segment_meta.py" "${trace_dir}" || true
    python3 "${TOOLS}/prepare_trace.py" "${trace_dir}"
  done
}

run_train() {
  local gpu="$1"
  local name="$2"
  shift 2
  local log="${LOG_DIR}/${name}.log"
  echo "Launch train ${name} on GPU ${gpu} -> ${log}"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    cd "${MODELS}"
    python3 train.py "$@" \
      -p "${DATA}" -o "${OUT}" -n "${name}" \
      --epochs "${EPOCHS}" --seed "${SEED}" \
      --metric seg_loss/val --patience 5 --val_interval 0.5 --log_interval 50 \
      --num_checkpoints 1 \
      --base_model "${BASE_MODEL}" --base_checkpoint "${BASE_CHECKPOINT}"
  ) >> "${log}" 2>&1
  echo "Done train ${name}"
}

run_eval() {
  local model_dir="$1"
  local log="${LOG_DIR}/eval_$(basename "${model_dir}").log"
  echo "Eval ${model_dir} -> ${log}"
  (
    cd "${MODELS}"
    python3 evaluate.py -m "${model_dir}" -p "${DATA}" -t eval/bike -b 8
  ) >> "${log}" 2>&1
}

latest_version_dir() {
  local name="$1"
  ls -1d "${OUT}/${name}"/version_* | sort | tail -1
}

launch_parallel_trains() {
  echo "=== Phase 2: four-way training (${EPOCHS} epochs) ==="
  local ts="${TS}"
  local r_cfar_name="compare_r_cfar_bike_full_e${EPOCHS}_${ts}"
  local r_grt_name="compare_r_grt_bike_full_e${EPOCHS}_${ts}"
  local l_name="compare_l_bike_full_e${EPOCHS}_${ts}"
  local rl_name="compare_rl_fusion_bike_full_e${EPOCHS}_${ts}"

  # Wave 1: three jobs on free GPUs.
  run_train "${PARALLEL_GPUS[0]}" "${r_cfar_name}" \
    -c grt/grt repr/cfar grt/small data/bike obj/segment "${SPLIT_CFG}" \
    --load_full_decoder --skip_encoder_load &
  local p1=$!
  run_train "${PARALLEL_GPUS[1]}" "${r_grt_name}" \
    -c grt/grt grt/small data/bike obj/segment "${SPLIT_CFG}" \
    --load_full_decoder --freeze &
  local p2=$!
  run_train "${PARALLEL_GPUS[2]}" "${l_name}" \
    -c "${LIDAR_CFG}" grt/small data/bike obj/segment "${SPLIT_CFG}" \
    --load_full_decoder --skip_encoder_load &
  local p3=$!
  wait "${p1}" "${p2}" "${p3}"

  # Wave 2: fusion on first GPU.
  run_train "${PARALLEL_GPUS[0]}" "${rl_name}" \
    -c grt/fusion_rl grt/small data/bike obj/segment "${SPLIT_CFG}" \
    --load_full_decoder --freeze
}

write_report() {
  echo "=== Phase 3: eval + report ==="
  local ts="${TS}"
  local r_cfar_dir l_dir r_grt_dir rl_dir
  r_cfar_dir="$(latest_version_dir "compare_r_cfar_bike_full_e${EPOCHS}_${ts}")"
  r_grt_dir="$(latest_version_dir "compare_r_grt_bike_full_e${EPOCHS}_${ts}")"
  l_dir="$(latest_version_dir "compare_l_bike_full_e${EPOCHS}_${ts}")"
  rl_dir="$(latest_version_dir "compare_rl_fusion_bike_full_e${EPOCHS}_${ts}")"

  run_eval "${r_cfar_dir}"
  run_eval "${r_grt_dir}"
  run_eval "${l_dir}"
  run_eval "${rl_dir}"

  export OUT REPORT EPOCHS SPLIT_CFG SEED BASE_MODEL BASE_CHECKPOINT TS
  export R_CFAR_DIR="${r_cfar_dir}" R_GRT_DIR="${r_grt_dir}" L_DIR="${l_dir}" RL_DIR="${rl_dir}"
  python3 - <<'PY'
import json
import os
from pathlib import Path

import numpy as np
import yaml

models = Path(os.environ["OUT"]).parents[1] / "models" / "grt"
eval_cfg = yaml.safe_load(
    open(models / "config" / "eval" / "bike.yaml", encoding="utf-8"))
# Expand !expand manually: traces listed under bike key in yaml source.
traces = [
    "bike/edgewood.back", "bike/edgewood.out",
    "bike/ptbreeze.back", "bike/ptbreeze.out",
]


def metrics_from_eval_dir(model_dir: str) -> dict:
    parts = {"frames": 0, "miou": [], "acc": [], "top2": [], "loss": []}
    for trace in traces:
        npz_path = os.path.join(model_dir, "eval", trace + ".npz")
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(npz_path)
        d = np.load(npz_path)
        n = int(d["seg_miou"].shape[0])
        parts["frames"] += n
        parts["miou"].extend(d["seg_miou"].tolist())
        parts["acc"].extend(d["seg_acc"].tolist())
        parts["top2"].extend(d["seg_top2"].tolist())
        parts["loss"].extend(d["seg_loss"].tolist())
    return {
        "frames": parts["frames"],
        "miou": float(np.mean(parts["miou"])),
        "acc": float(np.mean(parts["acc"])),
        "top2": float(np.mean(parts["top2"])),
        "loss": float(np.mean(parts["loss"])),
    }


def read_meta(model_dir: str) -> dict:
    meta_path = os.path.join(model_dir, "meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


rows = {
    "R_CFAR": metrics_from_eval_dir(os.environ["R_CFAR_DIR"]),
    "R_GRT": metrics_from_eval_dir(os.environ["R_GRT_DIR"]),
    "L": metrics_from_eval_dir(os.environ["L_DIR"]),
    "R+L": metrics_from_eval_dir(os.environ["RL_DIR"]),
}

report = {
    "setup": {
        "train_trace_config": "data/bike (16 traces)",
        "eval_trace_config": "eval/bike (4 traces)",
        "bike_trace_total": 20,
        "epochs": int(os.environ["EPOCHS"]),
        "split_cfg": os.environ["SPLIT_CFG"],
        "seed": int(os.environ["SEED"]),
        "pretrained_head": os.environ["BASE_MODEL"],
        "base_checkpoint": os.environ["BASE_CHECKPOINT"],
        "timestamp": os.environ["TS"],
        "init_strategy": {
            "R_CFAR": "--load_full_decoder --skip_encoder_load (repr/cfar CA-CFAR mask)",
            "R_GRT": "--load_full_decoder --freeze (pretrained radar encoder)",
            "L": "--load_full_decoder --skip_encoder_load (lidar scratch)",
            "R+L": "--load_full_decoder --freeze (radar frozen pretrained, lidar scratch)",
        },
    },
    "runs": {
        "R_CFAR": {
            "model_dir": os.environ["R_CFAR_DIR"],
            "train_duration_s": read_meta(os.environ["R_CFAR_DIR"]).get("duration"),
            "metrics": rows["R_CFAR"],
        },
        "R_GRT": {
            "model_dir": os.environ["R_GRT_DIR"],
            "train_duration_s": read_meta(os.environ["R_GRT_DIR"]).get("duration"),
            "metrics": rows["R_GRT"],
        },
        "L": {
            "model_dir": os.environ["L_DIR"],
            "train_duration_s": read_meta(os.environ["L_DIR"]).get("duration"),
            "metrics": rows["L"],
        },
        "R+L": {
            "model_dir": os.environ["RL_DIR"],
            "train_duration_s": read_meta(os.environ["RL_DIR"]).get("duration"),
            "metrics": rows["R+L"],
        },
    },
    "comparison": {
        "R+L_minus_R_CFAR_miou": rows["R+L"]["miou"] - rows["R_CFAR"]["miou"],
        "R+L_minus_R_GRT_miou": rows["R+L"]["miou"] - rows["R_GRT"]["miou"],
        "R+L_minus_L_miou": rows["R+L"]["miou"] - rows["L"]["miou"],
        "R+L_minus_R_CFAR_acc": rows["R+L"]["acc"] - rows["R_CFAR"]["acc"],
        "R+L_minus_R_GRT_acc": rows["R+L"]["acc"] - rows["R_GRT"]["acc"],
        "R+L_minus_L_acc": rows["R+L"]["acc"] - rows["L"]["acc"],
    },
}

out_path = os.environ["REPORT"]
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
print(out_path)
PY
  echo "Report written: ${REPORT}"
}

generate_all_cfar
verify_cfar
prepare_all_traces
launch_parallel_trains
write_report
echo "=== bike full orchestrator complete ${TS} ==="
