#!/usr/bin/env bash
set -euo pipefail

GRT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${GRT_ROOT}/models/grt"
DATA="${GRT_ROOT}/data/iq1m"
OUT="${GRT_ROOT}/experiments/results"

TS="$(date +%Y%m%d_%H%M%S)"
NAME="${NAME:-grt_small_seg_edgewood_a1_relaxed_${TS}}"
EPOCHS="${EPOCHS:-20}"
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
  -c grt/grt grt/small data/edgewood obj/segment "${SPLIT_CFG}" \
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

BASELINE_METRICS="${OUT}/history/t4x1_semseg_small/eval/bike/edgewood.back/metrics.npz"
export A1_NAME="${NAME}"
export A1_MODEL_DIR="${MODEL_DIR}"
export A1_BASELINE="${BASELINE_METRICS}"

python3 - <<'PY'
import json
import os
import numpy as np

model_dir = os.environ["A1_MODEL_DIR"]
baseline_path = os.environ["A1_BASELINE"]
metrics_path = os.path.join(model_dir, "eval/bike/edgewood.back.npz")

m = np.load(metrics_path)
cur = {
    "miou": float(np.mean(m["seg_miou"])),
    "acc": float(np.mean(m["seg_acc"])),
    "top2": float(np.mean(m["seg_top2"])),
    "loss": float(np.mean(m["seg_loss"])),
    "frames": int(m["seg_miou"].shape[0]),
}

criteria = {
    "min_miou": 0.5,
    "min_acc": 0.65,
    "min_top2": 0.85,
    "max_loss": 1.0,
    "min_frames": 200,
    "baseline_miou_max_drop": 0.20,
}

baseline = {}
miou_gap = None
failures = []
if os.path.exists(baseline_path):
    b = np.load(baseline_path)
    baseline["miou"] = float(np.mean(b["seg_miou"]))
    miou_gap = cur["miou"] - baseline["miou"]
    baseline["miou_gap"] = float(miou_gap)
else:
    baseline["warning"] = f"baseline not found: {baseline_path}"

if cur["miou"] < criteria["min_miou"]:
    failures.append(f"miou={cur['miou']:.4f} < min_miou={criteria['min_miou']:.4f}")
if cur["acc"] < criteria["min_acc"]:
    failures.append(f"acc={cur['acc']:.4f} < min_acc={criteria['min_acc']:.4f}")
if cur["top2"] < criteria["min_top2"]:
    failures.append(f"top2={cur['top2']:.4f} < min_top2={criteria['min_top2']:.4f}")
if cur["loss"] > criteria["max_loss"]:
    failures.append(f"loss={cur['loss']:.4f} > max_loss={criteria['max_loss']:.4f}")
if cur["frames"] < criteria["min_frames"]:
    failures.append(f"frames={cur['frames']} < min_frames={criteria['min_frames']}")
if miou_gap is not None and miou_gap < -criteria["baseline_miou_max_drop"]:
    failures.append(
        "relative mIoU drop too large: "
        f"{miou_gap:.4f} < {-criteria['baseline_miou_max_drop']:.4f}"
    )

result = "pass" if not failures else "fail"
out = {
    "result": result,
    "criteria": criteria,
    "current": cur,
    "baseline": baseline,
    "failures": failures,
    "metrics_file": metrics_path,
}
out_path = os.path.join(model_dir, "seg_success_relaxed.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

print(f"RELAXED_CHECK_WRITTEN {out_path} result={result}")
PY

echo "A1_RELAXED_DONE name=${NAME} model_dir=${MODEL_DIR}"
