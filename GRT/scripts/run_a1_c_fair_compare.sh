#!/usr/bin/env bash
set -euo pipefail

GRT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${GRT_ROOT}/models/grt"
DATA="${GRT_ROOT}/data/iq1m"
OUT="${GRT_ROOT}/experiments/results"
LOGS="${GRT_ROOT}/experiments/logs"

TS="$(date +%Y%m%d_%H%M%S)"
EPOCHS="${EPOCHS:-1}"
SPLIT_CFG="${SPLIT_CFG:-splits/p50}"
BASE_MODEL="${BASE_MODEL:-${OUT}/history/t4x1_semseg_small}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-}"
A1_NAME="${A1_NAME:-fair_a1_edgewood_e${EPOCHS}_${TS}}"
C_NAME="${C_NAME:-fair_c_lidar_edgewood_e${EPOCHS}_${TS}}"
REPORT="${REPORT:-${OUT}/fair_compare_${TS}.json}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate grt
export PYTHONPATH="${MODELS}/format/src:${PYTHONPATH:-}"

TRACE_DIR="${DATA}/bike/edgewood.back"
python3 "${GRT_ROOT}/tools/ensure_camera_segment_meta.py" "${TRACE_DIR}"
python3 "${GRT_ROOT}/tools/prepare_trace.py" "${TRACE_DIR}"

cd "${MODELS}"
if [[ -z "${BASE_CHECKPOINT}" ]]; then
  BASE_CHECKPOINT="$(ls -1 "${BASE_MODEL}/checkpoints"/epoch=*-step=*.ckpt | sort -V | tail -1 | xargs basename)"
fi

echo "=== [A1] radar segmentation fair run ==="
python3 train.py \
  -c grt/grt grt/small data/edgewood obj/segment "${SPLIT_CFG}" \
  -p "${DATA}" -o "${OUT}" -n "${A1_NAME}" \
  --epochs "${EPOCHS}" --metric seg_loss/val --patience 5 --val_interval 0.5 --log_interval 50 \
  --base_model "${BASE_MODEL}" --base_checkpoint "${BASE_CHECKPOINT}" \
  --load_full_decoder --skip_encoder_load

A1_VERSION="$(ls -1d "${OUT}/${A1_NAME}"/version_* | sort | tail -1 | xargs basename)"
A1_MODEL_DIR="${OUT}/${A1_NAME}/${A1_VERSION}"
python3 evaluate.py -m "${A1_MODEL_DIR}" -p "${DATA}" -t eval/edgewood -r -b 8

echo "=== [C] lidar segmentation fair run ==="
python3 train.py \
  -c grt/lidar grt/small data/edgewood obj/segment "${SPLIT_CFG}" \
  -p "${DATA}" -o "${OUT}" -n "${C_NAME}" \
  --epochs "${EPOCHS}" --metric seg_loss/val --patience 5 --val_interval 0.5 --log_interval 50 \
  --base_model "${BASE_MODEL}" --base_checkpoint "${BASE_CHECKPOINT}" \
  --load_full_decoder --skip_encoder_load

C_VERSION="$(ls -1d "${OUT}/${C_NAME}"/version_* | sort | tail -1 | xargs basename)"
C_MODEL_DIR="${OUT}/${C_NAME}/${C_VERSION}"
python3 evaluate.py -m "${C_MODEL_DIR}" -p "${DATA}" -t eval/edgewood -r -b 8

export OUT A1_NAME C_NAME EPOCHS SPLIT_CFG BASE_MODEL REPORT

python3 - <<'PY'
import json
import lzma
import os
import numpy as np

out = os.environ["OUT"]
a1_name = os.environ["A1_NAME"]
c_name = os.environ["C_NAME"]
report = os.environ["REPORT"]

def latest_model_dir(exp_name):
    exp_dir = os.path.join(out, exp_name)
    versions = sorted([d for d in os.listdir(exp_dir) if d.startswith("version_")])
    return os.path.join(exp_dir, versions[-1])

def metrics_from_npz(path):
    d = np.load(path)
    return {
        "frames": int(d["seg_miou"].shape[0]),
        "miou": float(np.mean(d["seg_miou"])),
        "acc": float(np.mean(d["seg_acc"])),
        "top2": float(np.mean(d["seg_top2"])),
        "loss": float(np.mean(d["seg_loss"])),
    }

def metrics_from_lzma(seg_path, gt_path, shape=(160, 160)):
    def load(path):
        with open(path, "rb") as f:
            raw = lzma.decompress(f.read())
        arr = np.frombuffer(raw, dtype=np.uint8)
        n = arr.size // (shape[0] * shape[1])
        return arr[: n * shape[0] * shape[1]].reshape(n, *shape)

    pred = load(seg_path)
    gt = load(gt_path)
    n = min(len(pred), len(gt))
    pred = pred[:n]
    gt = gt[:n]
    classes = sorted(set(np.unique(gt)).union(set(np.unique(pred))))
    ignore = 255 if 255 in classes else None
    mask = (gt != ignore) if ignore is not None else np.ones_like(gt, dtype=bool)
    acc = float((pred[mask] == gt[mask]).mean())

    ious = []
    for c in classes:
        if c == ignore:
            continue
        p = (pred == c) & mask
        g = (gt == c) & mask
        inter = np.logical_and(p, g).sum()
        union = np.logical_or(p, g).sum()
        if union > 0:
            ious.append(inter / union)
    miou = float(np.mean(ious)) if ious else float("nan")
    return {"frames": int(n), "miou": miou, "acc": acc}

a1_dir = latest_model_dir(a1_name)
c_dir = latest_model_dir(c_name)
a1_npz = os.path.join(a1_dir, "eval", "bike", "edgewood.back.npz")
a1_metrics = metrics_from_npz(a1_npz)

c_eval_dir = os.path.join(c_dir, "eval", "bike", "edgewood.back")
c_metrics = metrics_from_lzma(
    os.path.join(c_eval_dir, "seg"),
    os.path.join(c_eval_dir, "seg_gt"),
)

report_obj = {
    "setup": {
        "trace": "bike/edgewood.back",
        "epochs": int(os.environ["EPOCHS"]),
        "split_cfg": os.environ["SPLIT_CFG"],
        "pretrained_head": os.environ["BASE_MODEL"],
        "note": "Both runs load the same decoder head from base_model (--load_full_decoder --skip_encoder_load).",
    },
    "runs": {
        "a1_radar": {"name": a1_name, "model_dir": a1_dir, "metrics": a1_metrics},
        "c_lidar": {"name": c_name, "model_dir": c_dir, "metrics": c_metrics},
    },
    "comparison": {
        "miou_delta_c_minus_a1": c_metrics["miou"] - a1_metrics["miou"],
        "acc_delta_c_minus_a1": c_metrics["acc"] - a1_metrics["acc"],
    },
}

with open(report, "w", encoding="utf-8") as f:
    json.dump(report_obj, f, indent=2)
print(report)
PY

echo "=== Fair compare report ==="
echo "${REPORT}"
