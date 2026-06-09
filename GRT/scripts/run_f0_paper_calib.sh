#!/usr/bin/env bash
# F0: Calibration from official semseg checkpoint metrics on eval/bike.
#
# Usage:
#   bash GRT/scripts/run_f0_paper_calib.sh

set -euo pipefail

GRT_ROOT="/home/nas/polin/cmu-berlin/MSCV-Capstone/GRT"
OUT="${GRT_ROOT}/experiments/results"
LOGS="${GRT_ROOT}/experiments/logs"
mkdir -p "${LOGS}"

TS="$(date +%Y%m%d_%H%M%S)"
REPORT="${OUT}/f0_paper_calib_bike_${TS}.json"
LOG="${LOGS}/f0_paper_calib_${TS}.log"
SEMSEG_CKPT="${GRT_ROOT}/experiments/results/history/t4x1_semseg_small"

{
  echo "[$(date)] F0 paper calibration start"
  python3 - <<PY
import json, os, numpy as np
from pathlib import Path

semseg = Path("${SEMSEG_CKPT}") / "eval" / "bike"
traces = [
    "edgewood.back", "edgewood.out",
    "ptbreeze.back", "ptbreeze.out",
]
per_trace = {}
mious, accs, losses = [], [], []
for trace in traces:
    p = semseg / trace / "metrics.npz"
    if not p.is_file():
        raise FileNotFoundError(p)
    d = np.load(p)
    row = {
        "miou": float(np.mean(d["semseg/miou"])),
        "acc": float(np.mean(d["semseg/acc"])),
        "top2": float(np.mean(d["semseg/top2"])),
        "loss": float(np.mean(d["loss"])),
        "bce": float(np.mean(d["semseg/bce"])),
        "frames": int(d["semseg/miou"].shape[0]),
    }
    per_trace[trace] = row
    mious.append(row["miou"])
    accs.append(row["acc"])
    losses.append(row["loss"])

report = {
    "protocol": "paper_p90_finetune",
    "phase": "F0_calib",
    "source": str(semseg),
    "checkpoint_alias": "history/t4x1_semseg_small",
    "eval_traces": traces,
    "per_trace": per_trace,
    "pooled": {
        "miou": float(np.mean(mious)),
        "acc": float(np.mean(accs)),
        "loss": float(np.mean(losses)),
    },
    "paper_table10_bike_miou_ref": 0.69,
    "gate_note": "F1 R_GRT target >= pooled.miou - 0.05 and >= 0.58",
}
out = Path("${REPORT}")
with open(out, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
    f.write("\n")
print(out)
print(json.dumps(report["pooled"], indent=2))
PY
  echo "[$(date)] F0 DONE ${REPORT}"
} 2>&1 | tee "${LOG}"

echo "REPORT=${REPORT}"
echo "LOG=${LOG}"
