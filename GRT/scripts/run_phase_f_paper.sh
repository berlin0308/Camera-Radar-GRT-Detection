#!/usr/bin/env bash
# Phase F orchestrator: F0 calib → F1 radar gate → (optional) F2 fusion.
#
# Usage:
#   nohup bash GRT/scripts/run_phase_f_paper.sh > GRT/experiments/logs/phase_f_paper_nohup.log 2>&1 &
#   GPU=0 SKIP_F2=1 bash GRT/scripts/run_phase_f_paper.sh   # F0+F1 only

set -euo pipefail

GRT_ROOT="/home/nas/polin/cmu-berlin/MSCV-Capstone/GRT"
SCRIPTS="${GRT_ROOT}/scripts"
LOGS="${GRT_ROOT}/experiments/logs"
TS="$(date +%Y%m%d_%H%M%S)"
NOHUP_LOG="${LOGS}/phase_f_paper_${TS}.log"

GPU="${GPU:-0}"
SKIP_F2="${SKIP_F2:-0}"

mkdir -p "${LOGS}"
exec > >(tee -a "${NOHUP_LOG}") 2>&1

echo "=== Phase F paper protocol ${TS} GPU=${GPU} ==="
echo "Orchestrator log: ${NOHUP_LOG}"

echo "=== F0 ==="
F0_OUT="$(bash "${SCRIPTS}/run_f0_paper_calib.sh")"
F0_REPORT="$(echo "${F0_OUT}" | grep '^REPORT=' | cut -d= -f2-)"
echo "F0_REPORT=${F0_REPORT}"

echo "=== F1 ==="
F0_REPORT="${F0_REPORT}" GPU="${GPU}" bash "${SCRIPTS}/run_f1_paper_radar_gate.sh"
F1_RC=$?
if [[ "${F1_RC}" -ne 0 ]]; then
  echo "F1 gate failed (exit=${F1_RC}); skipping F2."
  exit "${F1_RC}"
fi

if [[ "${SKIP_F2}" == "1" ]]; then
  echo "SKIP_F2=1; done after F1."
  exit 0
fi

echo "=== F2 (fusion gate) ==="
GPU="${GPU}" bash "${SCRIPTS}/run_f2_paper_fusion_gate.sh"
