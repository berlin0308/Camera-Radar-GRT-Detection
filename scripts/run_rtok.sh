#!/bin/bash
# R-tok and its controls (docs/designs/r-tok.md; budgeted package <= 6 GPU-h, Po-Lin 2026-11-09): per fold fifth, central, ptbreeze the
# three heads rtok, rlogits, rmap on the frozen det-gt-v1-dev labels, then the score. Waits for the label freeze and for an idle GPU
# (never preempts another job; no OpenPCDet op here, so any GPU). Resumable: a head with a selection.json is not retrained.
#   tmux new -d -s rtok_s0 "bash scripts/run_rtok.sh 0 >> data_s4/logs/det_v1/rtok_s0.log 2>&1"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
SEED=${1:?usage: run_rtok.sh <seed>}
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
require_dir "$IQ1M_DATA"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
FREEZE=$IQ1M_DATA/labels/det_gt/det-gt-v1-dev/MANIFEST.json
while [ ! -f "$FREEZE" ]; do say "waiting for the det-gt-v1-dev freeze"; sleep "${RTOK_POLL_S:-600}"; done
pick_free() {  # an idle GPU: under 500 MB used and under 5 % busy
    local g=
    while [ -z "$g" ]; do
        g=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$2 < 500 && $3 < 5 {print $1; exit}') || g=
        [ -n "$g" ] || { say "no idle GPU, waiting" >&2; sleep "${RTOK_POLL_S:-600}"; }
    done
    echo "$g"
}
for fold in fifth central ptbreeze; do
    for kind in rtok rlogits rmap; do
        if [ -f "$IQ1M_DATA/results/det_v1/rtok/rtok_${kind}_${fold}_s${SEED}/selection.json" ]; then say "$kind $fold trained before"; continue; fi
        G=$(pick_free); T=$(date +%s)
        say "train $kind $fold on GPU $G"
        CUDA_VISIBLE_DEVICES=$G nice -n 10 $PY detect/rtok.py train --kind "$kind" --fold "$fold" --seed "$SEED" --labels frozen --device cuda:0 --workers 6 </dev/null
        say "GPU_SECONDS train_${kind}_${fold} $(( $(date +%s) - T ))"
    done
    G=$(pick_free); T=$(date +%s)
    CUDA_VISIBLE_DEVICES=$G $PY detect/rtok.py score --fold "$fold" --seed "$SEED" --labels frozen --device cuda:0 </dev/null
    say "GPU_SECONDS score_${fold} $(( $(date +%s) - T ))"
done
$PY eval/rtok_report.py --seed "$SEED" </dev/null
say "RTOK SEED $SEED DONE"
