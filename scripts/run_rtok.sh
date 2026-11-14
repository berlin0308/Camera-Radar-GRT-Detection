#!/bin/bash
# R-tok and its controls (docs/designs/r-tok.md; budgeted package <= 6 GPU-h, Po-Lin 2026-11-09): per fold fifth, central, ptbreeze the
# three heads rtok, rlogits, rmap on the frozen det-gt-v1-dev labels, then the score. Waits for the label freeze and for an idle GPU
# (never preempts another job; no OpenPCDet op here, so any GPU). Resumable: a head with a selection.json is not retrained.
# RTOK_GPUS (comma list, default all) limits the GPUs it may take, so every head of a seed trains on one GPU type (rule 15).
# Each GPU step is booked on the R-tok ledger line (results/det_v1/rtok/ledger.tsv, wall time x 1 GPU, failed steps included);
# a step does not start if the booked total plus RTOK_MARGIN_H passes RTOK_STOP_H (scripts/lib/rtok_ledger.sh).
#   tmux new -d -s rtok_s0 "bash scripts/run_rtok.sh 0 >> data_s4/logs/det_v1/rtok_s0.log 2>&1"
#   tmux new -d -s rtok_s1 "RTOK_GPUS=1 bash scripts/run_rtok.sh 1 >> data_s4/logs/det_v1/rtok_s1.log 2>&1"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
SEED=${1:?usage: run_rtok.sh <seed>}
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
require_dir "$IQ1M_DATA"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
FREEZE=$IQ1M_DATA/labels/det_gt/det-gt-v1-dev/MANIFEST.json
while [ ! -f "$FREEZE" ]; do say "waiting for the det-gt-v1-dev freeze"; sleep "${RTOK_POLL_S:-600}"; done
LEDGER_TAG=s$SEED
source "$(dirname "${BASH_SOURCE[0]}")/lib/rtok_ledger.sh"
RTOK_GPUS=${RTOK_GPUS:-}; RTOK_GPUS=${RTOK_GPUS// /}
[ -z "$RTOK_GPUS" ] || check_gpus_present "$RTOK_GPUS"
pick_free() {  # an idle GPU among RTOK_GPUS: under 500 MB used and under 5 % busy
    local g=
    while [ -z "$g" ]; do
        g=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v ok="${RTOK_GPUS:-}" '
            BEGIN { n = split(ok, a, ","); for (i = 1; i <= n; i++) allow[a[i]] = 1 }
            (ok == "" || ($1 in allow)) && $2 < 500 && $3 < 5 {print $1; exit}') || g=
        [ -n "$g" ] || { say "no idle GPU, waiting" >&2; sleep "${RTOK_POLL_S:-600}"; }
    done
    echo "$g"
}
for fold in fifth central ptbreeze; do
    for kind in rtok rlogits rmap; do
        if [ -f "$IQ1M_DATA/results/det_v1/rtok/rtok_${kind}_${fold}_s${SEED}/selection.json" ]; then say "$kind $fold trained before"; continue; fi
        check_budget; G=$(pick_free)
        say "train $kind $fold on GPU $G"
        CUDA_VISIBLE_DEVICES=$G gpu_step "train_${kind}_${fold}" nice -n 10 $PY detect/rtok.py train --kind "$kind" --fold "$fold" --seed "$SEED" --labels frozen --device cuda:0 --workers 6 </dev/null
    done
    check_budget; G=$(pick_free)
    say "score $fold on GPU $G"
    CUDA_VISIBLE_DEVICES=$G gpu_step "score_${fold}" $PY detect/rtok.py score --fold "$fold" --seed "$SEED" --labels frozen --device cuda:0 </dev/null
done
$PY eval/rtok_report.py --seed "$SEED" </dev/null
say "RTOK SEED $SEED DONE"
