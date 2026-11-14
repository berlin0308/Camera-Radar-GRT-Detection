#!/bin/bash
# R-tok and its controls (docs/designs/r-tok.md; budgeted package <= 6 GPU-h, Po-Lin 2026-11-09): per fold fifth, central, ptbreeze the
# three heads rtok, rlogits, rmap on the frozen det-gt-v1-dev labels, then the score. Waits for the label freeze and for an idle GPU
# (never preempts another job; no OpenPCDet op here, so any GPU). Resumable: a head with a selection.json is not retrained.
# RTOK_GPUS (comma list, default all) limits the GPUs it may take, so every head of a seed trains on one GPU type (rule 15).
# Each GPU step is booked on the R-tok ledger line (results/det_v1/rtok/ledger.tsv, wall time x 1 GPU, failed steps included);
# a step does not start if the booked total plus RTOK_MARGIN_H passes RTOK_STOP_H (Po-Lin 11/14: seed 1 approved, stop at 8 GPU-h).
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
LEDGER=$IQ1M_DATA/results/det_v1/rtok/ledger.tsv
booked_h() { if [ -f "$LEDGER" ]; then awk -F'\t' '{s += $4} END {printf "%.2f", s / 3600}' "$LEDGER"; else echo 0; fi; }
check_budget() {  # stop before a step that could carry the line past the stop; soft: the margin must exceed the longest step (R-map ~0.65 h)
    local h; h=$(booked_h)
    if awk -v h="$h" -v m="${RTOK_MARGIN_H:-0.7}" -v s="${RTOK_STOP_H:-8}" 'BEGIN {exit !(h + m > s)}'; then
        say "STOP: R-tok ledger $h GPU-h + margin ${RTOK_MARGIN_H:-0.7} passes the stop ${RTOK_STOP_H:-8} GPU-h"; exit 1
    fi
}
book() {  # <stage> <seconds>
    mkdir -p "$(dirname "$LEDGER")"
    printf '%s\t%s\t%s\t%s\t%s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "s$SEED" "$1" "$2" "$(hostname)" >> "$LEDGER"
    say "GPU_SECONDS $1 $2 (R-tok ledger $(booked_h) GPU-h)"
}
gpu_step() {  # <stage> <command...>: run, book its wall time whether it passed or failed, keep its exit status
    local stage=$1 t=$(date +%s) rc=0; shift
    "$@" || rc=$?
    book "$stage" $(( $(date +%s) - t ))
    return $rc
}
RTOK_GPUS=${RTOK_GPUS:-}; RTOK_GPUS=${RTOK_GPUS// /}
if [ -n "$RTOK_GPUS" ]; then  # every listed GPU must exist, or pick_free would wait forever
    present=$(nvidia-smi --query-gpu=index --format=csv,noheader | cut -d, -f1)
    for g in ${RTOK_GPUS//,/ }; do grep -qx "$g" <<<"$present" || { say "RTOK_GPUS names GPU $g, which is not present" >&2; exit 1; }; done
fi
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
