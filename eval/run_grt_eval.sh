#!/usr/bin/env bash
# Run GRT's official evaluate.py for a released checkpoint on I/Q-1M traces.
# Output: data/results/grt_eval/<ckpt>/<trace>/metrics.npz (same format as the authors'
# data/iq1m-checkpoints/<ckpt>/small/eval/<trace>/metrics.npz, for frame-by-frame comparison).
#
# Usage: eval/run_grt_eval.sh <ckpt: base|occ2d> <gpu> <timeout_min> <trace> [trace ...]
#   e.g. eval/run_grt_eval.sh base 1 60 outdoor/fifth
# Env: WAIT_SESSION=<tmux session> waits for that session (e.g. a download) to end first.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/lib/paths.sh"

CKPT="$1"; GPU="$2"; TIMEOUT_MIN="$3"; shift 3
ROOT=$CAPSTONE_ROOT
OUT="$ROOT/data/results/grt_eval/$CKPT"
LOG="$ROOT/data/logs/eval_${CKPT}_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$OUT" "$ROOT/data/logs"

ts() { date '+%Y-%m-%d %H:%M:%S'; }
if [ -n "${WAIT_SESSION:-}" ]; then
    while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
        echo "[$(ts)] waiting for tmux session $WAIT_SESSION" | tee -a "$LOG"; sleep 300
    done
fi

echo "[$(ts)] eval $CKPT on $* (GPU $GPU, timeout ${TIMEOUT_MIN}m) commit $(git -C "$REPO" rev-parse --short HEAD)" | tee -a "$LOG"
cd "$REPO/GRT/nrdk/grt"
CUDA_VISIBLE_DEVICES="$GPU" timeout "${TIMEOUT_MIN}m" \
    "$ROOT/envs/grt/bin/python" evaluate.py "$ROOT/data/iq1m-checkpoints/$CKPT/small" \
    --output "$OUT" --data-root "$ROOT/data/iq1m" --traces "$@" \
    --device cuda:0 --batch 32 --workers 16 2>&1 | tee -a "$LOG"
echo "[$(ts)] exit ${PIPESTATUS[0]} (124 = hit timeout)" | tee -a "$LOG"
