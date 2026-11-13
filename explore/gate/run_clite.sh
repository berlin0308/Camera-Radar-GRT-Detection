#!/usr/bin/env bash
# EXPLORATORY C-lite chain (design section 10), detached in tmux: wait for the Amendment A RA chain to leave GPU 3, train clite_fifth_s0 (25,000 steps, resumable), forward the
# clean validation frames and the 23 test rows, choose cd_min, score the records. Every GPU step is checked against and booked on the `explore` ledger line (stop 20 GPU-h).
#   tmux new -d -s clite-chain "bash explore/gate/run_clite.sh > <OUT>/logs/clite_chain.log 2>&1"
# Env: CLITE_GPU (default 3), CLITE_NOWAIT=1 skips the wait (use only on a GPU that is free), CLITE_STEPS (smoke only).
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/lib/paths.sh"
set -uo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID JAXTYPING_DISABLE=1 IQ1M_STRIDE=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 SCOREBOARD_PROFILE=v31
export IQ1M_DATA="${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4}"
GPU="${CLITE_GPU:-3}"
OUT="$IQ1M_DATA/explore/classical-learned"
R="$OUT/clite/v4"
PY=/home/nas/Personal/Andy/envs/grt/bin/python
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
echo "===== $(date '+%m-%d %H:%M') clite chain START (GPU $GPU)"
if [ -z "${CLITE_NOWAIT:-}" ]; then
  free=0
  while [ "$free" -lt 3 ]; do
    if tmux has-session -t v4_ra_chain 2>/dev/null; then free=0
    else
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')
      if [ "$used" -lt 3000 ]; then free=$((free + 1)); else free=0; fi
    fi
    sleep "${CHAIN_POLL_S:-120}"
  done
  echo "===== $(date '+%m-%d %H:%M') GPU $GPU is free (RA chain session gone, memory used < 3000 MiB for 3 polls)"
fi
export CUDA_VISIBLE_DEVICES="$GPU"
step() { name="$1"; est="$2"; shift 2; if [ -n "${CLITE_DRY:-}" ]; then echo "DRY: $name (est $est GPU-h): $*"; return 0; fi; SCOREBOARD_ROOT="$R" V4_ROOT="$R" bash explore/gate/gpu_step.sh "$name" "$est" "$@"; }
export V4_ROOT="$R" SCOREBOARD_ROOT="$R"
step "clite train clite_fifth_s0 (25,000 steps)" "${CLITE_EST:-13}" nice -n 19 $PY -m explore.gate.clite_train --fold fifth --run-root "$R/runs" ${CLITE_STEPS:+--steps $CLITE_STEPS} || { echo "===== $(date '+%m-%d %H:%M') clite chain FAILED at training"; exit 1; }
step "clite forward val (clean validation frames)" 0.15 nice -n 19 $PY -m explore.gate.clite_forward --split val --run-name clite_fifth_s0 --device cuda:0 || { echo "FAILED at forward val"; exit 1; }
if [ -z "${CLITE_DRY:-}" ]; then nice -n 19 $PY -m sbev.score curves --jobs 8 && nice -n 19 $PY -m sbev.score opoints; fi || { echo "FAILED at curves / opoints"; exit 1; }
step "clite forward test (23 rows)" 0.7 nice -n 19 $PY -m explore.gate.clite_forward --split test --run-name clite_fifth_s0 --device cuda:0 || { echo "FAILED at forward test"; exit 1; }
[ -n "${CLITE_DRY:-}" ] || nice -n 19 $PY -m sbev.score records --jobs 8 || { echo "FAILED at records"; exit 1; }
[ -n "${CLITE_DRY:-}" ] || ( unset V4_ROOT; SCOREBOARD_ROOT="$IQ1M_DATA/scoreboard_v4" nice -n 19 $PY -m explore.gate.clite_report ) || echo "clite_report FAILED (rerun by hand)"
echo "===== $(date '+%m-%d %H:%M') clite chain DONE"
