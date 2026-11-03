#!/bin/bash
# Protocol v3 item 11: detection heads of R and RALF (R+C) / RALF (R+C+L) (RAA's heads run inside fusion/raa_protocol.py).
# One chain per seed (arg 0 / 1). Waits for RALF's g1r and the clean-row fill (heads read clean maps); detect/head_v3.py
# itself waits for every teacher. Resumable (head.pt / selection.json / raw boxes are kept).
#   tmux new -d -s heads0 "bash scripts/run_heads_v3.sh 0 >> data_s4/logs/jobs/heads_v3_s0.log 2>&1"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
seed=$1
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1
require_dir "$IQ1M_DATA"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
L=$IQ1M_DATA/logs/jobs
source scripts/gpu_pick.sh
source scripts/lib/chain.sh
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
wait_for_chain $L/g1r_v1.log "G1R V1" "G1R V1 ALL DONE"
[ -f $IQ1M_DATA/cache/t2_scale/fill/MERGED ] || wait_for_chain $L/fill_clean.log FILL_CLEAN "MILESTONE fill merged"
[ -f $IQ1M_DATA/cache/t2_scale/fill/MERGED ] || { say "stopping: fill_clean.log says merged, but cache/t2_scale/fill/MERGED is missing"; exit 1; }
for fold in fifth shadyside.central ptbreeze; do for m in ${METHODS:-r ralf_rc ralf_rcl}; do   # METHODS="l c": single-sensor bounds (slide #161 A)
  run=head_${m}_${fold#shadyside.}_s$seed
  [ -f $IQ1M_DATA/results/det3d/$run.json ] && { say "$run done before, skipping"; continue; }
  G=$(gpu); say "$run on GPU $G"
  CUDA_VISIBLE_DEVICES=$G $PY detect/head_v3.py --method $m --fold $fold --seed $seed </dev/null >> $L/$run.log 2>&1 \
    && say "MILESTONE $run done" || { say "FAILED $run"; exit 1; }
done; done
say "HEADS V3 SEED $seed ALL DONE"
