#!/bin/bash
# RAA under protocol v3 (10/18, docs/experiments.md "Protocol v3 (10/18)"). One chain per seed (arg 0 / 1), each:
# RAA (R+C) fifth -> central -> ptbreeze, then RAA (R+C+L) on the same folds (each starts from its fold's v3 RAA (R+C)).
# Waits for RALF's seed 1 (g1r) to finish first (execution order, item 8). Resumable:
#   tmux new -d -s raa0 "bash scripts/run_raa_v3.sh 0 >> data_s4/logs/jobs/raa_v3_s0.log 2>&1"
#   tmux new -d -s raa1 "bash scripts/run_raa_v3.sh 1 >> data_s4/logs/jobs/raa_v3_s1.log 2>&1"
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
[ "$seed" = 1 ] && sleep 300   # stagger the two chains
wait_for_chain $L/g1r_v1.log "G1R V1" "G1R V1 ALL DONE"
[ -f $IQ1M_DATA/cache/t2_scale/fill/MERGED ] || wait_for_chain $L/fill_clean.log FILL_CLEAN "MILESTONE fill merged"   # + clean-row fill merged (item 11)
[ -f $IQ1M_DATA/cache/t2_scale/fill/MERGED ] || { say "stopping: fill_clean.log says merged, but cache/t2_scale/fill/MERGED is missing"; exit 1; }
for kind in rc rcl; do for fold in fifth shadyside.central ptbreeze; do
  run=raa_${kind}_${fold#shadyside.}_s$seed
  [ -f $IQ1M_DATA/results/fusion/$run/test_summary.json ] && { say "$run done before, skipping"; continue; }
  G=$(gpu); say "$run on GPU $G"
  CUDA_VISIBLE_DEVICES=$G $PY fusion/raa_protocol.py --kind $kind --fold $fold --seed $seed </dev/null >> $L/$run.log 2>&1 \
    && say "MILESTONE $run done" || { say "FAILED $run"; exit 1; }
done; done
say "RAA V3 SEED $seed ALL DONE"
