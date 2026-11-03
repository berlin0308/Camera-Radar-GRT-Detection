#!/bin/bash
# g1r under protocol v1 (10/17, pre-registered in docs/experiments.md). Resumable; one training at a time (~17 GiB RAM),
# each run's scoring (GPU-bound, no RAM cache) runs in the background next to the following trainings. A failed training or
# scoring ends the chain non-zero with "G1R V1 FAILED", which stops the drivers waiting on it (scripts/lib/chain.sh):
#   tmux new -d -s g1r "bash scripts/run_g1r_v1.sh >> data_s4/logs/jobs/g1r_v1.log 2>&1"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1
require_dir "$IQ1M_DATA"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
L=$IQ1M_DATA/logs/jobs
gpu() { nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | \
        awk -F', ' '{idle = ($2 < 500 && $3 < 5) ? 0 : 1; print idle, $2, $1}' | sort -n -k1,1 -k2,2 | head -1 | awk '{print $3}'; }
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
source scripts/lib/chain.sh
chain_begin "G1R V1"

G=$(gpu)
CUDA_VISIBLE_DEVICES=$G $PY bev/radar_prob_from_tokens.py --variants clean mud_s2 mud_s3 </dev/null || exit 1
say "MILESTONE radar prob maps done"
evals=()
for seed in 0 1; do for fold in fifth shadyside.central ptbreeze; do
  run=g1r_${fold#shadyside.}_s$seed
  G=$(gpu); say "$run train on GPU $G"
  CUDA_VISIBLE_DEVICES=$G $PY fusion/g1_protocol.py --fold $fold --seed $seed --stage train </dev/null >> $L/$run.log 2>&1 || { wait; exit 1; }
  G=$(gpu); say "$run eval on GPU $G"
  ( CUDA_VISIBLE_DEVICES=$G $PY fusion/g1_protocol.py --fold $fold --seed $seed --stage eval </dev/null >> $L/$run.log 2>&1 \
      && $PY fusion/g1_protocol.py --fold $fold --seed $seed --stage ci </dev/null >> $L/$run.log 2>&1 \
      && echo "===== $(date '+%m-%d %H:%M') MILESTONE $run done" \
      || { echo "===== $(date '+%m-%d %H:%M') FAILED $run eval"; exit 1; } ) &
  evals+=($!)
done; done
failed=0
for p in "${evals[@]}"; do wait "$p" || failed=1; done
[ "$failed" = 0 ] || exit 1
$PY scripts/t2_scale_summary.py </dev/null > /dev/null
$PY fusion/token_adapter_lidar_scale.py --summary </dev/null > /dev/null
say "G1R V1 ALL DONE"
