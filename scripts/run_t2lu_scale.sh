#!/bin/bash
# Claim 2 at scale (10/16, pre-registered in docs/experiments.md). Two chains, each its own tmux; every step resumes:
#   tmux new -d -s t2luA "bash scripts/run_t2lu_scale.sh A >> data_s4/logs/jobs/t2lu_A.log 2>&1"
#   tmux new -d -s t2luB "bash scripts/run_t2lu_scale.sh B >> data_s4/logs/jobs/t2lu_B.log 2>&1"
# A: g1 on u_ inputs (eval only, 3 folds), then T2+L seed 1 (each fold waits for its t2s2_* adapter). B: T2+L seed 0.
# GPU per job: an idle one if any, else the one with the most free memory. A failed step stops the chain; rerun to resume.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1
require_dir "$IQ1M_DATA"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
F=$IQ1M_DATA/results/fusion
gpu() { nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | \
        awk -F', ' '{idle = ($2 < 500 && $3 < 5) ? 0 : 1; print idle, $2, $1}' | sort -n -k1,1 -k2,2 | head -1 | awk '{print $3}'; }
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }

g1u() {  # run fold source-run config
  local run=$1 fold=$2 src=$3 cfg=configs/fusion/$1.yaml d=$F/$1/fold_$2
  mkdir -p $d
  ln -f $F/$src/fold_$fold/best.pt $d/best.pt
  CUDA_VISIBLE_DEVICES=$(gpu); export CUDA_VISIBLE_DEVICES; say "$run on GPU $CUDA_VISIBLE_DEVICES"
  [ -f $d/thresholds.json ] || $PY fusion/pick_threshold.py --run $run --fold $fold --config $cfg \
      --thresholds 2 1 0 -1 -2 -3 -4 -5 -6 --write </dev/null || return 1
  $PY fusion/train.py --run $run --fold $fold --config $cfg --folds configs/fusion/folds_s4.yaml --device cuda:0 \
      --predict-only --resume </dev/null || return 1
  say "MILESTONE $run done"
}

t2l() {  # fold seed
  local fold=$1 seed=$2
  # Accepted exception to wait_for_chain: the t2s2_* adapters come from fusion/token_adapter_scale.py, not from a driver with a failed line.
  [ $seed = 1 ] && { local w=$F/t2s2_${fold#shadyside.}/adapter.pt; until [ -f $w ]; do sleep 300; done; }
  CUDA_VISIBLE_DEVICES=$(gpu); export CUDA_VISIBLE_DEVICES; say "T2+L $fold seed $seed on GPU $CUDA_VISIBLE_DEVICES"
  $PY fusion/token_adapter_lidar_scale.py --fold $fold --seed $seed </dev/null || return 1
  say "MILESTONE T2+L $fold seed $seed done"
}

case $1 in
  A) g1u pp_g1u_fifth fifth avail_resid_g1; g1u pp_g1u_ptb ptbreeze pp_g1_ptb; g1u pp_g1u_cen shadyside.central pp_g1_cen
     say "MILESTONE G1U ALL DONE"
     for f in fifth ptbreeze shadyside.central; do t2l $f 1; done ;;
  B) for f in fifth ptbreeze shadyside.central; do t2l $f 0; done ;;
esac
$PY fusion/token_adapter_lidar_scale.py --summary </dev/null > /dev/null
say "CHAIN $1 EXIT"
