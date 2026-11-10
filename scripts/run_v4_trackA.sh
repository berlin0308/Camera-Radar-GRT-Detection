#!/bin/bash
# Protocol v4 Track A (docs/experiments.md "Protocol v4"): train a column on a fold, then its validation and test logits, on ONE GPU (bf16 kernels differ across GPU types);
# offline scoring on CPU. Writes under $V4_ROOT only. Resumable: a finished stage is skipped, training resumes from its last checkpoint. One chain per call, started by hand.
#   V4=$IQ1M_DATA/scoreboard_v4; L=$V4/logs
#   tmux new -d -s v4_c_fifth    "bash scripts/run_v4_trackA.sh run sbev_c fifth 0 2 >> $L/sbev_c_fifth_s0.log 2>&1"     # run <column> <fold> <seed> <gpu>
#   tmux new -d -s v4_rgrt_fifth "bash scripts/run_v4_trackA.sh rgrt fifth >> $L/rgrt_fifth.log 2>&1"                      # R-GRT single sensor (CPU)
#   tmux new -d -s v4_off        "bash scripts/run_v4_trackA.sh offline >> $L/offline.log 2>&1"                           # curves, operating points, records (CPU)
# Columns: sbev_c, sbev_cfar, sbev_grt, sbev_grt_md (Amendment A controls: sbev_ra, sbev_cfar1). Ledger: wall time x 1 GPU of every GPU stage (failed ones too), stop at SBEV_STOP_H (default 150 of the approved 157).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
chain=$1
unset IQ1M_FINAL_RUN
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 SCOREBOARD_PROFILE=v31
require_dir "$IQ1M_DATA"
export V4_ROOT=${V4_ROOT:-$IQ1M_DATA/scoreboard_v4}
export SCOREBOARD_ROOT=$V4_ROOT
V4=$V4_ROOT
mkdir -p "$V4/logs" "$V4/runs" "$V4/reports" "$V4/ledger"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
source scripts/gpu_pick.sh
source scripts/lib/chain.sh
STOP_H=${SBEV_STOP_H:-150}
# Amendment A runs book a ledger line of their own (SBEV_LEDGER=amend, SBEV_STOP_H=50, SBEV_APPROVED_H=50): the 50 GPU-h approved on top of Track A
LEDGER_ARGS=(); [ -z "${SBEV_LEDGER:-}" ] || LEDGER_ARGS=(--file "$SBEV_LEDGER" --approved "${SBEV_APPROVED_H:-50}")
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }

gpu_stage() {  # <ledger name> <margin GPU-h> <python args...>
  local name=$1 margin=$2 T0 rc=0
  shift 2
  $PY -m sbev.budget check --stop "$STOP_H" --margin "$margin" "${LEDGER_ARGS[@]}" </dev/null
  T0=$(date +%s)
  say "$name on GPU $G"
  CUDA_VISIBLE_DEVICES=$G $PY "$@" </dev/null || rc=$?
  $PY -m sbev.budget add --stage-name "$name" --seconds $(($(date +%s) - T0)) "${LEDGER_ARGS[@]}" </dev/null
  if [ "$rc" != 0 ]; then say "FAILED $name"; exit "$rc"; fi
  say "MILESTONE $name done"
}

chain_begin "V4 $chain"
case "$chain" in
  run)     # run <column> <fold> <seed> <gpu>
    col=$2; fold=$3; seed=$4; G=$5
    run=${col}_${fold}_s$seed
    case "$col" in   # Amendment A columns always book the amend line and stop at its own 50, whatever stop the queue passes for Track A
      sbev_ra|sbev_cfar1) SBEV_LEDGER=amend; STOP_H=${SBEV_AMEND_STOP_H:-50}; LEDGER_ARGS=(--file amend --approved "${SBEV_APPROVED_H:-50}");;
    esac
    if [ -f "$V4/runs/$run/trained.ok" ]; then say "$run trained before"; else
      gpu_stage "train_$run" 12 -m sbev.train --column "$col" --fold "$fold" --seed "$seed" --run-root "$V4/runs" --workers "${SBEV_WORKERS:-10}"
    fi
    gpu_stage "forward_${run}_val" 1 -m sbev.forward --column "$col" --fold "$fold" --seed "$seed" --split val --run-root "$V4/runs"
    until $PY -m sbev.ready --stage test --column "$col" --fold "$fold" </dev/null > "$V4/logs/ready_${run}.txt" 2>&1; do say "waiting for the test inputs of $run: $(cat "$V4/logs/ready_${run}.txt")"; sleep 300; done
    gpu_stage "forward_${run}_test" 1 -m sbev.forward --column "$col" --fold "$fold" --seed "$seed" --split test --run-root "$V4/runs"
    say "V4 run $run DONE"
    ;;
  smoke)   # smoke <column> <gpu>: 10 steps and 64 frames per shard under a throwaway root; its ledger is not the real one
    col=$2; G=$3
    S=$V4/smoke
    export V4_ROOT=$S SCOREBOARD_ROOT=$S
    mkdir -p "$S/runs" "$S/reports" "$S/ledger"
    # the smoke root borrows the real caches
    for d in cache; do [ -e "$S/$d" ] || ln -s "$V4/$d" "$S/$d"; done
    CUDA_VISIBLE_DEVICES=$G $PY -m sbev.train --column "$col" --fold fifth --seed 0 --smoke --run-root "$S/runs" --workers 6 </dev/null
    for sp in val test; do
      CUDA_VISIBLE_DEVICES=$G $PY -m sbev.forward --column "$col" --fold fifth --seed 0 --split "$sp" --limit 64 --run-root "$S/runs" </dev/null
    done
    say "V4 smoke $col DONE"
    ;;
  rgrt)    # rgrt <fold>...: no network, GRT's own map; needs the v3.2 radar caches
    shift
    for fold in "$@"; do
      $PY -m sbev.forward --column rgrt --fold "$fold" --seed 0 --split val </dev/null
      $PY -m sbev.forward --column rgrt --fold "$fold" --seed 0 --split test </dev/null
    done
    say "V4 rgrt $* DONE"
    ;;
  offline)
    nice -n 10 $PY -m sbev.score curves --jobs "${SCORE_JOBS:-16}" </dev/null
    $PY -m sbev.score opoints </dev/null
    nice -n 10 $PY -m sbev.score records --jobs "${SCORE_JOBS:-16}" </dev/null
    say "V4 offline DONE"
    ;;
  report)
    $PY -m sbev.report </dev/null
    say "V4 report DONE"
    ;;
  *) echo "unknown chain $chain" >&2; exit 2 ;;
esac
