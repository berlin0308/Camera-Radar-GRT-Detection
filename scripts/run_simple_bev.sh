#!/bin/bash
# Simple-BEV external-baseline pilot (docs/designs/simple-bev-baseline.md). One chain per first argument, started by hand; no chain waits on
# another. Every stage skips finished outputs, so a rerun resumes (training restarts from its last checkpoint). Writes under $SBEV_ROOT only.
#   SB=$IQ1M_DATA/scoreboard_v31_sbev; L=$SB/logs
#   tmux new -d -s sbev_frames "bash scripts/run_simple_bev.sh frames >> $L/frames.log 2>&1"     # CPU: degraded camera images of train / val items
#   tmux new -d -s sbev_cfar   "bash scripts/run_simple_bev.sh cfar >> $L/cfar.log 2>&1"         # CPU: CFAR on train / val rows (variant B)
#   tmux new -d -s sbev_smoke  "bash scripts/run_simple_bev.sh smoke sbev_grt >> $L/smoke.log 2>&1"   # 40 steps + a few frames, throwaway root
#   tmux new -d -s sbev_a      "bash scripts/run_simple_bev.sh run sbev_grt >> $L/sbev_grt.log 2>&1"  # train, then val and test logits, one GPU
#   tmux new -d -s sbev_off    "bash scripts/run_simple_bev.sh offline >> $L/offline.log 2>&1"   # CPU: curves, operating points, records, report
# Columns: sbev_grt, sbev_cfar (ImageNet init), sbev_grt_nus, sbev_cfar_nus (nuScenes init, NC). SBEV_GPU pins the GPU.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
chain=$1
unset IQ1M_FINAL_RUN
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 SCOREBOARD_PROFILE=v31
require_dir "$IQ1M_DATA"
export SBEV_ROOT=${SBEV_ROOT:-$IQ1M_DATA/scoreboard_v31_sbev}
export SCOREBOARD_ROOT=$SBEV_ROOT
SB=$SBEV_ROOT
L=$SB/logs
mkdir -p "$L" "$SB/runs" "$SB/reports"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
CFAR=$CAPSTONE_ROOT/envs/cfar/bin/python
source scripts/gpu_pick.sh
source scripts/lib/chain.sh
STOP_H=${SBEV_STOP_H:-27}
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }

gpu_stage() {  # <ledger name> <margin GPU-h> <python args...>: wall time x 1 GPU goes on the ledger, failed or not
  local name=$1 margin=$2 T0 rc=0
  shift 2
  $PY -m sbev.plan check </dev/null
  $PY -m sbev.plan budget --stop "$STOP_H" --margin "$margin" </dev/null
  T0=$(date +%s)
  say "$name on GPU $G"
  CUDA_VISIBLE_DEVICES=$G $PY "$@" </dev/null || rc=$?
  $PY -m scoreboard.v31 ledger --stage-name "$name" --seconds $(($(date +%s) - T0)) </dev/null
  if [ "$rc" != 0 ]; then say "FAILED $name"; exit "$rc"; fi
  say "MILESTONE $name done"
}

chain_begin "SBEV $chain"
case "$chain" in
  frames)
    nice -n 10 $PY -m sbev.frames --fold fifth --jobs 16 </dev/null
    say "SBEV frames DONE"
    ;;
  cfar)
    $PY -m sbev.frames --fold fifth --cfar-todo </dev/null
    $CFAR -m sbev.cfar_rows --jobs 16 </dev/null
    say "SBEV cfar DONE"
    ;;
  smoke)   # crash test and speed, numbers not read: its own root, its ledger stays with the real store
    col=$2
    $PY -m sbev.plan write </dev/null
    G=${SBEV_GPU:-$(gpu)}
    gpu_stage "smoke_$col" 1 -m sbev.train --column "$col" --fold fifth --seed 0 --smoke --run-root "$SB/smoke/runs"
    SCOREBOARD_ROOT=$SB/smoke CUDA_VISIBLE_DEVICES=$G $PY -m sbev.forward --column "$col" --fold fifth --seed 0 --split val --limit 64 --run-root "$SB/smoke/runs" </dev/null
    SCOREBOARD_ROOT=$SB/smoke CUDA_VISIBLE_DEVICES=$G $PY -m sbev.forward --column "$col" --fold fifth --seed 0 --split test --limit 64 --run-root "$SB/smoke/runs" </dev/null
    say "SBEV smoke $col DONE"
    ;;
  run)     # one column: train, then validation and test logits on the same GPU (bf16 kernels differ across GPU types)
    col=$2
    $PY -m sbev.plan write </dev/null   # no-op when unchanged; refuses a code change after the first run
    G=${SBEV_GPU:-$(gpu)}
    if [ -f "$SB/runs/${col}_fifth_s0/trained.ok" ]; then say "$col trained before"; else
      gpu_stage "train_${col}_fifth_s0" 4 -m sbev.train --column "$col" --fold fifth --seed 0 --run-root "$SB/runs"
    fi
    gpu_stage "forward_${col}_val_fifth_s0" 0.5 -m sbev.forward --column "$col" --fold fifth --seed 0 --split val --run-root "$SB/runs"
    gpu_stage "forward_${col}_test_fifth_s0" 0.5 -m sbev.forward --column "$col" --fold fifth --seed 0 --split test --run-root "$SB/runs"
    say "SBEV run $col DONE"
    ;;
  offline)
    $PY -m sbev.plan check </dev/null
    nice -n 10 $PY -m scoreboard.v31 curves --split val --jobs 24 </dev/null
    $PY -m scoreboard.v31 opoints </dev/null
    nice -n 10 $PY -m scoreboard.v31 records --jobs 24 </dev/null
    $PY -m sbev.report </dev/null
    say "SBEV offline DONE"
    ;;
  *) echo "unknown chain $chain" >&2; exit 2 ;;
esac
