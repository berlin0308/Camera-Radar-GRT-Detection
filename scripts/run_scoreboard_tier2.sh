#!/bin/bash
# Scoreboard Tier 2 (docs/designs/scoreboard-data.md). One chain per argument: pilot, A, B (forward passes), C (offline, CPU; waits for A and B). Resumable:
# finished outputs are skipped.
#   tmux new -d -s sb2p "bash scripts/run_scoreboard_tier2.sh pilot >> data_s4/logs/jobs/sb_tier2_pilot.log 2>&1"
#   tmux new -d -s sb2a "bash scripts/run_scoreboard_tier2.sh A >> data_s4/logs/jobs/sb_tier2_A.log 2>&1"     # after the pilot passed
#   tmux new -d -s sb2b "bash scripts/run_scoreboard_tier2.sh B >> data_s4/logs/jobs/sb_tier2_B.log 2>&1"
#   tmux new -d -s sb2c "bash scripts/run_scoreboard_tier2.sh C >> data_s4/logs/jobs/sb_tier2_C.log 2>&1"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
chain=$1
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1
require_dir "$IQ1M_DATA"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
source scripts/gpu_pick.sh
source scripts/lib/chain.sh
chain_begin "SB2 $chain"
run() {  # <stage> <split> <fold> [extra]
  local G; G=$(gpu); echo "===== $(date '+%m-%d %H:%M') $1 $2 $3 $4 on GPU $G"
  CUDA_VISIBLE_DEVICES=$G $PY -m scoreboard.forward --stage "$1" --split "$2" --fold "$3" $4 </dev/null
}
case "$chain" in
  pilot)
    for fold in fifth central ptbreeze; do
      run raa test $fold --pilot; run ralf test $fold --pilot; run raa val $fold --pilot; run ralf val $fold --pilot
    done
    $PY -m scoreboard.pilot
    ;;
  A)
    for fold in fifth central; do run raa val $fold ""; run raa test $fold ""; done
    run ralf val ptbreeze ""; run ralf test ptbreeze ""
    ;;
  B)
    run raa val ptbreeze ""; run raa test ptbreeze ""
    for fold in fifth central; do run ralf val $fold ""; run ralf test $fold ""; done
    ;;
  C)
    L=$IQ1M_DATA/logs/jobs
    wait_for_chain "$L/sb_tier2_A.log" "SB2 A" "SB2 A DONE"
    wait_for_chain "$L/sb_tier2_B.log" "SB2 B" "SB2 B DONE"
    off() { nice -n 10 $PY -m scoreboard.offline "$@" </dev/null; }
    off curves --split val
    off fmax
    off records
    nice -n 10 $PY -m scoreboard.gate --tier 2 --op r1
    nice -n 10 $PY -m scoreboard.gate --tier 2 --op fmax
    off curves --split test
    off swap
    off attribution
    off fine
    nice -n 10 $PY -m scoreboard.sheets
    nice -n 10 $PY -m scoreboard.report
    nice -n 10 $PY -m scoreboard.check
    ;;
  *) echo "unknown chain $chain" >&2; exit 2 ;;
esac
echo "SB2 $chain DONE"
