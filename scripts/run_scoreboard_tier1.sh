#!/bin/bash
# Scoreboard Tier 1 (docs/designs/scoreboard-data.md): no GPU. Baselines, single-sensor records, gate table. Resumable: finished files are skipped.
#   tmux new -d -s sb1 "bash scripts/run_scoreboard_tier1.sh >> data_s4/logs/jobs/sb_tier1.log 2>&1"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4
require_dir "$IQ1M_DATA"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
source scripts/lib/chain.sh
chain_begin SB1
for fold in fifth central ptbreeze; do
  nice -n 10 $PY -m scoreboard.baselines --fold $fold
done
nice -n 10 $PY -m scoreboard.tier1 singles
nice -n 10 $PY -m scoreboard.gate --tier 1
echo "SB1 ALL DONE"
