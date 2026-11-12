#!/usr/bin/env bash
# Run one GPU step of Explore B1 on the `explore` ledger line (stop 20 GPU-h since the C-lite approval of 2026-11-11; it was 4.5 for B1): check booked + estimate first, run, book the wall time after it (failed steps included).
#   bash explore/gate/gpu_step.sh <stage name> <estimate GPU-h> <command...>
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/lib/paths.sh"
export SCOREBOARD_PROFILE=v31
LEDGER_DATA="$CAPSTONE_ROOT/data_s4"          # the formal stride-4 root: the `explore` ledger line always lives in $LEDGER_DATA/scoreboard_v4/ledger, whatever IQ1M_DATA the step itself runs with
PY=/home/nas/Personal/Andy/envs/grt/bin/python
name="$1"; est="$2"; shift 2
( unset V4_ROOT SCOREBOARD_ROOT; IQ1M_DATA="$LEDGER_DATA" $PY -m sbev.budget check --file explore --stop "${EXPLORE_STOP:-20}" --margin "$est" --approved "${EXPLORE_STOP:-20}" ) || exit 3
t0=$(date +%s)
"$@"
rc=$?
t1=$(date +%s)
( unset V4_ROOT SCOREBOARD_ROOT; IQ1M_DATA="$LEDGER_DATA" $PY -m sbev.budget add --file explore --stage-name "$name" --seconds $((t1 - t0)) ) || true
exit $rc
