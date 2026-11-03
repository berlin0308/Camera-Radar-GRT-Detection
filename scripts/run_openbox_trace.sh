#!/bin/bash
# OpenBox teacher on one trace, every frame (protocol v3 item 11 / B; same pipeline as fifth / central:
# detect/openbox_pilot.py stage --rows-every 1 in the pcdet env, then run in the openbox env). Args: <trace> <name> [stage-only]
#   tmux new -d -s obptb_back "bash scripts/run_openbox_trace.sh bike/ptbreeze.back openbox_ptbreeze_back >> data_s4/logs/jobs/openbox_ptbreeze_back.log 2>&1"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4
require_dir "$IQ1M_DATA"
E=$CAPSTONE_ROOT/envs
S=$IQ1M_DATA/cache/det3d/openbox_pilot_in/$1
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
[ -f $S/rows.json ] || { say "stage $1"; nice -n 10 $E/pcdet/bin/python detect/openbox_pilot.py stage --trace $1 --rows-every 1 --rows </dev/null || exit 1; }
say "MILESTONE staged $1"
[ "${3:-}" = stage-only ] && exit 0
G=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | \
    awk -F', ' '{idle = ($2 < 500 && $3 < 5) ? 0 : 1; print idle, $2, $1}' | sort -n -k1,1 -k2,2 | head -1 | awk '{print $3}')
say "run $1 on GPU $G"
$E/openbox/bin/python detect/openbox_pilot.py run --trace $1 --name $2 --device cuda:$G --previews 4 </dev/null || exit 1
say "MILESTONE teacher $2 done"
