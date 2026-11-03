#!/bin/bash
# D*-v2 validation grid (10/12): fusion/evidential.py --pick on layout physics_v2 (results/sweep/dstar_pick_physics_v2.json)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES=0
require_dir "$IQ1M_DATA"
nice -n 5 $CAPSTONE_ROOT/envs/grt/bin/python fusion/evidential.py --pick --config configs/fusion/pp_dstar2.yaml --val-frames 300 --device cuda:0 > $IQ1M_DATA/logs/jobs/dstar2_pick.log 2>&1
echo "===== pick done $(date)" >> $IQ1M_DATA/logs/jobs/dstar2_pick.log
