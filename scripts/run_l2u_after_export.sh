#!/bin/bash
# Waits for the held-out u_ LiDAR exports (scripts/run_lidar_u.sh milestone), then runs the pre-registered L2u pilot on
# the GPU chosen by the 10/16 rule: an idle GPU if any, else the one with the most free memory.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4}
require_dir "$IQ1M_DATA"
source scripts/lib/chain.sh
CHAIN_POLL_S=${CHAIN_POLL_S:-120} wait_for_chain $IQ1M_DATA/logs/jobs/lidar_u.log LIDAR_U "MILESTONE held-out done"
GPU=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | \
      awk -F', ' '{idle = ($2 < 500 && $3 < 5) ? 0 : 1; print idle, $2, $1}' | sort -n -k1,1 -k2,2 | head -1 | awk '{print $3}')
echo "===== $(date '+%m-%d %H:%M') L2u on GPU $GPU"
export IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES=$GPU
$CAPSTONE_ROOT/envs/grt/bin/python fusion/token_adapter_lidar.py --name t2l2u_fifth --clutter --sector --prefix u_ --ring-min 0.6 </dev/null
echo "===== $(date '+%m-%d %H:%M') L2U_EXIT"
