#!/bin/bash
# det-v1 B2 coupling check (docs/designs/detection-protocol.md §7.3; approved by Po-Lin 11/06 with D1-D7, about 5 GPU-h):
# VoxelNeXt on the head-training rows (detect/b2_coupling.py rows), then the R and CAPRA (R+C) heads on VoxelNeXt targets, then the score.
# GPUs of compute capability 8.6 only (rule 14). Prints the GPU seconds of every step; resumable (a finished head is not retrained).
#   tmux new -d -s detv1_b2 "bash scripts/run_det_v1_b2.sh >> data_s4/logs/det_v1/b2.log 2>&1"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 CUDA_DEVICE_ORDER=PCI_BUS_ID JAXTYPING_DISABLE=1
require_dir "$IQ1M_DATA"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
pick() {  # an idle compute-8.6 GPU, else the one of them with the least memory used
    local g
    g=$(nvidia-smi --query-gpu=index,compute_cap,memory.used,utilization.gpu --format=csv,noheader,nounits | \
        awk -F', ' '$2 == "8.6" {idle = ($3 < 500 && $4 < 5) ? 0 : 1; print idle, $3, $1}' | sort -n -k1,1 -k2,2 | head -1 | awk '{print $3}') || g=
    if [ -z "$g" ]; then echo "no compute-8.6 GPU" >&2; return 1; fi
    echo "$g"
}
ROWS=$IQ1M_DATA/labels/det_gt/work/b2_train_rows.json
[ -f "$ROWS" ] || $PY detect/b2_coupling.py rows </dev/null
T=$(date +%s)
if [ ! -f "$IQ1M_DATA/logs/det_v1/b2_vxn.done" ]; then
    TRACES=$($PY -c "import json, sys; print(' '.join(json.load(open(sys.argv[1]))))" "$ROWS")
    VXN_ROWS_FILE=$ROWS VXN_NAME=voxelnext_detv1_train bash scripts/run_det_v1_vxn.sh $TRACES
    touch "$IQ1M_DATA/logs/det_v1/b2_vxn.done"
fi
say "GPU_SECONDS vxn $(( $(date +%s) - T ))"
for m in r raa_rc; do
    if [ -f "$IQ1M_DATA/results/det_v1/b2/b2_head_${m}_fifth_s0/selection.json" ]; then say "$m trained before"; continue; fi
    G=$(pick); T=$(date +%s)
    say "train $m on GPU $G"
    CUDA_VISIBLE_DEVICES=$G nice -n 10 $PY detect/b2_coupling.py train --method $m --device cuda:0 </dev/null
    say "GPU_SECONDS train_$m $(( $(date +%s) - T ))"
done
G=$(pick); T=$(date +%s)
CUDA_VISIBLE_DEVICES=$G $PY detect/b2_coupling.py score --device cuda:0 </dev/null
say "GPU_SECONDS score $(( $(date +%s) - T ))"
say "DETV1 B2 DONE"
