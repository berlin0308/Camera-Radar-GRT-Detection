#!/bin/bash
# det-v1 step A1 (docs/designs/detection-protocol.md): VoxelNeXt on the det-v1 label rows (every 4th GT row) of the development
# traces that have no clean VoxelNeXt run (central, ptbreeze back / out; fifth's formal cache covers every row). The Explore
# cache for these traces is not used: its NMS failed ("Error!" from OpenPCDet's iou3d_nms on every call, half the boxes have a
# same-class twin). Cause: OpenPCDet's CUDA ops are built for sm_86 (the A6000s, GPUs 0 / 1); on the Blackwell GPUs
# (compute capability 12.0, GPUs 2 / 3) the NMS kernel never launches. VXN_ROWS_FILE (JSON {trace: [rows]}) and VXN_NAME select
# other rows and cache name (decision (a): the validation rows, cache voxelnext_detv1_val). So this driver uses only GPUs whose compute capability
# is PCDET_CC (default 8.6), and a run that prints "Error!" still fails. Args: [trace ...] (default: the three traces).
#   tmux new -d -s detv1_vxn "bash scripts/run_det_v1_vxn.sh >> data_s4/logs/det_v1/vxn.log 2>&1"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
require_dir "$IQ1M_DATA"
OUT=$IQ1M_DATA/cache/det/voxelnext_detv1
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
pcdet_gpu() {  # an idle GPU of compute capability PCDET_CC, else the one of them with the most free memory
    local g
    g=$(nvidia-smi --query-gpu=index,compute_cap,memory.used,utilization.gpu --format=csv,noheader,nounits | \
        awk -F', ' -v cc="${PCDET_CC:-8.6}" '$2 == cc {idle = ($3 < 500 && $4 < 5) ? 0 : 1; print idle, $3, $1}' | sort -n -k1,1 -k2,2 | head -1 | awk '{print $3}') || g=
    if [ -z "$g" ]; then echo "no GPU of compute capability ${PCDET_CC:-8.6}" >&2; return 1; fi
    echo "$g"
}
TRACES=${*:-outdoor/shadyside.central bike/ptbreeze.back bike/ptbreeze.out}
# final-fold guard (CLAUDE.md, protocol v3.1): fusion.dev_split.refuse_final, plus the shell check below
$CAPSTONE_ROOT/envs/grt/bin/python -c "import sys; sys.path.insert(0, '$REPO'); from fusion.dev_split import refuse_final; refuse_final(sys.argv[1:])" $TRACES || exit 1
for t in $TRACES; do
    case $t in outdoor/shadyside.west|bike/edgewood.back|bike/edgewood.out) echo "final-fold trace refused: $t" >&2; exit 1;; esac
    G=$(pcdet_gpu)
    L=$IQ1M_DATA/logs/det_v1/vxn_${VXN_NAME:-voxelnext_detv1}_${t//\//_}.log
    mkdir -p "$(dirname "$L")"
    say "vxn $t on GPU $G"
    if [ -n "${VXN_ROWS_FILE:-}" ]; then SEL="--rows-file $VXN_ROWS_FILE"; else SEL="--rows-every 4"; fi
    nice -n 10 $CAPSTONE_ROOT/envs/pcdet/bin/python detect/run_lidar_detector.py --trace $t $SEL --gpu $G --name ${VXN_NAME:-voxelnext_detv1} --empty-on-sparse --out $IQ1M_DATA/cache/det </dev/null > "$L" 2>&1 || { tail -5 "$L"; exit 1; }
    n=$(grep -c 'Error!' "$L" || true)
    if [ "$n" != 0 ]; then say "FAILED: $n NMS errors in $L"; exit 1; fi
    say "MILESTONE vxn $t done"
done
say "DETV1 VXN DONE"
