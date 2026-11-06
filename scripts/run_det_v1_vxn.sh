#!/bin/bash
# det-v1 step A1 (docs/designs/detection-protocol.md): VoxelNeXt on the det-v1 label rows (every 4th GT row) of the development
# traces that have no clean VoxelNeXt run (central, ptbreeze back / out; fifth's formal cache covers every row). The Explore
# cache for these traces is not used: its NMS failed ("Error!" from OpenPCDet's iou3d_nms on every call, half the boxes have a
# same-class twin). A run that prints "Error!" fails here. Args: [trace ...] (default: the three traces).
#   tmux new -d -s detv1_vxn "bash scripts/run_det_v1_vxn.sh >> data_s4/logs/det_v1/vxn.log 2>&1"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
source "$REPO/scripts/gpu_pick.sh"
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
require_dir "$IQ1M_DATA"
OUT=$IQ1M_DATA/cache/det/voxelnext_detv1
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
TRACES=${*:-outdoor/shadyside.central bike/ptbreeze.back bike/ptbreeze.out}
for t in $TRACES; do
    case $t in *west*|*edgewood*) echo "final-fold trace refused: $t" >&2; exit 1;; esac
    G=$(gpu)
    L=$IQ1M_DATA/logs/det_v1/vxn_${t//\//_}.log
    mkdir -p "$(dirname "$L")"
    say "vxn $t on GPU $G"
    nice -n 10 $CAPSTONE_ROOT/envs/pcdet/bin/python detect/run_lidar_detector.py --trace $t --rows-every 4 --gpu $G --name voxelnext_detv1 --out $IQ1M_DATA/cache/det </dev/null > "$L" 2>&1 || { tail -5 "$L"; exit 1; }
    n=$(grep -c 'Error!' "$L" || true)
    if [ "$n" != 0 ]; then say "FAILED: $n NMS errors in $L"; exit 1; fi
    say "MILESTONE vxn $t done"
done
say "DETV1 VXN DONE"
