#!/usr/bin/env bash
# Q3 of the Cosmos trial on the server (docs/cosmos-server-runbook.md): score a clip video — the input
# control (real frames through the same mp4 path) or a Cosmos output — like the real camera pipeline:
#   cosmos_frames (mp4 -> per-row pinhole PNG) -> camera_depth --frames-from (GPU 0) -> camera_to_bev
#   -> chamfer_eval on the clip's GT rows (±56°) -> self_calibrate edge score on the same rows.
# Caches go to separate roots (camera_depth_cosmos / camera_bev_cosmos) so eval/sweep_eval.py single
# does not pick them up. Every step skips finished work, so a variant can be re-run.
#   bash scripts/run_cosmos_q3.sh refs                       # real-frame references on the clip rows
#   bash scripts/run_cosmos_q3.sh variant ctrl_hr $CAPSTONE_ROOT/data/cosmos/trial_hr/church_hr_rgb.mp4
#   bash scripts/run_cosmos_q3.sh variant cosmos_clean_B_hr $CAPSTONE_ROOT/data/cosmos/out/church_hr_clean_B/church_hr_clean_B.mp4
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
B=$CAPSTONE_ROOT
export IQ1M_DATA=${IQ1M_DATA:-$B/data_s4} IQ1M_STRIDE=4 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
require_dir "$IQ1M_DATA"
export HF_HOME=$B/data/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 JAXTYPING_DISABLE=1
ROOT=$IQ1M_DATA
T=${T:-$B/data/cosmos/trial_hr}
CLIP=${CLIP:-church_hr}
ROWS=${ROWS:-9334:9487}
FOV="--az-min -55.9 --az-max 56.3"
CFAR=$B/envs/cfar/bin/python; DEPTH=$B/envs/depth/bin/python; GRT=$B/envs/grt/bin/python
ts() { date '+%F %T'; }
memwait() {  # pod limit 60 GiB: wait while anonymous memory is above 52 GiB (max 60 min)
    for _ in $(seq 60); do
        anon=$(awk '/^anon /{print $2}' "${CGROUP_MEMSTAT:-/sys/fs/cgroup/memory.stat}")
        [ "$anon" -lt 55834574848 ] && return 0
        echo "[$(ts)] anon memory $((anon / 1073741824)) GiB, waiting"; sleep 60
    done
    echo "[$(ts)] memory still high, giving up"; exit 3
}
mkdir -p $ROOT/cache/camera_bev_cosmos
[ -e $ROOT/cache/camera_bev_cosmos/clean ] || [ -L $ROOT/cache/camera_bev_cosmos/clean ] || ln -s ../camera_bev/clean $ROOT/cache/camera_bev_cosmos/clean

variant() {  # NAME VIDEO
    local N=$1 V=$2
    echo "[$(ts)] $N: frames from $V"
    if [ ! -f $ROOT/cache/cosmos_frames/$N/outdoor/fifth/meta.json ]; then
        nice -n 10 $CFAR augment/cosmos_frames.py --video $V --meta $T/meta.json --clip $CLIP \
            --out $ROOT/cache/cosmos_frames/$N/outdoor/fifth
    fi
    echo "[$(ts)] $N: depth"; memwait
    nice -n 10 $DEPTH bev/camera_depth.py --traces outdoor/fifth --gpus 0 --name $N \
        --out $ROOT/cache/camera_depth_cosmos --frames-from $ROOT/cache/cosmos_frames/$N/outdoor/fifth
    echo "[$(ts)] $N: bev"
    nice -n 10 $DEPTH bev/camera_to_bev.py --traces outdoor/fifth --model $N --name $N \
        --depth $ROOT/cache/camera_depth_cosmos --out $ROOT/cache/camera_bev_cosmos
    echo "[$(ts)] $N: chamfer rows $ROWS"
    nice -n 10 $GRT eval/chamfer_eval.py --name C_${N}_fov56 --pred bev:$ROOT/cache/camera_bev_cosmos/$N \
        $FOV --rows $ROWS --traces outdoor/fifth --device cuda:0
    echo "[$(ts)] $N: edge score"; memwait
    if [ ! -f $B/data/results/calibration/q3_$N/report.json ]; then
        nice -n 10 $GRT calib/self_calibrate.py --traces outdoor/fifth --name q3_$N \
            --rows-from $T/meta.json:$CLIP --video $V --every ${EVERY:-1} --min-pts ${MIN_PTS:-5}
    fi
    tc "$N"
    echo "[$(ts)] $N: DONE"
}

tc() {  # NAME: the trained camera model (camnet tc_v1) on the same pre-rendered frames -> C_tc_<NAME>_fov56
    local N=$1
    echo "[$(ts)] $N: trained camera"; memwait
    nice -n 10 $GRT camnet/predict.py --run tc_v1 --traces outdoor/fifth --device cuda:0 --workers 4 --batch 16 \
        --frames-from $ROOT/cache/cosmos_frames/$N/outdoor/fifth --name tc_$N --out $ROOT/cache/camera_bev_cosmos
    nice -n 10 $GRT eval/chamfer_eval.py --name C_tc_${N}_fov56 --pred bev:$ROOT/cache/camera_bev_cosmos/tc_$N \
        $FOV --rows $ROWS --traces outdoor/fifth --device cuda:0
}

refs() {  # real camera on the same rows: Chamfer of the clean cache, edge score of the raw frames
    echo "[$(ts)] refs: chamfer of the clean cache on rows $ROWS"
    nice -n 10 $GRT eval/chamfer_eval.py --name C_clean_fov56_rows${ROWS/:/_} --pred bev:$ROOT/cache/camera_bev/clean \
        $FOV --rows $ROWS --traces outdoor/fifth --device cuda:0
    echo "[$(ts)] refs: edge score of the raw frames"; memwait
    if [ ! -f $B/data/results/calibration/q3_real_rows_${ROWS/:/_}/report.json ]; then
        nice -n 10 $GRT calib/self_calibrate.py --traces outdoor/fifth --name q3_real_rows_${ROWS/:/_} \
            --rows-from $T/meta.json:$CLIP --every ${EVERY:-1} --min-pts ${MIN_PTS:-5}
    fi
    echo "[$(ts)] refs: DONE"
}

case "${1:-}" in
    refs) refs ;;
    variant) variant "$2" "$3" ;;
    tc) tc "$2" ;;
    *) echo "usage: $0 refs | variant NAME VIDEO | tc NAME"; exit 2 ;;
esac
