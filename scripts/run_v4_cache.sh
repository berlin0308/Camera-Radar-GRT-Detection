#!/bin/bash
# Protocol v4 caches (docs/experiments.md "Protocol v4"), all under $V4_ROOT = $IQ1M_DATA/scoreboard_v4; v3.1 stores are never written. One chain per first argument,
# started by hand; no chain waits on another. Every stage skips finished outputs, so a rerun resumes. Logs in $V4/logs.
#   V4=$IQ1M_DATA/scoreboard_v4; L=$V4/logs
#   tmux new -d -s v4_rows  "bash scripts/run_v4_cache.sh rows >> $L/rows.log 2>&1"                    # row lists (CPU, seconds)
#   tmux new -d -s v4_grt0  "bash scripts/run_v4_cache.sh grt 0 rain snow >> $L/grt0.log 2>&1"          # v3.2 degraded GRT probability maps, one GPU per chain
#   tmux new -d -s v4_grt1  "bash scripts/run_v4_cache.sh grt 1 smoke mud >> $L/grt1.log 2>&1"
#   tmux new -d -s v4_cfar  "bash scripts/run_v4_cache.sh cfar clean >> $L/cfar_clean.log 2>&1"        # CFAR with meta, clean rows of train / val / test (CPU)
#   tmux new -d -s v4_cfard "bash scripts/run_v4_cache.sh cfar fifth central ptbreeze >> $L/cfar_deg.log 2>&1"   # v3.2 degraded test rows, 5 sweeps (CPU)
#   tmux new -d -s v4_ra    "bash scripts/run_v4_cache.sh ra clean >> $L/ra_clean.log 2>&1"                   # C+R-RA maps: clean rows of train / val / test, then `ra fifth central ptbreeze` for the degraded test rows (CPU)
#   tmux new -d -s v4_cam   "bash scripts/run_v4_cache.sh camera >> $L/camera.log 2>&1"                # camera images (CPU)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
chain=$1
unset IQ1M_FINAL_RUN
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1
require_dir "$IQ1M_DATA"
export V4_ROOT=${V4_ROOT:-$IQ1M_DATA/scoreboard_v4}
V4=$V4_ROOT
mkdir -p "$V4/logs" "$V4/cache" "$V4/runs" "$V4/reports"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
CFAR=$CAPSTONE_ROOT/envs/cfar/bin/python
source scripts/gpu_pick.sh
source scripts/lib/chain.sh
DEV="outdoor/fifth outdoor/shadyside.central bike/ptbreeze.back bike/ptbreeze.out"
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
fold_traces() { case "$1" in fifth) echo "outdoor/fifth";; central) echo "outdoor/shadyside.central";; ptbreeze) echo "bike/ptbreeze.back bike/ptbreeze.out";; *) return 1;; esac; }

chain_begin "V4 $chain"
case "$chain" in
  rows)
    $PY -m sbev.v4_rows </dev/null
    say "V4 rows DONE"
    ;;
  grt)   # grt <gpu> <condition>...: levels 1-4 of each condition on the 4 development traces; protocol v3.2 degradation (augment/radar_degrade.py)
    gpu=$2; shift 2
    for cond in "$@"; do
      for lvl in 1 2 3 4; do
        for t in $DEV; do
          CUDA_VISIBLE_DEVICES=$gpu $PY bev/grt_to_bev.py --variant "${cond}_s$lvl" --degrade "$cond:$lvl" --traces "$t" --out "$V4/cache/radar_bev" --device cuda:0 --workers 12 </dev/null
        done
      done
    done
    say "V4 grt $gpu DONE"
    ;;
  cfar)  # cfar clean | cfar <fold>...: CFAR detections with meta of each row's radar frame and the 4 before it
    if [ "$2" = clean ]; then
      for f in "$V4"/cache/rows/clean_all/*/*.npy "$V4"/cache/rows/clean_all/*/*/*.npy; do
        [ -e "$f" ] || continue
        t=${f#"$V4/cache/rows/clean_all/"}; t=${t%.npy}
        $CFAR bev/cfar_to_bev.py --meta --rows "$f" --sweeps 5 --az-sign -1 --batch 4 --jobs "${CFAR_JOBS:-12}" --degrade clean --out "$V4/cache/cfar_meta/clean" --traces "$t" </dev/null
      done
    else
      shift
      for fold in "$@"; do
        for v in rain snow smoke mud; do
          for lvl in 1 2 3 4; do
            for t in $(fold_traces "$fold"); do
              $CFAR bev/cfar_to_bev.py --meta --rows "$V4/cache/rows/test/$t.npy" --sweeps 5 --az-sign -1 --batch 4 --jobs "${CFAR_JOBS:-12}" --degrade "${v}_s$lvl" --out "$V4/cache/cfar_meta/${v}_s$lvl" --traces "$t" </dev/null
            done
          done
        done
      done
    fi
    say "V4 cfar $* DONE"
    ;;
  ra)  # ra clean | ra <fold>...: C+R-RA range-azimuth maps (Amendment A, docs/designs/v4-ra-freeze.md), native [128, 256] u8, one frame per row (CPU)
    if [ "$2" = clean ]; then
      for f in "$V4"/cache/rows/clean_all/*/*.npy "$V4"/cache/rows/clean_all/*/*/*.npy; do
        [ -e "$f" ] || continue
        t=${f#"$V4/cache/rows/clean_all/"}; t=${t%.npy}
        $CFAR bev/ra_to_bev.py --rows "$f" --batch 4 --jobs "${RA_JOBS:-8}" --degrade clean --out "$V4/cache/ra/clean" --traces "$t" </dev/null
      done
    else
      shift
      for fold in "$@"; do
        for v in rain snow smoke mud; do
          for lvl in 1 2 3 4; do
            for t in $(fold_traces "$fold"); do
              $CFAR bev/ra_to_bev.py --rows "$V4/cache/rows/test/$t.npy" --batch 4 --jobs "${RA_JOBS:-8}" --degrade "${v}_s$lvl" --out "$V4/cache/ra/${v}_s$lvl" --traces "$t" </dev/null
            done
          done
        done
      done
    fi
    say "V4 ra $* DONE"
    ;;
  camera)
    nice -n 5 $PY -m sbev.frames_v4 --jobs "${CAM_JOBS:-20}" </dev/null
    say "V4 camera DONE"
    ;;
  *) echo "unknown chain $chain" >&2; exit 2 ;;
esac
