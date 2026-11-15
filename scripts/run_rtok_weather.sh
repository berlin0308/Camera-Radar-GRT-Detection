#!/bin/bash
# R-tok under v5 weather (docs/designs/r-tok-weather.md; Po-Lin 11/15 "同意，开跑": ~2.5 GPU-h, the weather tag stops at 3.5, the line at 10.5).
#   lane <gpu> <cond>...  per condition: the token export for the dev folds' test rows (bev/grt_tokens_rows.py under degradation_v5.yaml,
#                         stamped), then the 18 clean-trained heads on it (detect/rtok_weather.py infer). One lane per GPU; only GPUs in
#                         RTOK_GPUS (default 0,1: never the v5 Blackwells). Waits until its GPU is idle (under RTOK_MAX_USED_MB, default 8000,
#                         since GPU 0 carries ~5.6 GB of an outside user's idle process, and under 5 % busy). Resumable.
#   score [jobs]          CPU (server5, rule 15): every (condition, fold, seed) with detections and no report; nice 19, one thread each.
#   report                the pre-registered outcome table.
#   tmux new -d -s rtokw_g1 "bash scripts/run_rtok_weather.sh lane 1 rain_s1 ... >> data_s4/logs/det_v1/rtok_weather_g1.log 2>&1"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
MODE=${1:?usage: run_rtok_weather.sh lane <gpu> <cond>... | score [jobs] | report}; shift
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
require_dir "$IQ1M_DATA"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
TRACES="outdoor/fifth outdoor/shadyside.central bike/ptbreeze.back bike/ptbreeze.out"
TOKV5=$IQ1M_DATA/cache/grt_tokens/occ2d_small/v5
DETS=$IQ1M_DATA/results/det_v1/rtok/weather/dets
case "$MODE" in
  lane)
    G=${1:?lane <gpu> <cond>...}; shift
    [ $# -gt 0 ] || { say "lane $G: no condition given" >&2; exit 1; }
    RTOK_GPUS=${RTOK_GPUS:-0,1}; RTOK_GPUS=${RTOK_GPUS// /}
    grep -qx "$G" <<<"${RTOK_GPUS//,/$'\n'}" || { say "GPU $G is not in RTOK_GPUS=$RTOK_GPUS" >&2; exit 1; }
    LEDGER_TAG=w TAG_STOP_H=${TAG_STOP_H:-3.5} RTOK_MARGIN_H=${RTOK_MARGIN_H:-0.5}
    source "$(dirname "${BASH_SOURCE[0]}")/lib/rtok_ledger.sh"
    check_gpus_present "$G"
    export IQ1M_DEGRADATION_CONFIG=$REPO/configs/degradation_v5.yaml     # this driver only, never globally
    wait_idle() {
        until nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
              awk -F', ' -v g="$G" -v m="${RTOK_MAX_USED_MB:-8000}" '$1 == g && $2 < m && $3 < 5 {f = 1} END {exit !f}'; do
            say "GPU $G busy, waiting"; sleep "${RTOK_POLL_S:-300}"
        done
    }
    $PY detect/rtok_weather.py rows </dev/null
    for cond in "$@"; do
        fresh=
        for t in $TRACES; do       # a finished folder without a stamp was not written by this driver: refuse it rather than stamp it now
            if [ -f "$TOKV5/$cond/$t/meta.json" ]; then
                [ -f "$TOKV5/$cond/$t/v5_degradation.json" ] || { say "$TOKV5/$cond/$t has meta.json but no v5 stamp: remove it to rebuild" >&2; exit 1; }
            else fresh="$fresh $t"; fi
        done
        if [ -n "$fresh" ]; then
            check_budget; wait_idle
            say "tokens $cond on GPU $G"
            CUDA_VISIBLE_DEVICES=$G JAXTYPING_DISABLE=1 gpu_step "w_tokens_$cond" nice -n 10 $PY bev/grt_tokens_rows.py --variant "$cond" \
                --rows-dir "$IQ1M_DATA/cache/rtok_weather/rows" --out "$TOKV5" --traces $fresh --device cuda:0 --workers 6 </dev/null
            for t in $fresh; do $PY -m sbev.common_v5 stamp "$TOKV5/$cond/$t" </dev/null; done     # the folders this step wrote, under this config
        fi
        todo=
        for f in fifth central ptbreeze; do for s in 0 1; do [ -f "$DETS/${cond}_${f}_s$s.pkl" ] || todo=1; done; done
        if [ -n "$todo" ]; then
            check_budget; wait_idle
            say "infer $cond on GPU $G"
            CUDA_VISIBLE_DEVICES=$G gpu_step "w_infer_$cond" nice -n 10 $PY detect/rtok_weather.py infer --cond "$cond" --device cuda:0 </dev/null
        fi
    done
    say "RTOK WEATHER lane $G DONE"
    ;;
  score)
    J=${1:-8}
    $PY detect/rtok_weather.py todo </dev/null | xargs -r -P "$J" -L 1 sh -c \
        'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 19 "$0" detect/rtok_weather.py score --cond "$1" --fold "$2" --seed "$3" </dev/null' "$PY"
    say "RTOK WEATHER score DONE"
    ;;
  report)
    $PY detect/rtok_weather.py report </dev/null
    say "RTOK WEATHER report DONE"
    ;;
  *) say "unknown mode $MODE" >&2; exit 1 ;;
esac
