#!/bin/bash
# Protocol v5 Phase 1 fusion runs on fold fifth (docs/designs/v5-detection-first.md sections 3.1, 3.3, 10, 12; configs/v5_detection.yaml), under $V5_ROOT.
#   phase 1a <gpu>   C, C+R-GRT, C+R-CFAR, seed 0, back to back (the recipe gate reads their validation forwards)
#   phase 1b <gpu>   C+R-GRT-5, C+R-CFAR-1, seed 0 (equal-frame controls)
#   phase 1c <gpu>   C+R-GRT, C+R-CFAR, seed 1 (same test rows as seed 0)
#   column <gpu> <column> <fold> <seed>   one column: train (sbev/train_v5.py), then val and test forwards (sbev/forward_v5.py; test includes the radar-clean rows)
# Every stage skips finished outputs, so a rerun resumes (training from last.pt). No speed-up (Po-Lin, 2026-11-13).
# Starts only if $V5_ROOT/phase1_go exists: main writes it after the det-v1 freeze and its check of the code PR. GPU stages are booked on the `v5` ledger line
# (wall time x 1 GPU, failures too) and stop before the line passes V5_STOP_H. The default 124 = Phase 0's 11.01 booked + 102.5 approved for 1a-1c + 10 %, the
# point where main asked to stop and report. Every formal column trains and forwards on one GPU type (rule 15): the driver refuses a GPU that is not a
# Blackwell (compute 12.0, GPUs 2-3), the type Track A used.
#   L=$IQ1M_DATA/scoreboard_v5/logs; tmux new -d -s v5_p1a "bash scripts/run_v5_phase1.sh phase 1a 3 >> $L/phase1a.log 2>&1"
#   heads <gpu>      the Phase 1a radar-only heads of section 7 (detect/head_a3.py, det-v1 Amendment 3, seed 0): first the GRT 20 Hz maps of the fold-fifth
#                    R-GRT-5 heads' training rows (sbev/grt5.py set a3_fifth_train; stops and reports past 2 GPU-h, main 2026-11-13), then R-GRT, R-CFAR-5,
#                    R-CFAR-1, R-CFAR occupancy-only and R-RA on fifth, central and ptbreeze, and R-GRT-5 mean / max on fifth (other folds: Phase 2).
#                    Heads on A6000 (Po-Lin, 2026-11-13: frees the Blackwells for the fusion columns): this stage, maps included, refuses anything but an
#                    A6000 (compute 8.6, GPUs 0-1), so all 17 heads share one GPU type. Before the maps and before each head it refuses a busy GPU: an
#                    OpenPCDet process or any other compute process on it, or utilization >= V5_BUSY_UTIL (default 20 %) in any of 3 samples.
set -euo pipefail

main() {
  source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
  local what=$1; shift
  unset IQ1M_FINAL_RUN V4_ROOT
  export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
  require_dir "$IQ1M_DATA"
  export V5_ROOT=${V5_ROOT:-$IQ1M_DATA/scoreboard_v5}
  export SCOREBOARD_ROOT=$V5_ROOT SCOREBOARD_PROFILE=v31
  local V5=$V5_ROOT PY=$CAPSTONE_ROOT/envs/grt/bin/python STOP_H=${V5_STOP_H:-124} APPROVED=113.2
  mkdir -p "$V5/logs"
  say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
  if [ ! -e "$V5/phase1_go" ]; then echo "no $V5/phase1_go: Phase 1 starts only after the det-v1 freeze and main's check of the code PR" >&2; exit 1; fi
  gpu_step() {  # <stage name> <margin GPU-h> <command...>: budget check, run, book the wall time on the v5 line whether it passed or failed
    local name=$1 margin=$2 t0 rc=0; shift 2
    $PY -m sbev.budget check --file v5 --stop "$STOP_H" --margin "$margin" --approved "$APPROVED" </dev/null
    t0=$(date +%s)
    "$@" </dev/null || rc=$?
    $PY -m sbev.budget add --file v5 --stage-name "$name" --seconds $(($(date +%s) - t0)) --approved "$APPROVED" </dev/null
    if [ "$rc" != 0 ]; then say "FAILED ($rc): $name"; return "$rc"; fi
  }
  blackwell() {  # <gpu index>: refuse anything but compute 12.0
    local cap
    cap=$(nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader | awk -F', ' -v g="$1" '$1 == g {print $2}')
    if [ "$cap" != "12.0" ]; then echo "GPU $1 has compute capability '${cap}', not 12.0: v5 columns train and forward on the Blackwell GPUs only" >&2; exit 1; fi
  }
  a6000() {  # <gpu index>: the heads' GPU type
    local cap
    cap=$(nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader | awk -F', ' -v g="$1" '$1 == g {print $2}')
    if [ "$cap" != "8.6" ]; then echo "GPU $1 has compute capability '${cap}', not 8.6: the radar-only heads run on the A6000s only (Po-Lin, 2026-11-13)" >&2; exit 1; fi
  }
  idle() {  # <gpu index>: refuse a GPU with an OpenPCDet job, another compute process, or utilization >= V5_BUSY_UTIL in any of 3 samples
    local uuid pid u k
    uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g="$1" '$1 == g {print $2}')
    for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u="$uuid" '$1 == u {print $2}'); do
      if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -Eq "envs/pcdet|run_lidar_detector|pcdet"; then
        echo "GPU $1 runs an OpenPCDet job (pid $pid): not taking it" >&2; exit 1
      fi
      echo "GPU $1 runs another compute process (pid $pid): not taking it" >&2; exit 1
    done
    for k in 1 2 3; do
      u=$(nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v g="$1" '$1 == g {print $2}')
      if [ "${u:-100}" -ge "${V5_BUSY_UTIL:-20}" ]; then echo "GPU $1 is busy ($u % utilization): not taking it" >&2; exit 1; fi
      [ "$k" = 3 ] || sleep "${V5_IDLE_SLEEP_S:-2}"
    done
  }
  column() {  # <gpu> <column> <fold> <seed>
    local gpu=$1 col=$2 fold=$3 seed=$4 split
    blackwell "$gpu"
    gpu_step "v5 train $col $fold s$seed (GPU $gpu)" 13 env CUDA_VISIBLE_DEVICES="$gpu" $PY -m sbev.train_v5 --column "$col" --fold "$fold" --seed "$seed" --device cuda:0
    for split in val test; do
      gpu_step "v5 forward $split $col $fold s$seed (GPU $gpu)" 0.6 env CUDA_VISIBLE_DEVICES="$gpu" $PY -m sbev.forward_v5 --column "$col" --fold "$fold" --seed "$seed" \
        --split "$split" --device cuda:0
    done
    say "MILESTONE v5 ${col}_${fold}_s$seed trained and forwarded"
  }
  train_head() {  # <gpu> <method> <fold>
    idle "$1"
    gpu_step "v5 head $2 $3 s0 (GPU $1)" 0.7 env CUDA_VISIBLE_DEVICES="$1" $PY -m detect.head_a3 train --method "$2" --fold "$3" --seed 0 --device cuda:0
  }
  case "$what" in
    heads)
      local gpu=$1 m f item t0 left stop_s=${V5_GRT5_A3_STOP_S:-7200}
      a6000 "$gpu"
      idle "$gpu"
      export IQ1M_DEGRADATION_CONFIG=$REPO/configs/degradation_v5.yaml
      t0=$(date +%s)
      for item in $($PY -m sbev.grt5 todo --set a3_fifth_train </dev/null); do
        left=$((stop_s - ($(date +%s) - t0)))
        if [ "$left" -le 0 ]; then echo "GRT-5 maps for the fifth R-GRT-5 heads passed $((stop_s / 3600)) GPU-h: stop and report" >&2; exit 1; fi
        gpu_step "v5 grt5 a3_fifth_train $item (GPU $gpu)" 0.5 timeout "$left" env CUDA_VISIBLE_DEVICES="$gpu" $PY -m sbev.grt5 run --set a3_fifth_train \
          --item "$item" --device cuda:0 || { echo "GRT-5 maps for the fifth R-GRT-5 heads stopped (exit $?; 124 = passed $((stop_s / 3600)) GPU-h): stop and report" >&2; exit 1; }
      done
      OMP_NUM_THREADS=1 nice -n 19 $PY -m sbev.grt5 combine --set a3_fifth_train --jobs 8 </dev/null
      for f in fifth central ptbreeze; do
        for m in r_grt r_cfar_5 r_cfar_1 r_cfar_occ r_ra; do train_head "$gpu" "$m" "$f"; done
      done
      for m in r_grt_5_mean r_grt_5_max; do train_head "$gpu" "$m" fifth; done
      say "V5 heads 1a DONE"
      ;;
    column)
      column "$@"
      say "V5 column $2_$3_s$4 DONE"
      ;;
    phase)
      local ph=$1 gpu=$2 runs x
      case "$ph" in
        1a) runs="c:0 cr_grt:0 cr_cfar:0" ;;
        1b) runs="cr_grt_5:0 cr_cfar_1:0" ;;
        1c) runs="cr_grt:1 cr_cfar:1" ;;
        *) echo "phase: $ph is not 1a, 1b or 1c" >&2; exit 2 ;;
      esac
      for x in $runs; do column "$gpu" "${x%:*}" fifth "${x#*:}"; done
      say "V5 phase $ph DONE"
      ;;
    *) echo "unknown: $what" >&2; exit 2 ;;
  esac
}

main "$@"
