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
# Not here: the radar-only heads of section 7 (Amendment A's head code is not on master).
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
  case "$what" in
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
