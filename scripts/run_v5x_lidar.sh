#!/bin/bash
# v5 extra 2, C+L and C+L+R on fold fifth, seed 0 (docs/designs/v5-extra-lidar.md), under $V5_ROOT. Budget 27 GPU-h, stop 33 (Po-Lin, 2026-11-15, via main);
# booked on the `v5x` line, whose combined approval is 42 and combined stop 53 (V5X_STOP_H), checked before every GPU stage and by the training guard.
#   smoke <gpu> <column>   trainer (3 steps) and both forwards (--limit 8) under $V5_ROOT/v5x/smoke_*: crash test, numbers not read; any idle GPU
#   cl <gpu>               C+L: train (sbev.train_v5xl), val and test forwards (sbev.forward_v5xl)
#   clr <gpu>              C+L+R: the front-end rule first (scripts/v5x_frontend.py: tokens if C+R-tok's clean VRU near S0 AP > C+R-GRT's, tokens by
#                          default if C+R-tok is not scored yet), then train and forward that column
#   score <clr column>     CPU, nice 19, 8 threads: scripts/v5x_lidar_contrast.py
# Training and forwards refuse any GPU outside V5X_GPUS (default "2 3"), a busy GPU (another compute process, or utilization >= 20 % in 3 samples) and
# anything but a Blackwell (compute 12.0; rule 15, every v5 column on one GPU type). During training sbev.v5x_guard stops the trainer below
# V5X_MIN_RATE (0.55 steps/s, over 10 min of wall time) or when the projected line total passes the stop.
#   L=$IQ1M_DATA/scoreboard_v5/v5x/logs; tmux new -d -s v5x_cl "bash scripts/run_v5x_lidar.sh cl 3 >> $L/v5x_cl.log 2>&1"
set -euo pipefail

main() {
  source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
  local what=$1; shift
  unset IQ1M_FINAL_RUN V4_ROOT
  export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
  require_dir "$IQ1M_DATA"
  export V5_ROOT=${V5_ROOT:-$IQ1M_DATA/scoreboard_v5}
  export SCOREBOARD_ROOT=$V5_ROOT SCOREBOARD_PROFILE=v31
  local V5X=$V5_ROOT/v5x PY=$CAPSTONE_ROOT/envs/grt/bin/python STOP_H=${V5X_STOP_H:-53} APPROVED=42
  mkdir -p "$V5X/logs" "$V5X/results"
  say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
  gpu_step() {  # <stage name> <margin GPU-h> <command...>
    local name=$1 margin=$2 t0 rc=0; shift 2
    $PY -m sbev.budget check --file v5x --stop "$STOP_H" --margin "$margin" --approved "$APPROVED" </dev/null
    t0=$(date +%s)
    "$@" </dev/null || rc=$?
    $PY -m sbev.budget add --file v5x --stage-name "$name" --seconds $(($(date +%s) - t0)) --approved "$APPROVED" </dev/null
    if [ "$rc" != 0 ]; then say "FAILED ($rc): $name"; return "$rc"; fi
  }
  allowed() { case " ${V5X_GPUS:-2 3} " in *" $1 "*) ;; *) echo "GPU $1 is not in the allow-list (${V5X_GPUS:-2 3})" >&2; exit 1 ;; esac; }
  blackwell() {
    local cap
    cap=$(nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader | awk -F', ' -v g="$1" '$1 == g {print $2}')
    if [ "$cap" != "12.0" ]; then echo "GPU $1 has compute capability '${cap}', not 12.0: v5 fusion columns train and forward on the Blackwell GPUs only" >&2; exit 1; fi
  }
  idle() {
    local uuid pid u k
    uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g="$1" '$1 == g {print $2}')
    for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u="$uuid" '$1 == u {print $2}'); do
      echo "GPU $1 runs another compute process (pid $pid): not taking it" >&2; exit 1
    done
    for k in 1 2 3; do
      u=$(nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v g="$1" '$1 == g {print $2}')
      if [ "${u:-100}" -ge "${V5_BUSY_UTIL:-20}" ]; then echo "GPU $1 is busy ($u % utilization): not taking it" >&2; exit 1; fi
      [ "$k" = 3 ] || sleep "${V5_IDLE_SLEEP_S:-2}"
    done
  }
  train() {  # <gpu> <column>
    local gpu=$1 col=$2 run=$V5X/runs/${2}_fifth_s0 pid rc=0 verdict pidf=$V5X/logs/train_$2.pid
    [ -e "$run/trained.ok" ] && { say "${col}_fifth_s0 trained before"; return 0; }
    rm -f "$pidf"
    guard() {
      local skip start=$(date +%s) state=$V5X/logs/guard_$col.json
      skip=$( [ -f "$run/log.jsonl" ] && wc -l < "$run/log.jsonl" || echo 0)
      rm -f "$state"
      while kill -0 "$1" 2>/dev/null; do
        verdict=$($PY -m sbev.v5x_guard --log "$run/log.jsonl" --skip-lines "$skip" --start-epoch "$start" --state "$state" \
          --after "${V5X_RATE_STEPS:-200}" --min-rate "${V5X_MIN_RATE:-0.55}" --stop "$STOP_H" </dev/null) || true
        case "$verdict" in
          stop*) echo "$verdict" >&2; kill "$1"; return 0 ;;
          ok*) echo "$verdict" ;;
        esac
        sleep "${V5X_POLL_S:-60}"
      done
    }
    gpu_step "v5x train $col fifth s0 (GPU $gpu)" 13 bash -c '
      env CUDA_VISIBLE_DEVICES="$0" "$1" -m sbev.train_v5xl --column "$3" --fold fifth --seed 0 --device cuda:0 & echo $! > "$2"; wait $!' \
      "$gpu" "$PY" "$pidf" "$col" &
    pid=$!
    for _ in $(seq 120); do [ -s "$pidf" ] || ! kill -0 "$pid" 2>/dev/null && break; sleep 1; done
    [ -s "$pidf" ] && guard "$(cat "$pidf")"
    wait "$pid" || rc=$?
    [ -e "$run/trained.ok" ] || { echo "${col}_fifth_s0 did not finish (exit $rc)" >&2; exit 1; }
  }
  column() {  # <gpu> <column>
    local split
    allowed "$1"; blackwell "$1"; idle "$1"
    train "$1" "$2"
    for split in val test; do
      gpu_step "v5x forward $split $2 fifth s0 (GPU $1)" 1 env CUDA_VISIBLE_DEVICES="$1" $PY -m sbev.forward_v5xl --column "$2" --fold fifth --seed 0 \
        --split "$split" --device cuda:0
    done
    say "MILESTONE v5x ${2}_fifth_s0 trained and forwarded"
  }
  case "$what" in
    smoke)
      local gpu=$1 col=$2 split
      idle "$gpu"
      gpu_step "v5x smoke train $col (GPU $gpu)" 0.2 env CUDA_VISIBLE_DEVICES="$gpu" $PY -m sbev.train_v5xl --column "$col" --fold fifth --seed 0 --smoke --device cuda:0
      for split in val test; do
        gpu_step "v5x smoke forward $split $col (GPU $gpu)" 0.2 env CUDA_VISIBLE_DEVICES="$gpu" $PY -m sbev.forward_v5xl --column "$col" --fold fifth --seed 0 \
          --split "$split" --limit 8 --device cuda:0
      done
      say "V5X smoke $col DONE"
      ;;
    cl) column "$1" c_l; say "V5X cl DONE" ;;
    clr)
      local gpu=$1 col
      allowed "$gpu"; blackwell "$gpu"; idle "$gpu"
      col=$(OMP_NUM_THREADS=8 nice -n 19 env CUDA_VISIBLE_DEVICES= $PY scripts/v5x_frontend.py --out "$V5X/results/frontend.json" </dev/null | tail -1)
      case "$col" in cl_r_tok|cl_r_grt) ;; *) echo "front-end rule gave '$col'" >&2; exit 1 ;; esac
      say "C+L+R front end: $col ($V5X/results/frontend.json)"
      column "$gpu" "$col"
      say "V5X clr DONE"
      ;;
    score)
      OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 nice -n 19 env CUDA_VISIBLE_DEVICES= $PY scripts/v5x_lidar_contrast.py --clr "$1" --fold fifth --seed 0 \
        --out "$V5X/results/cl_fifth_s0.json" </dev/null
      say "V5X score DONE"
      ;;
    *) echo "unknown: $what" >&2; exit 2 ;;
  esac
}

main "$@"
