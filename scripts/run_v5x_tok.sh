#!/bin/bash
# v5 extra 1, C+R-tok on fold fifth, seed 0 (docs/designs/v5-extra-rtok.md), under $V5_ROOT. Budget 15 GPU-h, stop 20 (Po-Lin, 2026-11-15, via main),
# booked on the `v5x` ledger line (wall time x 1 GPU per stage, failures too), checked before every GPU stage.
#   tokens <gpu>   the smoke S1-S4 tokens of fifth's test label rows (bev/grt_tokens_rows.py under configs/degradation_v5.yaml), stamped, then `check`
#   check          CPU: every token C+R-tok reads exists and sigmoid(Wt + b) matches the stored GRT map of its variant (sbev.data_v5x check)
#   smoke <gpu>    trainer (3 steps) and both forwards (--limit 8) under $V5_ROOT/v5x/smoke_*: crash test and speed, numbers not read
#   train <gpu>    sbev.train_v5x (25,000 steps); from V5X_RATE_STEPS (200) steps on, every 10 min of wall time (sbev.v5x_guard), it stops the trainer if
#                  the rate is below V5X_MIN_RATE (0.55 steps/s) or if the projected line total passes the stop
#   forward <gpu>  val then test detections (sbev.forward_v5x)
#   score          CPU, nice 19, 8 threads: scripts/v5x_tok_contrast.py -> $V5_ROOT/v5x/results/
#   all <gpu>      check, train, forward, score
# GPU stages refuse GPU 3 (C+R-CFAR s0 and the queued C+R-GRT s1), any GPU outside V5X_GPUS (default 2 for training and forwards; 0 1 2 for tokens), a GPU
# with another compute process or utilization >= 20 % in 3 samples, and, for training and forwards, anything but a Blackwell (compute 12.0; rule 15).
#   L=$IQ1M_DATA/scoreboard_v5/v5x/logs; tmux new -d -s v5x_tok "bash scripts/run_v5x_tok.sh all 2 >> $L/v5x_tok.log 2>&1"
set -euo pipefail

main() {
  source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
  local what=$1; shift
  unset IQ1M_FINAL_RUN V4_ROOT
  export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
  require_dir "$IQ1M_DATA"
  export V5_ROOT=${V5_ROOT:-$IQ1M_DATA/scoreboard_v5}
  export SCOREBOARD_ROOT=$V5_ROOT SCOREBOARD_PROFILE=v31
  local V5X=$V5_ROOT/v5x PY=$CAPSTONE_ROOT/envs/grt/bin/python STOP_H=${V5X_STOP_H:-20} APPROVED=15 TOK=$IQ1M_DATA/cache/grt_tokens/occ2d_small/v5x
  mkdir -p "$V5X/logs"
  say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
  gpu_step() {  # <stage name> <margin GPU-h> <command...>: budget check, run, book the wall time on the v5x line whether it passed or failed
    local name=$1 margin=$2 t0 rc=0; shift 2
    $PY -m sbev.budget check --file v5x --stop "$STOP_H" --margin "$margin" --approved "$APPROVED" </dev/null
    t0=$(date +%s)
    "$@" </dev/null || rc=$?
    $PY -m sbev.budget add --file v5x --stage-name "$name" --seconds $(($(date +%s) - t0)) --approved "$APPROVED" </dev/null
    if [ "$rc" != 0 ]; then say "FAILED ($rc): $name"; return "$rc"; fi
  }
  allowed() {  # <gpu> <allow-list>
    if [ "$1" = 3 ]; then echo "GPU 3 is not used by v5x (C+R-CFAR s0, then C+R-GRT s1)" >&2; exit 1; fi
    case " $2 " in *" $1 "*) ;; *) echo "GPU $1 is not in the allow-list ($2)" >&2; exit 1 ;; esac
  }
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
  check() { OMP_NUM_THREADS=8 nice -n 19 $PY -m sbev.data_v5x check --fold fifth </dev/null; }
  train() {  # <gpu>
    local gpu=$1 run=$V5X/runs/cr_tok_fifth_s0 pid rc=0 verdict
    allowed "$gpu" "${V5X_GPUS:-2}"; blackwell "$gpu"; idle "$gpu"
    [ -e "$run/trained.ok" ] && { say "cr_tok_fifth_s0 trained before"; return 0; }
    rm -f "$V5X/logs/train.pid"
    rate_guard() {  # <trainer pid>: polls sbev.v5x_guard for the whole run and stops the trainer on a "stop" verdict
      local skip start=$(date +%s)
      skip=$( [ -f "$run/log.jsonl" ] && wc -l < "$run/log.jsonl" || echo 0)
      rm -f "$V5X/logs/guard.json"
      while kill -0 "$1" 2>/dev/null; do
        verdict=$($PY -m sbev.v5x_guard --log "$run/log.jsonl" --skip-lines "$skip" --start-epoch "$start" --state "$V5X/logs/guard.json" \
          --after "${V5X_RATE_STEPS:-200}" --min-rate "${V5X_MIN_RATE:-0.55}" --stop "$STOP_H" </dev/null) || true
        case "$verdict" in
          stop*) echo "$verdict" >&2; kill "$1"; return 0 ;;
          ok*) echo "$verdict" ;;
        esac
        sleep "${V5X_POLL_S:-60}"
      done
    }
    gpu_step "v5x train cr_tok fifth s0 (GPU $gpu)" 13 bash -c '
      env CUDA_VISIBLE_DEVICES="$0" "$1" -m sbev.train_v5x --column cr_tok --fold fifth --seed 0 --device cuda:0 & echo $! > "$2"; wait $!' \
      "$gpu" "$PY" "$V5X/logs/train.pid" &
    pid=$!
    for _ in $(seq 120); do [ -s "$V5X/logs/train.pid" ] || ! kill -0 "$pid" 2>/dev/null && break; sleep 1; done
    [ -s "$V5X/logs/train.pid" ] && rate_guard "$(cat "$V5X/logs/train.pid")"
    wait "$pid" || rc=$?
    [ -e "$run/trained.ok" ] || { echo "cr_tok_fifth_s0 did not finish (exit $rc)" >&2; exit 1; }
  }
  forward() {  # <gpu>
    local gpu=$1 split
    allowed "$gpu" "${V5X_GPUS:-2}"; blackwell "$gpu"; idle "$gpu"
    for split in val test; do
      gpu_step "v5x forward $split cr_tok fifth s0 (GPU $gpu)" 1 env CUDA_VISIBLE_DEVICES="$gpu" $PY -m sbev.forward_v5x --column cr_tok --fold fifth --seed 0 \
        --split "$split" --device cuda:0
    done
  }
  score() {
    mkdir -p "$V5X/results"
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 nice -n 19 env CUDA_VISIBLE_DEVICES= $PY scripts/v5x_tok_contrast.py --fold fifth --seed 0 \
      --out "$V5X/results/cr_tok_fifth_s0.json" </dev/null
  }
  case "$what" in
    tokens)
      local gpu=$1 k v
      allowed "$gpu" "${V5X_GPUS:-0 1 2}"; idle "$gpu"
      export IQ1M_DEGRADATION_CONFIG=$REPO/configs/degradation_v5.yaml      # this stage only, never globally
      OMP_NUM_THREADS=8 nice -n 19 $PY -m sbev.data_v5x rows --fold fifth --rows-dir "$V5X/rows" </dev/null
      for k in 1 2 3 4; do
        v=smoke_s$k
        if [ -f "$TOK/$v/outdoor/fifth/meta.json" ]; then
          [ -f "$TOK/$v/outdoor/fifth/v5_degradation.json" ] || { echo "$TOK/$v/outdoor/fifth has meta.json but no stamp: remove it to rebuild" >&2; exit 1; }
          continue
        fi
        gpu_step "v5x tokens $v fifth (GPU $gpu)" 0.2 env CUDA_VISIBLE_DEVICES="$gpu" nice -n 10 $PY bev/grt_tokens_rows.py --variant "$v" --rows-dir "$V5X/rows" \
          --out "$TOK" --traces outdoor/fifth --device cuda:0 --workers 6
        $PY -c "import json, sys; from sbev.common_v5 import DEGRADATION_V5, config_sha256; json.dump({'IQ1M_DEGRADATION_CONFIG': str(DEGRADATION_V5), 'sha256': config_sha256(DEGRADATION_V5)}, open(sys.argv[1], 'w'), indent=1)" \
          "$TOK/$v/outdoor/fifth/v5_degradation.json" </dev/null
      done
      check
      say "V5X tokens DONE"
      ;;
    check) check; say "V5X check DONE" ;;
    smoke)
      local gpu=$1
      allowed "$gpu" "${V5X_GPUS:-2}"; blackwell "$gpu"; idle "$gpu"
      gpu_step "v5x smoke train cr_tok (GPU $gpu)" 0.2 env CUDA_VISIBLE_DEVICES="$gpu" $PY -m sbev.train_v5x --column cr_tok --fold fifth --seed 0 --smoke --device cuda:0
      local split
      for split in val test; do
        gpu_step "v5x smoke forward $split cr_tok (GPU $gpu)" 0.2 env CUDA_VISIBLE_DEVICES="$gpu" $PY -m sbev.forward_v5x --column cr_tok --fold fifth --seed 0 \
          --split "$split" --limit 8 --device cuda:0
      done
      say "V5X smoke DONE"
      ;;
    train) train "$1"; say "V5X train DONE" ;;
    forward) forward "$1"; say "V5X forward DONE" ;;
    score) score; say "V5X score DONE" ;;
    all)
      check
      train "$1"
      forward "$1"
      score
      say "V5X all DONE"
      ;;
    *) echo "unknown: $what" >&2; exit 2 ;;
  esac
}

main "$@"
