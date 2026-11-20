#!/bin/bash
# v5 robust training, option C (docs/designs/v5-robust-train.md; approved by Po-Lin 2026-11-19 via main: "好", "現在一邊跑"): C+L and C+L+R-GRT retrained with
# modality dropout and degradation augmentation, fold fifth, seed 0. Ledger line `v5r`: approved 56 GPU-h, hard stop 62 (checked before every GPU stage).
#   plan                    CPU: the assignment and the rows to build (sbev.v5r_build plan)
#   pinhole | lidar | camera   CPU, nice 19, one thread per process, V5R_JOBS (8) processes, raw reads V5R_MBPS (25) MB/s; camera after depth
#   depth <gpu> | radar <gpu>  build on an A6000 (V5R_BUILD_GPUS "0 1"), V5R_BUILD_MEM_GB (16) bound, neighbour guard; several GPUs share the list (claims)
#   verify                  CPU: every planned group is built (finished, rows as planned, radar stamped) -> $V5_ROOT/v5r/build.ok
#   check-radar <gpu>       GRT rows-only builder against v5's rebuilt test rows (central rain S1, 64 rows)
#   smoke <gpu> <column>    3 training steps and both forwards (--limit 8) under $V5_ROOT/v5r/smoke_*: crash test, numbers not read
#   train <column>          wait for a quiet Blackwell card (>= 50 GB free, utilization <= 10 % in 30 samples over 15 min; no shared compute), then train
#                           there under the 35 GB bound, the neighbour guard, the contention watchdog and sbev.v5r_guard (floor 0.25 steps/s over 2 h, line
#                           training stop 61.3); a second training starts only if sbev.v5r_guard projects the pair plus forwards within 56; then forwards
#   forward <gpu> <column>  val and test forwards at the 45 GB bound (>= 25 GB left free)
#   score                   CPU: scripts/v5r_contrast.py
# After any stop other than the end the stage exits non-zero with the reason in the log (no automatic retry).
#   L=$IQ1M_DATA/scoreboard_v5/v5r/logs; tmux new -d -s v5r_clr "bash scripts/run_v5r.sh train cl_r_grt_v5r >> $L/train_cl_r_grt_v5r.log 2>&1"
set -euo pipefail

main() {
  source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
  local what=$1; shift
  unset IQ1M_FINAL_RUN V4_ROOT
  export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
  require_dir "$IQ1M_DATA"
  export V5_ROOT=${V5_ROOT:-$IQ1M_DATA/scoreboard_v5}
  export SCOREBOARD_ROOT=$V5_ROOT SCOREBOARD_PROFILE=v31
  local V5R=$V5_ROOT/v5r PY=$CAPSTONE_ROOT/envs/grt/bin/python DPY=$CAPSTONE_ROOT/envs/depth/bin/python STOP_H=62 APPROVED=56
  local L=$V5R/logs
  mkdir -p "$L" "$V5R/results"
  export PYTHONPATH=$REPO/scripts/v5r_memcap PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  say() { echo "===== $(date '+%m-%d %H:%M %Z') $*"; }
  gpu_step() {  # <stage name> <margin GPU-h> <command...>
    local name=$1 margin=$2 t0 rc=0; shift 2
    $PY -m sbev.budget check --file v5r --stop "$STOP_H" --margin "$margin" --approved "$APPROVED" </dev/null
    t0=$(date +%s)
    "$@" </dev/null || rc=$?
    $PY -m sbev.budget add --file v5r --stage-name "$name" --seconds $(($(date +%s) - t0)) --approved "$APPROVED" </dev/null
    if [ "$rc" != 0 ]; then say "FAILED ($rc): $name"; return "$rc"; fi
  }
  cpu() { OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= nice -n 19 ionice -c3 "$@" </dev/null; }
  gpu_mem() {  # <gpu>: "used free util ours" (MiB, %); ours = our processes on it (the other tenants' are not visible from this container)
    local bus used free u ours
    read -r bus used free u < <(nvidia-smi -i "$1" --query-gpu=pci.bus_id,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    ours=$(nvidia-smi --query-compute-apps=gpu_bus_id,used_memory --format=csv,noheader,nounits | awk -F', ' -v b="$bus" '$1 == b {s += $2} END {print s + 0}')
    echo "$used $free $u $ours"
  }
  cap_of() { nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader | awk -F', ' -v g="$1" '$1 == g {print $2}'; }
  quiet() {  # <gpu> <samples> <min free MiB> <max util %>: 0 if every sample (30 s apart) meets both
    local k used free u ours
    for k in $(seq "$2"); do
      read -r used free u ours < <(gpu_mem "$1")
      { [ "$free" -ge "$3" ] && [ "$u" -le "$4" ]; } || return 1
      [ "$k" = "$2" ] || sleep "${V5R_QUIET_SLEEP_S:-30}"
    done
  }
  neighbour_guard() {  # <gpu> <label> <pgrep pattern> <tenant MiB at start>: stop ours if free < 15 GB, or the tenant grows by > 10 GB (3 samples)
    local g=$1 label=$2 pat=$3 base=$4 used free u ours ten peak=0 p k ok
    while :; do
      pgrep -f -- "$pat" >/dev/null || { sleep 20; continue; }
      read -r used free u ours < <(gpu_mem "$g"); [ "$ours" -gt "$peak" ] && peak=$ours
      if [ "$ours" = 0 ] && [ "$peak" -gt 0 ]; then sleep 60; continue; fi
      ten=$((used - ours)); [ "$ours" -gt 0 ] && [ "$ours" -lt $((peak - 2048)) ] && ten=$((used - peak))
      echo "$(date '+%m-%d %H:%M') gpu $g ours $ours MiB (peak $peak) tenant $ten MiB (start $base) free $free MiB util $u %" >> "$L/neighbour_$label.log"
      ok=0
      if [ "$free" -lt 15360 ]; then ok=1
      elif [ $((ten - base)) -gt 10240 ]; then
        ok=1
        for k in 1 2; do
          sleep 20; read -r used free u ours < <(gpu_mem "$g"); ten=$((used - ours)); [ "$ours" -lt $((peak - 2048)) ] && ten=$((used - peak))
          echo "$(date '+%m-%d %H:%M:%S') confirm $k: ours $ours tenant $ten free $free" >> "$L/neighbour_$label.log"
          [ "$free" -lt 15360 ] && break
          [ "$ours" -gt 0 ] && [ $((ten - base)) -gt 10240 ] || { ok=0; break; }
        done
      fi
      if [ "$ok" = 1 ]; then
        echo "$(date '+%m-%d %H:%M') NEIGHBOUR STOP: free $free MiB, tenant $ten MiB (start $base)" >> "$L/neighbour_$label.log"
        touch "$L/neighbour_$label.stopped"
        for p in $(pgrep -f -- "$pat"); do grep -qa "sbev" "/proc/$p/cmdline" && kill "$p"; done
        return 0
      fi
      sleep 60
    done
  }
  guarded() {  # <gpu> <label> <pgrep pattern> <stage name> <margin> <command...>: gpu_step with the neighbour guard beside it
    local g=$1 label=$2 pat=$3 used free u ours ngp rc=0; shift 3
    read -r used free u ours < <(gpu_mem "$g")
    rm -f "$L/neighbour_$label.stopped"
    neighbour_guard "$g" "$label" "$pat" $((used - ours)) & ngp=$!
    gpu_step "$@" || rc=$?
    kill "$ngp" 2>/dev/null || true
    [ -e "$L/neighbour_$label.stopped" ] && { say "$label stopped by the neighbour guard on GPU $g"; return 4; }
    return "$rc"
  }
  build_gpu() {  # <gpu>: an allowed build GPU with >= 20 GB free and no compute neighbour now (5 samples)
    case " ${V5R_BUILD_GPUS:-0 1} " in *" $1 "*) ;; *) echo "GPU $1 is not a build GPU (${V5R_BUILD_GPUS:-0 1})" >&2; exit 1 ;; esac
    quiet "$1" 5 20480 "${V5R_BUILD_UTIL:-30}" || { echo "GPU $1 is busy: not taking it" >&2; exit 3; }
  }
  case "$what" in
    plan) cpu $PY -m sbev.v5r_build plan; say "V5R plan DONE" ;;
    pinhole|lidar|camera)
      unset IQ1M_DEGRADATION_CONFIG
      cpu $PY -m sbev.v5r_build "$what" --jobs "${V5R_JOBS:-8}" --mbps "${V5R_MBPS:-25}"
      say "V5R $what DONE"
      ;;
    depth)
      local g=$1; build_gpu "$g"
      unset IQ1M_DEGRADATION_CONFIG
      V5R_MEM_GB=${V5R_BUILD_MEM_GB:-16} HF_HOME=$CAPSTONE_ROOT/data/hf OMP_NUM_THREADS=4 guarded "$g" "depth$g" "sbev.v5r_build depth" "v5r depth (GPU $g)" 2 \
        env CUDA_VISIBLE_DEVICES="$g" nice -n 10 $DPY -m sbev.v5r_build depth --claim
      say "V5R depth $g DONE"
      ;;
    radar|check-radar)
      local g=$1; build_gpu "$g"
      export IQ1M_DEGRADATION_CONFIG=$REPO/configs/degradation_v5.yaml
      if [ "$what" = radar ]; then
        V5R_MEM_GB=${V5R_BUILD_MEM_GB:-16} OMP_NUM_THREADS=4 guarded "$g" "radar$g" "sbev.v5r_build radar" "v5r radar (GPU $g)" 1 \
          env CUDA_VISIBLE_DEVICES="$g" nice -n 10 $PY -m sbev.v5r_build radar --claim --mbps "${V5R_MBPS:-25}"
      else
        V5R_MEM_GB=${V5R_BUILD_MEM_GB:-16} OMP_NUM_THREADS=4 guarded "$g" "radar$g" "sbev.v5r_build check" "v5r check radar (GPU $g)" 0.1 \
          env CUDA_VISIBLE_DEVICES="$g" nice -n 10 $PY -m sbev.v5r_build check radar --trace outdoor/shadyside.central --cond rain_s1 --limit 64 --scratch "$V5R/check_radar"
      fi
      say "V5R $what $g DONE"
      ;;
    verify) cpu $PY -m sbev.v5r_build verify && touch "$V5R/build.ok"; say "V5R build verified" ;;
    smoke)
      local g=$1 col=$2 split
      [ -e "$V5R/build.ok" ] || { echo "the v5r build is not verified" >&2; exit 1; }
      [ "$(cap_of "$g")" = 12.0 ] || { echo "GPU $g is not a Blackwell" >&2; exit 1; }
      quiet "$g" 5 51200 10 || { echo "GPU $g is busy: not taking it" >&2; exit 3; }
      V5R_MEM_GB=35 guarded "$g" "smoke" "-m sbev\.(train|forward)_v5r --column $col" "v5r smoke train $col (GPU $g)" 0.2 \
        env CUDA_VISIBLE_DEVICES="$g" $PY -m sbev.train_v5r --column "$col" --fold fifth --seed 0 --smoke --device cuda:0
      for split in val test; do
        V5R_MEM_GB=35 V5R_FWD_MEM_GB=45 guarded "$g" "smoke" "-m sbev\.(train|forward)_v5r --column $col" "v5r smoke forward $split $col (GPU $g)" 0.2 \
          env CUDA_VISIBLE_DEVICES="$g" $PY -m sbev.forward_v5r --column "$col" --fold fifth --seed 0 --split "$split" --limit 8 --device cuda:0
      done
      say "V5R smoke $col DONE"
      ;;
    train) train_column "$1" ;;
    forward) forward_column "$1" "$2" ;;
    score)
      OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 nice -n 19 env CUDA_VISIBLE_DEVICES= $PY scripts/v5r_contrast.py --fold fifth --seed 0 \
        --out "$V5R/results/v5r_fifth_s0.json" </dev/null
      say "V5R score DONE"
      ;;
    *) echo "unknown: $what" >&2; exit 2 ;;
  esac
}

forward_column() {  # <gpu> <column>
  local g=$1 col=$2 split
  for split in val test; do
    V5R_MEM_GB=35 V5R_FWD_MEM_GB=45 guarded "$g" "fwd_$col" "-m sbev\.forward_v5r --column $col" "v5r forward $split $col fifth s0 (GPU $g)" 1 \
      env CUDA_VISIBLE_DEVICES="$g" $PY -m sbev.forward_v5r --column "$col" --fold fifth --seed 0 --split "$split" --device cuda:0
  done
  say "MILESTONE v5r ${col}_fifth_s0 forwarded"
}

take_card() {  # <samples>: claim a Blackwell card (2 or 3) quiet over <samples> x 30 s (>= 50 GB free, utilization <= 10 %); prints it
  local c
  while :; do
    for c in 2 3; do
      mkdir "$L/claim_gpu$c" 2>/dev/null || continue
      if [ "$(cap_of "$c")" = 12.0 ] && quiet "$c" "$1" 51200 10; then echo "$c"; return 0; fi
      rmdir "$L/claim_gpu$c"
    done
    sleep 120
  done
}

train_column() {  # <column>: wait for the build, the projection (second run) and a quiet card; train; forward
  local col=$1 run=$V5R/runs/${1}_fifth_s0 g first start skip gp rc=0
  [ -e "$run/trained.ok" ] && say "${col} trained before"
  until [ -e "$V5R/build.ok" ]; do sleep 300; done
  if [ ! -e "$run/trained.ok" ]; then
    # the second run starts only once the first has a measured rate (300 steps) and the pair plus forwards projects within the approval
    if mkdir "$L/first_run" 2>/dev/null; then
      echo "$col" > "$L/first_run/column"
    else
      until [ -s "$L/first_run/column" ]; do sleep 5; done
      first=$(cat "$L/first_run/column")
      if [ "$first" != "$col" ]; then
        until [ -e "$V5R/runs/${first}_fifth_s0/trained.ok" ] || [ "$({ cat "$V5R/runs/${first}_fifth_s0/log.jsonl" 2>/dev/null || true; } | grep -c steps_per_s || true)" -ge 6 ]; do sleep 120; done
        if ! $PY -m sbev.v5r_guard project --new "$col" --limit "$APPROVED" </dev/null; then say "$col not started: the projection passes $APPROVED GPU-h (tell main)"; exit 5; fi
      fi
    fi
    g=$(take_card 30)
    say "$col on GPU $g (quiet for 15 min; tenant $(read -r u f t o < <(gpu_mem "$g"); echo $((u - o))) MiB); line $($PY -m sbev.budget show --file v5r </dev/null | tail -1)"
    start=$(date +%s); skip=$( [ -f "$run/log.jsonl" ] && wc -l < "$run/log.jsonl" || echo 0 )
    $PY - "$L/active.json" "$col" "$run/log.jsonl" "$skip" "$start" "$g" <<'EOF'
import fcntl, json, sys
p, col, log, skip, start, g = sys.argv[1:]
with open(p + ".lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    try:
        d = json.load(open(p))
    except FileNotFoundError:
        d = {}
    d[col] = {"log": log, "skip": int(skip), "start": float(start), "gpu": int(g)}
    json.dump(d, open(p, "w"), indent=1)
EOF
    rm -f "$L/guard_$col.json" "$L/guard_$col.stopped" "$L/contention_$col.stopped" "$L/train_$col.pid"
    watch_run "$col" "$run" "$g" "$start" &
    gp=$!
    V5R_MEM_GB=35 guarded "$g" "train_$col" "-m sbev\.train_v5r --column $col" "v5r train $col fifth s0 (GPU $g)" 1 bash -c '
      env CUDA_VISIBLE_DEVICES="$0" "$1" -m sbev.train_v5r --column "$3" --fold fifth --seed 0 --device cuda:0 & echo $! > "$2"; wait $!' \
      "$g" "$PY" "$L/train_$col.pid" "$col" || rc=$?
    kill "$gp" 2>/dev/null || true
    $PY - "$L/active.json" "$col" <<'EOF'
import fcntl, json, sys
p, col = sys.argv[1:]
with open(p + ".lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    d = json.load(open(p))
    d.pop(col, None)
    json.dump(d, open(p, "w"), indent=1)
EOF
    if [ ! -e "$run/trained.ok" ]; then
      rmdir "$L/claim_gpu$g" 2>/dev/null || true
      [ -e "$L/guard_$col.stopped" ] && { say "$col stopped by sbev.v5r_guard: $(cat "$L/guard_$col.stopped") (tell main)"; exit 1; }
      [ -e "$L/contention_$col.stopped" ] && { say "$col stopped by the contention watchdog on GPU $g (a tenant computing?): tell main"; exit 1; }
      [ "$rc" = 4 ] && { say "$col stopped by the neighbour guard on GPU $g: tell main (no automatic retry)"; exit 1; }
      say "$col did not finish on GPU $g (exit $rc): tell main"; exit 1
    fi
  else
    g=$(take_card 10)
  fi
  forward_column "$g" "$col"
  rmdir "$L/claim_gpu$g" 2>/dev/null || true
  say "V5R $col DONE"
}

watch_run() {  # <column> <run dir> <gpu> <start epoch>: sbev.v5r_guard every 4 min; contention watchdog (4 rows under V5R_CONTEND_RATE at >= 90 % util)
  local col=$1 run=$2 g=$3 start=$4 pid i=0 v last= lt= row t m n k0 um gaps=() us=()
  until [ -s "$L/train_$col.pid" ]; do sleep 5; done
  pid=$(cat "$L/train_$col.pid")
  while kill -0 "$pid" 2>/dev/null; do
    if [ $((i % 16)) = 0 ]; then
      v=$($PY -m sbev.v5r_guard watch --column "$col" --state "$L/guard_$col.json" </dev/null) || true
      case "$v" in
        stop*) echo "$(date '+%m-%d %H:%M') $v" >> "$L/guard_$col.log"; echo "$v" > "$L/guard_$col.stopped"; kill "$pid"; return 0 ;;
        ok*) echo "$(date '+%m-%d %H:%M') $v" >> "$L/guard_$col.log" ;;
      esac
    fi
    i=$((i + 1))
    row=$(grep '"lr"' "$run/log.jsonl" 2>/dev/null | tail -n 1 | cut -c1-24) || true
    t=$(date +%s); us+=("$(nvidia-smi -i "$g" --query-gpu=utilization.gpu --format=csv,noheader,nounits)")
    if [ -n "$row" ] && [ "$row" != "$last" ]; then
      [ -n "$lt" ] && [ $((t - lt)) -le 600 ] && [ $((t - start)) -ge 1200 ] && gaps+=($((t - lt)))
      last=$row; lt=$t
      if [ ${#gaps[@]} -ge 4 ]; then
        m=$(( (gaps[-1] + gaps[-2] + gaps[-3] + gaps[-4]) / 4 ))
        n=${#us[@]}; k0=$(( n > 40 ? n - 40 : 0 )); um=$(printf '%s\n' "${us[@]:$k0}" | awk '{s+=$1} END{printf "%d", s/NR}')
        if [ "$m" -gt "$(awk -v r="${V5R_CONTEND_RATE:-0.40}" 'BEGIN{printf "%d", 50 / r}')" ] && [ "$um" -ge 90 ]; then
          echo "$(date '+%m-%d %H:%M') contention watchdog: 50 steps took $m s on average over the last 4 rows at $um % utilization: stop" >> "$L/guard_$col.log"
          touch "$L/contention_$col.stopped"; kill "$pid"; return 0
        fi
      fi
    fi
    sleep 15
  done
}

main "$@"
