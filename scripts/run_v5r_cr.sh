#!/bin/bash
# The robust C+R pair (docs/designs/v5-robust-train.md section 0a, amendment 1; Po-Lin 2026-11-23 via main: "批准 42"): cr_grt_v5r and cr_cfar_v5r,
# v5r option C, fold fifth, seed 0. Ledger line `v5rcr`: 42 GPU-h, also the hard stop; trainings stop at 41.3 (sbev.v5r_cr_guard).
#   plan                 CPU: rows files of the degraded CFAR build (sbev.v5r_cr_build plan)
#   check-cfar           CPU: the CFAR builder on 64 of v5's rebuilt test rows (shadyside.central, rain S1) against v5's cache, exactly
#   cfar                 CPU (server5, rule 15): every planned (condition, trace) group, bev/cfar_to_bev.py --meta --sweeps 5 under degradation_v5.yaml,
#                        nice 19, pinned to V5RCR_CPUS (8 cores), V5RCR_CFAR_JOBS (8) workers; each group stamped; then verify -> cr/cfar_build.ok
#   verify               CPU: sbev.v5r_cr_build verify
#   pair                 GPU: smoke, train and forward cr_grt_v5r, then cr_cfar_v5r (after cfar_build.ok), one at a time, each stage on a quiet Blackwell
#                        card (30 samples over 15 min: >= 50 GB free, utilization <= 10 %, none of ours, foreign <= 4 GB and flat within 256 MiB) under its
#                        memory cap (training V5RCR_TRAIN_MEM_GB, default 35, with cap + 15 GB free; forwards 45 GB with >= 70 GB free) and the neighbour guard; the training also under sbev.v5r_cr_guard
#                        (every 4 min) and the contention watchdog. Every GPU stage first checks booked + its estimate <= 42 and books on `v5rcr`.
#   score | chart        CPU: scripts/v5r_cr_contrast.py, eval/v5r_cr_chart.py
# A neighbour-guard stop releases the card, waits 15 min and resumes (up to 3 times per stage); any other stop exits non-zero with "tell main".
#   L=$IQ1M_DATA/scoreboard_v5/v5r/cr/logs; tmux new -d -s v5rcr "bash scripts/run_v5r_cr.sh pair >> $L/pair.log 2>&1"
set -euo pipefail

main() {
  source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
  local what=$1; shift
  unset IQ1M_FINAL_RUN V4_ROOT IQ1M_DEGRADATION_CONFIG
  export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
  require_dir "$IQ1M_DATA"
  export V5_ROOT=${V5_ROOT:-$IQ1M_DATA/scoreboard_v5}
  export SCOREBOARD_ROOT=$V5_ROOT SCOREBOARD_PROFILE=v31
  V5R=$V5_ROOT/v5r CR=$V5_ROOT/v5r/cr PY=$CAPSTONE_ROOT/envs/grt/bin/python CFAR=$CAPSTONE_ROOT/envs/cfar/bin/python
  L=$CR/logs VL=$V5_ROOT/v5r/logs TRAIN_MEM_GB=${V5RCR_TRAIN_MEM_GB:-35}   # training cap (GB); amendment 2 sets it for the formal runs
  export PYTHONPATH=$REPO/scripts/v5r_memcap:$REPO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  mkdir -p "$L" "$CR/results"
  case "$what" in
    plan) cpu $PY -m sbev.v5r_cr_build plan; say "V5RCR plan DONE" ;;
    check-cfar)
      rm -rf "$CR/check"
      cpu $PY -m sbev.v5r_cr_build check --rows-out "$CR/check/rows.npy" --trace outdoor/shadyside.central --limit 64
      IQ1M_DEGRADATION_CONFIG=$REPO/configs/degradation_v5.yaml cpu $CFAR bev/cfar_to_bev.py --meta --rows "$CR/check/rows.npy" --sweeps 5 --az-sign -1 \
        --batch 4 --jobs "${V5RCR_CFAR_JOBS:-8}" --degrade rain_s1 --out "$CR/check/cfar_meta" --traces outdoor/shadyside.central
      cpu $PY -m sbev.v5r_cr_build check --scratch "$CR/check/cfar_meta" --trace outdoor/shadyside.central --cond rain_s1
      say "V5RCR check-cfar DONE"
      ;;
    cfar)
      local c t rows out
      while read -r c t rows out; do
        say "CFAR $c $t"
        IQ1M_DEGRADATION_CONFIG=$REPO/configs/degradation_v5.yaml cpu $CFAR bev/cfar_to_bev.py --meta --rows "$rows" --sweeps 5 --az-sign -1 --batch 4 \
          --jobs "${V5RCR_CFAR_JOBS:-8}" --degrade "$c" --out "$out" --traces "$t"
        IQ1M_DEGRADATION_CONFIG=$REPO/configs/degradation_v5.yaml cpu $PY -c "import sys; from sbev.common_v5 import stamp; stamp(sys.argv[1])" "$out/$t"
      done < <(cpu $PY -m sbev.v5r_cr_build jobs)
      cpu $PY -m sbev.v5r_cr_build verify
      say "V5RCR cfar DONE"
      ;;
    verify) cpu $PY -m sbev.v5r_cr_build verify; say "V5RCR verify DONE" ;;
    pair) pair ;;
    score)
      OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 nice -n 19 env CUDA_VISIBLE_DEVICES= $PY scripts/v5r_cr_contrast.py --out "$CR/results/v5r_cr_fifth_s0.json" </dev/null
      say "V5RCR score DONE"
      ;;
    chart) nice -n 19 env CUDA_VISIBLE_DEVICES= $PY eval/v5r_cr_chart.py "$CR/results/v5r_cr_fifth_s0.json" "$CR/results/v5r_cr_fifth_s0.png" </dev/null; say "V5RCR chart DONE" ;;
    *) echo "unknown: $what" >&2; exit 2 ;;
  esac
}

say() { echo "===== $(date '+%m-%d %H:%M %Z') $*"; }
cpu() { OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= nice -n 19 ionice -c3 taskset -c "${V5RCR_CPUS:-0-7}" "$@" </dev/null; }
gpu_mem() {  # <gpu>: "used free util ours" (MiB, %); ours = our processes on it (the other tenants' are not visible from this container)
  local bus used free u ours
  read -r bus used free u < <(nvidia-smi -i "$1" --query-gpu=pci.bus_id,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  ours=$(nvidia-smi --query-compute-apps=gpu_bus_id,used_memory --format=csv,noheader,nounits | awk -F', ' -v b="$bus" '$1 == b {s += $2} END {print s + 0}')
  echo "$used $free $u $ours"
}
cap_of() { nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader | awk -F', ' -v g="$1" '$1 == g {print $2}'; }
quiet() {  # <gpu> <samples> <min free MiB> <max util %>: every sample (30 s apart) meets the quiet rule, foreign memory <= 4 GB and flat within 256 MiB
  local k used free u ours f lo= hi=
  for k in $(seq "$2"); do
    read -r used free u ours < <(gpu_mem "$1")
    f=$((used - ours)); { [ -z "$lo" ] || [ "$f" -lt "$lo" ]; } && lo=$f; { [ -z "$hi" ] || [ "$f" -gt "$hi" ]; } && hi=$f
    { [ "$free" -ge "$3" ] && [ "$u" -le "$4" ] && [ "$ours" = 0 ] && [ "$f" -le 4096 ] && [ $((hi - lo)) -le 256 ]; } \
      || { echo "$(date '+%m-%d %H:%M') GPU $1 sample $k: used $used free $free MiB util $u % ours $ours foreign $f (window $lo..$hi)" >> "$L/quiet_gpu$1.log"; return 1; }
    [ "$k" = "$2" ] || sleep "${V5RCR_QUIET_SLEEP_S:-30}"
  done
  echo "$(date '+%m-%d %H:%M') GPU $1 quiet: foreign $lo..$hi MiB over $2 samples" >> "$L/quiet_gpu$1.log"
}
take_card() {  # sets G: a Blackwell card whose v5r claim is free and that is quiet over 30 samples; no time limit
  local g
  while :; do
    for g in ${V5RCR_GPUS:-2 3}; do   # card order; amendment 2 prefers GPU 3 (no tenant)
      [ "$(cap_of "$g")" = 12.0 ] || continue
      mkdir "$VL/claim_gpu$g" 2>/dev/null || continue
      if quiet "$g" 30 51200 10; then G=$g; return 0; fi
      rmdir "$VL/claim_gpu$g"
    done
    sleep 120
  done
}
release() { if [ -n "${G:-}" ]; then rmdir "$VL/claim_gpu$G" 2>/dev/null || true; fi; G=; }
card() {  # the quiet rule before every start: keep the claimed card only if it is quiet again over 30 samples, else release it and take one
  if [ -n "${G:-}" ] && ! quiet "$G" 30 51200 10; then release; fi
  [ -n "${G:-}" ] || take_card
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
        { [ "$ours" -gt 0 ] && [ $((ten - base)) -gt 10240 ]; } || { ok=0; break; }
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
stage() {  # <label> <estimate h> <mem GB> <min free MiB> <command...>: on a quiet card: fits check, guarded run, booking; retries after neighbour stops
  local label=$1 est=$2 mem=$3 minfree=$4 k rc used free u ours ngp t0 pat; shift 4
  pat="-m sbev\.(train|forward)_v5r_cr --column"
  for k in 1 2 3 4; do
    $PY -m sbev.v5r_cr_guard fits --estimate "$est" </dev/null || { say "$label: booked + estimate $est passes 42 GPU-h: not started (tell main)"; return 5; }
    card
    read -r used free u ours < <(gpu_mem "$G")
    if [ "$free" -lt "$minfree" ]; then say "$label: GPU $G has $free MiB free (< $minfree); waiting"; release; sleep 300; continue; fi
    rm -f "$L/neighbour_$label.stopped"
    neighbour_guard "$G" "$label" "$pat" $((used - ours)) & ngp=$!
    say "$label on GPU $G (try $k; used $used MiB, ours $ours; $($PY -m sbev.budget show --file v5rcr --approved 42 --stop 42 </dev/null | tail -1))"
    t0=$(date +%s); rc=0
    env CUDA_VISIBLE_DEVICES="$G" V5R_MEM_GB="$mem" "$@" </dev/null || rc=$?
    $PY -m sbev.budget add --file v5rcr --stage-name "v5rcr $label (GPU $G)" --seconds $(($(date +%s) - t0)) --approved 42 --stop 42 </dev/null | tail -1
    kill "$ngp" 2>/dev/null || true
    if [ -e "$L/neighbour_$label.stopped" ]; then
      say "$label stopped by the neighbour guard on GPU $G; waiting 15 min for a quiet card"; release; sleep 900; continue
    fi
    return "$rc"
  done
  say "$label: 3 neighbour-guard resumes used (tell main)"; return 1
}
train_proc() {  # <gpu> <column>: the trainer, with its pid for watch_run
  env CUDA_VISIBLE_DEVICES="$1" V5R_MEM_GB="$TRAIN_MEM_GB" $PY -m sbev.train_v5r_cr --column "$2" --fold fifth --seed 0 --device cuda:0 </dev/null & echo $! > "$L/train_$2.pid"; wait $!
}
watch_run() {  # <column> <run dir> <gpu> <start epoch>: sbev.v5r_cr_guard every 4 min; contention watchdog (4 rows under 0.40 steps/s at >= 90 % util)
  local col=$1 run=$2 g=$3 start=$4 pid i=0 v last= lt= row t m n k0 um gaps=() us=()
  until [ -s "$L/train_$col.pid" ]; do sleep 5; done
  pid=$(cat "$L/train_$col.pid")
  while kill -0 "$pid" 2>/dev/null; do
    if [ $((i % 16)) = 0 ]; then
      v=$($PY -m sbev.v5r_cr_guard watch --column "$col" </dev/null) || true
      echo "$(date '+%m-%d %H:%M') $v" >> "$L/guard_$col.log"
      case "$v" in stop*) echo "$v" > "$L/guard_$col.stopped"; kill "$pid"; return 0 ;; esac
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
        if [ "$m" -gt 125 ] && [ "$um" -ge 90 ]; then
          echo "$(date '+%m-%d %H:%M') contention watchdog: 50 steps took $m s on average over the last 4 rows at $um % utilization: stop" >> "$L/guard_$col.log"
          touch "$L/contention_$col.stopped"; kill "$pid"; return 0
        fi
      fi
    fi
    sleep 15
  done
}
active() {  # <column> <log> <skip> <start> <gpu> | <column>: set or clear the column in active.json
  $PY - "$L/active.json" "$@" <<'EOF'
import json, sys
p, col, *rest = sys.argv[1:]
try:
    d = json.load(open(p))
except FileNotFoundError:
    d = {}
if rest:
    log, skip, start, g = rest
    d[col] = {"log": log, "skip": int(skip), "start": float(start), "gpu": int(g)}
else:
    d.pop(col, None)
json.dump(d, open(p, "w"), indent=1)
EOF
}
train_column() {  # <column>: smoke, the projection, training under the guards, forwards
  local col=$1 run=$V5R/runs/${1}_fifth_s0 rc gp k
  if [ ! -e "$L/smoke_$col.ok" ]; then
    stage "smoke_train_$col" 0.15 35 51200 $PY -m sbev.train_v5r_cr --column "$col" --fold fifth --seed 0 --smoke --device cuda:0 \
      || { say "smoke train $col failed: tell main"; exit 1; }
    for split in val test; do
      stage "smoke_fwd_$col" 0.1 45 71680 $PY -m sbev.forward_v5r_cr --column "$col" --fold fifth --seed 0 --split "$split" --limit 8 --device cuda:0 \
        || { say "smoke forward $split $col failed: tell main"; exit 1; }
    done
    touch "$L/smoke_$col.ok"; say "smoke $col DONE"
  fi
  if [ ! -e "$run/trained.ok" ]; then
    local other=cr_grt_v5r; [ "$col" = cr_grt_v5r ] && other=cr_cfar_v5r
    if [ -e "$V5R/runs/${other}_fifth_s0/trained.ok" ]; then   # section 0a: the second training starts only if the projection is <= 41.3
      $PY -m sbev.v5r_cr_guard project --new "$col" </dev/null || { say "$col not started: the projection passes 41.3 GPU-h (tell main)"; exit 5; }
    fi
    for k in 1 2 3 4; do
      $PY -m sbev.v5r_cr_guard fits --estimate 15 </dev/null || { say "$col: booked + 15 passes 42 GPU-h: not started (tell main)"; exit 5; }
      card
      rm -f "$L/guard_$col.stopped" "$L/contention_$col.stopped" "$L/train_$col.pid" "$L/window_$col.json" "$L/neighbour_train_$col.stopped"
      local start skip used free u ours ngp t0
      start=$(date +%s); skip=$( [ -f "$run/log.jsonl" ] && wc -l < "$run/log.jsonl" || echo 0 )
      active "$col" "$run/log.jsonl" "$skip" "$start" "$G"
      read -r used free u ours < <(gpu_mem "$G")
      until [ "$free" -ge $(( (TRAIN_MEM_GB + 15) * 1024 )) ]; do   # amendment 2: the training cap plus the neighbour guard's 15 GB stay free
        say "train $col: GPU $G has $free MiB free (< cap $TRAIN_MEM_GB GB + 15 GB); waiting"; release; sleep 300; card; read -r used free u ours < <(gpu_mem "$G")
      done
      neighbour_guard "$G" "train_$col" "-m sbev\.train_v5r_cr --column $col" $((used - ours)) & ngp=$!
      watch_run "$col" "$run" "$G" "$start" & gp=$!
      say "train $col on GPU $G (try $k; tenant $((used - ours)) MiB; $($PY -m sbev.budget show --file v5rcr --approved 42 --stop 42 </dev/null | tail -1))"
      rc=0; train_proc "$G" "$col" || rc=$?
      $PY -m sbev.budget add --file v5rcr --stage-name "v5rcr train $col fifth s0 (GPU $G)" --seconds $(($(date +%s) - start)) --approved 42 --stop 42 </dev/null | tail -1
      kill "$gp" "$ngp" 2>/dev/null || true
      active "$col"
      [ -e "$run/trained.ok" ] && break
      [ -e "$L/guard_$col.stopped" ] && { say "$col stopped by sbev.v5r_cr_guard: $(cat "$L/guard_$col.stopped") (tell main)"; exit 1; }
      [ -e "$L/contention_$col.stopped" ] && { say "$col stopped by the contention watchdog on GPU $G (a tenant computing?): tell main"; exit 1; }
      if [ -e "$L/neighbour_train_$col.stopped" ]; then say "$col stopped by the neighbour guard on GPU $G; waiting 15 min"; release; sleep 900; continue; fi
      say "$col did not finish on GPU $G (exit $rc): tell main"; exit 1
    done
    [ -e "$run/trained.ok" ] || { say "$col: 3 neighbour-guard resumes used (tell main)"; exit 1; }
    say "MILESTONE $col trained"
  fi
  if [ ! -e "$L/forwarded_$col.ok" ]; then
    for split in val test; do
      stage "fwd_${split}_$col" "$([ "$split" = val ] && echo 0.1 || echo 0.7)" 45 71680 $PY -m sbev.forward_v5r_cr --column "$col" --fold fifth --seed 0 \
        --split "$split" --device cuda:0 || { say "forward $split $col failed: tell main"; exit 1; }
    done
    touch "$L/forwarded_$col.ok"; say "MILESTONE $col forwarded"
  fi
}
pair() {
  G=
  trap release EXIT
  say "V5RCR pair start, commit $(git -C "$REPO" rev-parse --short HEAD)"
  train_column cr_grt_v5r
  release
  until [ -e "$CR/cfar_build.ok" ]; do sleep 300; done
  train_column cr_cfar_v5r
  release
  say "GPU stages done: $($PY -m sbev.budget show --file v5rcr --approved 42 --stop 42 </dev/null | tail -1)"
  say "V5RCR pair DONE"
}

main "$@"
