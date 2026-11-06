#!/bin/bash
# Protocol v3.1, corrected split (docs/designs/baselines-clean-split.md, "Stage graph"). One chain per first argument, started by hand in the graph's order; no chain waits on
# another. Every stage skips finished outputs, so a rerun resumes, also after a pod restart. Writes under $IQ1M_DATA/scoreboard_v31 only.
# A GPU is used only while idle and memory is free, so this waits for other tenants rather than disturb them.
#   R=$IQ1M_DATA/scoreboard_v31; L=$R/logs
#   tmux new -d -s v31p "bash scripts/run_v31.sh prep >> $L/prep.log 2>&1"             # frame table, gates 1-3, then plan.json
#   tmux new -d -s v31s "bash scripts/run_v31.sh smoke >> $L/smoke.log 2>&1"           # every method through its real commands, under a throwaway root
#   tmux new -d -s v31r "bash scripts/run_v31.sh rcfar >> $L/rcfar.log 2>&1"           # CPU: R (CFAR) on 17 radar variants x 4 traces, then records
#   tmux new -d -s v31f "bash scripts/run_v31.sh floors >> $L/floors.log 2>&1"         # CPU: no-training floors
#   tmux new -d -s v31a "bash scripts/run_v31.sh raa 0 >> $L/raa_s0.log 2>&1"          # CAPRA: train, then logits
#   tmux new -d -s v31b "bash scripts/run_v31.sh head ralf 0 >> $L/ralf_s0.log 2>&1"   # GRLF; also cl, entropy, raf, unet
#   tmux new -d -s v31e "bash scripts/run_v31.sh entropy_cache >> $L/entropy.log 2>&1" # CPU: LiDAR entropy, before `head entropy`
#   tmux new -d -s v31c "bash scripts/run_v31.sh offline core >> $L/offline.log 2>&1"  # CPU: curves, operating points, records, report, check; `offline all` at the end
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
chain=$1
unset IQ1M_FINAL_RUN
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 SCOREBOARD_PROFILE=v31
require_dir "$IQ1M_DATA"
export SCOREBOARD_ROOT=${SCOREBOARD_ROOT:-$IQ1M_DATA/scoreboard_v31}
R=$SCOREBOARD_ROOT
L=$R/logs
mkdir -p "$L" "$R/runs" "$R/reports"
export IQ1M_ENTROPY_OVERLAY=$R/cache/lidar_entropy
PY=$CAPSTONE_ROOT/envs/grt/bin/python
CFAR=$CAPSTONE_ROOT/envs/cfar/bin/python
source scripts/gpu_pick.sh
source scripts/lib/chain.sh
FOLDS="fifth shadyside.central ptbreeze"
MEM_LIMIT_ANON=${MEM_LIMIT_ANON:-32212254720}   # 30 GiB of anonymous memory in the pod's 60 GiB limit
POLL_S=${POLL_S:-300}
STAGGER_S=${STAGGER_S:-600}                     # FrameMemory allocates over minutes: a start holds the lock this long
GPU_MARGIN_H=7                                  # two chains, each up to 3.5 GPU-h in flight
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
short() { echo "${1#shadyside.}"; }

wait_ram() {
  local stat=${CGROUP_MEMSTAT:-/sys/fs/cgroup/memory.stat}
  [ -r "$stat" ] || return 0
  while [ "$(awk '$1 == "anon" {print $2}' "$stat")" -gt "$MEM_LIMIT_ANON" ]; do say "waiting for memory"; sleep "$POLL_S"; done
}

quiet_gpu() {
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v g="$1" '$1 == g && $2 < 6000 && $3 < 5 {f = 1} END {exit !f}'
}

idle_gpu() {   # an idle GPU from gpu_pick; waits while none is idle; a failed query stops the driver
  local g
  while :; do
    g=$(gpu) || return 1
    # idle = under 5 % utilisation and under 6 GiB, twice 30 s apart: GPU 0 has held a quiet 5.6 GiB process for days, and a job that is still loading shows 0 %
    if quiet_gpu "$g"; then
      sleep "${QUIET_S:-30}"
      if quiet_gpu "$g"; then echo "$g"; return 0; fi
    fi
    say "waiting for an idle GPU" >&2
    sleep "$POLL_S"
  done
}

gpu_stage() {  # <ledger name> <python args...>: wall time x 1 GPU goes on the ledger, failed or not. CUDA OOM retries twice, on another pick. Starts staggered under a lock.
  local name=$1 G T0 rc tries=0 log pid
  shift
  log=$(mktemp)
  while :; do
    $PY -m scoreboard.v31 code_check </dev/null
    $PY -m scoreboard.v31 budget --margin "$GPU_MARGIN_H" </dev/null
    exec 8>"$R/.start.lock"; flock 8
    wait_ram
    G=$(idle_gpu)
    T0=$(date +%s); rc=0
    say "$name on GPU $G"
    CUDA_VISIBLE_DEVICES=$G $PY "$@" </dev/null > >(tee "$log") 2>&1 &
    pid=$!
    for ((i = 0; i < STAGGER_S / 5; i++)); do kill -0 "$pid" 2>/dev/null || break; sleep 5; done
    flock -u 8; exec 8>&-
    wait "$pid" || rc=$?
    $PY -m scoreboard.v31 ledger --stage-name "$name" --seconds $(($(date +%s) - T0)) </dev/null
    [ "$rc" = 0 ] && break
    tries=$((tries + 1))
    if [ "$tries" -le 2 ] && grep -q "CUDA out of memory" "$log"; then say "CUDA OOM in $name: retry $tries"; sleep "$POLL_S"; continue; fi
    rm -f "$log"
    say "FAILED $name"; exit "$rc"
  done
  rm -f "$log"
  say "MILESTONE $name done"
}

forward() {  # <stage> <method> <seed> <fold>: validation, then test, one seed
  local stage=$1 method=$2 seed=$3 s
  s=$(short "$4")
  SCOREBOARD_SEEDS=$seed gpu_stage "forward_${method}_val_${s}_s$seed" -m scoreboard.forward --stage "$stage" --method "$method" --split val --fold "$s"
  SCOREBOARD_SEEDS=$seed gpu_stage "forward_${method}_test_${s}_s$seed" -m scoreboard.forward --stage "$stage" --method "$method" --split test --fold "$s"
}

chain_begin "V31 $chain"
case "$chain" in
  prep)
    $PY -m scoreboard.v31 mark_start </dev/null
    $PY -m scoreboard.v31 frames </dev/null
    $PY scripts/v31_radar_recheck.py "$R/reports/radar_threshold_recheck.json" </dev/null
    G=$(idle_gpu); T0=$(date +%s)
    # A rerun after a code change sets V31_GATE_TAG, so the gates write fresh shards under new roots and never reuse the first run's
    TAG=${V31_GATE_TAG:+_$V31_GATE_TAG}
    # gate 1: the v3 path on the old weights, against the old store's pilot shards. Only under $R/repro$TAG
    for fold in fifth central ptbreeze; do
      for st in raa ralf; do for sp in test val; do
        SCOREBOARD_PROFILE=v3 SCOREBOARD_ROOT=$R/repro$TAG SCOREBOARD_SEEDS=0,1 CUDA_VISIBLE_DEVICES=$G $PY -m scoreboard.forward --stage $st --split $sp --fold $fold --pilot </dev/null
      done; done
    done
    $PY -m scoreboard.v31 gate1 --new-root "$R/repro$TAG" </dev/null
    # gate 2: the v3.1 path on the old weights, against stored scores. Only under $R/repro31$TAG
    $PY -m scoreboard.v31 gate2_setup </dev/null
    R31=$R/repro31$TAG
    SCOREBOARD_ROOT=$R31 SCOREBOARD_SEEDS=0 CUDA_VISIBLE_DEVICES=$G $PY -m scoreboard.forward --stage raa --split test --fold fifth --only-kinds rcl --only-modes CR R </dev/null
    for m in entropy raf unet; do
      SCOREBOARD_ROOT=$R31 SCOREBOARD_SEEDS=0 CUDA_VISIBLE_DEVICES=$G $PY -m scoreboard.forward --stage head --method $m --split test --fold fifth --only-row clean --only-modes CR R </dev/null
    done
    $PY -m scoreboard.v31 gate2 </dev/null
    # gate 3: 100 g1r steps on this code against the code at 706f852
    CUDA_VISIBLE_DEVICES=$G $PY scripts/v31_train_gate.py --out "$R/reports/gate3.json" </dev/null
    $PY -m scoreboard.v31 ledger --stage-name gates --seconds $(($(date +%s) - T0)) </dev/null
    # seed 1 keeps every 16th GT row of its test frames, a subset of seed 0's every 4th: the disk budget (design "Seed 1")
    $PY -m scoreboard.v31 plan --stride 4 --seed-stride 1=16 </dev/null
    $PY -m scoreboard.v31 projection </dev/null
    say "V31 prep DONE"
    ;;
  smoke)   # crash test, numbers not read: runs under a throwaway root; budget and ledger stay with the real store
    S=$R/smoke
    G=$(idle_gpu)
    for kind in rc rcl; do
      CUDA_VISIBLE_DEVICES=$G $PY fusion/raa_protocol.py --kind $kind --fold fifth --seed 0 --run-root "$S" --train-only --smoke </dev/null
    done
    for m in ralf unet raf cl; do
      recipe=configs/fusion/v31_$m.yaml; [ "$m" = ralf ] && recipe=configs/fusion/g1r_v1.yaml
      CUDA_VISIBLE_DEVICES=$G $PY fusion/g1_protocol.py --fold fifth --seed 0 --stage fit --recipe "$recipe" --name ${m}_fifth_s0 --run-root "$S" --workers 8 --smoke </dev/null
    done
    say "V31 smoke DONE"
    ;;
  rcfar)
    for t in outdoor/fifth outdoor/shadyside.central bike/ptbreeze.back bike/ptbreeze.out; do
      for v in clean rain_s1 rain_s2 rain_s3 rain_s4 snow_s1 snow_s2 snow_s3 snow_s4 smoke_s1 smoke_s2 smoke_s3 smoke_s4 mud_s1 mud_s2 mud_s3 mud_s4; do
        $CFAR bev/cfar_to_bev.py --az-sign -1 --jobs 8 --every 4 --degrade "$v" --out "$R/cache/rcfar/$v" --traces "$t" </dev/null
      done
    done
    $PY -m scoreboard.v31 rcfar_check </dev/null
    nice -n 10 $PY -m scoreboard.v31 rcfar </dev/null
    $PY -m scoreboard.v31 outside_check </dev/null
    say "V31 rcfar DONE"
    ;;
  floors)
    nice -n 10 $PY -m scoreboard.v31 floors --split val --jobs 16 </dev/null
    nice -n 10 $PY -m scoreboard.v31 floors --split test --jobs 16 </dev/null
    $PY -m scoreboard.v31 outside_check </dev/null
    say "V31 floors DONE"
    ;;
  raa)
    seed=$2
    for fold in $FOLDS; do
      s=$(short "$fold")
      for kind in rc rcl; do
        run=raa_${kind}_${s}_s$seed
        if [ -f "$R/runs/$run/threshold.json" ]; then say "$run trained before"; continue; fi
        gpu_stage "train_$run" fusion/raa_protocol.py --kind "$kind" --fold "$fold" --seed "$seed" --run-root "$R/runs" --train-only
        $PY -m scoreboard.v31 projection </dev/null
      done
      forward raa raa "$seed" "$fold"
    done
    $PY -m scoreboard.v31 outside_check </dev/null
    say "V31 raa $seed DONE"
    ;;
  head)
    method=$2; seed=$3
    recipe=configs/fusion/v31_$method.yaml
    [ "$method" = ralf ] && recipe=configs/fusion/g1r_v1.yaml
    for fold in $FOLDS; do
      run=${method}_$(short "$fold")_s$seed
      done_file=threshold.json; [ "$method" = cl ] && done_file=trained.ok
      if [ -f "$R/runs/$run/$done_file" ]; then
        say "$run trained before"
      else
        gpu_stage "train_$run" fusion/g1_protocol.py --fold "$fold" --seed "$seed" --stage fit --recipe "$recipe" --name "$run" --run-root "$R/runs" --workers 16
        $PY -m scoreboard.v31 projection </dev/null
      fi
      forward head "$method" "$seed" "$fold"
    done
    $PY -m scoreboard.v31 outside_check </dev/null
    say "V31 head $method $seed DONE"
    ;;
  entropy_cache)
    $PY -m scoreboard.v31 entropy_rows </dev/null
    VH="clean rain:1 rain:2 rain:3 rain:4 snow:1 snow:2 snow:3 snow:4 smoke:1 smoke:2 smoke:3 smoke:4 mud:1 mud:2 mud:3 mud:4"
    for t in outdoor/fifth outdoor/shadyside.central bike/ptbreeze.back bike/ptbreeze.out; do
      nice -n 10 $PY bev/lidar_observability.py --trace "$t" --prefix u_ --no-filter --min-range 0.6 --jobs 16 --entropy --variants $VH \
        --entropy-out "$R/cache/lidar_entropy" --rows "$R/cache/lidar_entropy_rows/$t.npy" </dev/null
    done
    for t in $($PY -c "from scripts.t2_scale_assign import grt_train; print(' '.join(grt_train()))" </dev/null); do
      nice -n 10 $PY bev/lidar_observability.py --trace "$t" --prefix u_ --no-filter --min-range 0.6 --jobs 16 --entropy --variants clean mud:2 mud:3 \
        --entropy-out "$R/cache/lidar_entropy" --rows "$R/cache/lidar_entropy_rows/$t.npy" </dev/null
    done
    # rule 11: CC BY-NC simulator, test rows only, last
    for t in outdoor/fifth outdoor/shadyside.central bike/ptbreeze.back bike/ptbreeze.out; do
      nice -n 10 $PY bev/lidar_observability.py --trace "$t" --prefix u_ --no-filter --min-range 0.6 --jobs 16 --entropy --variants hsmoke:2 hsmoke:3 hsmoke:4 \
        --entropy-out "$R/cache/lidar_entropy" --rows "$R/cache/lidar_entropy_rows/$t.npy" </dev/null
    done
    say "V31 entropy_cache DONE"
    ;;
  offline)
    scope=$2
    nice -n 10 $PY -m scoreboard.v31 curves --split val </dev/null
    $PY -m scoreboard.v31 opoints </dev/null
    nice -n 10 $PY -m scoreboard.v31 records </dev/null
    nice -n 10 $PY -m scoreboard.v31 curves --split test </dev/null
    nice -n 10 $PY -m scoreboard.v31_report --seeds ${SEEDS:-0} </dev/null
    $PY -m scoreboard.v31_check --scope "$scope" --seeds ${SEEDS:-0} </dev/null
    $PY -m scoreboard.v31 outside_check </dev/null
    $PY -m scoreboard.v31 projection </dev/null
    say "V31 offline $scope DONE"
    ;;
  *) echo "unknown chain $chain" >&2; exit 2 ;;
esac
