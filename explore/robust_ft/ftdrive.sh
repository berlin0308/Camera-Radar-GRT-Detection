#!/bin/bash
# EXPLORATORY driver: C+R-GRT robust finetune on fifth (docs/explore/cr-grt-robust-ft-prereg.md; Po-Lin via main 2026-11-22, "批准 3.5").
#   tmux new -d -s rft "bash explore/robust_ft/ftdrive.sh >> $IQ1M_DATA/explore/cr-grt-robust-ft/drive.log 2>&1"
# 1. waits until cr_cfar central (the C+R-CFAR tranche on GPU 2) is trained and forwarded ("P3 GPU 2 DONE"), so it delays nothing formal;
# 2. takes a Blackwell (GPU 2 or 3) whose v5r claim is free and that is quiet by main's rule (30 samples over 15 min: >= 50 GB free, util <= 10 %,
#    none of ours, foreign memory <= 4 GB and flat within 256 MiB); no time limit, it waits;
# 3. train (memory cap 35 GB), forward val and test (45 GB, started with >= 70 GB free), each under the neighbour guard (stop ours if free < 15 GB or
#    the tenant grows > 10 GB on 3 samples; a stopped stage waits for a quiet card and resumes), each booked on the `explore` line as
#    "cr-grt-robust-ft <stage> (GPU g)" with its wall seconds, after a check that the prefix's booked GPU-h + the stage estimate stays <= 4.0;
# 4. scores on CPU (nice 19, 8 threads) after releasing the card. Prints "RFT DONE" last; "tell main" on any stop.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO" || exit 1
source scripts/lib/paths.sh
unset IQ1M_FINAL_RUN V4_ROOT
export IQ1M_DATA=$CAPSTONE_ROOT/data_s4 IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export V5_ROOT=$IQ1M_DATA/scoreboard_v5
export SCOREBOARD_ROOT=$V5_ROOT SCOREBOARD_PROFILE=v31 PYTHONPATH=$REPO/scripts/v5r_memcap:$REPO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$CAPSTONE_ROOT/envs/grt/bin/python X=$IQ1M_DATA/explore/cr-grt-robust-ft VL=$V5_ROOT/v5r/logs P3L=$V5_ROOT/logs/phase3
HARD=4.0 PREFIX=cr-grt-robust-ft
mkdir -p "$X/logs"
say() { echo "===== $(date '+%m-%d %H:%M %Z') $*"; }
booked() { $PY -c "from explore.robust_ft.cr_grt_ft import booked_h; print(f'{booked_h():.3f}')" </dev/null; }
fits() { awk -v b="$1" -v e="$2" -v h="$HARD" 'BEGIN {exit !(b + e <= h)}'; }
gpu_mem() {
  local bus used free u ours
  read -r bus used free u < <(nvidia-smi -i "$1" --query-gpu=pci.bus_id,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  ours=$(nvidia-smi --query-compute-apps=gpu_bus_id,used_memory --format=csv,noheader,nounits | awk -F', ' -v b="$bus" '$1 == b {s += $2} END {print s + 0}')
  echo "$used $free $u $ours"
}
quiet() {  # <gpu> <samples> <min free MiB> <max util %>
  local k used free u ours f lo= hi=
  for k in $(seq "$2"); do
    read -r used free u ours < <(gpu_mem "$1")
    f=$((used - ours)); [ -z "$lo" ] || [ "$f" -lt "$lo" ] && lo=$f; [ -z "$hi" ] || [ "$f" -gt "$hi" ] && hi=$f
    { [ "$free" -ge "$3" ] && [ "$u" -le "$4" ] && [ "$ours" = 0 ] && [ "$f" -le 4096 ] && [ $((hi - lo)) -le 256 ]; } \
      || { echo "GPU $1 sample $k: used $used free $free MiB util $u % ours $ours MiB foreign $f MiB (window $lo..$hi)" >&2; return 1; }
    [ "$k" = "$2" ] || sleep 30
  done
  echo "GPU $1 quiet: foreign $lo..$hi MiB over $2 samples" >&2
}
neighbour_guard() {  # <gpu> <label> <pgrep pattern> <tenant MiB at start>
  local g=$1 label=$2 pat=$3 base=$4 used free u ours ten peak=0 p k ok
  while :; do
    pgrep -f -- "$pat" >/dev/null || { sleep 20; continue; }
    read -r used free u ours < <(gpu_mem "$g"); [ "$ours" -gt "$peak" ] && peak=$ours
    if [ "$ours" = 0 ] && [ "$peak" -gt 0 ]; then sleep 60; continue; fi
    ten=$((used - ours)); [ "$ours" -gt 0 ] && [ "$ours" -lt $((peak - 2048)) ] && ten=$((used - peak))
    echo "$(date '+%m-%d %H:%M') gpu $g ours $ours MiB (peak $peak) tenant $ten MiB (start $base) free $free MiB util $u %" >> "$X/logs/neighbour_$label.log"
    ok=0
    if [ "$free" -lt 15360 ]; then ok=1
    elif [ $((ten - base)) -gt 10240 ]; then
      ok=1
      for k in 1 2; do
        sleep 20; read -r used free u ours < <(gpu_mem "$g"); ten=$((used - ours)); [ "$ours" -lt $((peak - 2048)) ] && ten=$((used - peak))
        [ "$free" -lt 15360 ] && break
        [ "$ours" -gt 0 ] && [ $((ten - base)) -gt 10240 ] || { ok=0; break; }
      done
    fi
    if [ "$ok" = 1 ]; then
      echo "$(date '+%m-%d %H:%M') NEIGHBOUR STOP: free $free MiB, tenant $ten MiB (start $base)" >> "$X/logs/neighbour_$label.log"
      touch "$X/logs/neighbour_$label.stopped"
      for p in $(pgrep -f -- "$pat"); do grep -qa "cr_grt_ft" "/proc/$p/cmdline" && kill "$p"; done
      return 0
    fi
    sleep 60
  done
}
stage() {  # <gpu> <label> <estimate h> <mem GB> <args...>: budget check, guarded run, booking; rc 4 = neighbour stop
  local g=$1 label=$2 est=$3 mem=$4 b used free u ours ngp t0 rc=0; shift 4
  b=$(booked); fits "$b" "$est" || { say "$label: booked $b + estimate $est passes $HARD GPU-h: not started (tell main)"; return 5; }
  read -r used free u ours < <(gpu_mem "$g")
  rm -f "$X/logs/neighbour_$label.stopped"
  neighbour_guard "$g" "$label" "explore.robust_ft.cr_grt_ft $1" $((used - ours)) & ngp=$!
  say "$label on GPU $g (booked $b GPU-h; used $used MiB, ours $ours)"
  t0=$(date +%s)
  env V5R_MEM_GB="$mem" CUDA_VISIBLE_DEVICES="$g" nice -n 10 $PY -m explore.robust_ft.cr_grt_ft "$@" --device cuda:0 </dev/null || rc=$?
  $PY -m sbev.budget add --file explore --stage-name "$PREFIX $label (GPU $g)" --seconds $(($(date +%s) - t0)) </dev/null | tail -1
  kill "$ngp" 2>/dev/null || true
  [ -e "$X/logs/neighbour_$label.stopped" ] && { say "$label stopped by the neighbour guard on GPU $g"; return 4; }
  return "$rc"
}
take_card() {  # sets G; waits (no limit) for a free claim and a quiet card
  while :; do
    for g in 2 3; do
      [ -d "$VL/claim_gpu$g" ] && continue
      [ "$(nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader | awk -F', ' -v x="$g" '$1 == x {print $2}')" = 12.0 ] || continue
      if quiet "$g" 30 51200 10 2>> "$X/logs/quiet_gpu$g.log" && mkdir "$VL/claim_gpu$g" 2>/dev/null; then G=$g; return 0; fi
    done
    sleep 120
  done
}
release() { [ -n "${G:-}" ] && rmdir "$VL/claim_gpu$G" 2>/dev/null; G=; }
trap release EXIT
say "RFT start, commit $(git rev-parse --short HEAD); waiting for cr_cfar central (P3 GPU 2 DONE)"
until grep -q "P3 GPU 2 DONE" "$P3L/p3_gpu2.log" 2>/dev/null; do
  grep -q "tell main" "$P3L/p3_gpu2.log" 2>/dev/null && { say "the tranche on GPU 2 stopped (tell main); RFT waits for its DONE line"; sleep 1800; continue; }
  sleep 300
done
G=
run_stage() {  # <label> <estimate h> <mem GB> <min free MiB> <args...>: on a card, retry after neighbour stops (up to 6)
  local label=$1 est=$2 mem=$3 minfree=$4 k rc used free u ours; shift 4
  for k in 1 2 3 4 5 6; do
    [ -n "${G:-}" ] || take_card
    if [ "$minfree" -gt 51200 ]; then
      until read -r used free u ours < <(gpu_mem "$G"); [ "$free" -ge "$minfree" ]; do sleep 60; done
    fi
    rc=0; stage "$G" "$label" "$est" "$mem" "$@" || rc=$?
    [ "$rc" = 0 ] && return 0
    [ "$rc" = 4 ] && { release; sleep 900; continue; }
    return "$rc"
  done
  say "$label: 6 neighbour stops (tell main)"; return 1
}
if [ ! -e "$X/run/trained.ok" ]; then
  run_stage train 2.6 35 51200 train; rc=$?
  case $rc in
    0) ;;
    7) say "train: the rate after 250 steps projects past 3.5 GPU-h; stopped, not shortened (tell main)"; exit 7 ;;
    8) say "train: booked + elapsed + forwards reached 4.0 GPU-h; stopped (tell main)"; exit 8 ;;
    *) say "train failed (exit $rc): tell main"; exit 1 ;;
  esac
fi
run_stage forward_val 0.15 45 71680 forward --split val || { say "forward val failed: tell main"; exit 1; }
run_stage forward_test 0.7 45 71680 forward --split test || { say "forward test failed: tell main"; exit 1; }
release
say "GPU stages done: $(booked) GPU-h booked under $PREFIX"
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= nice -n 19 $PY -m explore.robust_ft.cr_grt_ft score </dev/null || { say "score failed: tell main"; exit 1; }
say "RFT DONE"
