#!/usr/bin/env bash
# GPU stages of realworld/rw_bench.py (grt, tokens, forward) on GPU 2 only (Blackwell; GPU 3 is the C+L+R trainer and is never used), with a neighbour guard:
# refuses to start if GPU 2 already holds more than RW_START_MAX_MIB (a tenant holds about 24 GB), and stops its own job (only its own process group)
# if the card's total memory passes the start level + 45 GB (this job's cap, also set per process in rw_bench.py) + RW_MARGIN_MIB, i.e. if the tenant grows.
#   bash realworld/rw_bench_gpu.sh grt tokens forward
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/lib/paths.sh"
GPU=2
RW_START_MAX_MIB=${RW_START_MAX_MIB:-30000}
RW_MARGIN_MIB=${RW_MARGIN_MIB:-6000}
PY="$CAPSTONE_ROOT/envs/grt/bin/python"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
used() { nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
start=$(used)
if [ "$start" -gt "$RW_START_MAX_MIB" ]; then echo "rw_bench_gpu: GPU $GPU holds $start MiB (> $RW_START_MAX_MIB): not starting" >&2; exit 1; fi
limit=$((start + 46080 + RW_MARGIN_MIB))
echo "rw_bench_gpu: $(hostname) $(date -Is) GPU $GPU start ${start} MiB, stop above ${limit} MiB; stages: $*"
for st in "$@"; do
  setsid nice -n 19 "$PY" realworld/rw_bench.py "$st" &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    u=$(used)
    if [ "$u" -gt "$limit" ]; then
      echo "rw_bench_gpu: GPU $GPU at $u MiB > $limit: stopping stage $st (own process group $pid)" >&2
      kill -TERM -- -"$pid" 2>/dev/null || true
      wait "$pid" || true
      exit 2
    fi
    sleep 10
  done
  wait "$pid"
  echo "rw_bench_gpu: stage $st done $(date -Is)"
done
echo "rw_bench_gpu: done $(date -Is)"
