#!/usr/bin/env bash
# Densified-CFAR probe driver (EXPLORATORY). One GPU step, booked on the explore ledger line whether it succeeds or fails.
#   bash explore/densified_cfar/drive.sh train <variant> <gpu>
#   bash explore/densified_cfar/drive.sh forward <variant> <gpu> <thr> <levels:0|1> <set>...
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/lib/paths.sh"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
export IQ1M_DATA=$CAPSTONE_ROOT/data_s4 OMP_NUM_THREADS=2
FOLD=${FOLD:-fifth}
what=$1; variant=$2; gpu=$3; shift 3
args=(train --variant "$variant" --fold "$FOLD")
if [ "$what" = forward ]; then
    thr=$1; lv=$2; shift 2
    args=(forward --variant "$variant" --fold "$FOLD" --thr "$thr" --sets "$@")
    [ "$lv" = 1 ] && args+=(--levels)
fi
t0=$(date +%s)
rc=0
CUDA_VISIBLE_DEVICES=$gpu nice -n 19 "$PY" -m explore.densified_cfar.train "${args[@]}" || rc=$?
t1=$(date +%s)
"$PY" -m sbev.budget add --file explore --stage-name "densified-cfar $what $variant fold $FOLD $* (host $(hostname), gpu $gpu, rc $rc)" --seconds $((t1 - t0))
if [ "$rc" -ne 0 ]; then
    echo "FAILED $what $variant rc $rc" >&2
    exit "$rc"
fi
echo "DONE $what $variant $((t1 - t0))s"
