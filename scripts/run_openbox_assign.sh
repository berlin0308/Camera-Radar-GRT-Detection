#!/bin/bash
# Protocol v3 item 11 (10/18, Po-Lin's OK): OpenBox teacher on the item-3 (t2_scale/assign) rows of the GRT training
# traces. One chain per GPU: stage (CPU, pcdet env) then run (openbox env) per trace; a trace whose det.npz exists is skipped.
# A failed trace does not stop the others; the chain then ends non-zero with OBASSIGN_FAILED and the failed traces.
#   bash scripts/run_openbox_assign.sh <trace list> <cuda device> <log>
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
LIST=$1; DEV=$2; LOG=$3
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1
require_dir "$IQ1M_DATA"
failed=""
while read T; do
  [ -z "$T" ] && continue
  [ -f $IQ1M_DATA/cache/det/openbox_assign/$T/det.npz ] && { echo "skip $T (done)"; continue; }
  echo "===== $(date '+%m-%d %H:%M') $T"
  nice -n 19 $CAPSTONE_ROOT/envs/pcdet/bin/python detect/openbox_pilot.py stage --trace $T --rows-from-assign --rows </dev/null || { echo "STAGE FAILED $T"; failed="$failed $T"; continue; }
  nice -n 10 $CAPSTONE_ROOT/envs/openbox/bin/python detect/openbox_pilot.py run --trace $T --name openbox_assign --device $DEV --previews 0 </dev/null || { echo "RUN FAILED $T"; failed="$failed $T"; }
done < $LIST
if [ -n "$failed" ]; then
  echo "===== $(date '+%m-%d %H:%M') OBASSIGN_FAILED:$failed"
  exit 1
fi
echo "===== $(date '+%m-%d %H:%M') OBASSIGN_DONE"
