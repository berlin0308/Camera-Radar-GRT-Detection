#!/bin/bash
# Formal-benchmark LiDAR caches (Po-Lin 10/16): no filter, returns within 0.6 m removed, prefix u_.
# Held-out traces: clean + rain / snow / smoke / mud S1-S4 + Hahner smoke S2-S4; then clutter.npy.
# GRT training traces: clean + mud S2 / S3 (the T2 scale-up scenarios on those traces); then clutter.npy.
# Resumable: lidar_observability.py skips finished variants (meta.json). Log: logs/jobs/lidar_u.log
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4
require_dir "$IQ1M_DATA"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
HELD="outdoor/fifth outdoor/shadyside.central outdoor/shadyside.west bike/edgewood.back bike/edgewood.out bike/ptbreeze.back bike/ptbreeze.out"
VH="clean rain:1 rain:2 rain:3 rain:4 snow:1 snow:2 snow:3 snow:4 smoke:1 smoke:2 smoke:3 smoke:4 mud:1 mud:2 mud:3 mud:4 hsmoke:2 hsmoke:3 hsmoke:4"
source scripts/lib/chain.sh
chain_begin LIDAR_U
NEW=$($PY -c "from scripts.t2_scale_assign import grt_train; print(' '.join(grt_train()))")
echo "===== $(date '+%m-%d %H:%M') held-out traces"
printf '%s\n' $HELD | xargs -P 3 -I{} bash -c "set -o pipefail; nice -n 10 $PY bev/lidar_observability.py --trace {} --prefix u_ --no-filter --min-range 0.6 --jobs 8 --variants $VH </dev/null 2>&1 | { grep -v -i 'warn\|deprecat\|ouster.sdk' || true; }"
nice -n 10 $PY bev/lidar_clutter.py --prefix u_ --traces $HELD </dev/null
echo "===== $(date '+%m-%d %H:%M') MILESTONE held-out done"
printf '%s\n' $NEW | xargs -P 3 -I{} bash -c "set -o pipefail; nice -n 10 $PY bev/lidar_observability.py --trace {} --prefix u_ --no-filter --min-range 0.6 --jobs 8 --variants clean mud:2 mud:3 </dev/null 2>&1 | { grep -v -i 'warn\|deprecat\|ouster.sdk' || true; }"
nice -n 10 $PY bev/lidar_clutter.py --prefix u_ --traces $NEW </dev/null
echo "===== $(date '+%m-%d %H:%M') MILESTONE LIDAR_U ALL DONE"
