#!/usr/bin/env bash
# After a densifier is trained: cd_min on validation (CPU), test forwards at that threshold (GPU, booked by drive.sh), records (CPU). EXPLORATORY.
#   FOLD=fifth bash explore/densified_cfar/post.sh <variant> <gpu> <test set>...
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/lib/paths.sh"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
export IQ1M_DATA=$CAPSTONE_ROOT/data_s4 OMP_NUM_THREADS=1
FOLD=${FOLD:-fifth}
export FOLD
variant=$1; gpu=$2; shift 2
nice -n 19 "$PY" -m explore.densified_cfar.score val --variant "$variant" --fold "$FOLD"
if [ "$FOLD" = fifth ]; then run="$IQ1M_DATA/explore/densified-cfar/runs/$variant"; else run="$IQ1M_DATA/explore/densified-cfar/runs/$FOLD/$variant"; fi
thr=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['cdmin'])" "$run/threshold.json")
bash "$(dirname "${BASH_SOURCE[0]}")/drive.sh" forward "$variant" "$gpu" "$thr" 0 "$@"
nice -n 19 "$PY" -m explore.densified_cfar.score dens --variant "$variant" --fold "$FOLD" --sets "$@"
echo "DONE post $variant fold $FOLD thr $thr"
