#!/bin/bash
# T2 scale-up driver (10/15, Po-Lin "照著計畫排"). Resumable: every stage writes data_s4/cache/t2_scale/<stage>.done
# and every tool skips finished outputs, so after a pod restart just relaunch:
#   tmux new -d -s t2scale "bash scripts/run_t2_scale.sh >> data_s4/logs/jobs/t2_scale.log 2>&1"
# GPU 0 only, one GPU job at a time; CPU jobs nice'd. Milestones are printed as "===== MILESTONE <text>".
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES=0
require_dir "$IQ1M_DATA"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
S=$IQ1M_DATA/cache/t2_scale
ROWS=$S/rows
mkdir -p $S
NEW=$($PY -c "from scripts.t2_scale_assign import grt_train; print(' '.join(grt_train()))")
HELD="outdoor/fifth outdoor/shadyside.central outdoor/shadyside.west bike/edgewood.back bike/edgewood.out bike/ptbreeze.back bike/ptbreeze.out"
stage() { [ -f $S/$1.done ] && { echo "== $1 done before, skipping"; return 1; }; echo "===== $(date '+%m-%d %H:%M') stage $1"; return 0; }
ok() { touch $S/$1.done; echo "===== $(date '+%m-%d %H:%M') MILESTONE $1 done"; }

if stage assign; then $PY scripts/t2_scale_assign.py </dev/null || exit 1; ok assign; fi

if stage camera; then
  # camera BEV on the GRT training traces' assigned rows (GPU, small) ...
  $PY camnet/predict.py --rows-dir $ROWS --traces $NEW --variants clean night:2 night:3 mud:2 mud:3 --workers 12 </dev/null || exit 1
  # ... and its availability inputs (CPU)
  nice -n 10 $PY bev/camera_quality.py --rows-dir $ROWS --traces $NEW --variants clean night:2 night:3 mud:2 mud:3 --workers 12 </dev/null || exit 1
  nice -n 10 $PY bev/camera_quality.py --entropy --rows-dir $ROWS --traces $NEW --variants clean night:2 night:3 mud:2 mud:3 --workers 12 </dev/null || exit 1
  ok camera
fi

if stage tokens; then
  for v in clean mud_s2 mud_s3 night_s2 rain_s2 rain_s3 snow_s2 snow_s3 smoke_s2 smoke_s3; do
    [ $v = night_s2 ] && continue   # night uses clean radar
    $PY bev/grt_tokens_rows.py --variant $v --rows-dir $ROWS --traces $NEW $HELD --workers 8 </dev/null || exit 1
  done
  ok tokens
fi

if stage entropy_s14; then
  # S1 / S4 camera caches of the test traces were built in Stage 2 without entropy.npy (the adapter reads it)
  jobs_bg=()
  for t in bike/ptbreeze.back bike/ptbreeze.out outdoor/shadyside.central; do
    nice -n 10 $PY bev/camera_quality.py --entropy --traces $t --workers 8 \
      --variants night:1 night:4 rain:1 rain:4 snow:1 snow:4 smoke:1 smoke:4 mud:1 mud:4 </dev/null &
    jobs_bg+=($!)
  done
  failed=0
  for p in "${jobs_bg[@]}"; do wait "$p" || failed=1; done
  [ "$failed" = 0 ] || exit 1
  for t in bike/ptbreeze.back bike/ptbreeze.out outdoor/shadyside.central; do
    for v in night rain snow smoke mud; do for l in 1 4; do
      [ -f $IQ1M_DATA/cache/camera_bev/tc_${v}_s$l/$t/entropy.npy ] || { echo "entropy missing: tc_${v}_s$l $t"; exit 1; }
    done; done
  done
  ok entropy_s14
fi

for f in "fifth t2s_fifth" "ptbreeze t2s_ptbreeze" "shadyside.central t2s_central"; do
  set -- $f
  if stage fold_$2; then
    $PY fusion/token_adapter_scale.py --fold $1 --name $2 </dev/null || exit 1
    $PY scripts/t2_scale_summary.py </dev/null
    ok fold_$2
  fi
done

if stage summary; then
  $PY eval/bootstrap_ci.py --name ci_t2_scale --trace outdoor/fifth \
    --pair t2s_fifth_clean_CR fusion_avail_resid_g1_clean_CR --pair t2s_fifth_night_s3_CR R_t_clean_fov56 \
    --pair t2s_fifth_night_s3_CR fusion_avail_resid_g1_night_s3_CR --pair t2s_fifth_clean_CR t2b_pilot_clean_CR </dev/null
  $PY scripts/t2_scale_summary.py </dev/null
  ok summary
fi
echo "===== $(date '+%m-%d %H:%M') T2SCALE ALL DONE"
