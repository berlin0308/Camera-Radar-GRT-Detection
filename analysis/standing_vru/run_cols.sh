#!/usr/bin/env bash
# explore/standing-vru stage 1: match tables of the v5 columns on the dev folds (CPU, nice 19, resumable per (fold, column, row)).
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/lib/paths.sh"
set -euo pipefail
export IQ1M_DATA=$CAPSTONE_ROOT/data_s4
export IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 SCOREBOARD_PROFILE=v31 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
export SCOREBOARD_ROOT=$IQ1M_DATA/scoreboard_v5 V5_ROOT=$IQ1M_DATA/scoreboard_v5
PY=$CAPSTONE_ROOT/envs/grt/bin/python
case "${1:-fifth}" in
  fifth)
    nice -n 19 $PY analysis/standing_vru/build_cols.py --fold fifth --cols c cr_grt cr_grt_5 cr_cfar_1 --rows clean night_s1 night_s2 night_s3 night_s4 smoke_s1 smoke_s2 smoke_s3 smoke_s4
    nice -n 19 $PY analysis/standing_vru/build_cols.py --fold fifth --cols cr_grt cr_grt_5 cr_cfar_1 --rows smoke_s3_rc smoke_s4_rc camera_absent radar_absent
    nice -n 19 $PY analysis/standing_vru/build_cols.py --fold fifth --cols r_grt r_cfar_5 --rows clean smoke_s3 smoke_s4 ;;
  fifth_b)    # a second worker: the controls' key rows first (the order inside build_cols.py is by column, then row)
    nice -n 19 $PY analysis/standing_vru/build_cols.py --fold fifth --cols cr_grt_5 cr_cfar_1 --rows clean night_s4 night_s3 smoke_s3_rc smoke_s4_rc camera_absent radar_absent ;;
  fifth_c)    # a third worker: C+R-GRT's removal rows, then the radar-only heads
    nice -n 19 $PY analysis/standing_vru/build_cols.py --fold fifth --cols cr_grt --rows camera_absent radar_absent smoke_s3_rc smoke_s4_rc
    nice -n 19 $PY analysis/standing_vru/build_cols.py --fold fifth --cols r_grt r_cfar_5 --rows clean smoke_s3 smoke_s4 ;;
  others)
    for f in central ptbreeze; do nice -n 19 $PY analysis/standing_vru/build_cols.py --fold $f --cols r_grt r_cfar_5 --rows clean; done ;;
esac
echo ALL_DONE "$1"
