#!/usr/bin/env bash
# Driver (server5, CPU): bash analysis/fusion_samples/run.sh outcomes|figures   — fifth fold, seed 0, interim; dev fold only.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/paths.sh
export IQ1M_DATA=$CAPSTONE_ROOT/data_s4 IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 SCOREBOARD_PROFILE=v31
export SCOREBOARD_ROOT=$IQ1M_DATA/scoreboard_v5 V5_ROOT=$IQ1M_DATA/scoreboard_v5
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
mkdir -p "$IQ1M_DATA/explore/fusion-samples/logs"
nice -n 19 "$CAPSTONE_ROOT/envs/grt/bin/python" analysis/fusion_samples/samples.py "$@"
echo ALL_DONE
