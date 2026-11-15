#!/usr/bin/env bash
# explore/standing-vru stage 3a: range-Doppler cubes of the near-VRU rows of fifth (CPU, nice 19).
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/lib/paths.sh"
set -euo pipefail
export IQ1M_DATA=$CAPSTONE_ROOT/data_s4
export IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
nice -n 19 $CAPSTONE_ROOT/envs/grt/bin/python analysis/standing_vru/rd_cubes.py
echo ALL_DONE cubes
