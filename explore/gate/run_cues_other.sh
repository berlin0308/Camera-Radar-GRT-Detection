#!/usr/bin/env bash
# GRT-map, CFAR-count and camera cues from the v4 caches for the three development folds (CPU, nice 19, one process). Resumable.
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/lib/paths.sh"
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
export IQ1M_DATA="${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4}"
nice -n 19 /home/nas/Personal/Andy/envs/grt/bin/python -m explore.gate.cues_other \
    --traces outdoor/fifth outdoor/shadyside.central bike/ptbreeze.back bike/ptbreeze.out
echo "cues_other done"
