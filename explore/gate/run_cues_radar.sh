#!/usr/bin/env bash
# Radar I/Q cues for every radar variant of the v4 rows on the three development folds (CPU, nice 19, 4 workers). Resumable (finished outputs are skipped).
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/lib/paths.sh"
set -euo pipefail
export IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export IQ1M_DATA="${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4}"
VARIANTS="clean $(for c in rain snow smoke mud; do for l in 1 2 3 4; do printf '%s_s%s ' $c $l; done; done)"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
nice -n 19 /home/nas/Personal/Andy/envs/grt/bin/python -m explore.gate.cues_radar --variant $VARIANTS \
    --traces outdoor/fifth outdoor/shadyside.central bike/ptbreeze.back bike/ptbreeze.out
echo "cues_radar done"
