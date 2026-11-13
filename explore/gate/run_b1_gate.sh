#!/usr/bin/env bash
# B1 gate cue g_near for every radar variant and development test trace (CPU pool of 6, nice 19, resumable).
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/lib/paths.sh"
set -euo pipefail
export IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export IQ1M_DATA="${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4}"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
nice -n 19 /home/nas/Personal/Andy/envs/grt/bin/python -m explore.gate.b1_gate cue --jobs "${JOBS:-6}" "$@"
echo "b1 gate cue done"
