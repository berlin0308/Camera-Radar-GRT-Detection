#!/usr/bin/env bash
# Demo clips from real capture batch A (eval/demo_clips/demo_clips.py): radar stage (envs/cfar), render (envs/grt), README.
# CPU only, for server5 (CLAUDE.md rule 15): nice 19, <= 8 threads (JOBS render workers, 1 ffmpeg thread each), well under 8 GB.
#   ssh berlin-berlin-2 'tmux new -d -s demo_clips "bash <checkout>/eval/run_demo_clips.sh > <log> 2>&1"'
#   ONLY="01" VIEWS="bev_grt camera" bash eval/run_demo_clips.sh     # a subset (segment ids, view-name prefixes)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/lib/paths.sh"
export IQ1M_DATA="${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4/realworld_v4}"
export JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_NUM_THREADS=1
JOBS="${JOBS:-4}"
only=(); views=()
[ -n "${ONLY:-}" ] && only=(--only $ONLY)
[ -n "${VIEWS:-}" ] && views=(--views $VIEWS)
echo "run_demo_clips: $(hostname) $(date -Is) IQ1M_DATA=$IQ1M_DATA JOBS=$JOBS"
nice -n 19 "$CAPSTONE_ROOT/envs/cfar/bin/python" eval/demo_clips/demo_clips.py radar "${only[@]}"
nice -n 19 "$CAPSTONE_ROOT/envs/grt/bin/python" eval/demo_clips/demo_clips.py render --jobs "$JOBS" "${only[@]}" "${views[@]}"
nice -n 19 "$CAPSTONE_ROOT/envs/grt/bin/python" eval/demo_clips/demo_clips.py readme
echo "run_demo_clips: done $(date -Is)"
