#!/usr/bin/env bash
# Promo grid (eval/demo_clips/promo*.py), on server5 only (rule 15: CPU and Explore GPU work). Demo-only: nothing here is a formal result.
#   STAGES="root gt prep opoints" bash eval/run_promo.sh          (CPU)
#   STAGES="grt tokens forward" bash eval/run_promo.sh            (GPU: the first idle card, half its memory, logged in demo_v5det/gpu_log.jsonl)
#   STAGES="grid" bash eval/run_promo.sh                          (CPU: render)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/lib/paths.sh"
PROMO="$CAPSTONE_ROOT/data_s4/realworld_v4/explore/promo_root"
STORE="$CAPSTONE_ROOT/data_s4/realworld_v4/explore/demo_v5det"
PY="$CAPSTONE_ROOT/envs/grt/bin/python"
STAGES="${STAGES:-root gt prep radar opoints grt tokens forward grid}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 JAXTYPING_DISABLE=1 DEMO_SET=promo
idle_gpu() {
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$2 < 500 && $3 < 5 {print $1; exit}'
}
gpu_env() {
    local g
    g=$(idle_gpu)
    if [ -z "$g" ]; then echo "run_promo: no idle GPU" >&2; exit 1; fi
    echo "run_promo: GPU $g" >&2
    echo "CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
}
echo "run_promo: $(hostname) $(date -Is) stages: $STAGES"
for st in $STAGES; do
    case "$st" in
        root|gt) IQ1M_DATA="$PROMO" nice -n 19 "$PY" eval/demo_clips/promo_prep.py "$st" ;;
        prep) IQ1M_DATA="$PROMO" nice -n 19 "$PY" eval/demo_clips/v5_demo_det.py prep ;;
        radar) IQ1M_DATA="$PROMO" JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4" \
                   nice -n 19 "$CAPSTONE_ROOT/envs/cfar/bin/python" eval/demo_clips/demo_clips.py radar ;;
        opoints) IQ1M_DATA="$CAPSTONE_ROOT/data_s4" nice -n 19 "$PY" eval/demo_clips/v5_demo_det.py opoints ;;
        grt|tokens) env $(gpu_env) IQ1M_DATA="$PROMO" nice -n 19 "$PY" eval/demo_clips/promo_prep.py "$st" ;;
        forward)
            env $(gpu_env) IQ1M_DATA="$PROMO" V5_ROOT="$STORE" SCOREBOARD_ROOT="$STORE" SCOREBOARD_PROFILE=v31 \
                nice -n 19 "$PY" eval/demo_clips/v5_demo_det.py forward --columns ${COLUMNS:-c cr_tok cr_cfar_1} --batch 4 --mem-fraction 0.5 --cap-h 1.0 ;;
        ulidar) IQ1M_DATA="$PROMO" nice -n 19 "$PY" eval/demo_clips/promo_extra.py ulidar ;;
        cl_opoint) IQ1M_DATA="$CAPSTONE_ROOT/data_s4" nice -n 19 "$PY" eval/demo_clips/promo_extra.py cl_opoint ;;
        grt3d|heads|c_l|c_l_feat)
            env $(gpu_env) IQ1M_DATA="$PROMO" V5_ROOT="$STORE" SCOREBOARD_ROOT="$STORE" SCOREBOARD_PROFILE=v31 IQ1M_STRIDE=4 \
                nice -n 19 "$PY" eval/demo_clips/promo_extra.py "$st" ;;
        grid) IQ1M_DATA="$PROMO" nice -n 19 "$PY" eval/demo_clips/promo.py ${GRID_ARGS:-} ;;
        *) echo "run_promo: unknown stage $st" >&2; exit 1 ;;
    esac
done
echo "run_promo: done $(date -Is)"
