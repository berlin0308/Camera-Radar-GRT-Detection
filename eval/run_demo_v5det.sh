#!/usr/bin/env bash
# Demo-only v5 detections for the batch-A demo clips (eval/demo_clips/v5_demo_det.py), on server5 (rule 15: Explore GPU work and CPU work only).
# Stages: opoints (CPU), prep (CPU), forward (GPU: the idle card picked below, batch 4, half the card's memory, 0.25 GPU-h cap), then the render.
#   STAGES="opoints prep" bash eval/run_demo_v5det.sh        LIMIT=8 STAGES=forward bash eval/run_demo_v5det.sh   (smoke)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/lib/paths.sh"
STORE="$CAPSTONE_ROOT/data_s4/realworld_v4/explore/demo_v5det"
PY="$CAPSTONE_ROOT/envs/grt/bin/python"
STAGES="${STAGES:-opoints prep forward}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 JAXTYPING_DISABLE=1
echo "run_demo_v5det: $(hostname) $(date -Is) stages: $STAGES"
for st in $STAGES; do
    case "$st" in
        opoints) IQ1M_DATA="$CAPSTONE_ROOT/data_s4" nice -n 19 "$PY" eval/demo_clips/v5_demo_det.py opoints ;;
        prep) IQ1M_DATA="$CAPSTONE_ROOT/data_s4/realworld_v4" nice -n 19 "$PY" eval/demo_clips/v5_demo_det.py prep ;;
        forward)
            gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$2 < 500 && $3 < 5 {print $1; exit}')
            if [ -z "$gpu" ]; then echo "run_demo_v5det: no idle GPU" >&2; exit 1; fi
            echo "run_demo_v5det: GPU $gpu"
            limit=(); [ -n "${LIMIT:-}" ] && limit=(--limit "$LIMIT")
            CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
                IQ1M_DATA="$CAPSTONE_ROOT/data_s4/realworld_v4" V5_ROOT="$STORE" SCOREBOARD_ROOT="$STORE" SCOREBOARD_PROFILE=v31 \
                nice -n 19 "$PY" eval/demo_clips/v5_demo_det.py forward --batch 4 --mem-fraction 0.5 --cap-h 0.25 "${limit[@]}" ;;
        *) echo "run_demo_v5det: unknown stage $st" >&2; exit 1 ;;
    esac
done
echo "run_demo_v5det: done $(date -Is)"
