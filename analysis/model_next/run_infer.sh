#!/usr/bin/env bash
# CPU re-inference of the clean R-tok / R-logits / R-map heads (explore/model-next). nice 19, 8 threads, no GPU. Resumable per (fold, kind).
set -euo pipefail
cd "$(dirname "$0")/../.."
export IQ1M_DATA=/home/nas/Personal/Andy/data_s4 IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=/home/nas/Personal/Andy/envs/grt/bin/python
for kinds in "rtok rlogits" "rmap"; do for fold in fifth central ptbreeze; do
  nice -n 19 $PY analysis/model_next/infer_clean_cpu.py --fold $fold --seed 0 --kinds $kinds
done; done
echo ALL_DONE
