#!/usr/bin/env bash
#
# Single-node multi-GPU. Use torchrun --standalone so every rank sees the same CUDA_VISIBLE_DEVICES
# (e.g. 0,1,2) and selects a device via local_rank. Legacy "torch.distributed.launch" + elastic can
# assign the same physical GPU to multiple ranks (Duplicate GPU / NCCL invalid usage).
#
set -x
NGPUS=$1
shift
PY_ARGS=("$@")

if [ -n "${CONDA_PREFIX:-}" ]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

torchrun --standalone --nproc_per_node="${NGPUS}" train.py --launcher pytorch "${PY_ARGS[@]}"
