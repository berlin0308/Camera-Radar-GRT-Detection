#!/usr/bin/env bash
# Activate legacy GRT environment (conda grt + local roverd format).
set -euo pipefail
export GRT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export GRT_MODELS="${GRT_ROOT}/models/grt"
export PYTHONPATH="${GRT_MODELS}/format/src:${PYTHONPATH:-}"
export DATA_IQ1M="${GRT_ROOT}/data/iq1m"
export EXPERIMENTS="${GRT_ROOT}/experiments/results"
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate grt
