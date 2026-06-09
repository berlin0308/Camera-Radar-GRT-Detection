#!/usr/bin/env bash
# NRDK env: prefer nrdk_eval conda (torch+cu118); uv sync optional fallback.
set -euo pipefail
export GRT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export NRDK_GRT="${GRT_ROOT}/nrdk/grt"
export NRDK_PYTHON="${NRDK_PYTHON:-/home/b11608041/miniconda3/envs/nrdk_eval/bin/python}"
export PATH="${HOME}/.local/bin:${PATH}"
cd "${NRDK_GRT}"
if [[ ! -L data ]]; then
  ln -sf /home/nas/polin/cmu-berlin/MSCV-Capstone/data/iq1m data
fi
if "${NRDK_PYTHON}" -c "import nrdk" 2>/dev/null; then
  echo "NRDK ready: ${NRDK_PYTHON}"
  exit 0
fi
echo "Installing nrdk into ${NRDK_PYTHON} ..."
"${NRDK_PYTHON}" -m pip install -e "${GRT_ROOT}/nrdk"
"${NRDK_PYTHON}" -m pip install "git+https://github.com/RadarML/red-rover.git#subdirectory=format"
"${NRDK_PYTHON}" -m pip install "ouster-sdk==0.13.1"
