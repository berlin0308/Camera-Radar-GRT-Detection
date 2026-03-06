#!/usr/bin/env bash
# Install deps in cosmos-drive-dreams conda env without building tensorstore from source.
# megatron_core requires tensorstore==0.1.45 which has no py3.12 wheel; we use 0.1.81 and install megatron_core with --no-deps.

set -e
echo "Step 1: Install tensorstore from wheel (avoid Bazel build)..."
pip install 'tensorstore==0.1.81' --only-binary ':all:' -q
echo "Step 2: Install requirements.txt..."
pip install -r requirements.txt
echo "Step 3: Install megatron_core without pulling tensorstore==0.1.45..."
pip install megatron_core==0.10.0 --no-deps
echo "Step 4: Install megatron_core runtime deps (excluding tensorstore)..."
pip install flask-restful sentencepiece tiktoken wrapt zarr wandb
echo "Step 5 (optional): Install megatron_core dev deps to silence warnings..."
pip install pytest pytest-cov pytest-mock pytest-random-order 2>/dev/null || true
echo "Done."
