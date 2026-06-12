#!/bin/bash
set -x
source /home/b11608041/miniconda3/etc/profile.d/conda.sh
conda activate 3dd2
export CONDA_PREFIX="/home/b11608041/miniconda3/envs/3dd2"
export CUDA_HOME="${CONDA_PREFIX}/targets/x86_64-linux"
export PATH="${CONDA_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="9.0+PTX"
export CPATH="${CUDA_HOME}/include:${CPATH:-}"
cd /home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet
find pcdet/ops -name "*.so" -delete 2>/dev/null
rm -rf build 2>/dev/null
python setup.py build_ext --inplace 2>&1 | tee /tmp/_rebuild_output.txt
echo "EXIT_CODE=$?"
