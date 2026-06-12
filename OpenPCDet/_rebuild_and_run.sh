#!/bin/bash
set -ex

source /home/b11608041/miniconda3/etc/profile.d/conda.sh
conda activate 3dd2

export CONDA_PREFIX="/home/b11608041/miniconda3/envs/3dd2"
export CUDA_HOME="${CONDA_PREFIX}/targets/x86_64-linux"
export PATH="${CONDA_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="9.0+PTX"
export CPATH="${CUDA_HOME}/include:${CPATH:-}"

cd /home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet

echo "=== nvcc version ==="
nvcc --version

echo "=== Check CUDA headers ==="
ls -l ${CUDA_HOME}/include/cuda_fp16.hpp

echo "=== Removing old .so files ==="
find pcdet/ops -name "*.so" -delete 2>/dev/null || true
find build -name "*.so" -delete 2>/dev/null || true

echo "=== Building extensions ==="
python setup.py build_ext --inplace 2>&1

echo "=== Verify import ==="
python -c "
import torch
print('torch', torch.__version__)
print('cuda', torch.version.cuda)
import pcdet.ops.iou3d_nms.iou3d_nms_cuda as m
print('iou3d OK', m.__file__)
" 2>&1

echo "=== Launching training ==="
nohup env \
  CUDA_DEVICE=1 \
  USE_AMP=1 \
  BATCH_SIZE=4 \
  WORKERS=2 \
  EPOCHS=6 \
  NUM_EPOCHS_TO_EVAL=1 \
  EXTRA_TAG="nusc-10pct-mixed-$(date +%Y%m%d_%H%M%S)" \
  NUSCENES_DATA_ROOT="/home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet/data/nuscenes" \
  NUSCENES_TRAIN_INFO="nuscenes_infos_10sweeps_train_10pct.pkl" \
  SWIN_PRETRAINED="/home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet/checkpoints/swint-nuimages-pretrained.pth" \
  LIDAR_PRETRAINED="/home/nas/polin/cmu-berlin/MSCV-Capstone/OpenPCDet/checkpoints/cbgs_transfusion_lidar.pth" \
  MIXED_TRAIN=1 \
  COSMOS_DATA_PATH="/home/nas/polin/cmu-berlin/MSCV-Capstone/data/cosmos_drive_dreams" \
  COSMOS_INFO_TRAIN="cosmos_infos_train.pkl" \
  COSMOS_BATCH_PROPORTION_BY_EPOCH="0.5,0.5,0.25,0.25,0.0,0.0" \
  NU_SCENE_IMG_AUG_TIER_BY_EPOCH="strong,strong,medium,medium,weak,weak" \
  bash scripts/run_bevfusion_train_nusc.sh \
  > "logs/bevfusion_nusc_10pct_mixed_cuda1_$(date +%Y%m%d_%H%M%S).log" 2>&1 &

TRAIN_PID=$!
echo "=== Training PID: ${TRAIN_PID} ==="

sleep 120

echo "=== Checking latest log ==="
LATEST_LOG=$(ls -t logs/bevfusion_nusc_10pct_mixed_cuda1_*.log | head -1)
echo "Log file: ${LATEST_LOG}"
echo "--- First 30 lines ---"
head -30 "${LATEST_LOG}"
echo "--- Last 30 lines ---"
tail -30 "${LATEST_LOG}"
echo "--- Checking for errors ---"
grep -i "Traceback\|RuntimeError\|no kernel image\|undefined symbol\|ImportError\|sm_120 is not compatible" "${LATEST_LOG}" || echo "NO_ERRORS_FOUND"

echo "=== DONE ==="
