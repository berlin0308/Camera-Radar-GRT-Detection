#!/usr/bin/env bash
# One-off, idempotent setup for the occupancy -> detection research spike (branch research/occ-to-det):
#   envs/pcdet            uv venv: torch 2.9.1+cu128 (same as envs/grt) + spconv + OpenPCDet (fresh clone,
#                         NOT the Spring copy in the repo) + roverd/ouster-sdk to read I/Q-1M LiDAR.
#   third_party/OpenPCDet upstream clone, built in place (python setup.py develop).
#   data/checkpoints/openpcdet/   nuScenes CenterPoint (voxel 0.075) from the OpenPCDet model zoo.
# Run detached:  tmux new -d -s pcdet-setup "bash scripts/setup_pcdet_env.sh 2>&1 | tee data/logs/pcdet_setup.log"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
B=$CAPSTONE_ROOT
ENV=$B/envs/pcdet
SRC=$B/third_party/OpenPCDet
CKPT_DIR=$B/data/checkpoints/openpcdet
UV=uv
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export TORCH_CUDA_ARCH_LIST="8.6"   # RTX A6000
export MAX_JOBS=16

echo "== $(date) venv"
[ -x $ENV/bin/python ] || $UV venv --python 3.12 $ENV
PY=$ENV/bin/python
$UV pip install --python $PY "torch==2.9.1" "torchvision==0.24.1" --index-url https://download.pytorch.org/whl/cu128
$UV pip install --python $PY spconv-cu126 numpy scipy numba easydict pyyaml tqdm scikit-image tensorboardX \
    matplotlib opencv-python-headless pandas pyquaternion shapely kornia "ouster-sdk==0.15.1" \
    "roverd[ouster] @ git+https://github.com/radarml/red-rover.git#subdirectory=format"

echo "== $(date) OpenPCDet source"
mkdir -p $(dirname $SRC)
[ -d $SRC/.git ] || git clone --depth 1 https://github.com/open-mmlab/OpenPCDet.git $SRC
cd $SRC && git rev-parse --short HEAD
if ! ls $SRC/pcdet/ops/iou3d_nms/*.so >/dev/null 2>&1; then
    echo "== $(date) building pcdet CUDA ops"
    $PY setup.py develop 2>&1 | tail -20
fi

echo "== $(date) checkpoints (OpenPCDet README model zoo, nuScenes)"
# The CenterPoint files (1XOHAWm1..., 1Cz-J1c3...) return 404 from Google Drive as of 2026-09-29.
mkdir -p $CKPT_DIR
dl() { [ -s $CKPT_DIR/$2 ] || curl -sL "https://drive.usercontent.google.com/download?id=$1&export=download&authuser=0&confirm=t" -o $CKPT_DIR/$2; }
dl 1IV7e7G9X-61KXSjMGtQo579pzDNbhwvf cbgs_voxel0075_voxelnext_nuscenes.pth   # VoxelNeXt 0.075: mAP 60.53 / NDS 66.65, 31 MB
dl 1cuZ2qdDnxSwTCsiXWwbqCGF-uoazTXbz transfusion_lidar_nuscenes.pth          # TransFusion-L:   mAP 64.58 / NDS 69.43, 32 MB
ls -la $CKPT_DIR

echo "== $(date) smoke test"
$PY - <<'EOF'
import torch, spconv, pcdet, roverd, ouster.sdk
from pcdet.ops.iou3d_nms import iou3d_nms_cuda
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("spconv", spconv.__version__, "pcdet", pcdet.__version__, "roverd ok, ouster ok, iou3d_nms ok")
EOF
echo "== $(date) SETUP DONE"
