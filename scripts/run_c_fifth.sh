#!/usr/bin/env bash
# C baseline on all of outdoor/fifth: Depth Pro (4 GPUs) -> ground-plane BEV -> Chamfer at ±56°.
set -euo pipefail
cd /home/nas/Personal/Berlin/MSCV-Capstone
export HF_HOME=/home/nas/Personal/Berlin/data/hf HF_HUB_OFFLINE=1
ts() { date '+%F %T'; }
echo "[$(ts)] depth"
/home/nas/Personal/Berlin/envs/depth/bin/python bev/camera_depth.py --traces outdoor/fifth --gpus 0 1 2 3
echo "[$(ts)] bev"
OMP_NUM_THREADS=4 nice -n 10 /home/nas/Personal/Berlin/envs/depth/bin/python bev/camera_to_bev.py --traces outdoor/fifth
echo "[$(ts)] chamfer"
JAXTYPING_DISABLE=1 /home/nas/Personal/Berlin/envs/grt/bin/python eval/chamfer_eval.py --name C_depthpro_ground_fov56 \
    --pred bev:/home/nas/Personal/Berlin/data/cache/camera_bev/depth_pro --az-min -55.9 --az-max 56.3 --traces outdoor/fifth
echo "[$(ts)] ALL DONE"
