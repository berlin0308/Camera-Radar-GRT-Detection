#!/bin/bash
# D*-v2 validation grid (10/12): fusion/evidential.py --pick on layout physics_v2 (results/sweep/dstar_pick_physics_v2.json)
cd /home/nas/Personal/Berlin/MSCV-Capstone
export IQ1M_DATA=/home/nas/Personal/Berlin/data_s4 IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES=0
nice -n 5 /home/nas/Personal/Berlin/envs/grt/bin/python fusion/evidential.py --pick --config configs/fusion/pp_dstar2.yaml --val-frames 300 --device cuda:0 > /home/nas/Personal/Berlin/data_s4/logs/jobs/dstar2_pick.log 2>&1
echo "===== pick done $(date)" >> /home/nas/Personal/Berlin/data_s4/logs/jobs/dstar2_pick.log
