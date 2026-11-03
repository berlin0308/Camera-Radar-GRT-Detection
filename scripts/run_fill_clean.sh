#!/bin/bash
# Clean camera / radar caches on the night + mud rows of GRT's 35 training traces (protocol v3 item 11; bev/fill_clean_rows.py).
# Computes into cache/t2_scale/fill now; merges after RALF's g1r finished; writes cache/t2_scale/fill/MERGED. Resumable.
#   tmux new -d -s fillclean "bash scripts/run_fill_clean.sh >> data_s4/logs/jobs/fill_clean.log 2>&1"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4} IQ1M_STRIDE=4 JAXTYPING_DISABLE=1
require_dir "$IQ1M_DATA"
PY=$CAPSTONE_ROOT/envs/grt/bin/python
F=$IQ1M_DATA/cache/t2_scale/fill
R=$IQ1M_DATA/cache/t2_scale/rows_fill
gpu() { nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | \
        awk -F', ' '{idle = ($2 < 500 && $3 < 5) ? 0 : 1; print idle, $2, $1}' | sort -n -k1,1 -k2,2 | head -1 | awk '{print $3}'; }
say() { echo "===== $(date '+%m-%d %H:%M') $*"; }
source scripts/lib/chain.sh
chain_begin FILL_CLEAN
GRT=$($PY -c "from scripts.t2_scale_assign import grt_train; print(' '.join(grt_train()))")
$PY bev/fill_clean_rows.py rows </dev/null || exit 1
G=$(gpu); say "camera on GPU $G"
CUDA_VISIBLE_DEVICES=$G $PY camnet/predict.py --rows-dir $R --traces $GRT --variants clean --out $F/camera_bev --workers 12 </dev/null || exit 1
nice -n 10 $PY bev/camera_quality.py --rows-dir $R --traces $GRT --variants clean --out $F/camera_bev --workers 12 </dev/null || exit 1
nice -n 10 $PY bev/camera_quality.py --entropy --rows-dir $R --traces $GRT --variants clean --out $F/camera_bev --workers 12 </dev/null || exit 1
G=$(gpu); say "clean tokens on GPU $G"
CUDA_VISIBLE_DEVICES=$G $PY bev/grt_tokens_rows.py --variant clean --rows-dir $R --traces $GRT --out $F/grt_tokens --workers 8 </dev/null || exit 1
say "MILESTONE fill computed"
wait_for_chain $IQ1M_DATA/logs/jobs/g1r_v1.log "G1R V1" "G1R V1 ALL DONE"
G=$(gpu); CUDA_VISIBLE_DEVICES=$G $PY bev/fill_clean_rows.py merge </dev/null || exit 1
touch $F/MERGED
say "MILESTONE fill merged"
