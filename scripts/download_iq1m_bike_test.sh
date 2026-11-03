#!/usr/bin/env bash
# Download the I/Q-1M bike TEST traces (GRT split; held out from the released checkpoints)
# incl. anonymized camera video and LiDAR reflectance (needed by LiDAR weather simulation),
# excluding LiDAR NIR. Then top up `lidar/rfl` for the 3 outdoor test traces.
# ~151 GiB + ~12 GiB rfl (approved by Po-Lin 2026-09-24). Resumable: rerun to continue.
#   tmux new -d -s iq1m-bike 'bash scripts/download_iq1m_bike_test.sh'
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"

RCLONE=rclone
REMOTE="osn-ro:/cmu-wiselab-iq1m/data"
LOCAL="$CAPSTONE_ROOT/data/iq1m"
LOG_DIR="$CAPSTONE_ROOT/data/logs"
BIKE=(edgewood.back edgewood.out ptbreeze.back ptbreeze.out)
OUTDOOR=(fifth shadyside.central shadyside.west)
OPTS=(--transfers 8 --retries 10 --low-level-retries 20 --stats 5m --stats-one-line -v)

ts() { date '+%Y-%m-%d %H:%M:%S'; }
mkdir -p "$LOG_DIR"

for t in "${BIKE[@]}"; do
    echo "[$(ts)] START bike/$t"
    $RCLONE sync "$REMOTE/bike/$t" "$LOCAL/bike/$t" \
        --exclude lidar/nir --exclude lidar/nir_i "${OPTS[@]}" \
        --log-file "$LOG_DIR/dl_bike_${t}.log"
    ln -sfn ../_camera/video.avi "$LOCAL/bike/$t/camera/video.avi"
    echo "[$(ts)] DONE bike/$t ($(du -sh "$LOCAL/bike/$t" | cut -f1))"
done

# copy (not sync) with an include filter, so nothing already downloaded is touched
for t in "${OUTDOOR[@]}"; do
    echo "[$(ts)] START rfl outdoor/$t"
    $RCLONE copy "$REMOTE/outdoor/$t" "$LOCAL/outdoor/$t" \
        --include "lidar/rfl" --include "lidar/rfl_i" "${OPTS[@]}" \
        --log-file "$LOG_DIR/dl_rfl_outdoor_${t}.log"
    echo "[$(ts)] DONE rfl outdoor/$t"
done
echo "[$(ts)] ALL DONE"
