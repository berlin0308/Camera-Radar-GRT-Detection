#!/usr/bin/env bash
# Download the I/Q-1M outdoor TEST traces (GRT split) incl. anonymized camera video,
# excluding LiDAR reflectance / NIR. ~180 GiB total (approved by Po-Lin 2026-09-23).
# Resumable: rerun to continue. Run detached, e.g.
#   tmux new -d -s iq1m-test 'bash scripts/download_iq1m_outdoor_test.sh'
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"

RCLONE=rclone
REMOTE="osn-ro:/cmu-wiselab-iq1m/data/outdoor"
LOCAL="$CAPSTONE_ROOT/data/iq1m/outdoor"
LOG_DIR="$CAPSTONE_ROOT/data/logs"
TRACES=(fifth shadyside.central shadyside.west)
WAIT_SESSION="${WAIT_SESSION:-iq1m-dl}"  # finish an earlier download into the same dir first

ts() { date '+%Y-%m-%d %H:%M:%S'; }
mkdir -p "$LOG_DIR"

while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
    echo "[$(ts)] waiting for tmux session $WAIT_SESSION to finish"; sleep 300
done

for t in "${TRACES[@]}"; do
    echo "[$(ts)] START $t"
    $RCLONE sync "$REMOTE/$t" "$LOCAL/$t" \
        --exclude lidar/nir --exclude lidar/rfl \
        --exclude lidar/nir_i --exclude lidar/rfl_i \
        --transfers 8 --retries 10 --low-level-retries 20 \
        --stats 5m --stats-one-line -v \
        --log-file "$LOG_DIR/dl_outdoor_${t}.log"
    # Anonymized video replaces the raw one (see red-rover I/Q-1M download docs).
    ln -sfn ../_camera/video.avi "$LOCAL/$t/camera/video.avi"
    echo "[$(ts)] DONE $t ($(du -sh "$LOCAL/$t" | cut -f1))"
done
echo "[$(ts)] ALL DONE"
