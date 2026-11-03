#!/usr/bin/env bash
# Download the rest of I/Q-1M (outdoor + bike train traces, all of indoor), incl. camera video and
# LiDAR reflectance, excluding LiDAR NIR. ~2.3 TiB remaining (approved by Po-Lin 2026-09-26).
# Uses `rclone copy` (never deletes): traces already on disk are skipped, and our local
# camera/video.avi symlinks (absent on the remote) are kept. Resumable: rerun to continue.
#   tmux new -d -s iq1m-all 'bash scripts/download_iq1m_all.sh'
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"

RCLONE=rclone
REMOTE="osn-ro:/cmu-wiselab-iq1m/data"
LOCAL="$CAPSTONE_ROOT/data/iq1m"
LOG_DIR="$CAPSTONE_ROOT/data/logs"

ts() { date '+%Y-%m-%d %H:%M:%S'; }
mkdir -p "$LOG_DIR"

for split in outdoor bike indoor; do
    echo "[$(ts)] START $split"
    nice -n 10 $RCLONE copy "$REMOTE/$split" "$LOCAL/$split" \
        --exclude "lidar/nir" --exclude "lidar/nir_i" \
        --transfers 8 --retries 10 --low-level-retries 20 \
        --stats 5m --stats-one-line -v \
        --log-file "$LOG_DIR/dl_all_${split}.log"
    # anonymized video replaces the raw one (red-rover I/Q-1M download docs)
    find "$LOCAL/$split" -path "*/_camera/video.avi" | while read -r v; do
        ln -sfn ../_camera/video.avi "$(dirname "$(dirname "$v")")/camera/video.avi"
    done
    echo "[$(ts)] DONE $split ($(du -sh "$LOCAL/$split" | cut -f1))"
done
echo "[$(ts)] ALL DONE"
