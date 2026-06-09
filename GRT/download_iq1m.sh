#!/usr/bin/env bash
set -euo pipefail

RCLONE=~/bin/rclone
REMOTE="osn-ro:/cmu-wiselab-iq1m/data"
LOCAL="/home/nas/polin/cmu-berlin/MSCV-Capstone/GRT/data/iq1m"
LOG_DIR="/home/nas/polin/cmu-berlin/MSCV-Capstone/GRT/data/iq1m"
TRANSFERS=4
CHECKERS=8

ts() { date '+%Y-%m-%d %H:%M:%S'; }

sync_split() {
    local split="$1"
    local log="$LOG_DIR/download_${split}.log"
    echo "[$(ts)] START $split" | tee -a "$log"
    $RCLONE sync "$REMOTE/$split" "$LOCAL/$split" \
        --transfers $TRANSFERS \
        --checkers $CHECKERS \
        --stats 60s \
        --log-level INFO \
        --log-file "$log" \
        --exclude "*/lidar/rfl/*" \
        --exclude "*/lidar/nir/*"
    echo "[$(ts)] DONE $split" | tee -a "$log"
}

echo "[$(ts)] === IQ1M download started ==="
sync_split bike
sync_split indoor
sync_split outdoor
echo "[$(ts)] === ALL SPLITS DONE ==="
