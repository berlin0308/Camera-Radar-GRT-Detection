#!/usr/bin/env bash
# Run RDS-HQ visualizer with Cosmos Drive Dreams data (web UI via viser on port 8080).
# Usage:
#   ./run_visualizer_cosmos.sh [clip_id]
# If clip_id is omitted, uses the clip from data/cosmos_drive_dreams/clip_list_one.json.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data/cosmos_drive_dreams}"
# Force absolute path so Python and webdataset resolve files correctly
DATA_ROOT="$(cd "$DATA_ROOT" 2>/dev/null && pwd || realpath "$DATA_ROOT" 2>/dev/null || echo "$DATA_ROOT")"
DEFAULT_CLIP="0079aad7-0fc5-4722-804d-e7c8c1b84263_570745200000_570765200000"

CLIP_ID="${1:-$DEFAULT_CLIP}"
if [ ! -f "$DATA_ROOT/pose/${CLIP_ID}.tar" ]; then
  echo "Error: pose file not found: $DATA_ROOT/pose/${CLIP_ID}.tar"
  echo "Set DATA_ROOT if your data is elsewhere, e.g. export DATA_ROOT=/path/to/cosmos_drive_dreams"
  exit 1
fi
echo "Input root: $DATA_ROOT"
echo "Clip ID:    $CLIP_ID"
echo "Open browser: http://localhost:8080"
echo ""

cd "$SCRIPT_DIR"
python visualize_rds_hq.py \
  -i "$DATA_ROOT" \
  -c "$CLIP_ID" \
  -d rds_hq_mv
