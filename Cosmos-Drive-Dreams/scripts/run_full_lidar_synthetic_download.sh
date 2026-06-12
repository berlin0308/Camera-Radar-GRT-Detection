#!/usr/bin/env bash
# Full download: common folders + lidar_raw + cosmos_synthetic (no hdmap by default).
# Resume-safe: re-run the same command; existing files are skipped.
#
# Prerequisites:
#   pip install huggingface_hub tqdm
#   huggingface-cli login   # after accepting HF dataset terms
#   python3 Cosmos-Drive-Dreams/scripts/check_hf_cosmos_access.py
#
# Disk: budget ~1–2 TB+ for lidar + synthetic + common (add hdmap if FILE_TYPES includes it).
#
# Usage (from MSCV-Capstone repo root):
#   bash Cosmos-Drive-Dreams/scripts/run_full_lidar_synthetic_download.sh
#   COSMOS_ODIR=/data/cosmos WORKERS=8 bash Cosmos-Drive-Dreams/scripts/run_full_lidar_synthetic_download.sh
#   FILE_TYPES=lidar,synthetic,hdmap WORKERS=4 bash ...
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ODIR="${COSMOS_ODIR:-$REPO_ROOT/data/cosmos_drive_dreams}"
WORKERS="${WORKERS:-4}"
FILE_TYPES="${FILE_TYPES:-lidar,synthetic}"

echo "Output dir: $ODIR"
echo "file_types: $FILE_TYPES  workers: $WORKERS"
exec python3 "$SCRIPT_DIR/download.py" \
  --odir "$ODIR" \
  --file_types "$FILE_TYPES" \
  --workers "$WORKERS" \
  "$@"
