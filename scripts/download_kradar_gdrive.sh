#!/usr/bin/env bash
# Download K-Radar public Google Drive folder via gdown.
# Folder: https://drive.google.com/drive/folders/1IfKu-jKB1InBXmfacjMKQ4qTm8jiHrG_
#
# If you see "Too many users have viewed or downloaded this file recently":
#   - Wait and retry later, OR
#   - Use browser while logged into Google and export cookies (see below), OR
#   - Use rclone with your own Drive (copy shortcut "Add shortcut to Drive" first).
#
# Usage:
#   ./scripts/download_kradar_gdrive.sh [OUTPUT_DIR]
# With cookies (recommended when quota hits):
#   ./scripts/download_kradar_gdrive.sh [OUTPUT_DIR] /path/to/cookies.txt

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-${ROOT}/data/k-radar-gdrive}"
COOKIES="${2:-}"

FOLDER_URL="https://drive.google.com/drive/folders/1IfKu-jKB1InBXmfacjMKQ4qTm8jiHrG_"

mkdir -p "${OUT}"
cd "${OUT}"

python3 -c "import gdown" 2>/dev/null || pip install -q gdown

GFLAGS=(--folder "${FOLDER_URL}" --remaining-ok)
if [[ -n "${COOKIES}" && -f "${COOKIES}" ]]; then
  GFLAGS=(--cookies "${COOKIES}" "${GFLAGS[@]}")
fi

echo "Downloading to: ${OUT}"
gdown "${GFLAGS[@]}"

echo "Done."
