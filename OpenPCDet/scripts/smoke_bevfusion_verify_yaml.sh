#!/usr/bin/env bash
# Fast smoke: verify merged YAML / augmentation consistency (no training).
# Usage (from OpenPCDet root, conda env with deps):
#   bash scripts/smoke_bevfusion_verify_yaml.sh
# Optional: OPENPCDET_ROOT, NUSC_ROOT for --dataset both
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${OPENPCDET_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
cd "$ROOT/tools"

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
python verify_bevfusion_augmentations.py --yaml-only

if [ -n "${NUSC_ROOT:-}" ] && [ -d "$NUSC_ROOT" ]; then
  python verify_bevfusion_augmentations.py --dataset both --nusc-root "$NUSC_ROOT" || true
fi

echo "smoke_bevfusion_verify_yaml: OK"
