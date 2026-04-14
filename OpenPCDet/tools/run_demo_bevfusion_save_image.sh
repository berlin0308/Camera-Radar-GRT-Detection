#!/usr/bin/env bash
# Run BEVFusion demo headless and save output to image(s).
# Uses xvfb for virtual display so --save_image works without a real display.
#
# Usage (from OpenPCDet or OpenPCDet/tools):
#   bash tools/run_demo_bevfusion_save_image.sh
#   bash tools/run_demo_bevfusion_save_image.sh [path/to/checkpoint.pth] [output_image.png]
#   DATA_PATH=/path/to/point_clouds bash tools/run_demo_bevfusion_save_image.sh
#
# Prerequisites: conda env mls, xvfb-run, and demo point cloud data in demo_data/ (or set DATA_PATH).

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENPCDET_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"

# Activate conda
# source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate mls

# Checkpoint: default to downloaded BEVFusion ckpt; resolve relative paths against repo root
CKPT="${1:-$OPENPCDET_ROOT/checkpoints/bevfusion_nuscenes.pth}"
OUT_IMAGE="${2:-demo_out.png}"
DATA_PATH="${DATA_PATH:-demo_data}"

[[ "$CKPT" != /* ]] && CKPT="$OPENPCDET_ROOT/$CKPT"

if [[ ! -f "$CKPT" ]]; then
  echo "Error: Checkpoint not found: $CKPT" >&2
  echo "Usage: $0 [path/to/checkpoint.pth] [output_image.png]" >&2
  echo "Download: bash scripts/download_bevfusion_ckpt.sh" >&2
  exit 1
fi

if [[ ! -d "$DATA_PATH" ]] && [[ ! -f "$DATA_PATH" ]]; then
  echo "Warning: Data path not found: $DATA_PATH (put .bin or .npy point clouds there)" >&2
fi

# Use .npy if data path has only .npy files (e.g. tools/demo_data/sample.npy) so we get samples > 0
EXT='.bin'
if [[ -d "$DATA_PATH" ]]; then
  n_bin=$(find "$DATA_PATH" -maxdepth 1 -name '*.bin' 2>/dev/null | wc -l)
  n_npy=$(find "$DATA_PATH" -maxdepth 1 -name '*.npy' 2>/dev/null | wc -l)
  if [[ "$n_bin" -eq 0 && "$n_npy" -gt 0 ]]; then
    EXT='.npy'
  fi
fi

echo "Running BEVFusion demo (headless, save image)..."
echo "  ckpt: $CKPT"
echo "  data: $DATA_PATH (ext: $EXT)"
echo "  out:  $OUT_IMAGE"

xvfb-run -a python demo.py \
  --cfg_file cfgs/nuscenes_models/bevfusion_front120_filter.yaml \
  --ckpt "$CKPT" \
  --data_path "$DATA_PATH" \
  --ext "$EXT" \
  --no_viz \
  --save_image "$OUT_IMAGE"

echo "Saved image to: $OUT_IMAGE"
