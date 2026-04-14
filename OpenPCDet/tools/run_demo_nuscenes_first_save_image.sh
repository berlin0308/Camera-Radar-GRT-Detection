#!/usr/bin/env bash
# Run BEVFusion demo on the first nuScenes sample (LIDAR + single front camera), headless, save image.
# Uses NuScenesDataset and pkl infos, so nuscenes_infos_10sweeps_val.pkl must exist under nuscenes root.
#
# Usage (from OpenPCDet or OpenPCDet/tools):
#   bash tools/run_demo_nuscenes_first_save_image.sh
#   bash tools/run_demo_nuscenes_first_save_image.sh [path/to/checkpoint.pth] [output_image.png]
#   NUSCENES_ROOT=/path/to/v1.0-trainval bash tools/run_demo_nuscenes_first_save_image.sh
#
# Prerequisites: conda env mls, xvfb-run, nuScenes data with pkl infos (see run_bevfusion_test.sh).

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENPCDET_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"

# Activate conda env mls if available (required for OpenPCDet CUDA ops)
if command -v conda &>/dev/null; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate mls
fi

CKPT="${1:-$OPENPCDET_ROOT/checkpoints/bevfusion_nuscenes.pth}"
OUT_IMAGE="${2:-demo_nuscenes_first.png}"
NUSCENES_ROOT="${NUSCENES_ROOT:-$OPENPCDET_ROOT/data/nuscenes/v1.0-trainval}"

[[ "$CKPT" != /* ]] && CKPT="$OPENPCDET_ROOT/$CKPT"
[[ "$NUSCENES_ROOT" != /* ]] && NUSCENES_ROOT="$OPENPCDET_ROOT/$NUSCENES_ROOT"

if [[ ! -f "$CKPT" ]]; then
  echo "Error: Checkpoint not found: $CKPT" >&2
  echo "Usage: $0 [path/to/checkpoint.pth] [output_image.png]" >&2
  exit 1
fi
if [[ ! -d "$NUSCENES_ROOT" ]]; then
  echo "Error: nuScenes root not found: $NUSCENES_ROOT" >&2
  exit 1
fi
if [[ ! -f "$NUSCENES_ROOT/nuscenes_infos_10sweeps_val.pkl" ]]; then
  echo "Error: nuscenes_infos_10sweeps_val.pkl not found under $NUSCENES_ROOT" >&2
  echo "Generate with: python -m pcdet.datasets.nuscenes.nuscenes_dataset --func create_nuscenes_infos \\" >&2
  echo "  --cfg_file cfgs/dataset_configs/nuscenes_dataset.yaml --version v1.0-trainval --with_cam" >&2
  exit 1
fi

echo "Running BEVFusion demo: first nuScenes sample (LIDAR + CAM_FRONT), headless, save image..."
echo "  ckpt:          $CKPT"
echo "  nuscenes_root: $NUSCENES_ROOT"
echo "  out:           $OUT_IMAGE"

xvfb-run -a python demo_nuscenes_first.py \
  --cfg_file cfgs/nuscenes_models/bevfusion_front120_filter.yaml \
  --ckpt "$CKPT" \
  --nuscenes_root "$NUSCENES_ROOT" \
  --sample_index 0 \
  --save_image "$OUT_IMAGE" \
  --no_viz

echo "Saved image to: $OUT_IMAGE"
