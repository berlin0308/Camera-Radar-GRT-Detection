#!/usr/bin/env bash
# Run BEVFusion on multiple nuScenes frames and save as MP4.
# Use --one_scene for consecutive frames from a single scene (temporally ordered).
#
# Usage (from OpenPCDet or OpenPCDet/tools):
#   bash tools/run_demo_nuscenes_video.sh
#   bash tools/run_demo_nuscenes_video.sh [path/to/checkpoint.pth] [output.mp4]
#   NUM_FRAMES=100 ONE_SCENE=1 bash tools/run_demo_nuscenes_video.sh
#
# Prerequisites: conda mls, xvfb-run, nuScenes data + pkl infos.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENPCDET_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"

if command -v conda &>/dev/null; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate mls
fi

CKPT="${1:-$OPENPCDET_ROOT/checkpoints/bevfusion_nuscenes.pth}"
OUT_MP4="${2:-demo_nuscenes.mp4}"
NUSCENES_ROOT="${NUSCENES_ROOT:-$OPENPCDET_ROOT/data/nuscenes/v1.0-trainval}"
NUM_FRAMES="${NUM_FRAMES:-50}"
ONE_SCENE="${ONE_SCENE:-0}"
FPS="${FPS:-10}"

[[ "$CKPT" != /* ]] && CKPT="$OPENPCDET_ROOT/$CKPT"
[[ "$NUSCENES_ROOT" != /* ]] && NUSCENES_ROOT="$OPENPCDET_ROOT/$NUSCENES_ROOT"

if [[ ! -f "$CKPT" ]]; then
  echo "Error: Checkpoint not found: $CKPT" >&2
  exit 1
fi
if [[ ! -f "$NUSCENES_ROOT/nuscenes_infos_10sweeps_val.pkl" ]]; then
  echo "Error: nuscenes_infos_10sweeps_val.pkl not found under $NUSCENES_ROOT" >&2
  exit 1
fi

echo "Running BEVFusion multi-frame demo -> MP4..."
echo "  ckpt: $CKPT"
echo "  nuscenes_root: $NUSCENES_ROOT"
echo "  num_frames: $NUM_FRAMES  one_scene: $ONE_SCENE  fps: $FPS"
echo "  output: $OUT_MP4"

EXTRA=()
[[ "$ONE_SCENE" = "1" ]] && EXTRA+=(--one_scene)

if xvfb-run -a python demo_nuscenes_video.py \
  --cfg_file cfgs/nuscenes_models/bevfusion_front120_filter.yaml \
  --ckpt "$CKPT" \
  --nuscenes_root "$NUSCENES_ROOT" \
  --num_frames "$NUM_FRAMES" \
  --output_mp4 "$OUT_MP4" \
  --fps "$FPS" \
  --no_viz \
  "${EXTRA[@]}"; then
  echo "Saved video to: $OUT_MP4"
else
  echo "Video generation failed (no frames or error)." >&2
  exit 1
fi
