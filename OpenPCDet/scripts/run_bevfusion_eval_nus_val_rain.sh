#!/usr/bin/env bash
# BEVFusion eval on nuScenes official val subset: scenes with "rain" in scene.description.
# Requires: data/nuscenes/v1.0-trainval/nuscenes_infos_10sweeps_val_rain.pkl
#           (bash scripts/create_nuscenes_val_weather_subsets.sh)
#
# Usage (from OpenPCDet root, after conda activate mls):
#   BEVFUSION_CKPT=/path/to.pth CUDA_ID=0 bash scripts/run_bevfusion_eval_nus_val_rain.sh
# Optional: MAX_SAMPLES=50 NO_INFER_TIME=1
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CFG_FILE="${CFG_FILE:-cfgs/nuscenes_models/bevfusion_val_rain.yaml}"
exec bash "$SCRIPT_DIR/run_bevfusion_eval_nus.sh"
