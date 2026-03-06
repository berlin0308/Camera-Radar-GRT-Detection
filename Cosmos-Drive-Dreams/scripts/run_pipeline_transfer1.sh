#!/usr/bin/env bash
# Run from Cosmos-Drive-Dreams repo root.
# Pipeline using Cosmos-Transfer1-7B-Sample-AV (hdmap/lidar -> single-view -> multiview).
# Usage: ./scripts/run_pipeline_transfer1.sh [--skip-render] [--skip-captions] [--skip-transfer1] [--skip-lidar]
# Layout: 1_conditions, 2_captions, 3_single_view, 4_multiview_rgb, 5_lidar_gen_input, 6_lidar_output

set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# --- Config: set these once (or export before running) ---
PIPELINE_ROOT="${PIPELINE_ROOT:-$(pwd)/pipeline_outputs}"
RDS_HQ_ROOT="${RDS_HQ_ROOT:-$(pwd)/assets/example}"
CAPTION_INPUT="${CAPTION_INPUT:-$RDS_HQ_ROOT/captions}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$(pwd)/checkpoints}"
NUM_GPUS="${NUM_GPUS:-1}"

# Optional: set for transformer_engine / cudnn (e.g. conda env)
export LD_LIBRARY_PATH="${CONDA_PREFIX:-}/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
export CUDA_HOME="${CUDA_HOME:-$CONDA_PREFIX}"
export PYTHONPATH="${REPO_ROOT}/cosmos-transfer1${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$PIPELINE_ROOT"/{1_conditions,2_captions,3_single_view,4_multiview_rgb,5_lidar_gen_input,6_lidar_output}

# --- Step 1: Prepare condition videos (HDMap + LiDAR for Transfer1; skip world_scenario) ---
step1() {
  echo "[Step 1] Render condition videos (hdmap + lidar) -> $PIPELINE_ROOT/1_conditions"
  cd cosmos-drive-dreams-toolkits
  python render_from_rds_hq.py \
    -i "$RDS_HQ_ROOT" \
    -o "$PIPELINE_ROOT/1_conditions" \
    -d rds_hq_mv \
    --skip world_scenario
  cd "$REPO_ROOT"
}

# --- Step 2: Enrich prompts ---
step2() {
  echo "[Step 2] Rewrite captions -> $PIPELINE_ROOT/2_captions"
  python scripts/rewrite_caption.py \
    -i "$CAPTION_INPUT" \
    -o "$PIPELINE_ROOT/2_captions"
}

# --- Step 3a: Cosmos-Transfer1 single-view (hdmap/lidar -> front RGB) ---
step3a_single_view() {
  echo "[Step 3a] Transfer1 single-view -> $PIPELINE_ROOT/3_single_view"
  python scripts/generate_video_single_view.py \
    --caption_path "$PIPELINE_ROOT/2_captions" \
    --input_path "$PIPELINE_ROOT/1_conditions" \
    --video_save_folder "$PIPELINE_ROOT/3_single_view" \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --is_av_sample \
    --controlnet_specs assets/sample_av_hdmap_spec.json \
    --num_gpus "$NUM_GPUS" \
    --offload_text_encoder_model \
    --skip_guardrail
}

# --- Step 3b: Cosmos-Transfer1 multiview (single-view + hdmap -> multi-view RGB) ---
step3b_multiview() {
  echo "[Step 3b] Transfer1 multiview -> $PIPELINE_ROOT/4_multiview_rgb"
  python scripts/generate_video_multi_view.py \
    --caption_path "$PIPELINE_ROOT/2_captions" \
    --input_path "$PIPELINE_ROOT/1_conditions" \
    --input_view_path "$PIPELINE_ROOT/3_single_view" \
    --video_save_folder "$PIPELINE_ROOT/4_multiview_rgb" \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --is_av_sample \
    --controlnet_specs assets/sample_av_hdmap_multiview_spec.json \
    --num_gpus "$NUM_GPUS" \
    --offload_text_encoder_model \
    --skip_guardrail
}

# --- Step 4a: Prepare Lidar-Gen input layout ---
step4a_lidar_layout() {
  echo "[Step 4a] Prepare lidar-gen input -> $PIPELINE_ROOT/5_lidar_gen_input"
  python scripts/prepare_lidar_gen_input.py \
    --multiview_dir "$PIPELINE_ROOT/4_multiview_rgb" \
    --rds_hq_root "$RDS_HQ_ROOT" \
    --out_dir "$PIPELINE_ROOT/5_lidar_gen_input"
}

# --- Step 4b: Cosmos-Transfer-LidarGen inference ---
step4b_lidar_gen() {
  echo "[Step 4b] Lidar-Gen -> $PIPELINE_ROOT/6_lidar_output"
  cd cosmos-transfer-lidargen
  torchrun --master_port=29502 --nproc_per_node=1 \
    cosmos_predict1/diffusion/inference/imagetolidar_cli.py \
    --save_dir "$PIPELINE_ROOT/6_lidar_output" \
    --checkpoint checkpoints/Cosmos-Transfer-LidarGen/model.pt \
    --experiment text2world_imagetolidar \
    --filter_outlier \
    -- experiment=text2world_imagetolidar dataloader_train.batch_size=1
  cd "$REPO_ROOT"
}

# --- Parse flags and run ---
SKIP_RENDER=false
SKIP_CAPTIONS=false
SKIP_TRANSFER1=false
SKIP_LIDAR=false
for arg in "$@"; do
  case $arg in
    --skip-render)     SKIP_RENDER=true ;;
    --skip-captions)   SKIP_CAPTIONS=true ;;
    --skip-transfer1)  SKIP_TRANSFER1=true ;;
    --skip-lidar)      SKIP_LIDAR=true ;;
  esac
done

$SKIP_RENDER    || step1
$SKIP_CAPTIONS  || step2
$SKIP_TRANSFER1 || { step3a_single_view; step3b_multiview; }
$SKIP_LIDAR     || { step4a_lidar_layout; step4b_lidar_gen; }

echo "Done. Outputs under $PIPELINE_ROOT"
