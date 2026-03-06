#!/usr/bin/env bash
# Run from Cosmos-Drive-Dreams repo root.
# Usage: ./scripts/run_pipeline.sh [--skip-render] [--skip-captions] [--skip-transfer25] [--skip-lidar]
# See cosmos/PIPELINE_TRANSFER25_PLAN.md for directory layout and references.

set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# --- Config: set these once (or export before running) ---
PIPELINE_ROOT="${PIPELINE_ROOT:-$(pwd)/pipeline_outputs}"
RDS_HQ_ROOT="${RDS_HQ_ROOT:-$(pwd)/assets/example}"
TRANSFER25_ROOT="${TRANSFER25_ROOT:-../cosmos-transfer2.5}"
CAPTION_INPUT="${CAPTION_INPUT:-$RDS_HQ_ROOT/captions}"
NUM_GPUS_MULTIVIEW="${NUM_GPUS_MULTIVIEW:-8}"

mkdir -p "$PIPELINE_ROOT"/{1_conditions,2_captions,3_transfer25_specs,4_multiview_rgb,5_lidar_gen_input,6_lidar_output}

# --- Step 1: Prepare condition videos (Drive-Dreams toolkit) ---
step1() {
  echo "[Step 1] Render condition videos -> $PIPELINE_ROOT/1_conditions"
  cd cosmos-drive-dreams-toolkits
  python render_from_rds_hq.py \
    -i "$RDS_HQ_ROOT" \
    -o "$PIPELINE_ROOT/1_conditions" \
    -d rds_hq_mv \
    --skip lidar
  cd "$REPO_ROOT"
}

# --- Step 2: Enrich prompts (Drive-Dreams script) ---
step2() {
  echo "[Step 2] Rewrite captions -> $PIPELINE_ROOT/2_captions"
  python scripts/rewrite_caption.py \
    -i "$CAPTION_INPUT" \
    -o "$PIPELINE_ROOT/2_captions"
}

# --- Step 3a: Generate Transfer 2.5 multiview spec(s) ---
step3a_generate_specs() {
  echo "[Step 3a] Generate Transfer 2.5 multiview specs -> $PIPELINE_ROOT/3_transfer25_specs"
  python scripts/generate_transfer25_specs.py \
    --conditions_dir "$PIPELINE_ROOT/1_conditions" \
    --captions_dir "$PIPELINE_ROOT/2_captions" \
    --out_dir "$PIPELINE_ROOT/3_transfer25_specs"
}

# --- Step 3b: Run Cosmos-Transfer 2.5 multiview (external repo) ---
step3b_transfer25() {
  echo "[Step 3b] Transfer 2.5 multiview -> $PIPELINE_ROOT/4_multiview_rgb"
  if [[ ! -d "$TRANSFER25_ROOT" ]]; then
    echo "TRANSFER25_ROOT=$TRANSFER25_ROOT not found. Clone cosmos-transfer2.5 or set TRANSFER25_ROOT."
    return 1
  fi
  SPEC_FILE=$(find "$PIPELINE_ROOT/3_transfer25_specs" -name "*.json" 2>/dev/null | head -1)
  if [[ -z "$SPEC_FILE" ]]; then
    echo "No spec in $PIPELINE_ROOT/3_transfer25_specs. Run step3a_generate_specs first."
    return 1
  fi
  cd "$TRANSFER25_ROOT"
  torchrun --nproc_per_node="$NUM_GPUS_MULTIVIEW" --master_port=12341 \
    -m examples.multiview \
    -i "$SPEC_FILE" \
    -o "$PIPELINE_ROOT/4_multiview_rgb"
  cd "$REPO_ROOT"
}

# --- Step 4a: Prepare Lidar-Gen input layout ---
step4a_lidar_layout() {
  echo "[Step 4a] Prepare lidar-gen input -> $PIPELINE_ROOT/5_lidar_gen_input"
  python scripts/prepare_lidar_gen_input.py \
    --multiview_dir "$PIPELINE_ROOT/4_multiview_rgb" \
    --rds_hq_root "$RDS_HQ_ROOT" \
    --out_dir "$PIPELINE_ROOT/5_lidar_gen_input"
}

# --- Step 4b: Run Cosmos-Transfer-LidarGen inference ---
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
SKIP_TRANSFER25=false
SKIP_LIDAR=false
for arg in "$@"; do
  case $arg in
    --skip-render)      SKIP_RENDER=true ;;
    --skip-captions)    SKIP_CAPTIONS=true ;;
    --skip-transfer25)  SKIP_TRANSFER25=true ;;
    --skip-lidar)       SKIP_LIDAR=true ;;
  esac
done

$SKIP_RENDER     || step1
$SKIP_CAPTIONS   || step2
$SKIP_TRANSFER25 || { step3a_generate_specs; step3b_transfer25; }
$SKIP_LIDAR      || { step4a_lidar_layout; step4b_lidar_gen; }

echo "Done. Outputs under $PIPELINE_ROOT"
