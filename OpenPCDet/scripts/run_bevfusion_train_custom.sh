#!/usr/bin/env bash
#
# Train BEVFusion on Cosmos-Drive-Dreams (CAM_FRONT + LiDAR) using train/val pkls.
#
# Prerequisites:
#   conda activate mls
#   cd OpenPCDet/tools && python create_cosmos_infos.py --data_path ... --train_ratio 0.85
#   -> cosmos_infos_train.pkl + cosmos_infos_val.pkl under COSMOS_DATA_PATH
#
# Usage (from repo root):
#   conda activate mls
#   bash OpenPCDet/scripts/run_bevfusion_train_custom.sh
#
# Optional env:
#   COSMOS_DATA_PATH, PRETRAINED_BEVFUSION, SWIN_PRETRAINED, BATCH_SIZE, EPOCHS, CUDA_DEVICE, EXTRA_TAG, WORKERS,
#   NUM_EPOCHS_TO_EVAL (default 0: no post-train eval; e.g. NUM_EPOCHS_TO_EVAL=$EPOCHS to eval after train)
#   USE_AMP=1, SYNC_BN=1 — recommended for multi-GPU BEVFusion (matches typical nuScenes/Cosmos runs).
#
# Multi-GPU: set CUDA_DEVICE=0,1,2 (comma-separated). BATCH_SIZE is the total batch across all GPUs and must be
#   divisible by the GPU count (e.g. 3 GPUs -> use 3, 6, 9, ...). Uses tools/scripts/dist_train.sh (--launcher pytorch).
#
# Resume: train.py auto-resumes from the latest checkpoint in output/.../<EXTRA_TAG>/ckpt/ if any exist.
# For a fresh run from pretrained only, use a new EXTRA_TAG or remove old *.pth in that ckpt directory.
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$(cd "$SCRIPT_DIR/../tools" && pwd)"
COSMOS_DATA_PATH="${COSMOS_DATA_PATH:-/home/nas/polin/cmu-berlin/MSCV-Capstone/data/cosmos_drive_dreams}"
PRETRAINED_BEVFUSION="${PRETRAINED_BEVFUSION:-$SCRIPT_DIR/../checkpoints/bevfusion_nuscenes.pth}"
SWIN_PRETRAINED="${SWIN_PRETRAINED:-$SCRIPT_DIR/../checkpoints/swint-nuimages-pretrained.pth}"
BATCH_SIZE="${BATCH_SIZE:-4}"
EPOCHS="${EPOCHS:-3}"
WORKERS="${WORKERS:-4}"
EXTRA_TAG="${EXTRA_TAG:-cosmos_trainval}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"

export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"

# Count visible GPUs (comma-separated indices, e.g. 0,1,2 -> 3)
CUDA_DEVICE_NOSPACES="${CUDA_DEVICE// /}"
IFS=',' read -r -a _CUDA_DEVICE_ARR <<< "$CUDA_DEVICE_NOSPACES"
NUM_GPUS="${#_CUDA_DEVICE_ARR[@]}"
if [ "$NUM_GPUS" -lt 1 ]; then
  echo "Error: CUDA_DEVICE is empty" >&2
  exit 1
fi

if [ ! -f "$PRETRAINED_BEVFUSION" ]; then
  echo "Error: pretrained BEVFusion checkpoint not found: $PRETRAINED_BEVFUSION" >&2
  exit 1
fi
if [ ! -f "$COSMOS_DATA_PATH/cosmos_infos_train.pkl" ]; then
  echo "Error: missing $COSMOS_DATA_PATH/cosmos_infos_train.pkl" >&2
  exit 1
fi
if [ ! -f "$COSMOS_DATA_PATH/cosmos_infos_val.pkl" ]; then
  echo "Error: missing $COSMOS_DATA_PATH/cosmos_infos_val.pkl" >&2
  exit 1
fi

cd "$TOOLS_DIR"

# --num_epochs_to_eval: 0 = train only; >0 evaluates last N epochs after training (see train.py).
CFG_FILE="${CFG_FILE:-cfgs/nuscenes_models/bevfusion_cosmos_front120_filter.yaml}"
# train.py: --set uses nargs=REMAINDER — anything after --set becomes cfg key/value pairs.
# Put --use_amp / --sync_bn BEFORE --set or they are swallowed and break cfg_from_list (odd length).
TRAIN_ARGS=(
  --cfg_file "$CFG_FILE"
  --extra_tag "$EXTRA_TAG"
  --batch_size "$BATCH_SIZE"
  --epochs "$EPOCHS"
  --workers "$WORKERS"
  --pretrained_model "$PRETRAINED_BEVFUSION"
  --num_epochs_to_eval "${NUM_EPOCHS_TO_EVAL:-0}"
)
[ "${USE_AMP:-0}" = "1" ] && TRAIN_ARGS+=(--use_amp)
[ "${SYNC_BN:-0}" = "1" ] && TRAIN_ARGS+=(--sync_bn)
TRAIN_ARGS+=(
  --set
  MODEL.IMAGE_BACKBONE.INIT_CFG.checkpoint "$SWIN_PRETRAINED"
  DATA_CONFIG.DATA_PATH "$COSMOS_DATA_PATH"
)

if [ "$NUM_GPUS" -gt 1 ]; then
  if [ $((BATCH_SIZE % NUM_GPUS)) -ne 0 ]; then
    echo "Error: BATCH_SIZE ($BATCH_SIZE) must be divisible by GPU count ($NUM_GPUS) for distributed training." >&2
    echo "Example: CUDA_DEVICE=0,1,2 BATCH_SIZE=6  (2 samples per GPU)" >&2
    exit 1
  fi
  # Consumer GPUs (e.g. TITAN/GeForce): NCCL P2P can trigger invalid usage; disable if you see DDP/NCCL errors.
  if [ "${NCCL_P2P_DISABLE:-}" = "" ]; then
    export NCCL_P2P_DISABLE=1
  fi
  bash "$TOOLS_DIR/scripts/dist_train.sh" "$NUM_GPUS" "${TRAIN_ARGS[@]}"
else
  python train.py "${TRAIN_ARGS[@]}"
fi
