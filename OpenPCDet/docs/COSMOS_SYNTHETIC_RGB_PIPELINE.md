# Cosmos synthetic RGB + LiDAR (OpenPCDet / BEVFusion)

## Current OpenPCDet behavior

[`tools/create_cosmos_infos.py`](../tools/create_cosmos_infos.py) sets **`CAM_FRONT`** to a single gray **`front_placeholder.png`** for every frame. LiDAR, poses, intrinsics, and GT come from **`lidar_raw`**, **`pose`**, **`pinhole_intrinsic`**, **`all_object_info`**.

Using **real synthetic RGB** requires an extra pipeline: decode MP4 frames and point each info entry at the correct image path.

## Official label ↔ synthetic video correspondence

From the Hugging Face dataset card (Cosmos-Drive-Dreams):

- One **clip** has **2 chunks** (`chunk_id=0` and `1`) and **7 weather** variants  
  (`Foggy`, `Golden_hour`, `Morning`, `Night`, `Rainy`, `Snowy`, `Sunny`).
- Synthetic files follow patterns such as  
  `{clip_id}_{chunk_id}_{weather}.mp4` (inside `generation.tar.gz.part-*` archives after extraction).
- **Chunk 0** corresponds to **label indices `000000`–`000120`** (121 frames).
- **Chunk 1** corresponds to **label indices `000121`–`000241`**.

LiDAR in `lidar_raw` is **10 Hz**; camera-related poses are **30 Hz** (see dataset README). You must use the dataset’s synchronization rules when picking the RGB frame for a given LiDAR sweep.

## Suggested implementation steps (future work)

1. Extract or stream frames from the chosen `{clip_id}_{chunk}_{weather}.mp4` (e.g. OpenCV, decord, ffmpeg).
2. Map each **`frame_id`** in `create_cosmos_infos` (six-digit string from `lidar_raw.npz` naming) to **global frame index** within the clip (0–241 for a 10 s clip at the label sampling rate used by Cosmos).
3. Choose **which weather variant** to use per clip (fixed policy, random aug, or multi-view training).
4. Write per-sample **`cams['CAM_FRONT']['data_path']`** to a repo-relative image path (PNG/JPG), and ensure **`image_calibrate`** / resize settings in the YAML match the stored resolution or add resize in the dataset loader.

Until those steps exist, **finetune with LiDAR (+ geometry)** uses the current infos; **image branch** sees the placeholder.

## Full download (lidar + synthetic)

From the repo root:

```bash
python3 Cosmos-Drive-Dreams/scripts/check_hf_cosmos_access.py
bash Cosmos-Drive-Dreams/scripts/run_full_lidar_synthetic_download.sh
python3 Cosmos-Drive-Dreams/scripts/verify_cosmos_download.py --data_path /path/to/cosmos_drive_dreams
```

Then regenerate infos:

```bash
cd OpenPCDet/tools && python create_cosmos_infos.py --data_path /path/to/cosmos_drive_dreams
```
