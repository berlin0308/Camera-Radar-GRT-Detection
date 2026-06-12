# Cosmos BEV spatial alignment training (`L_align`)

This project adds an **opt-in** path: same mixed nuScenes + Cosmos training as before when the flag is off; when on, Cosmos batches use a **second stochastic augmentation** (`BEV_ALIGN_DUAL_PREPARE`) and an extra loss aligns `**spatial_features_2d`** (after `backbone_2d`, before `dense_head`) between the two views.

## Switches


| Mechanism                                                 | Effect                                                                                                                                                |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| CLI `--cosmos_bev_align_train`                            | Enables `cfg.MODEL.BEV_SPATIAL_ALIGN`, sets Cosmos `BEV_ALIGN_DUAL_PREPARE`, optional Swin freeze, DDP `find_unused_parameters=True`.                 |
| Env `COSMOS_BEV_ALIGN_TRAIN=1` (or `true` / `yes` / `on`) | Same as adding `--cosmos_bev_align_train` (parsed after argparse).                                                                                    |
| `--cosmos_bev_align_lambda`                               | Weight on cosine alignment loss (default `0.1`).                                                                                                      |
| `--cosmos_bev_align_skip_swin_freeze`                     | Do **not** freeze Swin at startup; `TWO_STAGE_FINETUNE` image backbone logic runs as in the base code.                                                |
| `--cosmos_bev_align_pair_json`                            | Reserved: path to `cosmos_single_view_pair_index.json` for future RGB / mp4 pairing (current alignment uses **dual `prepare_data`**, not mp4 groups). |


When the flag is **off**, the training graph and dataloaders match the previous defaults (no `L_align`, nuScenes loader does not build a second view).

## Mixed training requirements

- `MIXED_DOMAIN_TRAINING.ENABLED: True` with Cosmos loader (same as existing mixed setup).
- Batches must carry `domain: cosmos` / `nuscenes` (handled by `MixedDualDomainTrainingWrapper`).
- `L_align` runs only when `domain == 'cosmos'`, `bev_align_has_view2`, and `BEV_SPATIAL_ALIGN.ENABLED`.

## Partial finetune (default with align)

`train.py` calls `apply_cosmos_bev_align_partial_freeze(..., freeze_image_backbone=True)` unless `--cosmos_bev_align_skip_swin_freeze` is set.

If `OPTIMIZATION.TWO_STAGE_FINETUNE` is enabled in the YAML, `**train_utils` skips per-epoch Swin unfreezing** while `COSMOS_BEV_ALIGN_TRAIN` is on and skip-freeze is off, so Swin stays frozen for the whole run (consistent with the partial finetune story).

## Ablation matrix (commands)

Use the same `--cfg_file` and data env as your baseline; only the align flags change.

1. **Baseline (no alignment)**
  Do **not** pass `--cosmos_bev_align_train`.
2. **+ `L_align` (Cosmos-only, dual aug)**
  Add: `--cosmos_bev_align_train --cosmos_bev_align_lambda 0.05` (tune λ; monitor `loss_trans` vs `loss_bev_align` in logs / TensorBoard).
3. **+ Swin trainable (ablation)**
  Add: `--cosmos_bev_align_train --cosmos_bev_align_skip_swin_freeze`.
4. **Optional: stricter two-stage**
  Train with align, then a second job: nuScenes-only tail (your existing `COSMOS_BATCH_PROPORTION_BY_EPOCH` zeros) or a short real-only finetune from a saved checkpoint.

## Pair index (mp4 grouping, offline)

Build a JSON of `pair_group_id -> [paths]` from extracted `generation/` trees or tar archives:

```bash
python tools/build_cosmos_single_view_pair_index.py \
  --scan /path/to/cosmos_synthetic/single_view/generation /path/to/more/parts.tar.gz \
  --output /path/to/cosmos_single_view_pair_index.json
```

Filenames are parsed as `{uuid}_{t0}_{t1}_{slot}_{Tag}.mp4`. Wiring this index into the dataloader for **decoded RGB pairs** is not required for the default **aug-pair** alignment and is left for follow-up work; `--cosmos_bev_align_pair_json` is reserved for that.

## Demo export (`spatial_features_2d`)

```bash
python tools/export_bev_spatial_features_2d_demo.py \
  --cfg_file tools/cfgs/nuscenes_models/bevfusion_cosmos.yaml \
  --ckpt /path/to/checkpoint_epoch_10.pth \
  --out_dir /path/to/demo_out \
  --sample_index 0 \
  --dual_view \
  --with_align_projector
```

- `**--dual_view**`: enables `BEV_ALIGN_DUAL_PREPARE` on a copy of `DATA_CONFIG` (train split, sequential sample `sample_index`).
- `**--with_align_projector**`: builds `BEV_SPATIAL_ALIGN` so projector weights from an align-trained ckpt load; meta JSON may include `cosine_projector`.
- Outputs: `spatial_features_2d_view1.png`, optional `view2` + `mean_diff`, `spatial_features_2d_tensors.npz`, `export_meta.json`.

Use a **BevFusion** checkpoint; the script uses `BevFusion._forward_until_before_dense_head` for the second view.

## BS and negatives

The first version uses **in-batch only** cosine loss (batch size 1 → pair from two views). No MoCo queue.