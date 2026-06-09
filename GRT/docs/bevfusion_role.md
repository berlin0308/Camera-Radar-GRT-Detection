# BEVFusion Role in This Repository

## Positioning

Within this project, BEVFusion (under `OpenPCDet/`) is treated as:
- an **external baseline** for 3D detection style benchmarks, and
- a **fusion reference implementation** for camera-lidar style multi-modal design.

It is **not** the canonical metric source for GRT semantic segmentation mIoU.

## Metrics boundary (must not mix directly)

- GRT segmentation experiments in `GRT/models/grt` report metrics such as mIoU/Acc/Top2 on segmentation maps.
- BEVFusion pipelines in `OpenPCDet/` report detection metrics (for example mAP/NDS style detection KPIs depending on config/dataset).

These metric families target different tasks and must not be directly mixed in one leaderboard value.

## Practical reference paths

- OpenPCDet root: `OpenPCDet/`
- BEVFusion detector implementation: `OpenPCDet/pcdet/models/detectors/bevfusion.py`
- BEVFusion eval protocol script: `OpenPCDet/scripts/run_bevfusion_eval_protocol.sh`
- BEVFusion train script example: `OpenPCDet/scripts/run_bevfusion_train_nuscenes.sh`
- Smoke config check script: `OpenPCDet/scripts/smoke_bevfusion_verify_yaml.sh`

## Recommended usage in comparison studies

1. Use GRT (`GRT/models/grt`) for segmentation-centric modality studies (R/L/R+L paired protocol).
2. Use OpenPCDet BEVFusion (`OpenPCDet/`) as external fusion reference for detection-centric studies.
3. Report segmentation metrics and detection metrics in separate sections, with explicit task labels.
