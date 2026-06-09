# Lidar-Friendly Baselines and Comparison Protocol

This document records executable choices for lidar-centric baselines in GRT.

## 1) Lidar input audit (executable)

Use the audit tool on any prepared trace:

```bash
python3 GRT/tools/audit_lidar_input.py GRT/data/iq1m/bike/edgewood.back
```

The script writes `lidar_audit_report.json` and reports:
- available lidar channels from `lidar/meta.json`,
- fusion index status from `_fusion/indices.npz`,
- lidar intrinsics coverage,
- recommended train configs for each lidar-friendly variant.

If fusion metadata is missing, run:

```bash
python3 GRT/tools/prepare_trace.py GRT/data/iq1m/bike/edgewood.back
```

## 2) Lidar-friendly train configs (`train.py -c ...`)

All configs live under `GRT/models/grt/config/grt/`.

- `grt/lidar` (existing): legacy lidar baseline kept intact.
- `grt/lidar_range_only`: explicit range-only baseline alias.
- `grt/lidar_bev_multichannel`: BEV multi-channel lidar input.
- `grt/lidar_range_image_multichannel`: depth/range-image multi-channel lidar input.

Example:

```bash
cd GRT/models/grt
python3 train.py -c grt/lidar_bev_multichannel grt/small data/edgewood obj/segment splits/p50 -p ../../data/iq1m -o ../../experiments/results --epochs 1
```

## 3) Scientific comparison protocol

Use the protocol script:

```bash
bash GRT/scripts/run_lidar_friendly_protocol.sh
```

The script defines fixed templates:
- `TEMPLATE=edgewood` (single trace benchmark),
- `TEMPLATE=full-bike` (full bike set benchmark),
- fixed split/epochs defaults per template,
- fixed seed (`SEED=3407`, overridable),
- shared initialization strategy via `BASE_MODEL` + `BASE_CHECKPOINT`,
- shared training metric strategy (`seg_loss/val`) and shared evaluation flow.

Modalities:
- `MODALITY=R` (radar baseline),
- `MODALITY=L` (lidar baseline),
- `MODALITY=RL` (paired fair compare: R then L with matched protocol),
- `MODALITY=RLC` (external fusion reference template in OpenPCDet).

Run (execute mode):

```bash
TEMPLATE=edgewood MODALITY=RL EXECUTE=1 bash GRT/scripts/run_lidar_friendly_protocol.sh
```
