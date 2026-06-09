# Phase F — Paper-Aligned Protocol

Align GRT bike semantic segmentation with the paper training recipe before comparing radar representations (R_GRT vs R_CFAR_PC) and fusion (RL_GRT vs RL_CFAR_PC).

**Do not mix** Phase F results with fair-e2 scratch runs (`protocol=scratch_fair_e2`).

## Protocol

| Item | Value |
|------|-------|
| Train traces | `data/bike` (16 traces) |
| Eval traces | `eval/bike` (4 held-out traces) |
| Split | `splits/p90` (`ptrain=0.9`, `pval=0.1` per trace) |
| Augmentation | `aug/full` |
| Epochs | 100 |
| Early stop | `--patience 3` on `seg_loss/val` |
| Step budget | none (no `--max_steps`) |
| Seed | 3407 |
| Report tag | `protocol=paper_p90_finetune` |

## Pretrained assets

| Lane | Init |
|------|------|
| **R_GRT** | Occupancy encoder from `history/t4x1_base_small` / `epoch=3-step=82101.ckpt`; decoder reinit |
| **R_CFAR_PC** | Scratch (protocol-only; no PointRadar occupancy pretrain) |
| **L** (F2) | Scratch lidar encoder |
| **RL_*** (F2) | Load lidar from L; radar from occupancy base (GRT) or scratch (CFAR_PC) |

## Phases

### F0 — Calibration

Official semseg checkpoint metrics on `eval/bike` (reference anchor ≈ 0.665 pooled mIoU).

```bash
bash GRT/scripts/run_f0_paper_calib.sh
```

Output: `experiments/results/f0_paper_calib_bike_*.json`

### F1 — Radar gate

Sequential: **R_GRT** → **R_CFAR_PC** → gate check.

```bash
GPU=0 bash GRT/scripts/run_f1_paper_radar_gate.sh
```

Gate (`check_f1_gate.py`):

- `R_GRT.miou >= REF - 0.05` and `>= 0.58`
- `R_GRT.loss <= 1.0`
- `R_CFAR_PC.miou >= 0.45`, `loss < 2.0`
- `R_CFAR_PC.miou <= R_GRT.miou + 0.02` (note only if violated)

### F2 — Fusion (after F1 PASS)

```bash
GPU=0 bash GRT/scripts/run_f2_paper_fusion_gate.sh
```

### Full orchestrator

```bash
nohup bash GRT/scripts/run_phase_f_paper.sh > GRT/experiments/logs/phase_f_paper_nohup.log 2>&1 &
```

Set `SKIP_F2=1` to run F0+F1 only.

## Logs

All logs under `GRT/experiments/logs/`:

- `f0_paper_calib_*.log`
- `f1_paper_radar_*.log`, `f1_R_GRT_*.log`, `f1_R_CFAR_PC_*.log`
- `f2_paper_fusion_*.log` (if run)

## Paper reference

- Table 10 bike mIoU **0.69±0.018** (full protocol, occupancy pretrain → seg fine-tune)
- Local REF from official ckpt: pooled **≈ 0.665** on `eval/bike`
