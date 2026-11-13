# det-v1 Amendment 3 box heads: the shared trainer (Eng, 2026-11-13)

`detect/head_a3.py` is the one trainer for every method's detection head: det-v1's Table 5 heads and Protocol v5's radar-only heads (`docs/designs/v5-detection-first.md` section 7, Amendment A P1). Rules: `docs/designs/detection-protocol.md` Amendment 3 and `configs/det_protocol.yaml` `head_training`. **No head has trained:** heads train only on the frozen, verified `det-gt-v1-dev` (the trainer refuses anything else), and the v5 heads start with Phase 1a after `phase1_go`.

## What it does
- **Training rows** (fold F): the label rows of the two other development locations, minus each trace's validation window and the label rows less than 10 s before it, drawn uniformly. `python -m detect.head_a3 rows` reproduces Amendment 3's counts before the gap exactly (fifth 6,287, central 5,984, ptbreeze 4,937; a test pins them). The gap removes 12 rows per trace, leaving 6,251 / 5,948 / 4,913.
- **Selection rows:** the fold's v3.1 validation shard rows that carry labels: fifth 1,106 (= B2's validation frames), central 1,051, ptbreeze 869. Amendment 3's 1,113 / 1,057 / 874 include rows without a teacher frame, which have no GT.
  - The NMS radius per class is chosen by validation near AP (`nms_grid`; ties go to the smaller radius).
  - Then comes the score threshold at 0.1 false positives per frame.
- **Targets:** from each box's final state (S0). Counted boxes inside the scoring region are positives. Ignore regions get no heatmap loss inside their footprint and no regression; these are the det-v1 ignore states, counted boxes in the edge band, and every cell outside the scoring region. Everything else is background.
- **Recipe** (item 11, unchanged):
  - `detect/bev_box_head.py`'s Head, with the method's input channels.
  - Focal loss + 0.5 × L1; 8,000 steps; batch 32; AdamW 1e-3, weight decay 1e-4; OneCycle 10 %; clip 5; bf16; seed = run seed.
  - Input: the clean map, max-pooled ×4 over azimuth (256 × 256 polar). Batches are built in 6 DataLoader workers, as `head_v3`.
- **Methods:**

| method | input | for |
|---|---|---|
| `r` | GRT clean prob / 255; degraded rows from scoreboard_v4 (v3.2) | det-v1 Table 5 R |
| `r_grt` | the same map; degraded rows from `$V5_ROOT` (degradation_v5) | v5 R-GRT |
| `r_cfar_5`, `r_cfar_1` | CFAR points of 5 / 1 ego-compensated sweeps on the head's polar grid: occupancy, power ((dB − 90) / 10), Doppler (m/s), newest point wins (`sbev/radar_meta.py`'s channels and convention) | v5 R-CFAR (3 channels, generous to CFAR on purpose, Amendment A) and its 1-sweep control |
| `r_cfar_occ` | the occupancy channel only, 5 sweeps | v5: how much is power and Doppler |
| `r_ra` | the frozen RA magnitude map / 255 | v5 R-RA |
| `r_grt_5_mean`, `r_grt_5_max` | `sbev/grt5.py` prob_mean / prob_max / 255 | v5 R-GRT-5, **fold fifth only in Phase 1** (other folds: Phase 2) |

  Table 5's fusion methods plug in the same way. Their map function, the fold model's outputs on the training, selection and test rows, is not in this PR.
- **Outputs:**
  - Run dir (`head.pt`, `head_log.jsonl`, `selection.json`, `run_config.json`): `$V5_ROOT/heads/` for v5 methods, `$IQ1M_DATA/results/det_v1/heads_a3/` otherwise.
  - Pre-NMS `det.npz` (`sbev/det_decode.py` layout): for v5 methods at `det/<method>/<row>/<trace>`, which `eval/v5_score.py` reads (D3 uses `det/r_grt`), plus `val_clean` for the selection rows. Test forwards run on clean and the 16 radar weather rows; the night rows reuse the clean maps (night radar = clean).
- **GRT-5 training maps:** `sbev/grt5.py` set `a3_fifth_train` (the 6,251 central and ptbreeze training rows). They are built at Phase 1a run time by `scripts/run_v5_phase1.sh heads`, which stops past 2 GPU-h (main, 2026-11-13).

- **Heads on A6000, Po-Lin 2026-11-13.** All 17 Phase 1 heads and the `a3_fifth_train` GRT-5 maps run on the A6000s (GPUs 0-1, compute 8.6), which frees the Blackwells for the fusion columns. The `heads` stage refuses a Blackwell, and it refuses a busy GPU: an OpenPCDet or other compute process, or >= 20 % utilization. Each head's `run_config.json` records `gpu` and `gpu_compute_capability`. The GRT-5 acceptance does not tie GRT-5 to one GPU type: Phase 0 built `fifth_val` / `fifth_test` on GPU 2 and `fifth_train` on GPUs 2 and 0. The R-GRT-5 heads' selection and test maps therefore come from the Blackwell and their training maps from the A6000.

## Driver: `bash scripts/run_v5_phase1.sh heads <gpu>` (Blackwell only; needs `phase1_go`)
1. The GRT 20 Hz maps for `a3_fifth_train`, then the CPU combine.
2. R-GRT, R-CFAR-5, R-CFAR-1, R-CFAR occupancy-only and R-RA on fifth, central and ptbreeze (15 heads).
3. R-GRT-5 mean and max on fifth (2 heads).

Every stage is booked on `v5`.

**Estimate:** 17 heads × about 0.65 GPU-h (B2's rate with maps) ≈ 11 GPU-h, plus the GRT-5 maps ≈ 0.9 GPU-h (Phase 0 rate; stop at 2) ≈ 12 GPU-h. The design's radar-only line is about 10, so about 2 GPU-h over that line, still inside Phase 1's 102.5 + 10 % stop.

## Verification
- **`python -m detect.head_a3 check`** (CPU) finds every input of every head on every fold and radar row. The only gap is the GRT-5 training set, which is built at run time.
- **Smoke** (A6000 GPU 0, provisional labels, scratch root, 64 rows per trace):
  - `r_cfar_5`, `r_ra` and `r_grt` each ran 30 steps, then selection and test forwards, in 80–90 s.
  - `r_cfar_5` ran 300 steps at 0.29 s/step (8,000 steps ≈ 40 min on an A6000 under host load 188), and its loss fell from 7.8 to 0.19.
  - 0.11 GPU-h booked on `v5`.
- **`tests/test_head_a3.py`:**
  - ignore and region targets; the masked focal loss (equal to `bev_box_head.focal` with nothing ignored, deaf to confident predictions in ignored cells);
  - the polar CFAR input; loader batches follow the draws;
  - guards: frozen labels only, GRT-5 fifth only, output paths;
  - NMS-then-threshold selection; the Amendment 3 row counts.
- **`tests/test_driver_failures.py`:** the order of the heads stage, the 2 GPU-h stop, and the refusal of an A6000.
