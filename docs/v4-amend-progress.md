# Protocol v4, Amendment A: progress and pre-score reports (no AP, no strata number)

Design: `docs/designs/v4-amendment-strata.md`; constants `configs/v4_strata.yaml` (sha256 `7757c245…5700ff`). Dev folds only. This file holds what the amendment's order of work asks to be reported before any AP stratum: the motion-label distribution and the in-sample check. Branch `eng/v4-amend`.

## 1. Motion labels (amendment section 3; `detect/motion_labels.py`)

Counted boxes = det-v1 **candidate** boxes on the label rows (OpenBox teacher boxes + VoxelNeXt-only candidates) that are not a VRU inside a vehicle and not an occluded pedestrian (e < 0.5 m). They are **before** Claude / Po-Lin labelling, so the counts are provisional and larger than the final GT. VoxelNeXt boxes are always `unknown`. Speed quantiles are over OpenBox boxes whose track has >= 7 samples (m/s). Outputs: `$IQ1M_DATA/results/v4_amend/motion_labels/<fold>.json`.

| fold | cell | boxes | moving | stopped | unknown | unknown share | VoxelNeXt share | speed p5 / p50 / p95 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| fifth | vru near | 322 | 142 | 61 | 119 | 37 % | 13 % | 0.022 / 0.854 / 1.677 |
| fifth | vru far | 518 | 180 | 30 | 308 | 59 % | 40 % | 0.044 / 1.02 / 1.63 |
| fifth | vehicle near | 642 | 282 | 45 | 315 | 49 % | 2 % | 0.132 / 2.109 / 11.101 |
| fifth | vehicle far | 512 | 124 | 32 | 356 | 70 % | 13 % | 0.074 / 3.416 / 12.417 |
| central | vru near | 1301 | 426 | 228 | 647 | 50 % | 21 % | 0.038 / 0.654 / 1.394 |
| central | vru far | 1286 | 334 | 83 | 869 | 68 % | 40 % | 0.045 / 0.986 / 1.525 |
| central | vehicle near | 3941 | 1794 | 852 | 1295 | 33 % | 2 % | 0.066 / 0.757 / 2.203 |
| central | vehicle far | 1272 | 137 | 249 | 886 | 70 % | 21 % | 0.032 / 0.205 / 2.646 |
| ptbreeze | vru near | 1141 | 381 | 198 | 562 | 49 % | 13 % | 0.012 / 1.013 / 1.975 |
| ptbreeze | vru far | 1173 | 117 | 13 | 1043 | 89 % | 62 % | 0.127 / 1.222 / 1.948 |
| ptbreeze | vehicle near | 3163 | 1660 | 360 | 1143 | 36 % | 3 % | 0.016 / 1.984 / 7.285 |
| ptbreeze | vehicle far | 1384 | 303 | 160 | 921 | 67 % | 15 % | 0.027 / 0.483 / 9.239 |

**Registered rule:** if the VRU-near unknown share exceeds 40 % on a fold, Table B is descriptive on that fold. It does on **central (50 %) and ptbreeze (49 %)**; fifth (37 %) stays below. Far cells have 59-89 % unknown (broken or short tracks at range), so Table B-style motion strata exist for the near bucket only.

Caveats: the surface-box centre of a vehicle moves with the viewpoint, so some parked cars read as slowly moving (vehicle-near moving speeds reach p95 7-11 m/s on fifth and ptbreeze, which are real traffic plus box jitter); nothing was tuned, thresholds are the registered ones. Radar frame = LiDAR frame ASSUMED for the ego pose, as for C+R-CFAR.

## 2. In-sample check for heads on fusion maps (amendment section 6)

Head-training rows = the 18,714 rows of `labels/det_gt/work/b2_train_rows.json` (35 GRT training traces); fusion-model frames = `fusion.token_adapter_scale.fold_items` train + validation items of each fold.

| fold | fusion train + val frames | head rows | head rows that are fusion TRAINING frames | in val only | in neither |
|---|---:|---:|---:|---:|---:|
| fifth | 44,793 | 18,714 | 18,714 (100 %) | 0 | 0 |
| central | 44,421 | 18,714 | 18,714 (100 %) | 0 | 0 |
| ptbreeze | 43,215 | 18,714 | 18,714 (100 %) | 0 | 0 |

**Overlap is total on every fold**, so under section 6 any P2 head (box head on a C+R-GRT or C+R-CFAR map) would be "in-sample heads": numbers only, no outcome words. **P2: not run (in-sample, section 6).** P1 (radar-only heads; GRT frozen, CFAR without training) is not affected. The Chamfer gap between in-sample and held-out frames was not measured (it would need forwards of the fusion models on training frames; only worth it if Po-Lin wants the numbers-only P2).

## 3. Controls: state

- RA input frozen: `docs/designs/v4-ra-freeze.md`. Columns `sbev_ra` and `sbev_cfar1` exist (`sbev/common.py`); own ledger line `amend` (stop 50 GPU-h, `sbev.budget --file amend`). No RA or CFAR 1-sweep model has been trained and no score exists.
- Not run yet: R-CFAR box head, degraded-row head forwards, latency, no-sensor prior row, follow-the-failing-sensor, strata scorer.
