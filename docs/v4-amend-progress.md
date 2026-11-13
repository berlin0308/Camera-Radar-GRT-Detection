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
- Done: no-sensor prior row and follow-the-failing-sensor (`sbev/controls.py`, output `data_s4/results/v4_amend/controls.{json,md}`), strata scorer (`eval/strata_score.py`, PR #21, no numbers), latency (below).
- Not run yet: R-CFAR box head, degraded-row head forwards, strata AP (wait for the Amendment 3 head code and a frozen det-v1 label set).

## 4. Latency and compute (2026-11-11, `eval/latency.py`)

Measured on GPU 0 (RTX A6000, idle compute; the card also holds about 5.6 GB of foreign memory) and one CPU core (core 40) of the shared 64-core host. 1,000 timed frames after 50 warm-up calls, every call synchronised, median and p95 per frame; 0.10 GPU-h on the amend line. Data and per-part loads: `data_s4/results/v4_amend/latency/`. This server only; nothing here says anything about embedded targets. Simple-BEV C+R-GRT and C+R-RA are the same network (the RA map goes in as GRT's does). The CFAR and RA CPU times are JAX on CPU, one core, unoptimised; the 5-sweep accumulation and voxelisation of C+R-CFAR are not timed. Reading: the camera network dominates the GPU time (about 25-30 ms per frame, all three variants within 2 ms of each other); GRT-small adds about 13-15 ms; CFAR-CASO on one CPU core is about 650 ms per frame and the RA FFT about 260 ms.

Per frame, median and p95 over the timed calls after warm-up; every call synchronised. This server only (not embedded). Not timed: disk reads, the 5-sweep accumulation and voxelisation of C+R-CFAR, the polar-to-Cartesian resample.

| system | device | precision | batch | median ms | p95 ms | params (M) | peak GPU mem (MB) |
|---|---|---|---:|---:|---:|---:|---:|
| C (camera only) | NVIDIA RTX A6000 | bf16 autocast | 1 | 30.4 | 34.4 | 42.0 | 2107 |
| C (camera only) | NVIDIA RTX A6000 | bf16 autocast | 8 | 23.5 | 23.7 | 42.0 | 15126 |
| C+R-GRT / C+R-RA | NVIDIA RTX A6000 | bf16 autocast | 1 | 30.6 | 34.7 | 42.0 | 2112 |
| C+R-GRT / C+R-RA | NVIDIA RTX A6000 | bf16 autocast | 8 | 25.3 | 25.5 | 42.0 | 15157 |
| C+R-CFAR | NVIDIA RTX A6000 | bf16 autocast | 1 | 29.8 | 32.3 | 42.2 | 2151 |
| C+R-CFAR | NVIDIA RTX A6000 | bf16 autocast | 8 | 25.4 | 25.5 | 42.2 | 15474 |
| GRT occ2d-small (raw I/Q to occupancy) | NVIDIA RTX A6000 | fp32 (no autocast in this harness) | 1 | 14.9 | 15.5 | 29.7 | 176 |
| GRT occ2d-small (raw I/Q to occupancy) | NVIDIA RTX A6000 | fp32 (no autocast in this harness) | 8 | 12.8 | 12.8 | 29.7 | 429 |
| CFAR-CASO detection + point cloud | CPU, one core (cpu) | float32 / complex64 | 1 | 652.6 | 676.6 | 0.0 | n/a |
| range-azimuth FFT magnitude map | CPU, one core (cpu) | float32 / complex64 | 1 | 262.3 | 275.1 | 0.0 | n/a |

Load each part ran under (nvidia-smi, all processes, of the device it used; 1-minute load average on the 64-core host), before / after:

| part | device util % before / after | device memory MB before / after | load average before / after |
|---|---|---|---|
| sbev | 0 / 0 | 5617 / 5969 | 23.9 / 21.8 |
| grt | 0 / 0 | 5617 / 6845 | 25.9 / 22.9 |
| cfar | CPU part (other GPUs were busy with training; not the timed device) | CPU part (other GPUs were busy with training; not the timed device) | 21.7 / 20.9 |
| ra | CPU part (other GPUs were busy with training; not the timed device) | CPU part (other GPUs were busy with training; not the timed device) | 22.4 / 25.7 |


## 5. C+R-CFAR-1 control, fold fifth (CPU, 2026-11-11)

Question (main, for Po-Lin): how much of C+R-CFAR's edge do the 5 sweeps explain, i.e. does GRT need sweeps (GRT-5)? CFAR-1 (`sbev_cfar1`, seed 0, fold fifth) was trained and forwarded on GPU 3 (train 39,731 s + val/test forwards 1,261 s on the amend ledger); its operating point is chosen on clean validation like every column; scored from the stored records by `sbev/cfar1_control.py` (paired 10 s block bootstrap, the fold's shared weights). Full tables: `docs/v4-amend-cfar1-control.md`. Single seed, single fold: descriptive.

* mCE (reference C+R-CFAR = 1): CFAR-1 **1.047 [1.032, 1.061]**; C+R-GRT 0.872 [0.835, 0.914]; CFAR-1 against GRT as the reference 1.348 [1.265, 1.437].
* Chamfer, CFAR-1 minus CFAR-5, mean over the 21 rows: **+0.019 m [+0.006, +0.032]** (clean +0.050 [+0.032, +0.073]; night +0.093; rain +0.074; snow +0.034; smoke +0.028; mud -0.142: fewer sweeps are better under mud). F@0.5 -0.019 [-0.022, -0.017].
* CFAR-1 minus GRT: clean +0.051 [+0.023, +0.075]; night +0.260; snow +0.174; smoke +0.691 (all worse than GRT); rain -0.095 [-0.168, -0.031] and mud -0.374 [-0.459, -0.289] (better than GRT).
* Share of CFAR-5's edge over GRT that the sweeps explain, only where CFAR-5 beats GRT with a CI excluding 0 (rain and mud): rain **0.44 [0.28, 0.71]**; mud -0.61 [-1.13, -0.36] (CFAR-1 is better than CFAR-5 in mud, so the sweeps are no part of that edge). On clean, night, snow and smoke GRT is at least as good as CFAR-5, so there is no CFAR edge to explain.
