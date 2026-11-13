# Explore B7: are GRT's maps better where GRT was trained? (EXPLORATORY)

**EXPLORATORY, not a claim.** Explore lane, branch `explore/b7-insample` (from master `5cac0dd`), approved by Po-Lin via main on 2026-11-13 after the direction review (PR #36, bias B7). CPU only, existing caches only, read-only on every cache; final folds (`edgewood`, `shadyside.west`) are never opened; no protocol, config or formal result changes.

## 1. Pre-registration (written and committed before any number below was computed)

**Question.** About 86 % of each fold's fusion training frames lie on the 35 traces GRT itself was trained on. If GRT's maps are better there than on held-out traces, every C+R-GRT column was trained on optimistic radar and tested on worse radar; C+R-CFAR has no such gap. The only earlier check (2026-10-15, `docs/experiments.md:853`) used whole-map Chamfer at logit 0 (1.403 m on training traces, 1.382 m held-out).

**What was read before writing this** (layout and settings only, no score): the cache folder names; `scoreboard_v4/opoints.json` (R-GRT `cd_min` is -4.0 on fifth and central, -3.5 on ptbreeze); the VoxelNeXt cache `meta.json` files (same checkpoint and config in every cache); GRT's data config. From the released checkpoint's own config (`iq1m-checkpoints/occ2d/small/.hydra/config.yaml`: `ptrain: 0.8`, `pval: 0.2`) and `nrdk/roverd/dataloader.py`, **GRT took gradients on the first 80 % of each training trace and used the last 20 % only as its validation split.** That gives a control the 10/15 check did not have.

**Three sets of frames** (clean radar, `cache/radar_bev/clean/<trace>/prob.npy`):
- **T80**: rows of GRT's 35 training traces in the first 78 % of the trace by time (in-sample for GRT's gradients).
- **T20**: rows of the same traces in the last 18 % (GRT's validation split: same places and day, no gradient). Rows between 78 % and 82 % are dropped as a guard band.
- **D**: the scored test rows of the dev traces, per fold: fifth; central; ptbreeze (back + out). Fully held out from GRT.
Rows: `scoreboard_v4/cache/rows/train/<trace>.npy` for T (every 4th row, to match the test stride and bound CPU), `rows/test/<trace>.npy` for D. Handheld (outdoor) and bike traces are kept apart: fifth and central are compared with the outdoor training traces, ptbreeze with the bike training traces.

**The comparison that answers the question is T80 against T20** (same traces, so scene mix is as close as this data allows). T against D is reported beside it, but a T-versus-D difference alone cannot be told from a difference in places.

**Measures.**
1. *In-box map response* (v5 §4.4 definitions, `realworld/grt_vru.py`): VoxelNeXt boxes filtered by `configs/det_teacher.yaml` (the only box source that exists on the training traces; caches `voxelnext_detv1_train` + `voxelnext_v5_gap` for T, `voxelnext_nusc_full` / `voxelnext_detv1` for D); footprint grown by 0.25 m; full 1024 x 256 grid. Per set: median in-box max, share of boxes with in-box max >= 0.5, and a **detectability AUC**: in-box max of each box against the same window moved to two random azimuths at the same range that overlap no grown box (seeded). VRU primary, vehicle secondary; near [0, 10) m primary, far [10, 22.4) m secondary.
2. *Occupancy Chamfer* (m, GRT's definition, FOV-cropped as `eval/chamfer_eval.py`) of the thresholded map against the clean LiDAR occupancy, at the v4 operating point (pseudo-logit >= -4.0, i.e. stored level k >= 5) and at logit 0 (k >= 128, the 10/15 setting), per frame.

**Not computed, and why.** v5 §4.4's "recall at 0.1 false positives per frame" needs a detection head. The stored heads were trained on the training traces' maps, so their outputs there are in-sample for the head and cannot be compared with dev traces. The detectability AUC stands in for it.

**Box mix.** Before reading any response, the script reports per set the number of frames, boxes per frame, the range histogram (0-2, 2-5, 5-10, 10-22.4 m) and the median LiDAR cells per box. In-box statistics are reported raw and standardised to the dev (or T20) range histogram over those four bins.

**Intervals.** 2,000 bootstrap resamples, seed 0. T80 and T20: resample traces (cluster bootstrap), paired by trace for T80 minus T20. D: resample 10 s blocks. 95 % percentile intervals.

**What counts as a real gap (fixed now).** Primary quantity: range-standardised share of near VRU boxes with in-box max >= 0.5.
- **IN-SAMPLE GAP**: T80 minus T20 >= +0.05 with the interval excluding 0, on handheld or on bike, and the Chamfer at the operating point agrees in direction (T80 lower) with its interval excluding 0.
- **NO GAP**: |T80 minus T20| < 0.05 on both platforms and both intervals include 0, and Chamfer at the operating point differs by less than 10 % of the T20 value.
- **MIXED** otherwise, reported as such.
The same words are given for T (all) minus D per fold, labelled "includes place differences".

**How each outcome will be read.**
- IN-SAMPLE GAP: C+R-GRT columns were trained on better radar maps than they are tested on. It is a named confound that works against GRT in every GRT-versus-CFAR comparison and may contribute to "fusion follows the failing sensor" for the GRT column. Options for Po-Lin (not decided here): disclose it; or add a control column trained only on frames GRT did not take gradients on.
- NO GAP: no evidence of an in-sample advantage in the map at the operating point; B7 is closed at this resolution and the 86 % overlap is reported as checked.
- T80 = T20 but T differs from D: a place difference between training and dev traces, not in-sample fit; reported as a domain-shift note.

**Limits known in advance.** VoxelNeXt boxes are unaudited pseudo-labels (a noisy box set dilutes both sides equally unless the noise differs by set). T20 is the end of each walk, which may differ systematically from the start. GRT's validation split still influenced checkpoint selection. One checkpoint, clean frames only.

**Amendment, 2026-11-13, before any number was computed** (found while writing the script, from row counts only). (1) T uses every row of `rows/train`, not every 4th: that list is already about every 8th GT row (e.g. 1,070 of 8,558 on one trace), and a further stride would leave too few T20 boxes. (2) Chamfer is also computed at pseudo-logit >= -3.5 (stored level k >= 8), ptbreeze's own `cd_min`; k >= 5 stays the registered operating point for the outcome words. (3) T minus D standardises T to D's range histogram; T80 minus T20 standardises both to T20's.

## 2. Results (computed 2026-11-13, after the pre-registration and its amendment were committed: `f879c41`, `b5c2e05`)

**Outcome by the registered rule: MIXED.** At labelled objects GRT's map is no better where GRT took gradients. As a whole map it is: occupancy Chamfer at the operating point is 26 % (handheld) and 31 % (bike) lower on the first 80 % of GRT's training traces than on the last 20 % of the same traces, and the change sits at the 80 % boundary.

Frames: T80 15,575 handheld / 13,609 bike; T20 3,592 / 3,140; D fifth 2,727, central 3,099, ptbreeze 4,317. 35 training traces (19 handheld, 16 bike). Intervals as registered (2,000 resamples; traces for T, 10 s blocks for D).

### 2.1 Primary: near VRU boxes, in-box map response (margin 0.25 m)

| Set | boxes | median in-box max | share >= 0.5 | share, range-standardised | detectability AUC |
|---|---:|---:|---:|---:|---:|
| Handheld T80 | 2,692 | 0.878 | 0.807 | 0.817 | 0.906 |
| Handheld T20 | 906 | 0.902 | 0.826 | 0.826 | 0.907 |
| **Handheld T80 minus T20** | | -0.024 [-0.078, +0.016] | -0.019 [-0.097, +0.051] | **-0.009 [-0.079, +0.058]** | -0.001 [-0.033, +0.034] |
| D fifth | 280 | 0.822 | 0.743 | 0.743 | 0.893 |
| D central | 1,087 | 0.808 | 0.733 | 0.733 | 0.872 |
| T (all) minus D fifth | | +0.065 [-0.024, +0.188] | +0.069 [-0.027, +0.162] | +0.075 [-0.018, +0.161] | +0.014 [-0.030, +0.059] |
| T (all) minus D central | | +0.078 [+0.027, +0.125] | +0.078 [+0.029, +0.126] | +0.078 [+0.033, +0.119] | +0.035 [+0.010, +0.061] |
| Bike T80 | 1,342 | 0.729 | 0.677 | 0.681 | 0.947 |
| Bike T20 | 457 | 0.710 | 0.632 | 0.632 | 0.953 |
| **Bike T80 minus T20** | | +0.020 [-0.090, +0.112] | +0.044 [-0.038, +0.116] | **+0.049 [-0.014, +0.100]** | -0.006 [-0.025, +0.021] |
| D ptbreeze | 970 | 0.675 | 0.621 | 0.621 | 0.959 |
| T (all) minus D ptbreeze | | +0.051 [-0.071, +0.145] | +0.044 [-0.044, +0.126] | +0.045 [-0.035, +0.117] | -0.012 [-0.033, +0.010] |

Neither platform reaches the registered +0.05 with an interval excluding 0, and the detectability AUC is the same in and out of sample to the third decimal on handheld. The other cells agree: far VRU, T80 minus T20 share -0.064 [-0.142, +0.011] handheld (the in-sample part is, if anything, lower) and +0.010 [-0.015, +0.043] bike; near vehicle -0.023 [-0.108, +0.081] and +0.024 [-0.022, +0.061]; far vehicle +0.050 [+0.004, +0.098] handheld (the one cell whose interval excludes 0) and +0.029 [-0.030, +0.080] bike. Every cell is in `report.json`.

**Box mix** (reported before reading the responses, as registered). VRU boxes per frame: handheld T80 0.37, T20 0.56, fifth 0.23, central 0.66; bike 0.30, 0.37, ptbreeze 0.50. Near-VRU range histogram (0-2 / 2-5 / 5-10 m): handheld T80 161 / 937 / 1,594, T20 59 / 349 / 498, fifth 31 / 92 / 157, central 73 / 382 / 632; bike T80 62 / 285 / 995, T20 9 / 115 / 333, ptbreeze 67 / 185 / 718. Median LiDAR cells per near VRU box: 97 / 104 / 83.5 / 83 handheld, 69 / 68 / 75 bike. The mixes differ a little, so the standardised column is the one to read; it moves no estimate by more than 0.01.

### 2.2 Occupancy Chamfer (m, mean per frame)

| Threshold | Platform | T80 | T20 | T80 minus T20 | D | T (all) minus D |
|---|---|---:|---:|---|---|---|
| **k >= 5 (logit >= -4.0, operating point)** | Handheld | 0.353 | 0.479 | **-0.125 [-0.206, -0.068]** | fifth 0.514; central 0.325 | -0.136 [-0.224, -0.057]; +0.053 [+0.023, +0.083] |
| | Bike | 0.531 | 0.768 | **-0.237 [-0.388, -0.100]** | ptbreeze 0.717 | -0.142 [-0.224, -0.064] |
| k >= 8 (logit >= -3.5) | Handheld | 0.339 | 0.465 | -0.127 [-0.214, -0.066] | 0.509; 0.315 | -0.145 [-0.236, -0.060]; +0.049 [+0.017, +0.081] |
| | Bike | 0.538 | 0.795 | -0.257 [-0.419, -0.102] | 0.739 | -0.154 [-0.234, -0.075] |
| k >= 128 (logit >= 0, the 10/15 setting) | Handheld | 0.982 | 1.075 | -0.092 [-0.236, +0.055] | 1.006; 0.773 | -0.004 [-0.161, +0.144]; +0.228 [+0.136, +0.323] |
| | Bike | 1.795 | 2.189 | -0.395 [-0.668, -0.117] | 2.069 | -0.200 [-0.390, -0.010] |

The dev folds fifth (0.514) and ptbreeze (0.717) sit beside GRT's own validation part (0.479, 0.768), not beside its training part (0.353, 0.531). Central (0.325) is an easy trace: it is better than the training part. Per-trace spread of the training traces at the operating point (10th / 50th / 90th percentile): 0.327 / 0.354 / 0.457 handheld, 0.450 / 0.581 / 0.685 bike. The 10/15 check missed the gap for two reasons visible here: it used logit 0, where the handheld interval includes 0, and it compared whole traces, where an easy held-out trace cancels a hard one.

**Added after readout (not registered): where along the trace does the Chamfer change?** Mean over traces by decile of trace time, k >= 5. Handheld: 0.352, 0.308, 0.342, 0.350, 0.380, 0.379, 0.346, 0.376 | 0.522, 0.425. Bike: 0.457, 0.508, 0.477, 0.586, 0.558, 0.465, 0.668, 0.491 | 0.760, 0.750. The bar marks 80 %. It is a step at GRT's split, not a drift toward the end of the walk: the last in-sample fifth (60 to 80 %) is 0.361 handheld and 0.580 bike, the validation fifth 0.473 and 0.755; the validation part is worse than the late in-sample part on 15 of 19 handheld and 13 of 16 bike traces.

### 2.3 What it means for reading C+R-GRT

GRT reproduces the LiDAR scene layout about 30 % better (0.13 m handheld, 0.24 m bike, at the threshold v4 uses) on frames it took gradients on than on its own validation frames of the same walks, and the held-out dev folds look like the validation frames. Counted from the fold definition (`fusion.token_adapter_scale.fold_items`, row lists only): 68.5 / 69.0 / 70.7 % of the fusion training frames of folds fifth / central / ptbreeze are frames GRT took gradients on, 17 % are on GRT's validation part, and the rest are on the other dev traces; no fusion validation frame is on a GRT training trace. So about seven in ten training frames carried a GRT map of training-set quality, and the validation and test frames carry a map of held-out quality. For the occupancy protocol (v4 Track A, Chamfer) this is a real, one-sided confound against the C+R-GRT column: it was trained to trust a radar map that is better than the one it is tested with, and C+R-CFAR has no such gap. It should be named beside C1 and C2; whether it changes them is not shown here (it could matter most where the GRT column lost, in the radar-degraded rows, but that is a guess). For the detection protocol (v5, VRU near), the map response at labelled objects shows no in-sample advantage, so this check gives no evidence that D1 inherits the confound; the mask and centre heads read objects, not layout. A second, separate observation: near-VRU response is higher on GRT's training places, in-sample or not, than on fifth and central (0.82 against 0.74), which is a difference between places or between box sets, not in-sample fit.

**Options for Po-Lin (nothing here is decided or changed).** (a) Disclose it as a named asymmetry in the v4 write-up and in v5 §3.3. (b) A control (about 13 GPU-h per run): C+R-GRT on fifth trained only on rows GRT did not take gradients on (the last 20 % of its training traces plus the other dev traces, about 31 % of the current training frames); C+R-CFAR would need the same restricted set to keep the comparison fair, so two runs. (c) Nothing further: the D1 quantity shows no gap.

**Limits.** VoxelNeXt boxes are unaudited. T20 is the end of each walk; the decile profile argues against a drift but was added after readout. GRT's validation part still steered checkpoint selection, so "held-out" is slightly generous to it. One checkpoint, clean frames, one threshold family. Recall at 0.1 false positives per frame was not computed (section 1).

**Reproduce.** `explore/b7_insample.py` (`check`: KD-tree Chamfer against `eval.polar_chamfer`, max difference 4.2e-07 bins on 6 frames x 3 levels; `measure`: 39 traces, about 6 minutes on 8 CPU workers at nice 19; `report`). Outputs: `$IQ1M_DATA/explore/b7-insample/` (one npz per trace, `report.json`). No GPU, no cache written to, final folds refused by `fusion.dev_split.refuse_final`.
