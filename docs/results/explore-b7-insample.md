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

## 2. Results

(not computed yet)
