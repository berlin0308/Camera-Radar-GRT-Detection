# Densified CFAR vs GRT: pre-registration (EXPLORATORY)

Explore lane, branch `explore/densified-cfar`, 2026-11-21. Written and committed **before any densifier output exists or is scored**. Source sketch: `docs/research-radar-datasets-2026-11-19.md` section 4.5; Po-Lin approved running it on 11/21. Nothing here changes a formal claim; main decides about adoption.

## Question
GRT (learned from raw I/Q) beats classical CFAR points as the radar branch. Is that because GRT is learned from richer evidence, or only because its output is denser? Test: train a LiDAR-supervised densifier on CFAR points and measure how much of the CFAR to GRT gap it closes, with the radar, the LiDAR GT and the metric held fixed.

## Data and folds (split by trace)
- Data root `data_s4` (stride 4). Outputs only under `data_s4/explore/densified-cfar/`. Formal caches are read only.
- **Fold fifth** (test trace `outdoor/fifth`) is the scored fold. Training and validation items = protocol v4's fold-fifth items (`fusion.token_adapter_scale.fold_items("fifth")`: 43,680 training rows on 38 traces, 1,113 validation rows on `shadyside.central` and `ptbreeze`, no fifth row, no final-fold trace). All items use clean radar.
- Test frames: every 4th GT row of fifth (`scoreboard_v4/cache/rows/test/outdoor/fifth.npy`, 2,727 frames), the frames protocol v4 scores.
- Folds central and ptbreeze: only if the GPU budget allows after Po-Lin's OK, same recipe, densifier retrained on that fold's own items.
- Final folds (edgewood, shadyside.west) are never opened. No Tartan / AOP data.

## CFAR point lists
- Detections: the existing protocol v4 CFAR meta cache `scoreboard_v4/cache/cfar_meta/<variant>/<trace>` (`bev/cfar_to_bev.py --meta`: xwr CFARCASO defaults + argmax angle FFT; per detection x, y, z, power, Doppler, SNR; az sign -1). Not re-run.
- Single frame: the row's own radar frame. 5 sweeps: that frame and the 4 before it, ego-motion compensated with `bev.cfar_sweeps.accumulate` (planar pose from `_radar/pose.npz`, as the v4 C+R-CFAR column).
- Cap N (ASSUMED to mimic nuScenes sparsity): keep the N detections with the highest SNR; N in {100, 200, 300}; plus the uncapped single frame and the uncapped 5-sweep list (the CFAR inputs our fusion models use). The fifth median is about 400 detections per frame, so every cap removes points.
- Raster: polar BEV grid of GRT (1024 azimuth x 256 range bins of 0.0874 m, azimuth index `rint((az + 90) / 180 * 1023)`, range `floor(r / res)`, as `bev/cfar_to_bev.py:to_bev`), restricted to the 638 FOV columns of `configs/fov.yaml`.

## Rows
| Row | What |
|---|---|
| CFAR (1 frame, all / N=100 / 200 / 300) | raw points rasterised, occupied where a point falls; no threshold |
| CFAR (5 sweeps, all) | the same for the accumulated 5-sweep list |
| CFAR + densifier (each of the five inputs above) | U-Net below, thresholded at its validation `cd_min` |
| GRT | GRT occ2d-small probability thresholded at its fold-fifth clean-validation `cd_min` (logit -4.0): the stored protocol v4 R-GRT records (`scoreboard_v4/records/test/fifth/s0/rgrt_CR__cdmin`), checked by recomputing 100 frames from `cache/radar_bev/clean` |
| Prior only (control) | per-cell mean of the training items' GT, thresholded at its validation `cd_min`: what a densifier could get with no radar at all |

## Densifier
- Input [7, 640, 256] (638 FOV columns + 2 zero pad columns): per cell log1p(detection count), max power ((dB - 90) / 10), max log10 SNR / 2, mean Doppler (m/s), recency (1 - min lag / 0.25 s; 1 for single frame), range coordinate, azimuth coordinate.
- Model: 2D U-Net, 4 levels, 32 / 64 / 128 / 256 channels, BatchNorm + ReLU, one logit per cell.
- Target: clean single-frame LiDAR occupancy (`cache/lidar_bev/clean`, the GT of every table), FOV columns.
- Recipe (every variant, seed 0): BCE with pos_weight 2.0 on FOV cells; AdamW lr 1e-3, weight decay 1e-4, cosine schedule with 3 % warm-up; batch 16; 8,000 steps (about 2.9 epochs); fp16 autocast; left-right flip with p = 0.5; final weights (no early stopping).
- Threshold: `cd_min` on the 1,113 validation frames over the repo's logit grid (-8 to +3, step 0.5, `scoreboard.defs.GRID`), fixed for every test row.
- Variants and priority if the budget runs short: d1_all, d5_all, d1_n200, d1_n100, d1_n300.

## Metric
`scoreboard.metrics.frame_record` (pinned nrdk `PolarChamfer2D` definition, Chamfer in metres = bins x 0.0874 m, `on_empty` = 64 bins), prediction and GT masked to the common FOV (-55.9 to +56.3 deg), all 256 range bins (at most 22.4 m). Also reported: F@0.5 m and the 0-10 / 10-22 m buckets, same function.

## Statistics and reading
- Per variant v: gap closed = (CD_CFAR(v) - CD_dens(v)) / (CD_CFAR(v) - CD_GRT), from mean Chamfer over the fifth test frames, where CD_CFAR(v) is the raw CFAR row with the same input. Also the residual CD_dens(v) - CD_GRT.
- 95 % intervals: paired 10 s block bootstrap, 2,000 resamples, percentile (`scripts/protocol_v3_report.py` blocks / weights, seed 0), for both differences and for the gap closed ratio (computed per resample).
- **Primary variant**: the variant with the lowest validation Chamfer (chosen before test scoring is read).
- **Reading (on the primary variant's point estimate, interval reported)**: gap closed >= 50 %: a fair CFAR baseline needs the densifier, and the headline must be restated. <= 25 %: the information gap is real (one extra line in the paper). In between: report both readings. If the interval straddles a bar, say so.

## Secondary (descriptive, no bar)
- Degraded radar rows on fifth, zero-shot (densifier trained on clean only): rain, snow, smoke, mud x S1 to S4 (v3.2 radar, `cfar_meta/<variant>` and the stored R-GRT records). Night radar = clean by construction, so night has no separate radar row. Gap closed per row only where CD_CFAR - CD_GRT >= 0.10 m; otherwise "no gap to close".
- Objects: det-v1 dev boxes (`labels/det_gt/det-gt-v1-dev/boxes.json`, read only) on fifth test rows, `final` in {pedestrian, vehicle}, range <= 10 m. Per box, hit = at least one occupied predicted cell whose centre lies in the footprint grown by 0.25 m (`realworld/grt_vru.py` `Grid.inside`, full grid). Per source: hit rate, and the background rate (share of occupied FOV cells within +-0.5 m of the box range outside every grown box). Block-bootstrap intervals. GT LiDAR hit rate is reported as the ceiling.

## Qualitative figures (frames fixed by rule, before results)
Fifth test rows with det-v1 boxes, one separate 1920 px wide PNG per frame, tiles: camera | CFAR points | CFAR + densifier | GRT | LiDAR ground truth. Densifier tile = the primary variant; CFAR tile = its input.
1. clean: the test row with the most near (<= 10 m) pedestrian boxes (ties: earliest row).
2. clean: the test row with the most near vehicle boxes, at least 10 s from frame 1.
3 to 5. clean: the test rows at 25, 50 and 75 % of the fifth test row list.
6. night S3 (night_s3 camera; radar clean by construction): the row with the next-most near pedestrians, at least 10 s from earlier picks.
7. rain S3 (rain_s3 radar and camera, densifier zero-shot): the next such row, at least 10 s from earlier picks.
Real world, zero-shot, labelled "no ground-truth score" (LiDAR tile shown for reference only): batch A night (`2026-11-05.19-11-08`) and batch B night (`2026-11-15.*`): the labelled row with the most near pedestrian boxes in `det-gt-rw-A-v1` and in `det-gt-rw-B-v1` (ties: earliest), plus the second-most row in batch B from another capture. Densifier = fold-fifth primary variant, unchanged.
Summary chart: mean Chamfer per row with the 95 % interval and the gap closed number. Display names "CFAR", "CFAR + densifier", "GRT"; radar red `#F0505A` (`eval/style.py`); no em or en dashes in figure text.

## Compute
CPU work (point lists, raw CFAR scoring, prior, bootstrap, figures) on server5, nice 19, at most 8 threads and 8 GB. GPU: ESTIMATE about 0.2 GPU-h per variant on fold fifth (to be replaced by a measured speed), 5 variants plus forwards about 1.1 GPU-h; three folds about 3.5. Before Po-Lin's OK the cap is 1 GPU-h in total; GPU seconds are booked on the `explore` ledger line (`python -m sbev.budget add --file explore`, stage prefix `densified-cfar`).

## Changes after this commit
Any change is listed here with its date and reason, marked as made after the pre-registration.
- 2026-11-21, after the densifier outputs were scored: (1) objects: a "fill" column (share of the grown footprint occupied, and fill / background) was added **post hoc** because the pre-registered hit rate saturates (even the prior-only map hits every near box); it is labelled post hoc in the results. (2) Folds central and ptbreeze: only the two uncapped variants (d1_all, d5_all) were trained, to stay well inside the 8 GPU-h cap; no degraded rows there. (3) Degraded rows on fifth were scored for both uncapped variants, not only the primary. (4) A per-condition chart (`conditions_chamfer.png`) was added. (5) Real-world densifier forwards ran on CPU (same weights and threshold). (6) Before any scoring (smoke only): cudnn autotuning and channels-last memory were turned on for speed; the recipe is unchanged.
- 2026-11-21, post hoc, after all results above: an inference latency measurement was requested by main (Po-Lin: "实测延迟"). Forwards only, no training. It covers densifier d1_all and d5_all, GRT occ2d-small, the CPU steps (5-sweep accumulation, raster, GRT's FFT spectrum) and CFAR + angle FFT from the raw cube, on server5 with 100 fifth test frames (`explore/densified_cfar/latency.py`). It is descriptive, with no bar. The summary chart's legend was also moved, with its numbers unchanged.
