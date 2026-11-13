# Radar vs camera reflections: pre-registration

Status: **registered 2026-11-14, before any radar, GRT or ego-speed number was computed for these boxes.** Explore lane, branch `explore/radar-reflection-check`. Exploratory and report-only: no protocol change, no new labels. The report is `radar-reflection-check-report.md` next to this file.

## Question

Po-Lin asked while labelling the det-v1 near-VRU queue: can radar reject a camera reflection or depiction the way radar ghost-point rejection works? Expected answer from physics: partly, through Doppler. A walking person has radial velocity and micro-Doppler. A reflection or a poster has the static structure behind it. This check measures it on our data.

## Data

- **Labels.** Po-Lin's labels in the `labels` collection of the review-page artifact, read 2026-11-14 with his three same-day corrections (`fixed` field: 292b81, 2bd6cf, 844aa1 → pedestrian). 524 labelled queue boxes: 288 `pedestrian`, 47 `reflection`, 52 `depiction`, 100 `other`, 31 `unclear`, 6 `vehicle`. Joined to the candidate records of `data_s4/labels/det_gt/work` in `radar-reflection-check/labels.csv` (`explore/radar_reflection/build_table.py`; no sensor data read). The det-v1 label files are not changed.
- **Traces.** Only the development traces the queue contains: `outdoor/fifth`, `outdoor/shadyside.central` (handheld), `bike/ptbreeze.back`, `bike/ptbreeze.out` (bike). Final folds (edgewood, shadyside.west) are refused in code (`fusion.dev_split.refuse_final`). No Tartan\* / AOP data.
- **What the sample is.** The queue holds the near (< 10 m) VRU boxes that Claude and the second rater did not settle, so both classes are *hard* cases, not a random sample of pedestrians. Counts by platform: non-person (reflection + depiction) 89 handheld, 10 bike; pedestrian 132 handheld, 156 bike. **88 of the 99 non-person boxes come from one trace (shadyside.central), 1 from fifth, 10 from ptbreeze.** The bike comparison therefore has too few non-person boxes to support a claim and is descriptive only.

## Unit, groups, matching

- **Unit:** one labelled box (one row of `labels.csv`). A row is a stride-4 frame (5 Hz). Adjacent rows of one storefront are correlated, so all intervals resample 10 s blocks (below).
- **Positives for "not a person" (N):** `reflection` ∪ `depiction`. Reported separately as well. **Controls (P):** `pedestrian`. **Positive control (K):** `other` (poles, signs, walls: real static objects) against `pedestrian`. K tells us whether the measure can see a person at all; if K does not separate, a null for N says nothing about reflections.
- **Matching rule.** A pair (n, p) is admissible when both boxes have the same platform *and the same trace* and `|range_n − range_p| ≤ 1.0 m`. The statistic is the pair-level AUC: over all admissible pairs, `P(score_p > score_n)` with ties counted 0.5. No box is thrown away. The matched-pair count is reported. A group with fewer than 10 admissible-pair boxes on a side is reported descriptive only.
- **Primary population:** handheld (shadyside.central + fifth).
- **Bootstrap:** 2000 resamples of 10 s blocks (block id = trace + `floor((ts − ts0) / 10)`, both classes resampled together), seed 0, percentile 95 % interval. Pair counts are recomputed inside each resample.

## Radar measures

Boxes give range `r` (m) and azimuth `θ` from the candidate record (`az`, degrees, the GRT polar convention: −90…90°, negative = left). The radar frame is row `r` of the stride-4 root (dataset index `4·row`). Cube = GRT's own `nrdk.roverd.Spectrum` output, as `bev/radar_cube_stats.py`: `[64 Doppler, 2 elevation, 8 azimuth, 256 range]`, power summed over elevation. Doppler bin `k` ↔ `v = (k − 32) · 0.2495 m/s` (`radar.json` Doppler resolution; unambiguous ±7.98 m/s). Zero-Doppler centring is the same assumption as `radar_cube_stats.CENTRAL`.

- **ROI.** Azimuth: the cube azimuth bin containing `θ` (22.5° wide; the cube has only 8 bins). Range: bins within ±0.5 m of `r` (±6 bins, 8.7 cm each). The range window is the same for every box.
- **Ego motion.** Forward speed `v_ego` from the SLAM trajectory (`cache/radar_bev/clean/<trace>/speed.npy`, central difference ±0.3 s). Heading is taken along the radar boresight. This is the *reference* estimate. The **deployable** estimate is GRT's `vel/small` head on the same frames (CPU), scaled by one factor fitted to SLAM on the trace's moving frames (as `eval/ego_speed_curve.py`), and is the pre-registered robustness check. Expected radial velocity of a static point at box azimuth: `v_static = σ · v_ego · cos θ`. Sign `σ ∈ {+1, −1}` is chosen **per trace without labels**: over up to 100 evenly spaced rows with `v_ego ≥ 1 m/s`, ranges 2–20 m, all azimuth bins (bin-centre azimuth), the sign that puts more total power at `|v − v_static| < 1 m/s`. If it is unclear (share within 0.02), the check stops and says so.
- **Residual Doppler** `v_res = wrap(v − v_static)` to ±7.98 m/s.

Scores, each oriented as "larger = more person-like" except where noted:

| id | score | role |
|---|---|---|
| **S2** | **non-static energy fraction**: share of ROI power (sum over the range window) at `|v_res| ≥ τ`, `τ = 0.5 + 0.1 · v_ego` m/s (the second term covers the ±11° azimuth-bin smear of the static Doppler line) | **primary** |
| S1 | peak ROI power (dB) minus the median power of the same azimuth bin over range ±3 m outside the window (local contrast). Direction not fixed; AUC reported as is | secondary |
| S3 | power-weighted standard deviation of `v_res` in the ROI (micro-Doppler spread) | secondary |
| S4 | cells in the ROI above the frame's median log10 power + 1.0 (10 dB), counted over Doppler × range ("radar points") | secondary |
| S5 | GRT occupancy: maximum `prob` (uint8/255, `cache/radar_bev/clean/<trace>/prob.npy`) over azimuth columns within ±5° of `θ` and range bins within ±0.5 m | secondary |
| S6 | GRT occupancy: mean of the same window | secondary |
| M | logistic regression on S1–S5 (standardised), 5-fold CV grouped by 10 s block, AUC of the held-out scores | secondary |

Secondary scores carry no claim. Six are looked at, so any single secondary result is read against a Bonferroni level of 0.05 / 6.

## What counts as a separation

For the primary score S2, handheld, N vs P (pair-level AUC with block bootstrap interval):

- **Useful separation:** the lower bound of the 95 % interval ≥ 0.60 (or the upper bound ≤ 0.40 for the reverse direction, which would be reported as unexpected), **and** the point estimate is on the same side of 0.5 for both reflection and depiction alone, **and** K (other vs pedestrian) has its lower bound ≥ 0.60 (so the measure can see motion at all), **and** the deployable `vel`-head ego estimate gives a point estimate ≥ 0.55.
- **Weak:** the interval excludes 0.5 but any condition above fails.
- **No separation:** the interval contains 0.5.

A rate view is added for readers who do not want an AUC: the share of pedestrian and of N boxes with `S2 ≥ 0.2`, with the same block bootstrap. Sensitivity (descriptive, no claim): `τ` fixed at 0.3, 0.5, 1.0 m/s; only rows with `v_ego ≥ 1 m/s` (compensation meaningful); range tolerance 0.5 and 2.0 m; the ROI azimuth widened to three bins.

The same table is produced for bike (descriptive) and for N vs P pooled over both platforms.

## Known limits, stated before the numbers

- Standing people have no Doppler. Part of the pedestrian queue is standing or sitting, so S2 for P is expected to be bimodal; the AUC cannot exceed the walking share. No motion label is used.
- The cube has 8 azimuth bins (22.5° each); the native resolution is about 14°, about 1.2 m at 5 m and 2.4 m at 10 m cross-range. A reflection in a storefront next to a pedestrian cannot be separated in one bin.
- Ego heading is assumed along the boresight; handheld rigs turn and sway.
- Radar has its own multipath ghosts, which look like a mirrored mover. A real person walking in front of the glass lights up the reflection's cell too.
- The queue is hard cases only, one trace supplies most non-person boxes, and labels were made on camera frames. Pedestrian/non-person is the camera's label, not a radar truth.
- Result is exploratory, a handful of correlated frames per storefront, and changes nothing in the det-v1 protocol.

## Compute and rules

CPU only: `nice -n 19`, at most 8 threads, at most 8 GB, no GPU; data on the same NAS as server3. Reads only the 524 queue frames. Not touched: `GRT/nrdk`, det-v1 label files, v5 hashed files. Code in `explore/radar_reflection/`, tests in `tests/test_radar_reflection.py`.

## Addendum 1 (2026-11-14): instrument checks and added scope, registered before any score was computed against a label

State at this point: cubes and vel-head outputs are extracted for the 524 labelled rows plus up to 100 label-free calibration rows per trace. Nothing was scored against a label. Three label-free checks were looked at on the calibration rows of `bike/ptbreeze.back` only.

**A. Instrument findings (label-free, change the measures below).**

1. *Zero-Doppler line.* The cube carries a narrow line at 0 m/s that does not follow ego speed: at 6.9 m/s the strongest Doppler bin is 0 m/s in every azimuth bin, while the static scene sits at −5.5 … −7 m/s. Doppler bins 31–33 are therefore zeroed before every ROI score (S1–S9, `features.dc_mask`). The pre-registered `τ` and the static line are unchanged. A standing person has no Doppler either way, so this does not hide a pedestrian signal.
2. *Sign.* On that trace σ = −1 (static scenery approaches, negative radial velocity): sign votes 0.20 against 0.10. The pre-registered per-trace rule stays; each trace's votes go to the report.
3. *Azimuth order.* Cube azimuth bins follow the GRT column order (correlation of per-bin log power with per-bin occupancy mass: +0.43 normal, −0.25 reversed).

**B. Added secondary measures and reference class (requested by main for Po-Lin's RCS question).** All secondary: no claim, Bonferroni level 0.05 / 9 now that nine scores are looked at.

- *Range-azimuth magnitude* `A[az, rng] = sqrt(Σ_Doppler P)` on the DC-masked cube. Same ROI as before (cube azimuth bin of the box, ±0.5 m in range).

| id | score |
|---|---|
| S7 | peak ROI power `10·log10 max(Σ_Doppler P)` + `40·log10 r`, the R⁴ range normalisation (dB) |
| S8 | the same with the ROI mean instead of the peak |
| S9 | peak ROI power (dB) minus the label-free per-cell baseline: the median, over the trace's calibration rows, of the Doppler-summed power of the same (azimuth bin, range bin) (dB). Replaces the R⁴ model with a measured one |

- *Vehicle reference class V.* Real vehicles from the det-v1 candidates: `group = vehicle`, source OpenBox, routed `accepted` with Claude's label `vehicle` at confidence `high`, range < 10 m, on the four dev traces. These are Claude-labelled, not Po-Lin-reviewed (the A5 audit sampled them). 80 boxes per trace drawn at random, seed 0 (`explore/radar_reflection/extract.py --vehicles`). Surface boxes of vehicles are larger than the 1 m range window, so an ROI is only part of a car.
- *Comparisons.* The same matched-pair AUC, block bootstrap, platform split and same-trace ±1 m rule, for **V vs P on S1–S9 and S2 (Doppler)** and **N (and reflection, depiction alone) vs P on S7–S9**, next to the N vs P results of the main table. The AUC convention is unchanged: `P(score_pedestrian > score_other-class)`, direction not assumed. The decision rule for the primary score and the K positive control are unchanged. A vehicle-versus-pedestrian result is a statement about class cues, not about reflection rejection.
- *Limit specific to amplitude:* reflections and depictions in glass or on walls often have a strong specular return, pedestrians a weak and aspect-dependent one, so amplitude may separate N from P for reasons unrelated to being a reflection. Range normalisation by R⁴ assumes a point target; a wall is an extended one.
