# Explore: combining classical radar (CFAR) with learned radar (GRT) — reliability selection

Status: **exploratory design, written 2026-11-11 before any selector score exists.** Lane: Explore, branch `explore/classical-learned`, worktree `MSCV-Capstone-explore-gate`. Requested by Po-Lin on 2026-11-11 ("開一個explore把A B C D寫進去 先做A"). Only **A** is run (CPU, stored per-frame records, no model). B, C and D get an estimate and a kill condition only. Everything is exploratory and on the three development folds (fifth, shadyside.central, ptbreeze); `bike/edgewood*` and `outdoor/shadyside.west` are never read. No claim in `docs/plan.md` changes.

**Wording.** This is *reliability selection* (decide, per frame or per cell, which radar to trust). It is not uncertainty modelling, which is a stated non-goal in `CLAUDE.md`. Cues are plain scalars from the radar, the ego motion and the camera; no calibrated probabilities are claimed.

**What is fixed here.** The cue definitions (section 3.3), the selectors and their hyper-parameters (3.4), the target, the cross-validation schemes (3.5), the metrics, the oracles and the bootstrap (3.6). The results document (`docs/results/explore-classical-learned-A.md`) lists every deviation from this file under "Deviations". Cue extraction code may be debugged before scoring; once the first selector is scored, nothing in 3.4-3.6 changes without a line in "Deviations".

## 1. Motivation

Protocol v4 Track A put either GRT's map or 5-sweep CFAR points into the same Simple-BEV network, trained on clean data only, and scored it zero-shot on 21 simulated degradation rows plus camera-absent and radar-absent (`docs/v4-trackA-results.md`; C1 clean, C1 degraded and C2 are KILL). The paired difference C+R-GRT minus C+R-CFAR ("Paired difference" section, mean Chamfer in m over the three folds, negative = GRT better) is *complementary by condition*:

| group | rows (mean over the folds, 95% CI excludes 0) | C+R-GRT − C+R-CFAR (m) |
|---|---|---|
| GRT better | clean (−0.030), night S1-S4 (−0.053 … −0.331), snow S1-S4 (−0.075 … −0.396), smoke S1-S4 (−0.236 … −1.553), mud S1-S2 (−0.091, −0.185), camera absent (−0.726) | 16 of 23 rows |
| CFAR better | rain S1-S4 (+0.096 … +0.525), mud S3-S4 (+1.063, +1.581), radar absent (+0.708) | 7 of 23 rows |

On clean data the two are a tie on fifth (−0.001, CI [−0.023, +0.027]) and central (+0.004, [−0.002, +0.010]); GRT is ahead only on ptbreeze (−0.095). GRT wins whenever the camera fails (night, smoke, snow, camera absent) because its map is a single-frame learned radar prior that does not need the image; CFAR wins when the radar itself is degraded (rain, heavy mud, radar absent) because its output degrades gracefully, an empty or sparse point set, while GRT leaves its training distribution and hallucinates. Classical radar is robust but gives poor data; learned radar is strong but goes out of distribution (Po-Lin, 11/11). If the wins are complementary by condition, **learning when to trust which** has a ceiling worth measuring before anything is trained: the oracle that picks the better column per row or per frame. That is A.

The CAPRA-era lesson matters for B-D: a fusion network trained on clean data only cannot learn when *not* to trust a sensor. Track A's C2 failure (12/21, 13/21, 9/21 rows against 19 needed) and the MetaBEV switched-modality run, whose mCE is worse still (1.29 on fifth, 1.40 on central), are the evidence. A tests the cheapest form of the idea: a *non-trained fusion* (pick one of two finished outputs per frame) driven by cues, with no network trained at all.

## 2. The four options at a glance

| | what | trains a network? | GPU-h (estimate) | decided by |
|---|---|---|---|---|
| **A** | oracle bound + no-training selector between the two finished C+R columns | no (a logistic regression on ~10 scalars) | 0 | run now, CPU |
| **B** | classical informs GRT: noise-floor normaliser as a gate; CFAR points or noise floor as an extra GRT input; fall back to CFAR when GRT's entropy is high | B1 no, B2 an adapter | B1 ~3, B2 ~15-30 | A, plus the existing normaliser result |
| **C** | feed both radars to Simple-BEV (C+R-GRT+CFAR) with a per-cell reliability gate | yes, with a degraded mix or per-stream dropout | 35-75 | A and B1 |
| **D** | anchored residual: CFAR base + gate x learned correction from GRT | yes, a small head | 10-20 | A and C-lite |

## 3. A. Oracle upper bound and a no-training selector (CPU, run now)

### 3.1 Question

Given the stored per-frame outputs of the two finished columns C+R-GRT and C+R-CFAR, (1) how much Chamfer and F@0.5 would be gained by choosing the better one per row or per frame (the ceiling), and (2) how much of that does a selector recover that sees only *radar, ego and camera cues, never the LiDAR GT and never a score*, when it must work (a) on a trace it did not train on and (b) in a weather condition it never saw?

### 3.2 Data (stored records only, no model)

- Per-frame Chamfer (`cd`, at each column's own clean-validation `cd_min`) and F@0.5 (`f`) of **C, R-GRT, C+R-CFAR, C+R-GRT**, seed 0, on the 3 development folds, rows: the 21 rows (clean; night, rain, snow, smoke, mud at S1-S4) plus `camera_absent` and `radar_absent` (23 rows; C and R-GRT have the 21 only). Loaded with `sbev.report.load_folds()` from `$IQ1M_DATA/scoreboard_v4` (with `SCOREBOARD_PROFILE=v31`, `SCOREBOARD_ROOT=$IQ1M_DATA/scoreboard_v4`, `IQ1M_DATA=data_s4`). Frames: fifth 2,727, central 3,099, ptbreeze 4,317 per row (every 4th GT row of the test traces); 10,143 frames x 23 rows in all.
- **The selected pair is C+R-GRT versus C+R-CFAR** (same network, same camera, only the radar input differs). C and R-GRT are reported as reference columns and never selected.
- Real-world check (3.9): `data_s4/realworld_v4/scoreboard_v4` records, day, dusk and night captures only.

### 3.3 Cues (per frame; computed only from radar data, ego data or the camera image; never from the LiDAR GT, a score, or the row label)

Each cue is computed on the *same input variant the columns saw* in that row (`sbev.data.row_spec`): the degraded radar for rain, snow, smoke and mud; the clean radar for clean and night (radar = clean by construction); the degraded camera image for night, rain, snow, smoke and mud. The radar variants use the v3.2 degradation from the v4 store; the older v3.1 cube statistics in `data_s4/cache/radar_bev/<variant>` are not used.

**Radar group (R)**

| id | cue | definition | source |
|---|---|---|---|
| r1 `nf_rise_db` | noise-floor rise | 10 log10(`thermal_noise_floor`(range spectrum of the frame's I/Q after the row's radar degradation)) minus the trace's clean level (median of the same quantity over the trace's clean test frames) | `augment/radar_degrade.thermal_noise_floor`, recomputed from the I/Q |
| r2 `cube_ent` | radar cube entropy | mean over the cube of the Doppler entropy / log 64 (1 = noise-like, 0 = one Doppler line) | `bev/radar_cube_stats.stats` on GRT's own `Spectrum` input, CPU |
| r3 `cube_static` | zero-Doppler share | mean over the cube of the energy share in the 3 central Doppler bins | same |
| r4 `cube_pmax_db` | peak echo power | max over the cube of the log10 Doppler-mean power (x10, dB) minus the trace's clean median of the same | same |
| r5 `speed` | ego speed (m/s) | SLAM trajectory central difference (+-0.3 s), the `speed.npy` of the clean radar cache (`eval/ego_speed_curve.slam_speed`; `_slam/trajectory.csv`; pose source `_radar/pose.npz` is the CFAR sweeps' ego motion) | ego |
| r6 `n_det` | CFAR detection count | log(1 + number of detections in the row's 5-sweep window) | v4 `cache/cfar_meta/<variant>/<trace>` (`dets`, `offs`, `rows`) |
| r7 `grt_mass` | GRT map mass | log(1 + sum of p over the FOV cells), p = `prob`/255 | v4 `cache/radar_bev/<variant>/<trace>/prob.npy` |
| r8 `grt_ent` | GRT map entropy | mean binary entropy (bits) of p over the FOV cells | same |

**Camera group (C), separate on purpose, so we see whether radar cues alone suffice**

| id | cue | definition |
|---|---|---|
| c1 `cam_bright` | brightness | mean grey level of the row's camera image |
| c2 `cam_contrast` | contrast | standard deviation of the grey level |
| c3 `cam_sharp` | sharpness | log(1e-3 + variance of the Laplacian of the grey image) |

**Sensor-absent rows.** `camera_absent` feeds no image: c1-c3 are computed from an all-zero image (0, 0, log 1e-3). `radar_absent` feeds an empty radar input: r6, r7, r8 are 0 (no points, empty map), and r1-r4 are computed from an all-zero I/Q frame and then clipped like every cue (below). These rows are scored and are one of the held-out groups in leave-one-condition-out (3.5); they are *not* detection tasks the selector can solve by a hard "sensor present" flag, because no such flag is given.

**Preprocessing (fitted on the training data of each split only).** Winsorise each cue to its [0.5, 99.5] training percentiles, then z-score with the training mean and standard deviation. `nf_rise_db` and `cube_pmax_db` use a per-trace clean reference that is itself a radar statistic of that trace's clean frames (no labels); it is available at deployment as a start-up calibration.

**Pre-score amendment (2026-11-11, after the cue caches were built, before any selector was fitted or scored).** The all-zero `radar_absent` input gives a peak echo power of about -112 dB relative to the clean level; with 1 of 23 rows at that value it would dominate the standardisation of r4 for every other row. Both r1 and r4 are therefore clipped below at -30 dB relative to the trace's clean level (a dead radar and a radar 30 dB down look the same to the selector). Nothing else changes.

**Leakage check.** No cue reads `lidar_bev`, `occ.npy` of the LiDAR, a Chamfer or an F value, a row name, or a degradation level. A unit test asserts the cue builder's signature has none of these inputs.

### 3.4 Selectors (fixed here, before scoring)

Target: `y = 1` if the frame's Chamfer of C+R-GRT is lower than that of C+R-CFAR (ties, |difference| < 1e-6 m, get weight 0 in fitting). Decision: pick C+R-GRT when the selector says `y = 1`, else C+R-CFAR. Primary metric Chamfer (m) at each column's `cd_min`; F@0.5 is reported beside it everywhere.

| id | selector | fit |
|---|---|---|
| **S-i** | single-threshold rule on **one** radar cue | for each radar cue and each direction, the threshold among the 99 training percentiles that maximises training accuracy for `y`; S-i is the cue/direction/threshold with the best training accuracy (chosen inside the training split) |
| **S-ii** | logistic regression, all 8 radar cues | L2 (strength 1.0 on the z-scored cues, intercept unpenalised), L-BFGS, decision at p >= 0.5 |
| **S-iii** | S-ii plus the 3 camera cues | same, 11 cues |
| **S-iv (camera only)** | logistic regression on the 3 camera cues | same; shows whether the camera cues alone carry the information |

Declared variants, reported beside the primary ones and labelled secondary:

- **Regret-weighted fit (suffix `-w`).** Each frame is weighted by |Chamfer difference| (normalised to mean 1). Minimising the weighted error equals minimising the selected mean Chamfer, which the plain accuracy target does not; mean Chamfer is dominated by a few large-error frames (mud S3-S4), so the plain target can lose to the best fixed column.
- **F-target (suffix `-F`).** `y = 1` if F@0.5 of C+R-GRT is higher than that of C+R-CFAR, S-ii and S-iii only. This is the detection-leaning sensitivity (3.8).

Baselines inside every split: always C+R-GRT, always C+R-CFAR, and the better of the two *in hindsight* on the evaluated set ("best fixed"; favourable to the baselines on purpose).

### 3.5 Splits

1. **Leave-one-fold-out (LOFO).** For each fold k, fit on all 23 rows of the other two folds, score on all 23 rows of fold k.
2. **Leave-one-condition-out (LOCO, the real question).** Hold out one group g entirely, g in {night, rain, snow, smoke, mud, camera_absent, radar_absent} (a weather group is its S1-S4 rows); fit on every other row, **all three folds**; score on g in each fold. The clean row is always in the training data.
3. **LOFO x LOCO (strict).** Hold out fold k *and* group g; fit on the other two folds and the other groups. Weather unseen and trace unseen.

LOCO answers "does a selector fitted in other weather work in a weather it never saw"; the clean frames of the held-out fold's traces are in its training data, so the scene is seen. The strict split removes that.

### 3.6 Oracles, metrics, statistics

- **Per-row oracle.** For each row the better of the two columns' *row means* (a decision that knows the row but nothing about its frames).
- **Per-frame oracle.** `min(GRT, CFAR)` per frame (a decision that knows every frame's score). Both against C+R-GRT and C+R-CFAR, per fold and row, for Chamfer, and with `max` for F@0.5.
- **Optional, only if under ~2 CPU-h: per-cell oracle** from the stored logits in `$IQ1M_DATA/scoreboard_v4/logits` (per cell, take the column that agrees with the GT; Chamfer of the composite map), on a subset of rows. Skipped otherwise, and said so.
- **Reported per fold (and over the folds):** mean Chamfer and F@0.5 of the selector, C+R-GRT, C+R-CFAR, best fixed, per-row oracle, per-frame oracle; paired differences with CI; **share of the oracle gap recovered** = (B - S) / (B - O), B = mean of the best fixed column, S = the selector, O = the per-frame oracle (and, secondarily, the per-row oracle); cue AUC for `y` (pooled over rows in the fold, and the mean of within-row AUCs, which isolates frame-level information from the row-level "which weather is this"); where it fails (rows where the selector is worse than the better column, and the confusion on `y`).
- **Aggregation.** A row's number is the mean over its frames; a set's number is the mean over its rows (every row weighs the same); "mean over the folds" is the mean of the three fold numbers.
- **Confidence intervals.** The paired 10 s block bootstrap of `sbev.report`/`sbev.report_conditions` (2,000 resamples, seed 0, one set of resampling weights per fold shared by all series, the series being the selector's chosen per-frame value and the columns). The selector is fitted once per split, so the interval covers test-frame variability, not the variance of the fit; it is optimistic in that respect. Draws of the share recovered are ratios of draws.

### 3.7 Reading the result (descriptive, no verdict)

A has no pass bar and nothing here goes into a claim. To make the read repeatable, before any score: the *gap is worth chasing* if the per-frame oracle beats the best fixed column by at least 10% of its mean Chamfer on the weather-mean; the *selector works on a new trace* if, under LOFO, S-ii or S-iii has a CI of S minus best fixed that excludes 0 on every fold and recovers at least 30% of the per-frame gap; it *works in unseen weather* if the same holds under LOCO for at least 4 of the 5 weather groups. These are reading aids, not tests.

### 3.8 Detection follow-up (Chamfer is not the goal; 3D detection is)

Po-Lin considers Chamfer unfair: it rewards copying LiDAR patterns, and the end task is 3D boxes. So F@0.5 is reported beside Chamfer in every table and the `-F` selectors exist. The design makes the selector re-scorable on box-head AP once Amendment A's B2 heads exist (not yet; `docs/designs/v4-amendment-strata.md`, pairs P1 radar-only and P2 camera+radar):

1. A selector is stored as a **decision file**, one `choice` bit per (fold, row, trace, timestamp), keyed by the radar timestamp, not by an array position. The cue builder takes an arbitrary list of (trace, row) pairs, so it can run on the det-v1 row list.
2. Each box head writes its per-frame predictions keyed by the same timestamps. The re-scored detector for a row is the union over frames, taking the GRT head's boxes where `choice = 1` and the CFAR head's boxes where `choice = 0`; AP is then computed once per row by the detection protocol's own scorer (`eval/det_score.py`), including its strata (class, distance, motion).
3. The selector is **not** refitted to Chamfer for this. It is refitted on a per-frame detection quality (for example the frame's matched-box F1 or TP minus FP of each head) with the same `selector.py` code and the same splits, with the label rows of the heads' own validation shard; whether the Chamfer-fitted and the detection-fitted selectors agree is itself reported.
4. Caveat: the det-v1 labels are provisional until the freeze (about 11/14-15); the cue pipeline and the decision files do not depend on them, so nothing needs to be redone when they change.

### 3.9 Real-world sanity check (descriptive)

The final selectors (fitted on all three folds, all 23 rows) are applied to the real captures in `data_s4/realworld_v4` (day, dusk, night only; no weather exists there). Cues come from the capture's own I/Q, CFAR meta, GRT map, camera and ego trace by the same code. Reported: the share of frames sent to GRT per condition, the selector's mean Chamfer and F@0.5 against C+R-GRT and C+R-CFAR on the real records, and the per-frame oracle. No interval is read as a test; the captures are few and not weather.

### 3.10 Cost and risks of A

CPU only, `nice 19`, at most 8 threads and 8 GB per job: radar cues for 17 radar variants (clean + 16 weather) x 10,143 frames are about 1.5 h of wall time at 4 workers (about 6-10 CPU-h in total; measured 64 frames in 2 s per worker group on CPU); GRT-map and CFAR cues read the v4 caches (the GRT `prob.npy` is read at the 10,143 scored rows only). Selector fitting and the bootstrap are minutes. Risks: (i) a per-trace clean reference makes the noise-floor cue look better than a real vehicle could have it; (ii) camera cues are close to the degradation label for night, so S-iii may largely rediscover the camera-failure rows (which is exactly what S-iv shows); (iii) the cues are weak where the failure is inside the radar but not in the statistics (mud sector occlusion keeps most of the cube normal); (iv) mean Chamfer is heavy-tailed, so accuracy-fitted selectors may not move it.

## 4. B. Classical informs GRT

**What.** The existing instance is the test-time noise-floor rain normaliser (Notion page 414503add8a681e29af4fca34c87fdd3, Explore 2026-11-08 to 11-10; radar only, simulated rain): rain S3 GRT − CFAR5 went from +0.20 / −0.087 / +1.408 to −0.18 / −0.089 / −0.372 on fifth / central / ptbreeze, i.e. ahead on all three folds; rain S4 improved but stays behind (+0.13 / +0.088 / +0.236); clean cost +0.023 / +0.030 / −0.012. Extensions:

- **B1, gated normaliser (no training).** Apply the normaliser only when the noise-floor-rise cue (r1) says clutter is present, and run it inside C+R-GRT at test time (replace the GRT map fed to the frozen Simple-BEV network; no retrain). Cost: GRT map regeneration for the rain and mud rows on 4 traces (about 1 GPU-h, from the `grt_cache_v32` 4.13 GPU-h for 16 variants) + forwards of C+R-GRT (about 0.3-0.7 GPU-h per column and fold) = **about 3 GPU-h**, 2-3 CPU-h, 1 h of Po-Lin's time. Data: the v4 store, the frozen normaliser. Test: paired difference to C+R-GRT and C+R-CFAR on rain, mud, clean, per fold, with the clean cost bounded to 0.02 m (the normaliser's own slack). **Kill:** inside Simple-BEV the gain at rain S3 does not reproduce on all three folds, or the clean cost exceeds 0.02 m on the fold average.
- **B2, CFAR points or the noise floor as an extra GRT input.** An adapter on the cached GRT tokens (`cache/grt_tokens`, the token-adapter code) that also sees the CFAR BEV channels (occupancy, power) and a floor channel, trained on clean plus degraded frames. Needs degraded token caches for the training traces (not in the store: the degraded caches cover only the 4 development test traces), so most of the cost is data: **about 15-30 GPU-h** (token and map regeneration for 35 training traces, about 4.7 x the test set, plus adapter training), 10+ CPU-h for CFAR meta, **about 200 GB of disk**, 3 h of Po-Lin's time (design review). Test: GRT-with-adapter against GRT and CFAR5 radar-only, then inside Simple-BEV. **Kill:** on the radar-only rain S3-S4 and mud S3-S4 rows the adapter does not beat the better of GRT and CFAR5 on every fold, or its clean Chamfer is worse than GRT's by more than 0.02 m. It also cannot add a claim that depends on the ASSUMED radome water film (the normaliser's finding: rain loss comes from volume clutter plus that film).
- **B3, fall back to CFAR when GRT's map entropy is high.** This is exactly the single-threshold selector on cue r8 in A (S-i restricted to `grt_ent`); A's AUC table answers it. Cost: 0.

## 5. C. Both radars into Simple-BEV (C+R-GRT+CFAR) with a per-cell reliability gate

**What.** One Simple-BEV network that takes the GRT map and the 5-sweep CFAR meta input, with a learned per-cell gate (a sigmoid over cell features, in the spirit of the "gated head with explicit per-cell sensor weights" decided 9/30) choosing between the two radar streams per BEV cell.

**Must be trained with a degraded mix or per-stream dropout.** A clean-only network cannot learn when not to trust a stream (CAPRA-era lesson; Track A's C2 failure; MetaBEV's switched-modality run improved camera-absent, 0.527 against 0.864 on fifth, but made clean worse, 0.533 against 0.418, and mCE worse). So two variants:

- **C-lite, per-stream dropout only** (drop GRT, drop CFAR, drop camera at random): no new caches. The gate can learn "absent", not "degraded". About **35-55 GPU-h** for 3 folds (one Simple-BEV training on the v4 store is 10.5-11 GPU-h per fold-column, 18.6 for the MetaBEV dropout run on fifth), or about **15-19 GPU-h** for fifth alone as a first step; 3 CPU-h; code changes in the hashed `sbev/{model,data,train}.py`, so an Eng PR with design review (`egm-draft` → `egm-review` → `egm-resolve`), 4-5 h of Po-Lin's time.
- **C-full, degraded mix.** Adds degraded training caches for the 35 training traces (the radar variants GRT map + CFAR meta + degraded camera images; about 19 GPU-h for GRT maps by the 4.13 GPU-h scale, about 840 GB if kept like the test caches, about 200 GB if only the train rows' maps are kept; CFAR and camera degradation on CPU, 30+ CPU-h) and a longer training: **about 55-75 GPU-h in all**, plus Rule 7 approval. 5-6 h of Po-Lin's time.

Data: v4 store + new train caches (C-full). Test: the 21 rows + 2 failure rows, paired difference against both Track A columns, per fold; C2-style check against min(R-GRT, C). **Kill:** C-lite fifth (first step) is worse than the better of C+R-GRT and C+R-CFAR on clean by more than 0.02 m *and* does not win at least 15 of the 23 rows against the per-row oracle's column; or the learned gate is near-constant (mean gate within ±0.1 of 0.5 on every row), which means it learned nothing about reliability.

## 6. D. Anchored residual

**What.** CFAR is the robust base; a learned correction from the GRT map is scaled by a confidence gate g in [0, 1]: `logit = z_CFAR + g(x) · Δ(GRT map, camera, cues)`. Under out-of-distribution input g goes to 0 and the output falls back to the classical C+R-CFAR logits; in distribution the correction uses GRT.

- **D-lite (no new degraded data).** `z_CFAR` is the frozen C+R-CFAR Track A network's logit (cached; forwards over the clean training rows cost about 0.2 GPU-h per column); Δ is a small head trained on clean data; g is the *A selector's soft output* (its logistic probability, frozen), so the gate is fixed by cues, not learned in weather. Cost **about 6-10 GPU-h** for 3 folds, 3-5 CPU-h, an Eng PR (new code, not in the hashed files) and 3 h of Po-Lin's time.
- **D-full (learned gate).** Needs the same degraded training caches as C-full: **about 30-45 GPU-h** in all (cache 19 + training), Rule 7 approval.

Data: Track A logits and runs; training rows for D-lite are the clean ones already in the store. Test: as C. **Kill:** D-lite clean is worse than C+R-CFAR by more than 0.02 m (the residual does not help in distribution, so D cannot beat A's selector by anything but a soft gate), or under LOCO the residual's gate does not beat A's S-ii/S-iii on the weather-mean by a CI that excludes 0.

## 7. What A tells us about B-D (decision rules fixed in advance)

- *Small per-frame oracle gap* (less than 10% of the best fixed Chamfer on the weather-mean): combining is not worth GPU; stop after reporting. B1 stays interesting only as a rain repair.
- *Large gap, LOCO selector recovers little* (below 30% on at least 3 weather groups): the cues do not predict reliability in unseen weather; B2/C/D would have to learn it from degraded training data and A suggests they would fit the training weather. Prefer B1 and the real-captures route (no new training).
- *Large gap, LOCO selector recovers most:* cheap selection already works; C/D are justified only if they beat the selector, so the first GPU step is C-lite fifth (15-19 GPU-h) or D-lite, in that order of information per GPU-h, after Po-Lin's OK under Rule 7.

## 8. Not done in this lane

No model run, no GPU, no training, no Notion edit beyond adding one child page, no change to a file in `sbev.forward.code_hashes()`, no read of the final folds or Tartan/AOP data. The Amendment A queue (RA control and CFAR 1-sweep) is untouched; B2 box heads wait for the det-v1 freeze.

## 9. B1 specification (written 2026-11-11, at Po-Lin's "run B1" via main, before any normalised GRT map and before any B1 score exists)

B1 = the gated noise-floor normaliser inside C+R-GRT, at test time, no training (section 4). **Nothing below is tuned on a B1 score; the constants are fixed here or come from a rule that reads only clean validation radar data.** Any pipeline bug found later is fixed without touching a constant and logged in the results document under "Deviations".

**System.** The Track A C+R-GRT networks, seed 0, one per fold (`$V4/runs/sbev_grt_<fold>_s0/final.pt`), unchanged weights, forwarded with `--code-root /home/nas/Personal/Andy/MSCV-Capstone-trackA-code` (read-only, detached at 98b19dc; the code-hash guard of `sbev/forward.py` is kept in substance, as `realworld/v4_forward.py` does). Operating point: each fold's own `cd_min` of C+R-GRT from `opoints.json` (-3.5 on fifth), **not** re-chosen for B1. The only change to the input of the network is the GRT map (uint8 `floor(sigmoid x 255)`), as below. Camera, CFAR, GT, rows and frames are Track A's.

**Normaliser.** The `bin` form picked on fold fifth in the Explore of 2026-11-08 to 11-10 (Notion page 414503add8a681e29af4fca34c87fdd3), code ported unchanged to `explore/gate/normaliser.py` (`Normaliser`, `floor_profile`, `PartialDegradation`) and `explore/gate/b1_spectrum.py`. On the range spectra x of each I/Q frame (after the row's degradation, before GRT's own processing): one gain per range bin, `g_b = sqrt(ref_floor_bin[b] / floor_bin[b])`, floor_bin = lower quartile of the Doppler-FFT power per bin / -ln 0.75. **Reference: the frozen `ref.npz` of that Explore** (141 clean validation frames, every 8th validation row of shadyside.central, ptbreeze.back, ptbreeze.out; sha256 `f46769b02b2a784eb85511b0a6208ce0b9b302148044327ad6f2800823885b43`), the same file on all three folds, copied unchanged to `$IQ1M_DATA/explore/classical-learned/b1/ref.npz`. GRT: the occ2d checkpoint recorded in the v4 radar caches' `meta.json` (`epoch=2-step=60207`), the same I/Q degradation (v3.2, same timestamp seeds), the maps written as `bev/grt_to_bev.py` does. The earlier Explore's radar-only operating point (-3.5 against -4.0) does not enter: the network has no threshold on the map.

**Gate.** Per radar frame, `g_near` = the mean over range bins 8 to 63 (0.70 to 5.5 m) of `10 log10(floor_bin[b] / ref_floor_bin[b])`, computed on the same (degraded) I/Q the row's GRT map is made from. The normalised map replaces the stored map **iff `g_near > tau`**, otherwise the stored Track A map is kept (so an ungated frame is bit-identical to C+R-GRT). **`tau` = the 99th percentile (numpy linear interpolation) of `g_near` over the 141 clean validation frames of the reference set** (the same frames as `ref.npz`, recomputed; the recomputed median floor profile must equal the stored one to 1e-6 relative, else stop). `tau` is a single number for all folds, rows and traces, written to `b1/gate.json` before any map is made. The gate cue is not the A-cue `nf_rise_db` (thermal floor in range bins 100-230, frame-to-frame spread 0.4-1 dB against a rain effect of 1.5-2 dB); it is the near-range quantity the normaliser itself measures (rain adds about 8-10 dB there; the clutter is generated near the radar). Night rows use the clean radar, so they are gated like clean. `radar_absent` has no radar input: not gated, not forwarded, identical to C+R-GRT.

**Rows, frames.** The three development folds (fifth 2,727, central 3,099, ptbreeze 4,317 frames per row; every 4th GT row of the test traces), all 21 rows plus `camera_absent` and `radar_absent`. Only gated frames are forwarded (their GRT map differs); the B1 record of a frame is the new forward's record where gated, else Track A's stored C+R-GRT record, at the same `cd_min`. Control: the C+R-GRT network re-forwarded with the *unnormalised* maps on every gated frame of fold fifth rain_s3 must reproduce the stored records (reported as the maximum and mean absolute difference); GPU / bf16 differences between the original forwards and these are thereby measured, not assumed.

**Columns and metrics.** C+R-GRT+B1, C+R-GRT and C+R-CFAR (stored records; C and R-GRT as reference); Chamfer (m) and F@0.5 per frame; paired 10 s block bootstrap (2,000 resamples, seed 0, the fold's shared weights of `sbev.report.Fold`) for every difference; CE per condition, mCE (reference C+R-CFAR, as v4: CE_c = sum_s CD(model, c, s) / sum_s CD(C+R-CFAR, c, s), mean over night, rain, snow, smoke, mud), worst row, per fold, with the paired CI of mCE and of the worst-row difference as `sbev.report.mce_boot`; per row: B1 minus C+R-GRT and B1 minus C+R-CFAR, the share of frames gated, and for clean / night rows the false-gate rate.

**Questions and the kill condition (descriptive; no claim and no verdict changes).** (1) Does the gain of B1 over C+R-GRT at rain S3 reproduce inside Simple-BEV on all three folds (upper CI bound of B1 minus C+R-GRT below 0)? (2) Is B1 ahead of C+R-CFAR at rain S1-S4 (CI of B1 minus C+R-CFAR)? (3) The clean cost of B1 (B1 minus C+R-GRT on clean and on the clean-radar night rows; the false-gate rate). (4) mCE against C+R-CFAR and the worst row, per fold, against C+R-GRT's (0.872 / 1.010 / 0.904 on fifth / central / ptbreeze). **Kill (section 4): the S3 gain does not reproduce on all three folds, or the clean cost (B1 minus C+R-GRT on clean, mean over the folds) exceeds 0.02 m.**

**Real-world check (descriptive).** The same gate (same `tau`), normaliser and reference on the red-rover captures (day, dusk, night; primary windows of `docs/designs/v4-realworld.md`), the fold-fifth C+R-GRT checkpoint, the capture store; reported: the gated share per capture, C+R-GRT+B1 minus C+R-GRT and minus C+R-CFAR per condition, with CIs. No capture is used to set anything.

**Budget.** Ledger line `explore` (`sbev.budget --file explore`, stop 4.5 GPU-h; the line is added to `OWN_LINES` on this branch only, so it does not count against Track A's line once that edit is on master), booked as wall time x 1 GPU after each GPU step, failed steps included. GPU 1 only (GPU 0 only if 1 is busy and 0 has no foreign load; never GPUs 2-3). Estimate 2.5-3 GPU-h (maps at most about 1, forwards about 1.4 with only gated frames: less); a smoke run that projects above 4.5 stops the work and goes to main first. CPU jobs `nice 19`, at most 8 threads and 8 GB.

## 10. C-lite specification (written 2026-11-11, at Po-Lin's "做 C-lite" via main, before any C-lite training step beyond speed smokes and before any C-lite score)

C-lite = the bounded probe of option C (section 5): one Simple-BEV network that takes **both** radars, a **learned per-cell reliability gate**, trained with **per-stream dropout** on clean data only, on **fold fifth, seed 0**. Exploratory; nothing here changes a claim. Budget: ledger line `explore`, stop raised from 4.5 to **20 GPU-h** (0.78 booked after B1 and the speed smokes), approved by Po-Lin through main for the 15-19 GPU-h estimate. New model code lives in this worktree (`explore/gate/clite_*.py`); no hashed file is edited, `third_party/simple_bev` is imported unchanged, `MSCV-Capstone-trackA-code` and the main checkout are not touched. Run name `clite_fifth_s0` under `$IQ1M_DATA/explore/classical-learned/clite/v4/runs`; nothing formal is overwritten. Final folds stay unopened.

**Architecture.** Track A's C+R-CFAR network (Segnet's metaradar path, the 16 radar feature channels per height bin, `bev_compressor` re-initialised) with the CFAR meta input (validity, power, Doppler, lag) in channels 0-3 and GRT's probability map (resampled polar to the Cartesian grid, in [0, 1]) in channel 4, both at the sensor-plane height bin as in Track A. In front of the radar branch, a **per-cell gate**: a convolutional net on the two radar maps (GRT map and the four CFAR channels, 5 channels) plus two global summaries (mean GRT map, mean CFAR validity, broadcast; they tell the gate whether a stream reports anything at all): 3x3 conv (7 to 16), GELU, 3x3 conv (16 to 16), GELU, 1x1 conv (16 to 2), sigmoid, giving two weights in (0, 1) per BEV cell, one for each stream, that multiply that stream's channels. 3,378 parameters. The gate sees only radar inputs (no camera, no degradation label, no score). The last-layer bias starts at +3 (weights about 0.95), so training starts as the plain two-radar network. Camera, image encoder, decoder, loss and the polar resampling are Segnet / Track A's; the released camera-only nuScenes checkpoint initialises the encoder and decoder as in every v4 column (non-commercial terms, `nc_derived`).

**Per-stream dropout.** Per training sample one of five modes, drawn from a generator seeded by (seed, micro-batch): all streams 0.50; no camera 0.15; no GRT 0.15; no CFAR 0.15; no radar (both off, camera only) 0.05. An absent stream is all zeros (as the sensor-failure rows of Track A). No degraded frame is ever used in training: the gate can learn "a stream is absent", and whether it generalises to "a stream is degraded" is the point of the probe.

**Recipe.** The Simple-BEV v4 recipe of `sbev/train.py` unchanged otherwise: clean training frames of fifth's split (43,680), uniform draws, seed 0, **25,000 steps** of batch 8 x accumulation 5 (no fewer: the schedule is the one the Track A columns had), AdamW 5e-4, weight decay 1e-7, OneCycle (5% warm-up), grad-norm clip 5, bf16 autocast, final weights, no checkpoint selection (the validation loss is logged only). **Operating point:** `cd_min`, the threshold on the common grid (-8 to 3, step 0.5) with the lowest mean Chamfer on all clean validation frames of fold fifth (as `sbev.forward --split val`, `sbev.score curves / opoints`), fixed across rows; F@0.5 is read at the same threshold. A speed smoke on GPU 1 (A6000) gave 0.30 steps/s (GPU-bound, 98% utilisation), i.e. about 23 GPU-h for 25,000 steps, which does not fit the 20 GPU-h line; the full run is queued for GPU 3 (Blackwell, about 0.6 steps/s as Track A's columns, about 12 GPU-h) to start when the Amendment A RA chain (`v4_ra_chain`) has ended. GPU 1 is used only for tests of the forward / scoring pipeline.

**Rows and columns.** Fold fifth, every 4th GT row of `outdoor/fifth` (2,727 frames), all 21 rows plus `camera_absent` (camera off, both radars on) and `radar_absent` (both radar streams off, camera on). Compared, per row and over the rows, with paired 10 s block bootstrap CIs (`sbev.report.Fold` weights): C-lite against C+R-GRT, C+R-CFAR (stored Track A records), **A's selectors** (S-ii and S-iii, leave-one-fold-out, fold fifth: the stored decision bits applied to the two stored columns; the selector never saw a C-lite number) and A's oracles (per-row and per-frame, over C+R-GRT and C+R-CFAR); Chamfer and F@0.5; CE per condition, mCE with C+R-CFAR as reference, and the worst row; a per-group table (clean, night, rain, snow, smoke, mud, camera absent, radar absent); the gate's mean weight per stream on every row (the mean over all cells and frames).

**Per-cell check.** On the 8 rows of A's section 9 (clean, night S3, rain S3, snow S3, smoke S3, mud S3, camera absent, radar absent), every 4th scored frame, the share of the per-cell oracle gap that C-lite recovers: (B - D) / (B - O) per row, B = the better of C+R-GRT and C+R-CFAR on those frames (recomputed from the stored logits as in A section 9, `percell.json`), D = C-lite's Chamfer on the same frames, O = the per-cell oracle of A section 9; mean over the rows. O is a heuristic bound (not strict for Chamfer), so a share above 100% is possible.

**Expectation, written before the run.** Dropout costs clean accuracy: Track A's MetaBEV switched-modality run (two thirds of the samples missing a modality) lost 0.115 m on clean (0.533 against 0.418). With half the samples at all streams I expect a clean cost of **+0.03 to +0.06 m** above the better Track A column (0.418 on fifth), a clearly better camera-absent and radar-absent row than C+R-CFAR / C+R-GRT, and no better rain or mud rows than the better of the two (the gate has never seen a degraded stream).

**Pre-registered conditions (fold fifth, Chamfer, mean over the 23 rows with every row equal; references from experiment A: C+R-GRT 1.050, C+R-CFAR 1.143, best fixed 1.050, A's S-iii 0.938, per-row oracle 0.922, per-frame oracle 0.777).**
- **Pass (worth three folds / v5):** all five of (a) the 23-row mean is below A's S-iii selector (0.938) with the paired CI of the difference excluding 0; (b) clean Chamfer at most 0.468 (+0.05 above 0.418); (c) the worst row is no worse than C+R-GRT's (4.202); (d) the gate is not near-constant: for each stream the largest minus the smallest per-row mean weight over the 23 rows is at least 0.10; (e) the mean per-cell share of the oracle gap on the 8 rows is at least 25%.
- **Kill:** any of (i) the 23-row mean is not below the best fixed column (1.050) with a CI excluding 0; (ii) clean Chamfer above 0.498 (+0.08); (iii) the gate is near-constant on both streams (the range in (d) below 0.10).
- **Anything else** (between the two, for example better than the best fixed column but not better than the free selector): reported as *partial*, with what it learned; not recommended for three folds on its own.
These are reading rules, not tests of a claim. C-lite is compared against the selector because the selector is free: a trained gate that does not beat it at fifth is not worth the GPU of two more folds.

## 11. D-lite specification (written 2026-11-12, at Po-Lin's "兩個都做" via main, before any D-lite training and before any D-lite score)

D-lite = option D (section 6) as a bounded probe on **fold fifth**, seed 0, exploratory. Branch `explore/dlite` (from origin/master 485a4a2 plus this lane's `explore/gate` code), CPU only, run on server5 (`berlin-berlin-2`, nice 19, at most 8 threads and 8 GB, at most 2 own jobs at once; v5 is not touched).

**Question.** Can a residual correction learned on clean data, anchored on the frozen C+R-CFAR output and scaled by experiment A's frozen reliability gate, beat the free selector of experiment A (and C+R-CFAR itself) on fifth, while falling back to the classical output when the radar input is out of distribution? What it **can** say: whether a clean-trained, radar-side correction adds anything beyond choosing between the two finished columns, and whether the cue gate protects it in rain and mud. What it **cannot** say: anything about a gate *learned* in weather (nothing here sees a degraded frame in training), about the camera's role (it enters only through the frozen base), about folds other than fifth, or about a head trained on far more data.

**Estimate.** **0 GPU-h.** The frozen C+R-GRT-side inputs already exist: the C+R-CFAR network's logits are stored for the fold's clean validation frames and for every test shard (`$V4/logits/{val_clean,test}/fifth/s0/sbev_cfar_CR`, uint8 levels at the 0.1 grid, mid-point decoded), and GRT's maps are the stored probability caches. So no forward is needed, and nothing is forwarded on server5's TITAN RTXs (measured there: about 7.7 frames/s for a forward, which would make even 10,000 training-row forwards cost 0.4 GPU-h). The training frames are the **clean validation frames of fifth's split (1,113 frames: shadyside.central 465, ptbreeze.back 316, ptbreeze.out 332), not the 43,680 training rows**, on purpose: the base network has never seen them, whereas on its own training rows its logits are over-fitted (train loss 0.266 against validation 0.344) and a residual trained there would learn the wrong thing. CPU: about 1-2 CPU-h (head training on about 800 frames; the head and the Chamfer records on 62,721 test frames). Nothing is booked on the ledger (no GPU step); if a step later needs a GPU it is stopped and reported first (limit 1 GPU-h).

**Inputs, head, output.**
- Base `z_c`: the stored C+R-CFAR logit on the polar FOV grid (638 x 256), mid-point of its uint8 level. GRT side `z_g`: `ln(p / (1 - p))` of the stored GRT map, `p = (k + 0.5) / 256` (as `sbev.forward.prob_levels`), cropped to the FOV; for `radar_absent` GRT's map is empty (k = 0). Two fixed coordinate channels (range / 256, azimuth scaled to [-1, 1]). No camera input, no cue input to the head.
- Head `Delta`: Conv3x3(4 to 16), GELU, Conv3x3(16 to 16), GELU, Conv1x1(16 to 1), the last layer zero-initialised (so the untrained head is exactly the base). About 3,000 parameters.
- Output: `logit = z_c + g * Delta(z_c, z_g, coordinates)`. **Gate `g`** = the probability of experiment A's **S-ii** (logistic regression on the 8 radar cues; target "C+R-GRT better than C+R-CFAR on this frame"), fitted by `explore.gate.analysis.Fitted` on the other two folds (central, ptbreeze, all 23 rows), i.e. A's leave-one-fold-out model for fifth, **frozen** before any D-lite number; `g` is one number per frame in [0, 1], computed from the cue table. It is not trained here. With `g = 0` the output is exactly C+R-CFAR.
- **Training** treats the gate as open (`g = 1`): the clean frames carry no cue table (cues were computed for the test rows only) and the head is meant to learn the full correction, the gate then says how much to trust it. Loss: BCE with `pos_weight` 2.13 on every FOV cell against the GT (Track A's loss, without its x10 and learned weight), Adam lr 2e-3, batches of 4 frames, up to 30 epochs, early stopping by the BCE of the held-out trace. **Split by trace:** train on shadyside.central and ptbreeze.back (781 frames), select the epoch on ptbreeze.out (332 frames); then no refit. Seed 0.
- **Operating point:** the base's own, fixed: D is thresholded at C+R-CFAR's `cd_min` (-3.5 on fifth), on the continuous logit (not the 0.1 level grid). Nothing is re-chosen, so `g = 0` reproduces C+R-CFAR's records exactly (up to the 0.1 quantisation of the stored logits, measured).

**Rows, columns, metrics.** Fifth, all 21 rows plus `camera_absent` and `radar_absent` (23 rows x 2,727 frames, every 4th GT row). Compared, with paired 10 s block bootstrap CIs (`sbev.report.Fold` weights): D-lite against **C+R-CFAR** (stored records; the base), **C+R-GRT** (stored), **A's S-ii and S-iii** (leave-one-fold-out hard selectors for fifth, the stored decision bits on the two stored columns) and A's per-row and per-frame oracles. Chamfer and F@0.5, per row and per group; mCE with C+R-CFAR as reference; worst row; the gate's mean per row. Secondary variants, reported and labelled, none used for the verdict: `D-lite ungated` (`g = 1` at test), and `D-lite hard gate` (`g` = the S-ii decision bit, 0 or 1).

**Pre-registered conditions (fold fifth, Chamfer, mean over rows with every row equal; references from A: C+R-CFAR 1.143, C+R-GRT 1.050, A's S-ii 0.940, S-iii 0.938).**
- **Kill:** (i) clean Chamfer above C+R-CFAR's clean 0.418 by more than 0.02 m (above 0.438): the residual does not help in distribution; or (ii) the 20-weather-row mean is not below A's S-ii with the paired CI of the difference excluding 0 (the learned correction on top of the same cue gate must beat the free selector, else D adds nothing).
- **Pass (worth more than a probe):** not killed, and the worst of the 21 rows is no worse than C+R-CFAR's worst (3.779, mud S4), and the 23-row mean is below A's S-iii with a CI excluding 0.
- **Otherwise partial**, with what it learned.
- **Expectation, written before the run:** a correction fitted on about 800 clean frames of a tied pair (C+R-GRT and C+R-CFAR are equal on clean) can at best fuse the two maps cell by cell: clean change -0.03 to 0.00 m against C+R-CFAR, rain and mud close to C+R-CFAR (the gate is small there), night, snow and smoke between the two columns; I expect `partial` or `kill (ii)`: a selector that already reaches 0.940 is hard to beat by a few thousand parameters trained on one tied regime.
These are reading rules, not tests of a claim. D-lite on one fold and one seed cannot say that the idea is dead, only whether the cheapest form of it adds anything to the free selector.
