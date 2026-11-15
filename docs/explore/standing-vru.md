**Verdict: YES on the core of the assumption, NOT YET on the fusion half.** Radar alone does not find standing pedestrians (recall 0.03–0.09 at 0.1 FP/frame, against 0.59–0.89 for walking ones) and a radar head cannot tell them from person-shaped static objects (AUC 0.50–0.59); the camera heads find them (C 0.88 [0.72, 1.00]) almost as often as walking ones (0.93). What the data does **not** show is that fusion rescues them better than C alone (C+R − C on standing: +0.00 [−0.25, +0.23]; the gain over C sits on walking people, +0.07 [+0.02, +0.14]), and the camera-degraded counter-test points the predicted way at night S2–S3 but no interval excludes zero. Fifth holds only 5 independent standing episodes. All numbers: exploratory, dev folds, seed 0.

# Do standing pedestrians need camera semantics? Population test, the two slide examples, and layer-by-layer checks

Explore lane, branch `explore/standing-vru`, 2026-11-15. **EXPLORATORY: development folds only (fifth for every column that has a camera; fifth, central, ptbreeze for the radar-only heads); seed 0; clean-trained networks; final folds were never loaded; no Tartan / AOP data.** Question from Po-Lin (via Design, oral slides 22–24): is the slide's bullet "Assumption: need semantics from camera" right, i.e. are standing pedestrians hard for radar because they look like static objects, and does the camera fix that?

Provenance: every number is `[own]`, computed from stored detections and labels this session by the scripts in section 8. Figures and full tables: `docs/explore/standing-vru-assets/`. Related: `docs/explore/model-next.md` (PR #57; motion × ego strata, R-tok failure modes).

## 0. Answers

1. **Population test (section 2).** On fifth, near VRUs (0–10 m), recall at 0.1 false positives per frame: **C 0.93 walking / 0.88 standing; C+R-GRT 1.00 / 0.88; C+R-GRT-5 0.99 / 0.85; C+R-CFAR-1 0.97 / 0.88; R-GRT head 0.61 / 0.09; R-CFAR-5 head 0.59 / 0.03; R-tok 0.89 / 0.06.** The camera-bearing columns lose almost nothing on standing people; the radar-only columns lose nearly everything. Over three folds the radar-only gap is not a fifth artefact: R-tok 0.60 walking vs 0.05 standing (n = 692 vs 330; 128 vs 50 episodes).
2. **Fusion gain (section 2.2).** C+R-GRT − C: walking +0.07 [+0.02, +0.14], standing +0.00 [−0.25, +0.23]. C+R-GRT-5 − C: +0.06 [+0.02, +0.13] and −0.03 [−0.18, +0.07]. The expectation "gain concentrated on walking" holds in the point estimates, but the standing interval is too wide to call it a result (33 truths, 5 episodes).
3. **Counter-test (section 3).** Camera degraded, radar clean (night S2–S4, smoke S3–S4 with the clean radar): standing recall drops more than walking recall at night S2 and S3 for every fusion column (difference of drops +0.10 to +0.25), the direction the assumption predicts, but **every interval contains 0** (e.g. C+R-GRT night S3 +0.23 [−0.12, +0.56]); at night S4 both collapse (walking 0.47, standing 0.27 for C+R-GRT). Removing the camera from the fusion network does not leave a radar detector (walking recall 0.01), so that row is uninformative.
4. **The two examples (section 4).** Row 5820 (walking) and 10368 (standing): C scores 0.50 / 0.55 (both found), C+R-GRT 0.89 / 0.23 (both found), R-tok 0.75 / 0.000. Feature maps (figure): the fusion head's VRU field sits on the walking person and is weak and displaced on the standing one; C's field sits on both. The camera BEV feature energy is smeared along camera rays and carries no object-specific signal by itself.
5. **More pairs (section 5).** Five further walking-found vs standing-missed pairs (each pair: one R-tok-found walking person and one R-tok-missed standing person at similar range): the Doppler peak is on the static line for all standing rows (|peak − line| ≤ 0.29 m/s; all five walking rows 1.1–1.7 m/s off), the box power off the static line is 18–28 % (walking 67–79 %), the 25 nearest decoder tokens hold 3–13 people (walking 16–23), the R-tok score at the box is ≤ 0.013 (walking 0.26–0.80), while **C scores the standing person at 0.39–0.68 in every pair** and C+R-GRT loses two of the five (0.00, 0.08). The two slide examples are typical of the radar layers; they are not typical of C+R-GRT's score on standing people (median C+R − C on standing +0.09, higher in 58 % of the 33).
6. **Slide figure.** Slide 24: `docs/explore/standing-vru-assets/figures/recall_walking_vs_standing.png`. Slide 23 (feature-map view of the two examples): `docs/explore/standing-vru-assets/figures/example_pair.png`.
7. **GPU used: about 0.07 GPU-h** (two forwards of 2 and 10 frames on GPU 1, 117 s and 113 s wall including model load; cap 0.3). GPUs 0, 2 and 3 were not used; the pinned device was GPU 1 (RTX A6000).

## 1. Method

**Rows and labels.** The 985 fifth det-v1 test rows of `explore/model-next` (2,563 central, 2,624 ptbreeze), S0 labels of `det-gt-v1-dev`. Near VRU = counted VRU, inside the evaluation region, 0–10 m. Motion label = Amendment A (`results/v4_amend/motion_labels`): `moving` (called **walking** here), `stopped` (≤ 0.3 m/s track speed, called **standing**), `unknown` (VoxelNeXt-only boxes, not interpreted). Fifth is a handheld trace: ego speed is always ≥ 0.3 m/s there (172 of 184 near VRUs are at ≥ 1.2 m/s, none below 0.3), so "ego stopped" cells exist only on the other folds, for the radar-only heads.

**Detections.** The v5 columns' stored `det.npz` (pre-NMS), each column's validation-chosen NMS radius (`eval/v5_score.Fold.frames`), matched with `analysis/model_next/failure_lib.traced_match` (asserted equal to `det_score.match_frame`), so truths carry the same indices as the model-next tables. R-tok = model-next's seed-0 CPU re-inference (clean). Check: my 101-point AP on this machinery reproduces model-next's R-tok near-VRU AP (0.540 vs 0.540). The interim v5 log's C near-VRU AP (0.792) is computed on 2,725 rows; on these 985 rows C is 0.80.

**Operating point.** Per column, the score giving 0.1 VRU false positives per frame over all ranges on the clean row of these test rows (descriptive, as model-next); degraded rows keep that threshold (and are also shown at their own 0.1 FP/frame). Intervals: paired block bootstrap over 10 s blocks, 2,000 draws; differences use the same draws.

**Counts and episodes.** Fifth: 95 walking, 33 standing, 56 unknown near VRUs; **19 walking and 5 standing episodes** (consecutive rows ≤ 12 apart = one episode). Three folds: 692 / 330 truths, 128 / 50 episodes. The block bootstrap already respects the correlation, but 5 episodes is a small number of people: read every fifth standing interval as wide.

## 2. Population test

### 2.1 Recall by motion (fifth, clean)

![recall](standing-vru-assets/figures/recall_walking_vs_standing.png)

| column | threshold | walking (n=95) | standing (n=33) | motion unknown (n=56) | all (n=184) | standing / walking |
|---|---|---|---|---|---|---|
| C | 0.143 | 0.93 [0.86, 0.98] | 0.88 [0.72, 1.00] | 0.66 [0.49, 0.80] | 0.84 [0.76, 0.90] | 0.95 |
| C+R-GRT | 0.182 | 1.00 [1.00, 1.00] | 0.88 [0.73, 1.00] | 0.68 [0.51, 0.89] | 0.88 [0.80, 0.96] | 0.88 |
| C+R-GRT-5 | 0.171 | 0.99 [0.96, 1.00] | 0.85 [0.74, 0.96] | 0.77 [0.63, 0.92] | 0.90 [0.83, 0.96] | 0.86 |
| C+R-CFAR-1 | 0.201 | 0.97 [0.93, 1.00] | 0.88 [0.69, 1.00] | 0.75 [0.61, 0.88] | 0.89 [0.82, 0.94] | 0.91 |
| R-GRT head | 0.335 | 0.61 [0.46, 0.74] | 0.09 [0.00, 0.20] | 0.09 [0.02, 0.19] | 0.36 [0.24, 0.50] | 0.15 |
| R-CFAR-5 head | 0.426 | 0.59 [0.47, 0.71] | 0.03 [0.00, 0.09] | 0.09 [0.02, 0.21] | 0.34 [0.22, 0.47] | 0.05 |
| R-tok | 0.093 | 0.89 [0.83, 0.95] | 0.06 [0.00, 0.19] | 0.20 [0.07, 0.38] | 0.53 [0.38, 0.70] | 0.07 |

R-tok is a different pipeline (trained on the other three locations' labels, GRT decoder tokens), shown for context. Near-VRU **AP** by stratum (point estimates, `tables.md` C): walking / standing C 0.87 / 0.61, C+R-GRT 0.96 / 0.49, C+R-GRT-5 0.95 / 0.52, C+R-CFAR-1 0.95 / 0.82, R-GRT head 0.48 / 0.03, R-CFAR-5 0.55 / 0.01, R-tok 0.84 / 0.02. The standing AP of the fusion columns is below their standing recall because standing people are scored lower than walking ones and share one false-positive pool with 95 walking ones; n = 33 gives no usable interval, and C+R-CFAR-1's 0.82 against C+R-GRT's 0.49 is within the noise of 5 episodes.

**Radar-only heads over three folds** (motion × ego speed; `tables.md` D). R-tok: walking 0.13 / 0.10 / 0.72 and standing 0.01 / 0.07 / 0.08 at ego < 0.3, 0.3–1.2, ≥ 1.2 m/s; R-GRT head 0.16 / 0.15 / 0.37 and 0.06 / 0.07 / 0.05; R-CFAR-5 head 0.01 / 0.04 / 0.14 and 0.01 / 0.00 / 0.01. A standing person is missed by every radar-only head whatever the ego speed; a walking one is found when the radar is moving (the 0.72 of R-tok reproduces model-next's 0.77 at its own operating point).

### 2.2 Fusion gain over C (paired recall difference, fifth, clean)

| difference | walking | standing | all near VRU |
|---|---|---|---|
| C+R-GRT − C | +0.07 [+0.02, +0.14] | +0.00 [−0.25, +0.23] | +0.04 [−0.02, +0.12] |
| C+R-GRT-5 − C | +0.06 [+0.02, +0.13] | −0.03 [−0.18, +0.07] | +0.06 [+0.01, +0.12] |
| C+R-CFAR-1 − C | +0.04 [−0.02, +0.10] | +0.00 [−0.29, +0.17] | +0.05 [−0.01, +0.11] |
| C − R-GRT head | +0.32 [+0.19, +0.47] | +0.79 [+0.60, +1.00] | +0.48 [+0.35, +0.59] |
| C − R-tok | +0.03 [−0.04, +0.10] | +0.82 [+0.68, +1.00] | +0.30 [+0.15, +0.44] |

Reading: adding radar to the camera helps walking people a little (C is already at 0.93; the headroom is 7 points), and does not measurably help standing ones. On clean fifth the camera is near saturation (model-next section 1), so this table cannot show what radar adds where the camera is weak; that is the counter-test.

### 2.3 Standing people against person-shaped static objects

LiDAR candidates in the VRU group that the label audit called `other` (poles, signs, bins), 0–10 m, **n = 12 on fifth** (very small: a handful of distinct objects). Score = largest VRU-class detection after NMS within the match radius.

| column | objects scoring ≥ threshold | AUC walking vs object | AUC standing vs object | median score standing | median score objects |
|---|---|---|---|---|---|
| C | 0 % | 0.99 | 0.94 | 0.54 | 0.000 |
| C+R-GRT | 17 % | 1.00 | 0.95 | 0.54 | 0.001 |
| C+R-GRT-5 | 17 % | 0.99 | 0.93 | 0.48 | 0.010 |
| C+R-CFAR-1 | 8 % | 0.99 | 0.97 | 0.68 | 0.004 |
| R-GRT head | 8 % | 0.84 | 0.50 | 0.08 | 0.078 |
| R-CFAR-5 head | 8 % | 0.93 | 0.59 | 0.00 | 0.000 |
| R-tok | 8 % | 0.98 | 0.57 | 0.00 | 0.000 |

A radar head ranks a walking person above a pole (AUC 0.84–0.98) and a standing one at chance (0.50–0.59), the same pattern as the oral session's token probe (walking 0.82, standing 0.45). The camera heads rank a standing person above the poles at 0.93–0.97. This is the most direct evidence for "semantics", and also the thinnest in count.

## 3. Counter-test: camera degraded

If camera appearance is what recovers standing people, fusion's standing recall should fall when the camera degrades while walking recall survives on the radar. Rows with a clean radar: night S2–S4 (night radar = clean by construction, rule 4) and `smoke_s3_rc`, `smoke_s4_rc` (smoke camera, clean radar). Clean-trained networks, zero-shot; clean-row threshold kept (the row's own 0.1 FP/frame is the sensitivity). Full table: `tables.md` E.

![counter](standing-vru-assets/figures/counter_test.png)

| column | row | walking | standing | walking / standing at the row's own threshold |
|---|---|---|---|---|
| C | clean / night S3 / night S4 | 0.93 / 0.53 / 0.19 | 0.88 / 0.36 / 0.15 | 0.93 / 0.88, 0.54 / 0.39, 0.23 / 0.21 |
| C+R-GRT | clean | 1.00 | 0.88 | 1.00 / 0.88 |
| C+R-GRT | night S2 | 0.97 [0.93, 1.00] | 0.67 [0.36, 0.91] | 0.98 / 0.67 |
| C+R-GRT | night S3 | 0.86 [0.78, 0.95] | 0.52 [0.22, 0.79] | 0.86 / 0.58 |
| C+R-GRT | night S4 | 0.47 [0.32, 0.65] | 0.27 [0.04, 0.52] | 0.58 / 0.33 |
| C+R-GRT | smoke S3 (radar clean) | 0.21 [0.12, 0.33] | 0.03 [0.00, 0.14] | 0.72 / 0.27 |
| C+R-GRT | smoke S4 (radar clean) | 0.00 | 0.00 | 0.35 / 0.18 |
| C+R-GRT | camera removed | 0.01 | 0.03 | 0.03 / 0.03 |
| C+R-GRT | radar removed | 0.09 | 0.18 | 0.22 / 0.42 |
| C+R-CFAR-1 | night S3 | 0.68 [0.57, 0.81] | 0.42 [0.09, 0.73] | 0.74 / 0.55 |
| C+R-CFAR-1 | radar removed | 0.85 [0.74, 0.93] | 0.58 [0.36, 0.83] | 0.91 / 0.61 |

**Difference of drops** (recall lost clean → degraded, standing minus walking; positive = standing lost more; paired bootstrap; `tables.md` E3). C+R-GRT: night S2 +0.18 [−0.09, +0.50], S3 +0.23 [−0.12, +0.56], S4 +0.08 [−0.27, +0.40]; C+R-GRT-5: +0.12, +0.25, +0.03; C+R-CFAR-1: +0.10, +0.17, +0.10 (all intervals contain 0, widths about ±0.4). Smoke S3 / S4 with the clean radar at the clean threshold: +0.06 / −0.12 (C+R-GRT; the network's scores collapse, VRU FP/frame 0.00), and at each row's own threshold +0.32 [−0.02, +0.60] / +0.04.

Reading. (i) The signs at night S2 and S3 (all three fusion columns, both thresholds) and at smoke S3 with its own threshold favour the assumption, and at night S3 C+R-GRT keeps 0.86 of walking people but 0.52 of standing ones. (ii) None of it is resolved: 5 standing episodes. (iii) At night S4 and smoke S4 both classes collapse even though the radar is clean, so the clean-trained fusion networks do not fall back on the radar; the counter-test cannot show "walking survives via radar" there. (iv) The camera-removed row is not a radar-only detector (walking 0.01): zeroed camera features are out of distribution for a network trained with a camera. The radar-only heads (trained for the purpose) carry the radar half of the story in section 2. (v) Radar-removed C+R-GRT is also broken (0.09 / 0.18), C+R-CFAR-1 holds up (0.85 / 0.58), a difference between heads, not a statement about the assumption.

## 4. The two examples

![examples](standing-vru-assets/figures/example_pair.png)

Fifth rows 5820 (walking toward the radar, 5.9 m) and 10368 (standing at a fence, 6.2 m), both Claude-high, OpenBox source, ego 1.3–1.4 m/s. Score = largest VRU detection within the match radius, before NMS; found = after NMS and at least the column's threshold (C 0.143, C+R-GRT 0.182, R-tok 0.10 as in the oral).

| layer or column | walking (5820) | standing (10368) |
|---|---|---|
| range-Doppler: peak minus static line (m/s) / box power off the line | −1.42 / 54 % | −0.01 / 26 % |
| GRT occupancy map, max in box | 0.89 | 0.70 |
| decoder token, 25 nearest: people / static | 23 / 2 | 9 / 15 |
| R-tok VRU score | 0.748 (found) | 0.000 |
| C score | 0.50 (found) | 0.55 (found) |
| C+R-GRT score | 0.89 (found) | 0.23 (found) |

My Doppler, map and token numbers equal the oral session's (checked by `pairs.py`: 0.78 vs 0.78, −1.37 vs −1.37, 23 vs 23, 9 vs 9, 0.89 vs 0.89, 0.70 vs 0.70 m/s and counts). The forward of the stored C and C+R-GRT weights reproduces the stored `det.npz` top-1 score within 0.001 (C: 0.0002 max over the top-10 of the two frames; C+R-GRT 0.0064; on the extra frames the top-1 matches to ≤ 0.03; lower ranks can reorder).

What the maps show (`feature_maps.py`, hooks on Segnet's `bev_compressor`; the networks are the v5 fifth seed-0 weights):
- **C's VRU field** is a compact blob on the person in both examples (box max 0.51 and 0.57); there is no radar and no motion cue, so the evidence is appearance only.
- **C+R-GRT's VRU field**: on the walking person it is sharper and higher than C's (0.89); on the standing person it is **weaker than C's (0.29 pre-NMS, 0.23 scored) and diffuse**, with its faint maximum behind the box. The GRT map is lit at 0.69 in the box and has a long, much stronger linear return nearer the radar (the fence line). The fused network sees the camera's person cue and a radar return that looks like static structure, and ends up less sure than the camera alone; this is an observation on two frames, not an established mechanism.
- **Counterfactual inputs** (same C+R-GRT weights, one input zeroed; out of distribution, a readout only): with the camera zeroed the walking person keeps 0.23 and the standing one 0.00; with the radar zeroed the walking person's score is 0.00 and the standing one's 0.16. So in C+R-GRT the walking person's score needs the radar (0.89 → 0.00 without it) and is helped by the camera, while the standing person's score is low with either input removed (0.00 without the camera, 0.16 without the radar).
- **Camera BEV feature energy** (norm of the lifted 1024 channels) is smeared along camera rays and shows no object-specific peak (box 602 vs frame 99th percentile 491 at 5820; 550 vs 616 at 10368). The person-vs-pole information is in the feature directions, not their energy, so this panel does not show "semantics"; a probe on the camera features would (section 7).
- **Fused BEV PCA** is a qualitative colour map (per-frame components); I do not read it quantitatively.

## 5. More pairs

Selection (fixed before C and C+R scores were read): fifth near VRUs, Claude confidence high, OpenBox source, no other counted VRU within 2 m, ego ≥ 1.2 m/s; standing = motion `stopped` and no R-tok VRU detection ≥ 0.10; walking = `moving` and R-tok finds it (≥ 0.10); one standing row per episode (range nearest 6 m), the episode holding row 10368 excluded, each paired with the walking row of nearest range (≤ 1 m) in another 10 s block. That gives five pairs.

![pairs 1-3](standing-vru-assets/figures/pairs_1_3.png)
![pairs 4-5](standing-vru-assets/figures/pairs_4_5.png)

| | row | range m | Doppler peak − static line (m/s) | box power off the line | GRT map max | 25 nearest tokens: people / static | R-tok VRU score | C score | C+R-GRT score |
|---|---|---|---|---|---|---|---|---|---|
| walking, example | 5820 | 5.9 | −1.42 | 54 % | 0.89 | 23 / 2 | 0.748 | 0.50 | 0.89 |
| standing, example | 10368 | 6.2 | −0.01 | 26 % | 0.70 | 9 / 15 | 0.000 | 0.55 | 0.23 |
| walking, pair 1 | 8448 | 5.5 | −1.27 | 76 % | 0.95 | 22 / 2 | 0.334 | 0.63 | 0.89 |
| standing, pair 1 | 2252 | 5.6 | +0.02 | 20 % | 0.51 | 11 / 10 | 0.000 | 0.68 | 0.40 |
| walking, pair 2 | 1508 | 6.9 | +1.10 | 79 % | 0.99 | 20 / 4 | 0.795 | 0.55 | 0.82 |
| standing, pair 2 | 3652 | 7.0 | +0.29 | 28 % | 0.42 | 13 / 11 | 0.000 | 0.39 | 0.00 (below thr) |
| walking, pair 3 | 5468 | 2.7 | −1.35 | 71 % | 0.93 | 16 / 9 | 0.788 | 0.10 (below thr) | 0.84 |
| standing, pair 3 | 3668 | 2.8 | −0.07 | 20 % | 0.96 | 8 / 17 | 0.000 | 0.68 | 0.08 (below thr) |
| walking, pair 4 | 9060 | 6.2 | −1.36 | 72 % | 0.80 | 23 / 2 | 0.556 | 0.58 | 0.79 |
| standing, pair 4 | 10404 | 6.3 | −0.00 | 28 % | 0.60 | 3 / 17 | 0.000 | 0.52 | 0.60 |
| walking, pair 5 | 5544 | 4.5 | −1.66 | 67 % | 0.91 | 23 / 2 | 0.256 | 0.59 | 0.92 |
| standing, pair 5 | 10892 | 4.5 | −0.03 | 18 % | 0.89 | 7 / 18 | 0.013 | 0.64 | 0.53 |

The same layers over **every** near VRU of fifth (medians; `tables_layers.md` H, per-row values in `pairs.json`):

| pedestrian | n | box power off static line | abs(Doppler − line) m/s | GRT map max | tokens people / static | R-tok | C | C+R-GRT |
|---|---|---|---|---|---|---|---|---|
| walking | 95 | 0.70 | 1.00 | 0.95 | 22 / 2 | 0.399 | 0.59 | 0.86 |
| standing | 33 | 0.21 | 0.05 | 0.77 | 11 / 13 | 0.000 | 0.54 | 0.54 |

All 33 standing rows have their Doppler peak within 0.3 m/s of the static line, against 16 % of the walking ones; 73 % of standing boxes have a GRT map ≥ 0.5 (95 % of walking). Per truth, C+R-GRT's score beats C's on 96 % of walking people (median +0.25) and on 58 % of standing ones (median +0.09; the examples 10368, 3652 and 3668 sit in the 42 % where it is lower, so the slide's standing example understates how often fusion matches C).

**Typical?** Yes for radar: each radar layer separates the two classes in all five pairs, and in the population, as on the slide. It does **not** support a "fusion fixes it" panel: in pairs 2 and 3 the camera head finds the person and C+R-GRT loses it. Pair 3's walking row (2.7 m) is the one C misses (0.10) and fusion finds (0.84): the case where radar rescues the camera.

## 6. What this means for the slide

"Assumption: need semantics from camera" is supported **as a statement about radar and camera heads**: the radar frame holds no class cue for a person with no motion of their own (Doppler on the static line in 33 of 33 standing rows, token neighbours half static, pole-vs-person AUC at chance), and a head with the camera finds them at about the walking rate. Safer wording than "camera semantics fix it": *"standing people are found by the camera, not the radar; fusion keeps the camera's detection but does not add to it (yet shown on 5 people)"*. What we have not shown: that appearance, rather than something else the camera head learned, is the cue (no probe on camera features); that fusion is robust when the camera fails (the counter-test is unresolved and the clean-trained networks collapse at night S4).

Label caveat that favours the camera: the det-v1 ground truth for people is LiDAR boxes confirmed by Claude from the camera image, so a standing person the camera cannot see is not in the counted set, and C's 0.88 is measured on people the camera could see. The standing / walking contrast for radar-only heads is not affected by this.

## 7. Not done, and caveats

- Fusion columns exist on **fifth only** (C+R columns on central and ptbreeze are Phase 2 of the v5 plan, GPUs 2–3 busy); the standing sample there is 33 truths / 5 episodes, so every standing interval is wide. The decoy test has n = 12.
- Seed 0 only; the radar-only R-GRT / R-CFAR-5 heads and R-tok are also single-seed. R-tok seed 1 was not re-inferred. Intervals cover frame sampling, not training variance.
- The 0.1 FP/frame operating point is set on the test rows (descriptive, as in model-next); Table 5's validation-chosen threshold would move levels, not the strata contrast. At degraded rows the clean threshold is harsh (smoke scores collapse, VRU FP 0.00); the own-threshold column is the sensitivity.
- Smoke S3–S4 "radar clean" are the `_rc` rows; the network's response to a smoke camera is outside what this note explains.
- No probe on the camera features was run. A direct test (linear probe of the lifted or fused camera features, standing people vs pole-like objects, leave-one-fold-out) needs forwards over about 1,000 frames of C on fifth and the other folds' images with C (~0.1 GPU-h) plus the person-shaped-object labels; fifth alone has 12 such objects. Not run: it needs a decision on scope.
- Motion labels exist for OpenBox-tracked boxes only; `stopped` is ≤ 0.3 m/s track speed, not verified stillness. `unknown` (56 near VRUs on fifth) is not interpreted.
- Feature-map panels are qualitative; "camera zeroed / radar zeroed" use the `camera_absent` / `radar_absent` rows of the v5 store (networks trained without absent-modality dropout).
- Final folds and Tartan / AOP data were not touched; `GRT/nrdk` and the hash-pinned v5 files were read, not edited. The Design session's `tokens.npz` and `figs/vru_pair.json` (branch `design/oral-1120`, commit da902e08) were read for the token neighbours and the cross-check, so the token numbers depend on that file.

## 8. Reproduce

All CPU except `feature_maps.py` (GPU 0 or 1 pinned). `IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 SCOREBOARD_ROOT=V5_ROOT=<root>/data_s4/scoreboard_v5 SCOREBOARD_PROFILE=v31`, GRT env python, `nice -n 19`.

```bash
bash analysis/standing_vru/run_cols.sh fifth        # stage 1: match tables of C, C+R-GRT, GRT-5, CFAR-1, R-GRT, R-CFAR-5 on fifth, clean + camera-degraded rows (also fifth_b, fifth_c workers, 'others')
bash analysis/standing_vru/run_cubes.sh              # range-Doppler cubes of fifth's near-VRU rows
python analysis/standing_vru/population.py --out docs/explore/standing-vru-assets          # tables.md, results.json, recall and counter-test figures
python analysis/standing_vru/pairs.py --out docs/explore/standing-vru-assets               # pairs.json, tables_layers.md
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python analysis/standing_vru/feature_maps.py --rows 5820 10368 --models c cr_grt --variants clean camera_absent radar_absent --out <npz>
python analysis/standing_vru/map_figures.py --maps <npz> --rows 5820 10368 --labels "Walking pedestrian" "Standing pedestrian" --out docs/explore/standing-vru-assets/figures/example_pair.png
```

Outputs outside the repo: `data_s4/explore/standing-vru/{tables,cubes,maps,logs}`. Detached jobs ran in tmux sessions `svru_cols_*` and `svru_cubes` (logs in `…/standing-vru/logs/`).
