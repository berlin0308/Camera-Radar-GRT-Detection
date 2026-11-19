# Motion labels, velocity, and what GRT already encodes

Explore lane, branch `explore/motion-velocity`, 2026-11-19. **EXPLORATORY.** It uses development folds only (fifth, central, ptbreeze), clean data, CPU only (about 25 CPU-min at nice 19), and no GPU and no API. Final folds, Tartan and AOP data were never opened. Nothing frozen was edited. It is not for the 11/20 oral. Po-Lin's question: "之前说的 Motion Label，后来是如何？Velocity 真的可以帮助吗？或是 Velocity 已经 encode 到里面了？"

## Verdicts

1. **What became of the motion labels.**
   - They exist, passed a human audit (after a post-hoc adjudication) and are frozen as `motion-v5` (17,846 boxes, 11/18).
   - So far they have fed two descriptive analyses of fifth and the radar-only heads (`motion-audit.md` §4, §4b).
   - No registered table has been scored with them yet. Vehicle motion and the `cr_tok` fusion column are untouched. (Later the same day: `cr_tok` on fifth was stratified, §4b.)
2. **Does velocity help detection?**
   - Only for radar-only heads, only on movers, and not everywhere. The CFAR Doppler + power channels lift R-CFAR-5 over its occupancy-only twin on moving people on the two handheld folds: fifth +0.22 [+0.10, +0.33], central +0.18 [+0.12, +0.23] AP.
   - They do nothing for stopped people (+0.00) and slightly hurt on the bike (ptbreeze −0.02 [−0.04, −0.01]).
   - In fusion, no result isolates velocity: no Doppler-off fusion column exists. The one fusion contrast with an interval that excludes zero goes the other way: on fifth, GRT fusion loses AP to CFAR fusion on standing people (−0.26 [−0.37, −0.07]).
   - H_M ("Doppler helps movers") is supported on no eligible cell.
3. **Is velocity already encoded?**
   - Mostly yes, but mostly as scene context, not as a per-object reading. A linear probe on the GRT decoder token at the box tells moving from stopped people at AUC 0.92 [0.89, 0.96] (vehicles 0.95). That beats the C+R-CFAR input's Doppler (0.75 raw, 0.89 after ego compensation) and range + power + ego speed (0.74).
   - But a token 2.8 m away at the same azimuth, where the object's echo cannot reach, already gives 0.88. The object-specific part is +0.04 [+0.02, +0.06] for people and +0.00 for vehicles.
   - Where the rig stands still (bike, n = 98 / 159 people), the token falls to 0.64 [0.47, 0.82], while plain ego-compensated Doppler gives 0.98.
   - GRT's occupancy probability (the `cr_grt` input) carries no motion information for people (0.48 [0.43, 0.53]).

## 1. What became of the motion labels

| step | what, who | when | result | source |
|---|---|---|---|---|
| Automatic labels (Amendment A) | moving (track speed ≥ 0.6 m/s, ≥ 7 samples) / stopped (≤ 0.3 m/s, ≥ 9 samples) / unknown, from OpenBox LiDAR tracks + SLAM ego pose, world frame; never radar Doppler | 11/10 | fifth 751 / 172 / 1,183, central 2,741 / 1,460 / 4,105, ptbreeze 2,549 / 792 / 4,093 boxes | `results/v4_amend/motion_labels/*.json`; `configs/v4_strata.yaml` |
| Rubric + two-model pass (v5 §6.1) | moving / stopped / unsure / ignore on the near (< 10 m) unknown boxes; Opus + Fable on camera crops ±1 s and an ego-compensated BEV track; consensus = both agree | 11/11 to 11/13 | 4,081 items, 98.22 USD; a blank-image control: 400 / 400 blank replies unsure | `docs/designs/motion-rubric/README.md` |
| Human audit | Yihao, 200 items, gold gate 10 / 10 | 11/17 | **raw:** vehicle 23 / 25 = 0.92 [0.750, 0.978] PASS; VRU 18 / 24 = 0.75 [0.55, 0.88] FAIL (he read cyclists riding alongside the bike rig as stopped) | `motion-audit.md` §1 |
| Adjudication | Po-Lin, the 8 misses, **post hoc** (after the raw FAIL and after reading Claude's reading) | 11/18 | VRU 24 / 24 = 1.00 [0.862, 1.000], vehicle 24 / 25 = 0.96 [0.805, 0.993] | `motion-audit.md` §1 A2 |
| Freeze | `motion-v5` = automatic label, plus consensus moving / stopped where automatic is unknown (near only); unsure / ignore stay unknown | 11/18 | 17,846 records: 8,465 automatic, 808 consensus (VRU 136 moving / 108 stopped, vehicle 200 / 364), 8,573 unknown | `labels/motion_v5/motion-v5/MANIFEST.json` |

**Used so far.**
- The standing-VRU recall table, redrawn with the consensus (`motion-audit.md` §4).
- Table v5-5 descriptively on fifth (fusion pair C+R-GRT occupancy map vs C+R-CFAR) and learned vs classical radar alone on all three folds (`motion-audit.md` §4b).
- This note's probe.

**Not used yet.**
- The formal Phase 1 scoring (Eng re-derives §4b once v5 Phase 1 runs).
- Any C+R column on central or ptbreeze: none exists.
- The `cr_tok` fusion column (v5 extra 1; `scoreboard_v5/v5x/runs/cr_tok_fifth_s0` exists, never motion-stratified). Done as a follow-up on fifth: §4b.
- Vehicle motion in any registered table (Table v5-5 is VRU only).
- Far boxes (≥ 10 m): automatic labels only.
- The real-world sets: no motion labels.
- About 1,957 vehicle and 764 VRU consensus-unsure boxes, which stay unknown.

**A new label caveat found here (vehicles, automatic labels).** On central, 1,839 of the 1,943 "moving" vehicles have a track speed below 3 m/s (median 1.3 m/s, median range about 3 m). Their ego-compensated Doppler residual is 0.06 m/s, the same as stopped vehicles (0.04).
- Likely reading (not checked on camera): these are parked cars whose LiDAR box centre slides as the walking rig passes and sees a different part of the car.
- Moving people do not show this (residual 0.73 m/s on central).
- Treat automatic vehicle "moving" at close range as suspect until a camera spot-check; the `veh3` reading below (vehicles moving only at ≥ 3 m/s) is the sensitivity.

## 2. Does velocity help detection? What existing results say

Every number below was computed earlier by another session; this session re-read it from the file named. Two terms: the "v5 reading" uses `motion-v5` labels, and "auto" uses the automatic labels only. **Bold** marks an interval that excludes 0.

| evidence | class / stratum | number [95 % CI] | excludes 0? | source |
|---|---|---|---|---|
| **Doppler-channel ablation, radar-only** (R-CFAR-5 3-channel − R-CFAR occupancy-only; Doppler + power together, AP, v5) | VRU moving: fifth / central / ptbreeze | **+0.22 [+0.10, +0.33]** / **+0.18 [+0.12, +0.23]** / **−0.02 [−0.04, −0.01]** | yes, all three (bike: negative) | `motion-audit-assets/motion_strata.md` |
| same | VRU stopped, all folds | +0.00 (every head at AP ≤ 0.02, the floor) | no | same |
| same | vehicle moving: fifth / central / ptbreeze | **+0.09 [+0.03, +0.14]** / **−0.10 [−0.13, −0.06]** / **−0.39 [−0.43, −0.34]** | yes (mixed sign) | same |
| same | vehicle stopped: fifth / central / ptbreeze | **+0.23 [+0.06, +0.40]** / **−0.19 [−0.24, −0.14]** / +0.02 [−0.07, +0.09] | 2 of 3 (mixed sign) | same |
| Doppler-channel ablation, fusion (C+R-CFAR without meta, "C+R-CFAR-0") | – | **does not exist** (a Phase 3 option, `docs/designs/v5-detection-first.md` line 115) | – | – |
| Fusion pair C+R-GRT (occupancy map, `cr_grt`) − C+R-CFAR, AP, fifth, v5 | VRU moving / stopped | +0.03 [−0.01, +0.11] / **−0.26 [−0.37, −0.07]** | stopped only | `motion-audit.md` §4b |
| same, DiD_M (moving − stopped) | VRU | +0.29 [+0.12, +0.40], opposite sign to H_M; fifth ineligible (43 stopped in 10 blocks), descriptive | yes, descriptive | same |
| same | vehicle moving / stopped | −0.00 [−0.04, +0.05] / −0.03 [−0.10, +0.03] | no | `motion_strata.md` |
| Fusion gain over the camera, AP, fifth, v5 | C+R-GRT − C: VRU moving / stopped | **+0.07 [+0.01, +0.15]** / −0.13 [−0.25, +0.06] | moving only | same |
| same | C+R-CFAR-1 − C: VRU moving / stopped | +0.05 [−0.01, +0.12] / +0.16 [−0.03, +0.33] | no | same |
| Learned vs classical radar alone (R-GRT − R-CFAR-5), AP, v5 | VRU moving: fifth / central / ptbreeze | **−0.22 [−0.38, −0.06]** / +0.02 [−0.06, +0.10] / **+0.14 [+0.09, +0.20]** | 2 of 3 | `motion-audit.md` §4b |
| same | vehicle stopped: central / ptbreeze | **+0.37 [+0.32, +0.41]** / **+0.23 [+0.13, +0.33]** (fifth −0.06 [−0.26, +0.13]) | 2 of 3 | same |
| H_M ("Doppler helps movers": DiD_M < 0 for GRT − CFAR) | eligible cells | contradicted on 3 (ptbreeze VRU +0.12 [+0.05, +0.18], fifth vehicle +0.38 [+0.18, +0.60], ptbreeze vehicle +0.40 [+0.30, +0.51]), supported on 0, unresolved on central | – | same |
| Recall at 0.1 FP / frame, near VRU, fifth (auto) | walking vs standing: R-tok / R-GRT head / R-CFAR-5 head | 0.89 [0.83, 0.95] vs 0.06 [0.00, 0.19] / 0.61 vs 0.09 / 0.59 vs 0.03 | yes (non-overlapping) | `standing-vru.md` §2.1 |
| same | camera columns: C / C+R-GRT | 0.93 vs 0.88 / 1.00 vs 0.88 | no gap | same |
| Fusion recall gain over C, fifth | C+R-GRT − C: walking / standing | **+0.07 [+0.02, +0.14]** / +0.00 [−0.25, +0.23] | walking only | `standing-vru.md` §2.2 |
| Motion × ego speed, R-tok recall, three folds | moving VRU, ego ≥ 1.2 / < 0.3 m/s | 0.77 (n 557) / 0.21 (n 67) | (intervals in `model-next-assets/tables_miss.md`) | `model-next.md` §3.3 |
| same | stopped VRU, ego ≥ 1.2 / < 0.3 m/s | 0.14 (n 198) / 0.03 (n 118) | – | same |
| Single-frame cube, real static objects vs pedestrians (ego-compensated non-static Doppler share) | handheld | AUC 0.58 [0.47, 0.70] (the positive control of PR #51) | no | `radar-reflection-check-report.md` |
| Earlier token probe (radar-repr, 11/09; code not in git, not reproduced here) | VRU world speed > 1.5 vs < 0.5 m/s | tokens 0.805 [0.749, 0.847] vs position only 0.702; CFAR Doppler residual 0.695 vs range-only prior 0.698 (vehicles 0.569 vs 0.639) | – | `data_s4/explore/radar-repr/probe_{b,c}*` |

**Reading.**
- **For** velocity helping: radar's ability to see a person rests almost entirely on the person moving. On handheld folds the explicit Doppler + power channels add about +0.2 AP on movers to a radar-only CFAR head. Fusing radar with the camera helps walking people, not standing ones.
- **Against** a Doppler-specific benefit:
  - The help vanishes or reverses on the bike (coarser Doppler bins, 0.25 m/s, and a fast rig).
  - It is mixed in sign for vehicles.
  - Learned radar (GRT, which also sees the Doppler axis) gains *more* over CFAR on movers, not less (H_M contradicted).
  - No fusion result isolates Doppler.
  - The only fusion contrast that excludes zero (stopped people, −0.26) is about how standing people are ranked, not about motion.
- **Ego motion:**
  - Fifth is handheld and never stopped (only 6 % of labelled boxes are on frames under 0.3 m/s, and they are vehicles), so every fusion result is for a moving rig.
  - Stopped-ego cells exist only on ptbreeze and for radar-only heads.

## 3. Is velocity already encoded? The probe

### 3.1 Design

**What a box is.**
- Every det-gt-v1-dev counted VRU or vehicle box on the three dev folds with a `motion-v5` label of moving or stopped, inside the common FOV and < 22.4 m: **8,999 boxes**.
- The label is in the world frame: LiDAR track speed after SLAM ego compensation; moving ≥ 0.6 m/s, stopped ≤ 0.3 m/s.

| fold | class | moving | stopped | 10 s blocks (moving / stopped) | boxes on frames with ego < 0.3 m/s |
|---|---|---|---|---|---|
| fifth | VRU | 335 | 104 | 36 / 12 | 0 |
| fifth | vehicle | 512 | 90 | 119 / 26 | 60 |
| central | VRU | 775 | 386 | 93 / 50 | 0 |
| central | vehicle | 1,943 | 1,379 | 226 / 202 | 7 |
| ptbreeze | VRU | 606 | 231 | 84 / 32 | 257 |
| ptbreeze | vehicle | 2,045 | 593 | 261 / 127 | 497 |

**Why three folds, not fifth alone.**
- Fifth has 104 stopped people in 12 blocks.
- On fifth alone the shuffled-label control lands at 0.64 [0.55, 0.75] (CV) and 0.30 [0.19, 0.48] (leave-one-location-out), both away from 0.5. So fifth-only AUC differences below about 0.15 are noise. Fifth cells are reported, but the verdicts rest on the pooled cells, where the control sits at 0.50 [0.45, 0.54] (VRU) and 0.50 [0.48, 0.52] (vehicle).

**Feature sets** (all at the box, all from one radar frame; `explore/motion_velocity/extract.py`):
- (a) **GRT token**: the occ2d-small decoder token (512 values) of the 64 × 16 patch holding the box centre. This is what `cr_tok` and R-tok read.
- (b) **GRT occupancy**: the probability map (the `cr_grt` input) in a window around the box (half-width 0.6 m for VRU, 1.5 m for vehicles): max, mean, and share ≥ 0.5.
- (c) **CFAR Doppler**: the C+R-CFAR-1 input, i.e. the CFAR-CASO points of the row's own sweep in the window (`scoreboard_v5/cache/cfar_meta/clean`), in two versions:
  - *raw*: as the network receives it, not ego-compensated (median, median |d|, std, has-point);
  - *ego-compensated*: the residual from a per-sweep static-world fit d = v_x cos θ + v_y sin θ, wrapped to ±v_max (median |res|, max |res|, share above max(0.25, 1.5 Doppler bins), power-weighted |res|, has-point).

  The fit searches speeds within ±0.5 m/s of the SLAM speed and headings within ±45°. It matches SLAM to a median 0.05 m/s (correlation 0.999 over the 8,999 boxes' frames). The released GRT `vel` head gives the same speed to 0.064 m/s, so this is deployable without poses.
- (d) **range + power**: range, |azimuth|, CFAR point count, max and summed power. **+ ego**: the SLAM ego speed.
- **Controls**:
  - labels shuffled inside each training split;
  - **context tokens**: the token 2 range patches (2.8 m) away at the same azimuth, and 3 or 10 azimuth patches (8° or 28°) away at the same range.

  Range resolution is 8.7 cm, so the range-offset token cannot hold the object's echo. The 8° one is inside the ~14° beam of the 8 virtual antennas and can.

**Probe and split.**
- L2-regularised logistic regression with balanced class weights and features standardised on the training part. The L2 strength is chosen by an inner grouped 3-fold CV.
- One probe per class.
- **Primary split**: grouped 5-fold CV, where the group is a 60 s chunk of a trace, so neighbouring frames never straddle train and test.
- **Second split**: leave one location out (train on two dev folds, test on the third). It is harsher: handheld vs bike changes the ego-speed distribution and the Doppler resolution.
- Interval: 95 % percentile bootstrap over 10 s blocks of the test items (2,000 draws), paired across feature sets. It covers sampling of blocks, not refits of the probe.

**Ego motion and aliasing, explicitly.**
- "Moving" is world-frame. Doppler measures the radial velocity relative to the rig.
- A static object sits on the static line −v_ego · cos(angle). A mover departs from it by its own radial component only: tangential motion is invisible, and the value wraps at ±v_max.
- Outdoor chirp: v_max 1.79 m/s, 0.056 m/s per bin, rig median 1.43 m/s.
  - 2.6 % of moving people and 33 % of moving vehicles have a track speed above v_max (their radial component can alias); 17 % of vehicles are above 2 v_max.
- Bike chirp: v_max 7.98 m/s, 0.249 m/s per bin, rig median 6.2 m/s, and 22 % of ptbreeze boxes are on frames with ego < 0.3 m/s.
  - The coarse bins put stopped boxes at about one bin (the 0.25 m/s bump in the figure).
- The raw Doppler a C+R-CFAR network gets is not compensated. Compensation is worth +0.14 [+0.11, +0.18] AUC for people (CV), and +0.27 [+0.19, +0.34] across locations.

![doppler](motion-velocity-assets/figures/doppler_physics.png)

### 3.2 Results (v5 reading)

![probe](motion-velocity-assets/figures/probe_auc.png)

AUC moving vs stopped, pooled over three folds (full per-cell tables: [tables.md](motion-velocity-assets/tables.md), numbers: `probe_v5.json`):

| features | VRU, CV (1,716 / 721) | VRU, leave-one-location-out | vehicle, CV (4,500 / 2,062) | vehicle, leave-one-location-out |
|---|---|---|---|---|
| range + power | 0.72 [0.68, 0.77] | 0.72 | 0.82 | 0.75 |
| range + power + ego speed | 0.74 [0.69, 0.79] | 0.74 [0.68, 0.79] | 0.87 [0.85, 0.88] | 0.49 [0.45, 0.52] |
| (b) GRT occupancy | **0.48 [0.43, 0.53]** | 0.47 | 0.70 [0.68, 0.72] | 0.67 |
| (c) CFAR Doppler, raw | 0.75 [0.71, 0.78] | 0.62 | 0.83 | 0.51 |
| (c) CFAR Doppler, ego-compensated | 0.89 [0.87, 0.91] | 0.88 [0.86, 0.90] | 0.85 [0.83, 0.87] | 0.80 [0.77, 0.82] |
| range + power + ego + Doppler | 0.93 [0.91, 0.94] | 0.89 | 0.93 | 0.80 |
| (a) GRT token at the box | **0.92 [0.89, 0.96]** | **0.93 [0.91, 0.95]** | **0.95 [0.95, 0.96]** | 0.83 [0.81, 0.84] |
| context: token 2 range patches (2.8 m) away | 0.88 [0.85, 0.91] | 0.84 [0.81, 0.87] | 0.95 [0.94, 0.96] | 0.77 |
| context: token 3 azimuth patches (8°) away | 0.87 | 0.83 | 0.94 | 0.78 |
| context: token 10 azimuth patches (28°) away | 0.77 [0.72, 0.83] | 0.69 | 0.91 | 0.64 |
| token + ego-compensated Doppler | 0.96 [0.94, 0.97] | 0.95 | 0.96 | 0.85 |
| token, shuffled labels | 0.50 [0.45, 0.54] | 0.47 [0.40, 0.55] | 0.50 [0.48, 0.52] | 0.49 [0.46, 0.52] |

Paired differences (same bootstrap draws):

| difference | VRU, CV | VRU, leave-one-location-out | vehicle, CV | vehicle, leave-one-location-out |
|---|---|---|---|---|
| token − range + power + ego | **+0.18 [+0.12, +0.26]** | **+0.19 [+0.14, +0.26]** | **+0.09 [+0.07, +0.10]** | **+0.34 [+0.31, +0.37]** |
| token − ego-compensated Doppler | +0.04 [−0.00, +0.08] | **+0.05 [+0.02, +0.08]** | **+0.10 [+0.09, +0.12]** | **+0.03 [+0.01, +0.05]** |
| **token − token 2.8 m away (object-specific part)** | **+0.04 [+0.02, +0.06]** | **+0.09 [+0.07, +0.12]** | +0.00 [+0.00, +0.01] | **+0.06 [+0.05, +0.07]** |
| token − token 28° away | **+0.15 [+0.11, +0.19]** | **+0.24 [+0.20, +0.29]** | **+0.04 [+0.03, +0.05]** | **+0.19 [+0.16, +0.21]** |
| token + Doppler − token | **+0.03 [+0.01, +0.05]** | **+0.02 [+0.01, +0.03]** | +0.00 [+0.00, +0.00] | **+0.02 [+0.02, +0.03]** |
| ego-compensated − raw Doppler | **+0.14 [+0.11, +0.18]** | **+0.27 [+0.19, +0.34]** | **+0.02 [+0.01, +0.03]** | **+0.29 [+0.25, +0.33]** |

**By stratum (VRU, CV)** (n moving / stopped, blocks with a stopped box):

| stratum | n | token | token 2.8 m away | CFAR Doppler, ego-comp. | range + power + ego |
|---|---|---|---|---|---|
| fifth | 335 / 104 (12) | 0.99 [0.98, 1.00] | 0.97 | 0.90 [0.85, 0.95] | 0.69 |
| central | 775 / 386 (50) | 0.96 [0.94, 0.97] | 0.90 | 0.84 [0.81, 0.87] | 0.72 |
| ptbreeze (bike) | 606 / 231 (32) | **0.81 [0.74, 0.90]** | 0.79 | **0.95 [0.92, 0.97]** | 0.80 |
| near < 10 m | 1,085 / 594 | 0.92 [0.88, 0.96] | 0.89 | 0.94 [0.92, 0.95] | 0.75 |
| far 10–22 m | 631 / 127 | 0.93 [0.88, 0.96] | 0.82 | 0.74 [0.67, 0.81] | 0.61 |
| ego ≥ 1.2 m/s | 1,511 / 542 | 0.97 [0.95, 0.98] | 0.92 | 0.88 [0.85, 0.90] | 0.72 |
| **ego < 0.3 m/s** (ptbreeze only) | 98 / 159 (8) | **0.64 [0.47, 0.82]** | 0.51 | **0.98 [0.96, 1.00]** | 0.77 |

**Doppler-matched subset.** On people whose CFAR Doppler looks static (≥ 1 point and median |residual| < 0.15 m/s; 188 moving / 368 stopped), the token still separates them: 0.92 [0.87, 0.95], against Doppler 0.54 [0.48, 0.60]. The token 2.8 m away gives 0.88 [0.84, 0.92] there. So the token does not just re-read the Doppler at the box, and most of what it adds is not at the box either (`doppler_matched.json`).

**Sensitivities** (all pooled, `tables.md`):
- Automatic labels only: VRU token 0.94, 2.8 m away 0.88, object-specific +0.06 [+0.04, +0.09].
- `veh3` (vehicles moving only at ≥ 3 m/s; 1,456 / 2,062): vehicle token 0.99, Doppler 0.96 [0.95, 0.97]. Across locations, Doppler 0.96 beats the token at 0.90. With the suspect slow "movers" removed, ego-compensated Doppler alone nearly solves vehicles.

### 3.3 Reading

- **Velocity is in the tokens, but mostly as a property of the scene, not of the object.**
  - The decoder is a transformer with global attention, so each token can carry frame-level state: is the rig moving, is this a street with walkers.
  - A token 2.8 m away at the same azimuth predicts a person's motion at 0.88, and the box's own token adds +0.04 (CV) to +0.09 (across locations). For vehicles the object-specific part is +0.00 to +0.06.
  - Plausible mechanism, not tested: crowds of walkers and stopped cars at lights are scene states, and the token encodes the scene.
- **The token is weakest exactly where Doppler is cleanest.** With the rig stopped (static world at zero Doppler, bike chirp), ego-compensated Doppler tells movers from standers at 0.98, and the token at 0.64.
  - This matches model-next's R-tok recall for moving people from a stopped rig (0.21 vs 0.77 from a moving rig).
  - Ego-stopped training data is scarce (22 % of ptbreeze boxes, none on the handheld folds).
- **The map a C+R-GRT occupancy network sees has no motion information for people** (0.48). For vehicles it reaches 0.70, below range + power + ego speed (0.87). So `cr_grt` cannot use velocity, and `cr_tok` can, at least the scene-level part.
- **The CFAR column's Doppler is uncompensated.** The network gets the raw value, which reads motion at 0.75 for people. A one-line classical compensation lifts that to 0.89.
- **Caveat on "encoded".** A linear probe reads what is linearly available at one token, with labels from LiDAR tracks. It says nothing about whether the trained detector uses it.

## 4. What this would change

- **No Eng item for a velocity input on the GRT-token path now.** The token already carries most of what a single-frame Doppler at the box shows (+0.03 AUC from adding it, CV). The detection results give no fusion evidence that velocity is the bottleneck: the standing-people gap is a camera job, and H_M is contradicted.
- **One cheap, specific item if motion matters later: ego-compensate the Doppler channel of C+R-CFAR.**
  - It is a few lines (per-sweep static-world fit, as here, or the GRT `vel` head's speed) and costs no GPU to prepare.
  - The input reads motion +0.14 to +0.27 AUC better.
  - Testing it needs a retrain of C+R-CFAR-1 on fifth (about the v5 column cost; not estimated here, no GPU is free) and would be judged on the moving-VRU AP stratum.
  - Expected effect on AP: unknown. The radar-only attribution suggests Doppler helps movers on handheld folds by about +0.2 AP, and the fusion column is already at 0.92–0.94 on moving people (fifth).
- **Where velocity could matter: a stopped rig.** It is the regime where explicit Doppler beats tokens by +0.34 AUC and R-tok's recall of moving people falls to 0.21. A token + Doppler-residual channel for R-tok / `cr_tok`, trained with stopped-rig frames, would target it. It is only worth it if the paper or the Oshkosh use case cares about the stopped rig (a vehicle waiting at a light). Estimate: a temporal or Doppler-augmented R-tok variant on two folds is about 0.5 GPU-h (`model-next.md` §6).
- **Before any vehicle-motion claim**, spot-check about 20 close-range central "moving" vehicles on camera (§1 caveat).
- **Cheapest next look (CPU, about 10 min): `cr_tok` by motion stratum on fifth. Done, §4b.** Run explore/motion-audit's `motion_strata.py` with the `v5x/runs/cr_tok_fifth_s0` detections. It needs that column's NMS radius from the main checkout. It would tell whether the token fusion column loses standing people as `cr_grt` does.

## 4b. Follow-up: `cr_tok` by motion stratum (fifth)

**EXPLORATORY.** Added 2026-11-19 on branch `explore/motion-crtok`. One fold (fifth), seed 0, clean row, CPU only (470 s wall at nice 19, one process). Descriptive only, no claim.

**What was run.** `explore/motion_strata.py` with one more column on fifth: `cr_tok` ("C+R-tok", the decoder-token fusion column of v5 extra 1). Everything else is as in `motion-audit.md` §4b: det-gt-v1-dev S0 truths, near (< 10 m), each column's validation-chosen NMS radius, 10 s block bootstrap. The `cr_tok` radius (VRU 1.0 m, vehicle 2.0 m) is the `nms` field of `scoreboard_v5/v5x/results/cr_tok_fifth_s0.json`. The 869 numbers of the earlier run (`motion-audit-assets/motion_strata.json`: every column, pair and support count on three folds) come out identical, max absolute difference 0.

**Support, VRU near, fifth** (counted S0 truths, boxes and 10 s blocks):

| reading | moving | stopped | unknown boxes | unknown share | H_M eligible |
|---|---|---|---|---|---|
| auto | 95 boxes, 25 blocks | 33 boxes, 8 blocks | 56 | 0.30 | no |
| v5 | 103 boxes, 26 blocks | 43 boxes, 10 blocks | 38 | 0.21 | no |

**VRU near AP by motion, fifth** (point [95 % CI]):

| column | moving, auto | stopped, auto | moving, v5 | stopped, v5 |
|---|---|---|---|---|
| C | 0.88 [0.80, 0.95] | 0.61 [0.38, 0.82] | 0.89 [0.80, 0.95] | 0.64 [0.42, 0.80] |
| C+R-CFAR-1 | 0.95 [0.90, 0.98] | 0.81 [0.58, 0.93] | 0.94 [0.89, 0.97] | 0.80 [0.60, 0.90] |
| C+R-CFAR | 0.91 [0.84, 0.96] | 0.75 [0.53, 0.88] | 0.92 [0.85, 0.96] | 0.77 [0.57, 0.88] |
| C+R-GRT (occupancy map, `cr_grt`) | 0.95 [0.91, 0.98] | 0.46 [0.27, 0.68] | 0.96 [0.92, 0.98] | 0.51 [0.34, 0.70] |
| C+R-tok (`cr_tok`) | 0.95 [0.91, 0.99] | 0.47 [0.24, 0.66] | 0.96 [0.92, 0.99] | 0.49 [0.28, 0.67] |

**Paired AP differences, VRU near, fifth.** DiD_M = difference on moving minus difference on stopped. These four pairs are not registered, so they carry intervals only and no outcome word. **Bold** marks an interval that excludes 0.

| difference | reading | moving | stopped | DiD_M |
|---|---|---|---|---|
| C+R-tok − C+R-CFAR-1 | auto | +0.00 [−0.04, +0.06] | **−0.33 [−0.50, −0.16]** | **+0.34 [+0.18, +0.50]** |
| C+R-tok − C+R-CFAR-1 | v5 | +0.02 [−0.02, +0.06] | **−0.30 [−0.42, −0.16]** | **+0.32 [+0.19, +0.43]** |
| C+R-tok − C+R-CFAR | auto | +0.04 [−0.01, +0.11] | **−0.27 [−0.42, −0.11]** | **+0.32 [+0.17, +0.47]** |
| C+R-tok − C+R-CFAR | v5 | +0.04 [−0.01, +0.10] | **−0.28 [−0.41, −0.13]** | **+0.31 [+0.18, +0.45]** |
| C+R-tok − C | auto | **+0.07 [+0.00, +0.15]** | −0.14 [−0.33, +0.02] | **+0.20 [+0.08, +0.37]** |
| C+R-tok − C | v5 | **+0.07 [+0.00, +0.16]** | −0.15 [−0.31, +0.00] | **+0.22 [+0.08, +0.35]** |
| C+R-tok − C+R-GRT | auto | +0.00 [−0.03, +0.03] | +0.02 [−0.15, +0.11] | −0.01 [−0.10, +0.14] |
| C+R-tok − C+R-GRT | v5 | +0.00 [−0.03, +0.03] | −0.02 [−0.16, +0.08] | +0.02 [−0.07, +0.15] |

The two C+R-tok − C moving intervals have lower bounds of +0.0006 (auto) and +0.0018 (v5), which print as +0.00. The v5 stopped interval of the same pair has an upper bound of +0.005 and includes 0.

**Reading.**
- C+R-tok loses standing people on fifth to the same extent as C+R-GRT (occupancy map). Under v5 its stopped AP is 0.49 against 0.51, and the paired difference between the two is −0.02 [−0.16, +0.08].
- Against both CFAR fusion columns the stopped difference excludes 0 under both readings: −0.30 [−0.42, −0.16] against C+R-CFAR-1 and −0.28 [−0.41, −0.13] against C+R-CFAR (v5). On moving people C+R-tok is level with them (+0.02 and +0.04, intervals include 0).
- Against the camera alone, C+R-tok gains +0.07 on moving people and is 0.15 lower on stopped people, where the interval reaches 0 (−0.15 [−0.31, +0.00]). Both CFAR fusion columns sit above the camera on stopped people (0.80 and 0.77 against 0.64 under v5; C+R-CFAR-1 − C is +0.16 [−0.03, +0.33], `motion-audit.md` §4b).
- The decoder token holds motion information that the occupancy map lacks (§3.2). On this fold that did not change the standing-people result: the two GRT fusion inputs give the same stopped AP.

**Vehicles** (near, fifth, v5: 322 moving boxes in 106 blocks, 45 stopped in 21). C+R-tok is 0.91 [0.84, 0.96] on moving and 0.79 [0.59, 0.95] on stopped vehicles, and all four pair differences include 0 in both strata under both readings (largest: C+R-tok − C, stopped, +0.04 [−0.04, +0.15]). The automatic vehicle "moving" label at close range is suspect (§1), so the vehicle split is weaker evidence than the VRU split.

**Caveats.**
- The stopped VRU cell is 43 boxes in 10 blocks under v5 (33 in 8 under auto). Fifth is H_M-ineligible for VRU, so every DiD_M above is descriptive.
- One fold and one seed. The intervals cover sampling of 10 s blocks, not training seeds. No C+R column exists on central or ptbreeze.
- The four `cr_tok` pairs were chosen after the `cr_grt` result was known.
- Read only: the v5 `det.npz` of 8 columns on fifth and 3 on central and ptbreeze, the label sets, `motion-v5`. Nothing under `cache/`, `labels/` or `scoreboard_v5/` was written.
- Files: [crtok_strata/motion_strata.md](motion-velocity-assets/crtok_strata/motion_strata.md) and `motion_strata.json` next to it (all folds and columns). Outside git: `data_s4/explore/motion-crtok/{nms_radii_v5_s0_crtok.json, motion_strata.log}`. tmux session `mcrtok_strata`, finished.

```bash
export IQ1M_DATA=/home/nas/Personal/Andy/data_s4 IQ1M_STRIDE=4 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
D=$IQ1M_DATA/explore/motion-crtok
# $D/nms_radii_v5_s0_crtok.json = labels/motion_v5/audit_yihao/nms_radii_v5_s0.json plus "fifth|cr_tok": {"vru": 1.0, "vehicle": 2.0}
SCOREBOARD_ROOT=$IQ1M_DATA/scoreboard_v5 V5_ROOT=$IQ1M_DATA/scoreboard_v5 SCOREBOARD_PROFILE=v31 nice -n 19 /home/nas/Personal/Andy/envs/grt/bin/python explore/motion_strata.py --nms $D/nms_radii_v5_s0_crtok.json --out $D   # about 8 min
cp $D/motion_strata.json $D/motion_strata.md docs/explore/motion-velocity-assets/crtok_strata/
```

## 5. Not checked, caveats

- The probe is linear, on one token per box and a single frame; nonlinear or multi-token readouts could read more. No detector was retrained or re-run. The context-token result shows what is available, not what any head uses.
- Labels are LiDAR-track motion, not verified stillness. Consensus labels cover near boxes only (808 of the 8,999 here, all near). `veh3` shows how much the vehicle reading depends on slow automatic "movers".
- The probe intervals cover block sampling only, not refits. Leave-one-location-out cells on ptbreeze have shuffled-label controls far from 0.5 (VRU 0.32, vehicle 0.29), so single-location cross-domain AUCs are unreliable; the pooled controls are fine.
- The 8° context token can hold azimuth sidelobes. The 2.8 m range-offset token can fall on a neighbouring object, which is still context, not the object.
- The ego fit uses the SLAM speed as its search centre (the `vel` head would do); its heading is searched within ±45°. The CFAR window counts points of the same object and of clutter alike.
- `speed_auto` (track speed) is a magnitude; no radial-vs-tangential split of the movers was made.
- Fifth's C+R columns are the only fusion evidence; no fusion column exists on central or ptbreeze. Seed 0 everywhere.
- The radar-repr probe of 11/09 is quoted from its logs; its code is not in git and it was not reproduced.
- Read only: tokens, probability maps, CFAR meta, speed caches, `motion-v5`, det-gt-v1-dev, the Amendment A labels. Nothing under `cache/`, `labels/`, `scoreboard_v5/` was written.
- Outputs outside git: `data_s4/explore/motion-velocity/` (boxes.json, tokens*.npy, out-of-fold scores, logs). tmux sessions: `mvel_extract`, `mvel_probe`, both finished.

## Reproduce

```bash
export IQ1M_DATA=/home/nas/Personal/Andy/data_s4 IQ1M_STRIDE=4 OMP_NUM_THREADS=8
PY=/home/nas/Personal/Andy/envs/grt/bin/python; D=$IQ1M_DATA/explore/motion-velocity
nice -n 19 $PY explore/motion_velocity/extract.py --out $D                     # about 4 min
nice -n 19 $PY explore/motion_velocity/offset_tokens.py --data $D              # about 1 min
for rd in v5 auto veh3; do nice -n 19 $PY explore/motion_velocity/probe.py --data $D --out docs/explore/motion-velocity-assets --reading $rd; done   # about 5 min each
nice -n 19 $PY explore/motion_velocity/report.py --data $D --out docs/explore/motion-velocity-assets && cp $D/doppler_matched.json docs/explore/motion-velocity-assets/
```
