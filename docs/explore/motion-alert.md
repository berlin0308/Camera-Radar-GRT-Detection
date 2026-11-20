# Motion as an output: closing speed, ego motion, standing people at night

Explore lane, branch `explore/motion-alert`, 2026-11-21. **EXPLORATORY**: no claim, no registered table. Pre-registration
[motion-alert-prereg.md](motion-alert-prereg.md), committed before any scoring (`11646067`); Amendment 1 (part 3 views and cost rule, after a
20-item probe, before any part 3 score) in `6a699c76`. Development folds fifth, central, ptbreeze and the frozen real-world sets only; the final folds,
Tartan and AOP data were never opened; no frozen file was written. Spend: **API 11.95 USD** of 15 (Message Batches), **GPU 0 h** (CPU only, nice 19).

Po-Lin's question (11/21): can motion join the story as an output (warn the driver, self-awareness) instead of an AP input?

## Verdicts

1. **Part 1, closing speed per detection: it works for people, and time to reach survived the kill line.**
   - One radar sweep (ego-compensated CFAR Doppler at the box) reads a moving pedestrian's closing speed to **0.22 [0.19, 0.26] m/s** median absolute
     error (669 boxes with a reading, 150 blocks, three folds), against a pre-registered kill line of 0.7 m/s. Standing people: 0.06 [0.04, 0.08] m/s.
     96 % of near people get a reading.
   - The alert "approaching, reaches the rig within 3 s" on people: radar precision **0.66 [0.54, 0.78]**, recall **0.70 [0.59, 0.80]** (56 positives).
     A LiDAR-only tracker that needs 5 frames (0.8 s) does better once it is running: 0.85 / 0.89. Radar's edge is the first look only: 11 of its 70
     alerts on positive boxes come before a 5-frame LiDAR track exists; median lead over events is 0 s (radar is evaluated every 0.8 s here, a bias
     against it).
   - Vehicles are not usable: cars faster than the handheld chirp's v_max (1.79 m/s) alias (error 5.9 m/s on those), and the alert's precision is 0.21.
   - On the detector's own output (C+R-GRT = `cr_tok`, fifth): true-positive people get a reading 98 % of the time, error 0.30 [0.13, 0.58] m/s on
     movers; the end-to-end alert (detection + closing speed, T = 3 s) has recall 10 / 18 and precision 11 / 20, too few events for an interval.
2. **Part 2, ego motion: the data cannot say whether fusion loses people when the vehicle waits at a light.**
   - On the two handheld folds no labelled person is ever seen from a still rig (0 boxes under 0.3 m/s); all still-rig people are on the bike fold
     ptbreeze, where only the radar-only heads have forwards. There, R-GRT recall of moving people is 0.21 [0.13, 0.33] at < 0.3 m/s against
     0.31 [0.23, 0.38] at >= 1.2 m/s (n too small at < 0.3: 72 boxes, 13 blocks).
   - **Self-awareness works:** the radar alone (no SLAM prior) estimates the rig's own speed to 0.05 m/s (fifth), 0.04 (central), 0.11 (bike), and
     flags "rig stopped" with precision 0.97 [0.96, 0.99] and recall 0.88 [0.84, 0.93] (572 stopped sweeps, pooled).
3. **Part 3, real captures: at night the radar rescues moving people; standing people at night are too few to call.**
   - Night, moving (A + B pooled, 73 boxes, 25 blocks): C recall **0.18 [0.08, 0.29]**, C+R-GRT **0.66 [0.50, 0.81]**, difference +0.48 [+0.29, +0.66];
     AP 0.08 vs 0.65.
   - **Night, stopped** (the requested cell): C **0.19**, C+R-GRT **0.22**, C+R-CFAR 0.26 on **27 boxes in 7 blocks: n too small** (A night 10 boxes:
     C 0.50, C+R-GRT 0.40; B night 17 boxes: C 0.00, C+R-GRT 0.12).
   - Day: moving C 0.77, C+R-GRT 0.90 (+0.13 [+0.03, +0.23]); stopped C 0.59, C+R-GRT 0.63, C+R-CFAR 0.78 (41 boxes, 18 blocks).
   - Labels are a two-model Claude consensus, **exploratory, no human audit**: 133 moving / 68 stopped of 416 labelled boxes; the rest unsure.

## Figures (1920 px; copies in `/home/nas/Personal/Andy/slide_figs/motion_alert/`)

| file | what |
|---|---|
| [part1_error.png](motion-alert-assets/part1_error.png) | radar vs LiDAR-track closing speed (people, vehicles) and the error by stratum with the kill line |
| [part1_still_fifth.png](motion-alert-assets/part1_still_fifth.png), [_central](motion-alert-assets/part1_still_central.png), [_ptbreeze](motion-alert-assets/part1_still_ptbreeze.png) | one still per development fold by the pre-registered rule, boxes coloured by closing speed |
| [part1_still_fifth_crtok.png](motion-alert-assets/part1_still_fifth_crtok.png) | C+R-GRT detections with closing speed (fifth) |
| [part1_still_rw_A_night.png](motion-alert-assets/part1_still_rw_A_night.png), [part1_still_rw_B_night.png](motion-alert-assets/part1_still_rw_B_night.png) | Po-Lin's own night captures: C+R-GRT detections with a closing speed, ego speed from radar alone |
| [part2_egospeed.png](motion-alert-assets/part2_egospeed.png) | recall of moving and standing people by ego-speed bin, per column |
| [part3_rw_2x2.png](motion-alert-assets/part3_rw_2x2.png) | real captures: moving / stopped x day / night, C, C+R-GRT, C+R-CFAR |

The pre-registered still rule picked the frames in [stills_chosen.json](motion-alert-assets/stills_chosen.json). No 10 s clip was made.

## Part 1 tables

Doppler limits from `radar/radar.json`: handheld chirp (fifth, central, all real captures) 0.0559 m/s per bin, unambiguous +-1.79 m/s; bike chirp
(ptbreeze) 0.249 m/s per bin, +-7.98 m/s; unambiguous range 256 x 0.0874 = 22.4 m on both. The sign was fixed from the static-world fit alone (fit . v_ego /
|v_ego|^2 = -0.99 over 9,513 sweeps: the Doppler value is the range rate). Full rows: [part1_part2ego.md](motion-alert-assets/part1_part2ego.md).

| stratum (three folds) | boxes (blocks) | with a reading | median abs error, m/s | bias | p90 |
|---|---|---|---|---|---|
| people, moving | 694 (150) | 0.96 | **0.22 [0.19, 0.26]** | +0.06 | 1.20 |
| people, stopped | 366 (67) | 0.97 | 0.06 [0.04, 0.08] | -0.00 | 0.25 |
| people moving, 0 to 5 m / 5 to 10 m | 247 / 447 | 1.00 / 0.94 | 0.18 / 0.28 | | 0.74 / 1.29 |
| people moving, per fold: fifth / central / ptbreeze | 97 / 311 / 286 | | 0.25 / 0.22 / 0.21 | | |
| people moving, ego < 0.3 / >= 1.2 m/s | 68 (12, n too small) / 561 | | 0.17 / 0.23 | | |
| vehicles, stopped | 1,063 (269) | 1.00 | 0.06 | | 0.23 |
| vehicles, \|reference v_r\| <= v_max / > v_max | 3,851 / 259 | | 0.50 / **5.91** (aliased) | -0.44 / -5.91 | |
| sensitivity: strongest point instead of the weighted median, people moving | 694 | | 0.24 | | |
| secondary: relative range rate (includes the rig's motion), people moving | 694 | | 0.20 | | |

| flag or alert (boxes with a LiDAR-track reference) | positives | fired | precision | recall |
|---|---|---|---|---|
| people "approaching" (closing >= 0.5 m/s) | 352 | 227 | 0.91 [0.86, 0.95] | 0.59 [0.52, 0.65] |
| people "moving" (\|v_r\| >= 0.5) vs motion-v5 moving | 694 | 475 | 0.99 | 0.67 (tangential walkers are invisible to Doppler) |
| people alert, T = 3 s: radar, 1 sweep | 56 | 59 | 0.66 [0.54, 0.78] | 0.70 [0.59, 0.80] |
| people alert, T = 3 s: LiDAR track, k = 5 / k = 3 | 56 | 59 / 64 | 0.85 / 0.75 | 0.89 / 0.86 |
| people alert, T = 5 s: radar / LiDAR k = 5 | 174 | 127 / 166 | 0.85 / 0.95 | 0.62 / 0.90 |
| vehicle alert, T = 3 s: radar / LiDAR k = 5 | 55 | 146 / 53 | 0.21 / 0.64 | 0.56 / 0.62 |

**Lead time (T = 3 s, both classes, 95 reference-positive tracks).** Radar fires on 62, LiDAR k = 5 on 77; on the 53 where both fire, the median lead is
0 s (radar first 6, same label row 43, LiDAR first 4); radar only 9, LiDAR only 24. 18 tracks start with fewer than 5 LiDAR frames.

**Detector output (`cr_tok`, fifth, VRU threshold 0.082 at 0.1 FP/frame on validation).** 1,123 near detections, 488 TP, 353 TP on a box with a
reference. TP people: reading 98 %, error 0.13 [0.10, 0.30] (all), 0.30 [0.13, 0.58] (moving, 93). End-to-end people alert, T = 3 s: 18 positive boxes,
21 alerts, 11 true, 9 false (5 on TP detections of non-approaching people, 3 on false detections, 1 duplicate); recall 0.56, precision 0.55. Vehicles: 0
of 8.

## Part 2 tables

Recall of near people at the column's validation operating point (0.1 FP/frame), pooled where the column exists on several folds; full cells with AP in
[egostrata.json](motion-alert-assets/egostrata.json). Test frames per bin (< 0.3 / 0.3 to 1.2 / >= 1.2 m/s): fifth 82 / 45 / 2,598, central 6 / 12 / 3,062,
ptbreeze 484 / 115 / 3,711. Eng's Phase 2 C and `cr_grt` forwards on ptbreeze were not complete, so they are absent.

| column | moving, < 0.3 | moving, 0.3 to 1.2 | moving, >= 1.2 | stopped, >= 1.2 |
|---|---|---|---|---|
| C (fifth + central) | no boxes | 6 boxes | 0.87 [0.83, 0.90] (418) | 0.63 [0.54, 0.72] (225) |
| C+R-GRT tokens (fifth) | no boxes | 6 boxes | 0.99 [0.96, 1.00] (97) | 0.80 (40, n too small) |
| C+R-CFAR (fifth) | no boxes | 6 boxes | 0.99 [0.96, 1.00] (97) | 0.90 (40, n too small) |
| C+R-GRT occupancy map (fifth + central) | no boxes | 6 boxes | 0.97 [0.96, 0.99] (418) | 0.75 [0.68, 0.82] (225) |
| R-GRT head, ptbreeze only | 0.21 [0.13, 0.33] (72, n too small) | 0.21 (61, n too small) | 0.31 [0.23, 0.38] (225) | 0.09 (34, n too small) |
| R-CFAR-5 head, ptbreeze only | 0.10 (72, n too small) | 0.18 (61, n too small) | 0.13 [0.09, 0.19] (225) | 0.06 (34, n too small) |

| radar-only ego speed vs SLAM | sweeps | median abs error | p90 | SLAM stopped / radar stopped / both | stopped precision | recall |
|---|---|---|---|---|---|---|
| fifth | 2,725 | 0.05 m/s | 0.12 | 82 / 76 / 74 | 0.97 | 0.90 |
| central | 3,080 | 0.04 | 0.10 | 6 / 6 / 6 | 1.00 | 1.00 |
| ptbreeze (bike) | 4,310 | 0.11 | 0.31 | 484 / 437 / 426 | 0.97 | 0.88 |

## Part 3 table

Fifth-validation thresholds (C 0.169, C+R-GRT 0.082, C+R-CFAR 0.131), the benchmark's NMS (1.0 m / 2.0 m), S0, 10 s block bootstrap over all 159
real-world blocks. Full table with AP: [rw_scores.md](motion-alert-assets/rw_scores.md).

| row set | motion | boxes (blocks) | C | C+R-GRT | C+R-CFAR | C+R-GRT - C, recall |
|---|---|---|---|---|---|---|
| A day | moving | 60 (15) | 0.77 [0.68, 0.85] | 0.90 [0.83, 0.96] | 0.88 [0.78, 0.96] | +0.13 [+0.03, +0.23] |
| A day | stopped | 41 (18) | 0.59 [0.44, 0.75] | 0.63 [0.44, 0.83] | 0.78 [0.59, 0.93] | +0.05 [-0.08, +0.17] |
| night pooled | moving | 73 (25) | 0.18 [0.08, 0.29] | 0.66 [0.50, 0.81] | 0.30 [0.18, 0.43] | **+0.48 [+0.29, +0.66]** |
| night pooled | stopped | 27 (7), n too small | 0.19 | 0.22 | 0.26 | +0.04 |
| A night | moving / stopped | 53 (18) / 10 (4) | 0.17 / 0.50 | 0.66 / 0.40 | 0.26 / 0.70 | |
| B night | moving / stopped | 20 (7) / 17 (3) | 0.20 / 0.00 | 0.65 / 0.12 | 0.40 / 0.00 | |

**Labels.** 599 near VRU boxes eligible (A day 345, A night 179, B 75); labelled: all 254 night boxes and the first 162 of the seeded day order
(Amendment 1's cost rule). Consensus moving / stopped / unsure: A day 60 / 41 / 61, A night 53 / 10 / 116, B 20 / 17 / 38; 86 of 416 are
disagreements (unsure). In the 20-item re-probe, views v2 gave 9 definite consensus answers against 4 with the pre-registered single-box views.

## Caveats

- **Found after scoring (descriptive):** 74 approaching walkers (mostly central, median 7.5 m, near boresight) read about 0 m/s although the LiDAR track
  says about 1.2 m/s closing. Their window holds few CFAR points (median 7.5 against 22 where radar agrees) and the strongest one is static too: CFAR
  missed the walker's echo and the "reading" is background clutter. This is most of the approaching flag's missed recall (0.59). A reading only
  counts points in a window; it does not check that the object itself was detected.
- The radar measures only the radial part. Tangential walkers read as still (the moving flag's recall is 0.67 at precision 0.99).
- Time to reach is "if the rig held still" (object velocity in the world frame). The relative range rate is about as accurate (0.20 m/s on movers) but
  was not turned into an alert.
- Vehicles: the handheld chirp's v_max of 1.79 m/s makes closing speed unusable for most moving cars; the automatic "moving" vehicle label at close
  range is itself suspect (`motion-velocity.md` §1).
- The LiDAR-track comparison is a reference tracker, not the ADAS's camera tracker; radar alerts are evaluated only at label rows (every 0.8 s).
- Part 2: the still-rig question is answered only for radar-only heads on one bike fold, with n too small; the pooled ">= 1.2" points mix folds.
- Part 3: labels are Claude-only (no human audit), on views adapted to label rows 0.8 s apart (Amendment 1); the night stopped cell has 27 boxes in
  7 blocks. One seed, models trained on fifth only.
- All intervals cover 10 s block sampling, not training seeds.

## Not done or not checked

- No 10 s clip (optional; `design/demo-clips` was not read).
- No human audit of the real-world motion labels; no camera spot-check of the clutter cluster.
- Ego-speed strata for C and `cr_grt` on ptbreeze (Phase 2 forwards were incomplete at scoring time).
- The `vel` head as the ego prior was not used; the part 1 fit uses the SLAM speed as its search centre (as `motion-velocity`), the part 2 fit does not.

## Reproduce

```bash
cd MSCV-Capstone-motion-alert; PY=/home/nas/Personal/Andy/envs/grt/bin/python; PA=/home/nas/Personal/Andy/envs/claudeapi/bin/python
export IQ1M_DATA=/home/nas/Personal/Andy/data_s4 IQ1M_STRIDE=4 SCOREBOARD_ROOT=$IQ1M_DATA/scoreboard_v5 V5_ROOT=$IQ1M_DATA/scoreboard_v5 SCOREBOARD_PROFILE=v31
for f in fifth central ptbreeze; do nice -n 19 $PY explore/motion_alert/closing.py extract --fold $f; done   # about 35 min in all
nice -n 19 $PY explore/motion_alert/closing.py dets
nice -n 19 $PY explore/motion_alert/egostrata.py                                                         # about 10 min
nice -n 19 $PY explore/motion_alert/score.py --out docs/explore/motion-alert-assets
# part 3 labels (API, about 12 USD; already done: data_s4/explore/motion-alert/rw_motion/)
$PY explore/motion_alert/rw_label.py items
MALERT_VIEW=v2 IQ1M_DATA=$IQ1M_DATA/../data_s4/realworld_B $PY explore/motion_alert/rw_label.py render --batch B   # and A with realworld_v4
MALERT_VIEW=v2 $PA explore/motion_alert/rw_label.py probe|collect --model opus|collect --model fable|plan|submit|consensus
nice -n 19 $PY explore/motion_alert/rw_score.py
for c in error stills ego rw; do $PY explore/motion_alert/figures.py $c --out docs/explore/motion-alert-assets; done
```

Outside git: `data_s4/explore/motion-alert/` (closing_*.pkl, dets_cr_tok_fifth.pkl, egostrata.json, rw_scores.*, rw_motion/ with key, images,
images_v2, both models' raw replies and usage, consensus.json; logs/). tmux sessions `malert_*`, all finished.
