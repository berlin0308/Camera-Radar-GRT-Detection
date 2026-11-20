# Motion as an output: pre-registration (explore/motion-alert)

Explore lane, branch `explore/motion-alert`, written 2026-11-21 **before any number below is scored**. EXPLORATORY: no claim, no bar for a registered table.
Development folds only (fifth, central, ptbreeze) and the frozen real-world sets `det-gt-rw-A-v1`, `det-gt-rw-B-v1`; the final folds are never opened.
Read only: every frozen label set, `data_s4/scoreboard_v5/`, `data_s4/cache/`, `data_s4/labels/`, raw captures. Writes: `data_s4/explore/motion-alert/`,
this worktree, `slide_figs/motion_alert/`. Budgets: API at most USD 15 (Message Batches), GPU at most 1 GPU-h (none planned).

Question (Po-Lin, 11/21): can motion enter the story as an OUTPUT of the radar (a closing speed per detection, a self-awareness signal about the rig's own
motion), rather than as an input that might raise AP?

## Common definitions

- **Frames and boxes.** Det-v1 test rows of each development fold (`eval.v5_score.Fold`), S0 counted truths of `det-gt-v1-dev`, inside the evaluation region.
  **Near** = range < 10 m. VRU = the det-v1 `vru` group (pedestrians and riders); vehicle = `vehicle`.
- **Radar frame of a row** = the row's own sweep (`np.searchsorted(radar ts, lidar ts)`, as `sbev/radar_meta.MetaSource` and `explore/motion_velocity/extract.py`).
- **Radar reading at a box (or a detection centre).** The CFAR-CASO points of that one sweep (`scoreboard_v5/cache/cfar_meta/clean`, the C+R-CFAR-1 input)
  inside a window of half-width 0.6 m (VRU) or 1.5 m (vehicle) in range and in arc length around the centre (extract.py's window).
  Ego compensation: the per-sweep static-world fit of extract.py (`ego_fit`, searched around the SLAM speed), residual wrapped to [-v_max, v_max).
  **Reading** = the power-weighted median (weights 10^(dB/10)) of the residuals of the points in the window; no point = **no reading**.
  Sensitivity (reported, never used for a verdict): the residual of the single strongest point.
- **Sign convention.** The Doppler sign is fixed from the static-world fit alone (the fitted static-world velocity against the SLAM ego velocity in the sensor
  frame), never from the object reference. After that, v_r > 0 means the object moves away from the rig; **closing speed** c = -v_r.
- **What is measured: the object's own radial velocity in the world frame** (ego-compensated), v_r = v_obj . r_hat. Time to reach = range / c is then "how soon
  the object reaches the rig's current place if the rig held still" (the waiting-at-a-light case). The relative range rate (v_obj - v_ego) . r_hat is
  reported as a secondary error row only (radar: reading + fitted static line at the bearing; reference: LiDAR track minus SLAM ego velocity).
- **Reference (never radar).** The radial component of the LiDAR track velocity: the OpenBox teacher chain of `detect/motion_labels.chain` (same gate,
  window +-5 teacher rows of 0.2 s, SLAM pose `_radar/pose.npz`), least-squares world velocity (vx, vy), rotated into the sensor frame of the row and
  projected on the line of sight. A reference exists only for OpenBox-source boxes with at least 7 samples (Amendment A `min_samples`).
- **Motion strata** = `motion-v5` (automatic label, consensus filling near unknowns). In part 1 only boxes with a reference enter the error rows, so they are
  automatic labels (moving: track speed >= 0.6 m/s, stopped: <= 0.3 m/s).
- **Doppler limits** stated from each trace's `radar/radar.json`: v_max = 32 x doppler_resolution, unambiguous range = 256 x range_resolution.
- **Intervals.** 95 % percentile bootstrap over 10 s blocks (2,000 draws, `eval.det_score.boot_weights`), the same weights for every column of a fold.
  **"n too small"**: a cell under 40 boxes or under 15 blocks gets its point value and the words "n too small", no interval-based reading.
- **Operating point.** Per column and class, the score threshold at 0.1 false positives per frame on the fold's v5 validation rows after the column's
  validation-chosen NMS (`eval.det_score.threshold_at_fppf` on the near series, as `analysis/fusion_samples/samples.py`). The real-world sets use the fifth
  validation threshold of the same column (no re-thresholding, as `rw-benchmark-v1`) and the benchmark's NMS radii (`realworld_bench/nms.json`).

## Part 1: closing speed per detection

**Rows (pooled over the three folds, and per fold).** VRU near and vehicle near boxes with a reference; for each class: all, moving, stopped; by range
(0-5, 5-10 m); by ego speed (bins of part 2); by fold.
**Numbers per row:** n boxes, n blocks, share with a reading, and on boxes with a reading: median absolute error, bias (median signed error,
radar - reference), 90th percentile of the absolute error. Vehicles also split by |reference v_r| <= v_max or > v_max (aliasing).

**Kill criterion (fixed here).** Population: moving VRU near with a reference and a reading, three folds pooled. If the **median absolute error is above
0.7 m/s** (half of a 1.4 m/s walk), time to reach is not built: only the flag (below) is scored.

**Flag (always scored).** From the reading: approaching if c >= 0.5 m/s, receding if c <= -0.5 m/s, else radially still. Against the reference flag
with the same thresholds: precision and recall of "approaching", and of "moving" read as |v_r| >= 0.5 m/s against the motion-v5 moving label
(with stopped as the negative class; unknown excluded). No reading = flag not raised.

**Alert (only if the kill criterion is passed).** Fires when c >= 0.5 m/s and range / c <= **T = 3 s** (sensitivity T = 5 s). Reference positive:
the same rule on the reference. Per box: precision, recall (no reading = not fired). **LiDAR-only baseline:** a causal tracker that needs **k = 5**
teacher rows (0.8 s: the row and the 4 before it, contiguous chain, least squares), the same rule on its velocity; a box whose track is younger than
k rows cannot fire (sensitivity k = 3). **Lead time:** events = reference-positive boxes grouped by their track (the backward chain to the track's first
teacher row); per event, the first label row at which each method fires; lead = t(LiDAR-k) - t(radar). Radar is evaluated at label rows only (0.8 s
apart; the CFAR cache holds those sweeps), a bias against radar that is stated.

**Detections, not only truths (fifth only).** `cr_tok` (C+R-GRT) clean detections, seed 0, at its operating point. Radar reading at the detection centre
(the class window). On detections matched to a box with a reference: share with a reading and the error rows. Alert (if built): fires on a detection
with the rule; recall over reference-positive boxes, precision over fired detections (a firing detection on no box, or on a reference-negative box, is
a false alarm).

## Part 2: ego motion and radar

**Ego-speed bins** (SLAM speed of the row, `cache/radar_bev/clean/<trace>/speed.npy`): **< 0.3, 0.3 to 1.2, >= 1.2 m/s.**
**Columns:** fifth: C, C+R-GRT (`cr_tok`), C+R-CFAR (`cr_cfar_1`), C+R-GRT occupancy map (`cr_grt`), R-GRT head (`r_grt`), R-CFAR-5 head (`r_cfar_5`);
central: C, `cr_grt`, `r_grt`, `r_cfar_5`; ptbreeze: `r_grt`, `r_cfar_5`, plus C and `cr_grt` only if their clean test and validation forwards are
complete when part 2 is scored (Eng's Phase 2; read only).
**Cells:** VRU near, all / moving / stopped (motion-v5, other motion strata demoted to ignore regions), per bin: recall at the operating point and AP;
a bin keeps only its own frames (its FPs too). "n too small" as above. Vehicles near: the same, descriptive.
**Chart:** recall against ego-speed bin per column (moving VRU near), pooled where the column exists on more than one fold, per fold otherwise.

**Radar-only ego speed (self-awareness).** Per sweep of the test rows, the static-world fit **without the SLAM prior**: speed grid 0 to v_max in steps of
half a Doppler bin, heading within +-45 deg, maximise inliers, least squares on the inliers (as extract.py). Against the SLAM speed: median absolute
error, 90th percentile, by fold; "rig stopped" (< 0.3 m/s) from radar against SLAM: precision and recall. CPU only.

## Part 3: standing vs moving people in the real captures, day vs night

**Items.** S0 counted near VRU boxes inside the evaluation region: A night (2026-11-05) 179 and B night (2026-11-15) 75, all of them; A day (2026-10-29)
345, a seeded sample (numpy default_rng(61) permutation, first N_day). Dusk is not labelled. The cost rule fixes N_day before any label exists:
a probe of 20 items (seeded, mixed A day / A night / B) on each model, then N_day = min(345, floor((13.0 - spent - cost(254 night items)) / cost per item)),
cost per item = the probe's mean x 1.15.
**Labeller.** Rubric v1 and the two-model pass of `detect/motion_pass.py` (claude-opus-5-5 and claude-fable-5-1, the same system prompt, ten worked
examples and effort), consensus = both agree on moving or stopped; anything else is unknown. **Exploratory, no human audit.**
**Views** (a documented deviation: the real captures have teacher boxes on label rows only, 0.8 s apart): camera crops at t-1 s, t, t+1 s from the raw
camera with the capture's display gamma; top-down map ego-compensated with the KISS-ICP pose, with the capture's own above-ground band (0.8-1.7 m) of
LiDAR points of the three frames as gray context; the box at t only (as the VoxelNeXt items of the development pass). Labels go to
`data_s4/explore/motion-alert/rw_motion/`, never into a frozen set.
**Scoring.** Columns C, C+R-GRT (`cr_tok`), C+R-CFAR (`cr_cfar_1`) on `rw_clean`. Cells moving / stopped x day (A day) / night (A night, B night, and
pooled). Recall at the operating point with box and block counts in every cell; AP where the cell is not "n too small". The headline cell is
stopped x night (pooled), C vs C+R-GRT, with the paired difference.

## Figures and the frame-selection rule (fixed here)

All 1920 px wide, colours from `eval/style.py`, no em or en dashes in figure text.
- Part 1 error chart (absolute error by class and motion, with coverage).
- Part 1 stills, chosen by rule (camera + BEV, boxes coloured by closing speed):
  - one per development fold: among frames holding a reference-approaching near VRU box with a reading, the frame of the box at the lower-median range;
  - one on fifth with `cr_tok` detections: the frame with the most matched detections that have a reading (ties: earliest);
  - two real night stills, one from A night and one from B night: the label row with the most near VRU boxes with a radar reading (ties: earliest).
    If no row has a reading, say so and draw no still.
- Part 2 ego-speed chart; part 3 2 x 2 chart.

## What changes the plan

Only the kill criterion of part 1 and the cost rule of part 3. Anything else found after scoring is reported as found after scoring.

## Amendment 1 (2026-11-21, part 3 only; before any label beyond the 20-item probe, and before any part 3 score)

**What the probe showed.** The 20-item probe of the pre-registered views (box at t only) came back unsure on 15 of 20 (Opus) and 13 of 20 (Fable),
nearly every reply giving the reason "the box exists only at t, fewer than two usable frames" (rubric v1, R7). Labelling the rest that way would spend
the budget on unsure answers. The probe cost 0.79 USD, of which 0.34 USD is the one-time 1-hour cache write of the 12k-token prefix (worked examples),
which the pre-registered rule (probe mean x 1.15) charged to every item.

**Changes.**
1. **Views v2.** The three frames are the label rows t-0.8 s, t, t+0.8 s (the real captures hold teacher boxes on label rows only, every 0.8 s). At
   t +- 0.8 s the box is the nearest VRU box of the frozen set (any S0 state) within 2.0 m of the item's box in the world frame (KISS-ICP pose); no box
   within 2.0 m = "no teacher box" on that frame. Camera crops and the top-down map show the three boxes (legend: "dot and footprint at -0.8 s, t,
   +0.8 s"); the gray LiDAR context is the band of those three frames. One text block after the item's images (after the cached prefix, so the rubric,
   examples and system prompt are unchanged) says the clip spans 1.6 s and asks for D = displacement over 1.6 s x 1.25.
2. **Cost rule.** Per-item cost = the probe's mean per-item cost of both models without the cache-write term, x 1.15; plus one cache write per model,
   x 1.15, as a fixed cost. N_day = min(345, floor((13.0 - spent - fixed - cost(night items left)) / per-item cost)), the same seeded day order.
3. **Re-probe.** The same 20 probe items are labelled again with views v2 (0.8 USD expected); those answers are the v2 labels of the 20 items.
   The v1 probe answers are kept on disk and not used.

Everything else in part 3 (items, models, consensus, scoring, cells) is unchanged.
