# Explore N3: cost framing and a duty-cycle curve (EXPLORATORY)

> **EXPLORATORY. Advice, not a result of any protocol.** Explore lane, branch `explore/n3-duty-cycle` (from master `a58a8ce`), approved by Po-Lin on 2026-11-13 (via main) as direction N3 of `docs/explore/direction-review.md`. CPU only, from stored results only, development folds only (`fifth`, `central`, `ptbreeze`). The final folds (`edgewood`, `shadyside.west`) are not read. No protocol, config, claim or run changes.

## 1. Pre-registration (written 2026-11-13, before any policy score or curve was computed)

### 1.1 Question

The learned radar path (raw I/Q off the chip, then GRT) costs more than the on-chip path (CFAR points over a serial link). If the raw path is switched on only when the camera looks unreliable, **how much of its benefit is kept, at what share of frames on the raw path?**

### 1.2 What I had seen when writing this

**Seen.** The Track A per-row tables (`docs/v4-trackA-results.md`): C+R-GRT is ahead of C+R-CFAR in night, snow, smoke and mud, behind in rain, and near zero on clean for fifth and central (-0.095 m on ptbreeze). The real-capture means (`docs/v4-realworld-results.md`): day C+R-CFAR 0.657 against C+R-GRT 0.861 m, night 1.289 against 0.714 m. Explore A's summary (a learned selector recovers 49 % of the per-frame oracle gap but is a condition detector). C-lite's gate (mean GRT weight 1.000 on all 23 rows). The latency table of Amendment A. So the rough shape is predictable: a darkness trigger should work for night and should miss smoke.

**Not seen.** The image-brightness value of any frame, row or capture (I opened Explore A's cue table to read its keys and array shapes only). Any policy score, any curve, any oracle value at a fixed duty.

### 1.3 Inputs (existing files; nothing is recomputed from sensors)

| Input | File |
|---|---|
| Per-frame occupancy Chamfer (m) of C+R-GRT and C+R-CFAR, test rows, seed 0, at the formal `cd_min` threshold | `$IQ1M_DATA/scoreboard_v4/records/test/<fold>/s0/{sbev_grt,sbev_cfar}_CR__cdmin/`, column `chamfer_m` |
| Per-frame F@0.5 of the same columns (second metric) | the `__fmax` records, column `f05` |
| Image cues per frame and row | Explore A's cue table, `$IQ1M_DATA/explore/classical-learned/cue_table.npz`: `cam_bright` = mean grey level (0 to 255) of the image the network was fed; `cam_contrast` = its grey standard deviation |
| Real captures: the same two columns and cues | `data_s4/realworld_v4/scoreboard_v4/records/realworld/fifth/s0/`, `data_s4/realworld_v4/explore/classical-learned/realworld_cues.pkl`; windows and labels as `docs/designs/v4-realworld.md` section 11 (primary windows) |
| Host latency | `docs/v4-amend-progress.md` (A6000, batch 1, median) |
| C-lite | `data_s4/explore/classical-learned/clite/` and `clite_summary.json` (branch `explore/classical-learned`, `548490c`) |

Rows: clean and the 20 weather rows (night, rain, snow, smoke, mud at S1 to S4). The camera-absent and radar-absent rows are left out. Records and cues are joined on the stored row index and timestamp; a mismatch stops the script.

### 1.4 The policy (fixed now)

**Brightness trigger.** On each frame, use the raw path (C+R-GRT's output) if `cam_bright < tau`, otherwise the on-chip path (C+R-CFAR's output). One frame at a time, no memory, the current image only.

**The registered threshold `tau*`.** For a fold, `tau*` is the 1st percentile of `cam_bright` over the clean test frames of the other two development folds (so about 1 % of daylight frames trigger by mistake; the 1 % is ASSUMED). For the real captures, the 1st percentile over the clean test frames of all three folds. Sensitivities: the 0.1st and 5th percentiles. The threshold never sees a score, a degraded row or the fold it is used on. (Explore A's camera cues exist for the development test traces only, so "the other two folds" stands in for "training traces".)

**Second policy, descriptive.** "Camera unreliable" = `cam_bright < tau_b` or `cam_contrast < tau_c`, each the 1st percentile of its cue on the other folds' clean frames. No bar.

### 1.5 The duty-cycle curve (definition)

A **population** P is a set of (frame, row) pairs with weights. For a threshold `tau`:

- **duty** `d(tau)` = weighted share of P with `cam_bright < tau` (the share of frames on the raw path);
- **error** `y(tau)` = weighted mean, over P, of the per-frame Chamfer of the column the policy picks.

The curve is `(d(tau), y(tau))` for `tau` from below the darkest frame (d = 0, always on-chip) to above the brightest (d = 1, always raw). Drawn with it:

| Reference | Definition |
|---|---|
| Always on-chip, always raw | the end points `y_C`, `y_G` |
| Random duty cycling | the straight line between the end points: `y_rand(d) = (1 - d) y_C + d y_G` |
| Frame oracle | at duty d, the raw path goes to the d share of pairs with the largest per-frame Chamfer(CFAR) minus Chamfer(GRT) |
| Row oracle | whole rows go to the raw path in order of their mean gain per frame (the best a perfect condition detector can do) |

**Populations (fixed now), each per fold.**

| Name | Rows and weights | Role |
|---|---|---|
| **P-DN** (primary) | clean with weight 1 - p; night S1 to S4 with weight p / 4 each; **p = 0.25** (ASSUMED: a quarter of use time in the dark); sensitivities p = 0.10 and 0.50 | Carries the outcome |
| P-CAM | clean, night S1 to S4, smoke S1 to S4, equal row weights | Descriptive |
| P-ALL | clean and the 20 weather rows, equal row weights | Descriptive |

**Statistics at `tau*`.** Duty `d*`; error `y*`; **gain over random at equal duty** `G = y_rand(d*) - y*` (positive is good); **retained share** `R = (y_C - y*) / (y_C - y_G)`, stated only where `y_C - y_G` is positive with an interval excluding 0; **share of the frame oracle's gain** `G / (y_rand(d*) - y_oracle(d*))`. The same for F@0.5 with signs reversed.

**Intervals.** Paired 10 s block bootstrap per fold, 2,000 resamples, seed 0. Blocks are 10 s of a trace; one set of block weights is shared by both columns and all rows (the rows are the same frames under different simulated conditions). Fold mean: the mean of the three folds' draws, folds resampled independently (Track A's rule).

### 1.6 Outcome rule

| Check | Passes when |
|---|---|
| **K1, the cue on real captures** | `cam_bright` separates the frames of the real primary night windows from the primary day windows with AUC >= 0.90, **and** at `tau*` at least 90 % of the night frames and at most 10 % of the day frames trigger |
| **K2, the policy on P-DN, p = 0.25** | on every fold `G` has a 95 % interval above 0, **and** `R` has a point estimate >= 0.80 with a lower bound >= 0.50 |

- **PASS**: K1 and K2 both pass.
- **KILL**: K1 fails, or on any fold the interval of `G` on P-DN includes 0 (the trigger is no better than switching at random).
- **PARTIAL**: anything else. The text then says which part failed.

P-CAM, P-ALL, the second policy and F@0.5 are descriptive: no bar, reported whatever they show. **Expected before looking** (from 1.2): the brightness trigger does not fire on smoke, so on P-CAM it loses most of GRT's smoke advantage; on P-ALL it sends rain to the on-chip path (right) and snow and mud too (wrong); on ptbreeze `R` on P-DN is limited because C+R-GRT is also ahead on clean frames there.

### 1.7 Cost conversion (a model with fixed constants, not a measurement)

| Cost | On-chip path | Raw path | At duty d | Source |
|---|---:|---:|---|---|
| Host compute per frame | 29.8 ms (C+R-CFAR; CFAR runs on the radar chip, 0 host ms, ASSUMED) | 45.5 ms (C+R-GRT 30.6 + GRT 14.9) | 29.8 + 15.7 d ms | `docs/v4-amend-progress.md`; desktop A6000, not an embedded figure |
| Radar link bitrate | 0.92 Mbit/s (921,600 baud UART) | 126 Mbit/s (raw I/Q, GRT paper) | 0.92 + 125 d Mbit/s | `docs/explore/direction-review-notes/egocentric_low_power_radar.md` [lit] |

ASSUMED: the raw stream can be switched per frame with no start-up cost; both networks stay loaded. Our own Python CFAR takes 653 ms on one CPU core; that is our implementation, not the chip's cost, and it is shown only as a footnote. **No energy figure is given: none was measured.**

### 1.8 Also reported, descriptive

- **Switching.** At `tau*`: trigger changes per minute and the median run length on clean and night rows; duty and error with a hold rule (once triggered, the raw path stays on for 2 s; ASSUMED).
- **Real captures.** The policy at `tau*` on the primary day and night windows: duty and error per window against always-raw and always-on-chip. Two captures on different routes: an illustration.
- **C-lite (fifth).** C-lite reads both radars on every frame, so its duty is 1 by construction, and its gate does not turn the GRT stream down on any row. Its error on the same populations is placed at d = 1.

### 1.9 Limits known in advance

Occupancy Chamfer, not detection AP (no v5 fusion AP exists). Night is simulated by darkening the image, and the night radar is clean by construction, so on P-DN the trigger is tested on the cue the simulator itself changes; K1 is the only real-data check. The policy switches between two separately trained networks. One seed. The cost table is a model.

## 2. Results (2026-11-13; pre-registration commit `90545c3`)

**Outcome: PARTIAL.** K1 passes: on the real captures the brightness trigger picks the better column in every day and night frame. K2 fails on two of three folds: the trigger beats random duty cycling everywhere, but on fifth and ptbreeze it keeps less than 80 % of the raw path's advantage. No definition of section 1 was changed. `explore/n3_duty_cycle.py run` takes 15 s on CPU; every number below is in `$IQ1M_DATA/explore/n3-duty-cycle/report.json`.

![Duty-cycle curves](explore-n3-duty-cycle.png)

*Error against the share of frames on the raw path, per fold (rows) and population (columns). Blue: the brightness trigger as its threshold moves. Red dot: the registered threshold. Dashed: random duty cycling. Green: whole rows switched in the best order. Dotted: the per-frame oracle, which uses the scores and is not reachable.*

### 2.1 K1: the cue on the real captures (passes)

Threshold for the captures: 50.3 grey levels (the 1st percentile of clean brightness over the three folds; per fold it is 50.0 / 50.4 / 51.7).

| Condition | Frames / blocks | Brightness p5 / p50 / p95 | Triggered | Always on-chip (m) | Always raw (m) | Policy (m) [95 % CI] |
|---|---|---|---:|---:|---:|---|
| Day | 790 / 71 | 65 / 98 / 134 | 0.0 % | 0.657 | 0.861 | 0.657 [0.571, 0.754] |
| Night | 588 / 51 | 9 / 13 / 21 | 100.0 % | 1.289 | 0.714 | 0.714 [0.580, 0.859] |
| Dusk (descriptive) | 149 / 15 | 49 / 63 / 86 | 10.7 % | 1.672 | 1.214 | 1.680 [0.914, 2.568] |

AUC of night against day 1.000 (bar 0.90); 100 % of night frames and 0 % of day frames trigger (bars 90 % and 10 %). The policy equals the better fixed column in both conditions. **Dusk is missed:** only 11 % of its frames are dark enough, and there the raw path is 0.46 m better. That is one capture of 15 blocks, on a different route.

### 2.2 K2: the day and night population, p = 0.25 (fails on fifth and ptbreeze)

| Fold | Duty | Always on-chip | Always raw | Policy | Random at equal duty | Gain over random `G` [95 % CI] | Retained share `R` [95 % CI] | K2 |
|---|---:|---:|---:|---:|---:|---|---|---|
| fifth | 0.093 | 0.492 | 0.450 | 0.462 | 0.488 | +0.026 [+0.024, +0.029] | 0.71 [0.49, 1.75] | fails (R below 0.80) |
| central | 0.112 | 0.322 | 0.303 | 0.303 | 0.320 | +0.016 [+0.015, +0.018] | 0.97 [0.75, 1.43] | passes |
| ptbreeze | 0.130 | 0.843 | 0.702 | 0.800 | 0.824 | +0.024 [+0.017, +0.030] | 0.30 [0.23, 0.43] | fails |
| Mean of the folds | 0.111 | 0.552 | 0.485 | 0.522 | 0.544 | +0.022 [+0.020, +0.024] | | |

Chamfer in metres. `G` is above 0 on every fold, so this is not a KILL.

**Why R falls short.** The trigger fires by row as follows (share of frames, fifth / central / ptbreeze):

| Row | Median brightness (fifth) | Triggered | C+R-GRT minus C+R-CFAR, Track A (m) |
|---|---:|---|---|
| clean | 97 | 0.000 / 0.012 / 0.024 | -0.001 / +0.004 / -0.095 |
| night S1 | 97 | 0.001 / 0.015 / 0.025 | -0.022 / -0.002 / -0.136 |
| night S2 | 97 | 0.001 / 0.015 / 0.028 | -0.071 / -0.028 / -0.241 |
| night S3 | 51 | 0.475 / 0.615 / 0.741 | -0.200 / -0.097 / -0.346 |
| night S4 | 27 | 1.000 / 1.000 / 1.000 | -0.375 / -0.224 / -0.393 |

- The simulator's night S1 and S2 do not lower the mean grey level at all, so a brightness trigger cannot see them, and S3 sits on the threshold (it switches 4 to 6 times a minute there).
- On ptbreeze C+R-GRT is ahead on clean daylight frames too. No camera cue can recover that part; it caps `R` near one half, as expected in 1.6.

**Sensitivities** (`R`, fifth / central / ptbreeze). Threshold at the 0.1st percentile: 0.67 / 0.95 / 0.28; at the 5th: 0.75 / 1.03 / 0.38. Night share p = 0.50: 0.72 / 0.87 / 0.46; p = 0.10: the raw path's advantage has an interval including 0 on fifth and central, so `R` is not stated there; ptbreeze 0.14. A 2 s hold changes duty by at most 0.013 and `R` by at most 0.03. The reading does not move.

**F@0.5** agrees in sign: `G` +0.012 / +0.009 / +0.013 (all intervals above 0), `R` 0.44 / 0.47 / 0.34.

### 2.3 What that duty would cost (model of 1.7, not a measurement)

| | Always on-chip | Policy, mean duty 0.111 | Always raw |
|---|---:|---:|---:|
| Host compute per frame (A6000) | 29.8 ms | 31.5 ms | 45.5 ms |
| Radar link | 0.92 Mbit/s | 14.8 Mbit/s | 126 Mbit/s |

The saving is in the link, not the compute: the two fusion networks cost the same, and GRT adds only 14.9 ms on a desktop GPU. No energy figure exists.

### 2.4 Descriptive: populations with smoke and with radar weather

Fold order fifth / central / ptbreeze; Chamfer.

| Population | Policy | Duty | `G` | `R` |
|---|---|---|---|---|
| P-CAM (clean, night, smoke) | brightness | 0.16 / 0.18 / 0.20 | **-0.007 / -0.009 / -0.093** (all intervals below 0) | 0.14 / 0.15 / 0.09 |
| P-CAM | brightness or low contrast | 0.58 / 0.58 / 0.66 | +0.128 / +0.080 / +0.226 | 0.93 / 0.94 / 0.93 |
| P-ALL (clean and 20 weather rows) | brightness | 0.07 / 0.08 / 0.09 | +0.015 / +0.021 / +0.016 | 0.21 / n/a / 0.17 |
| P-ALL | brightness or low contrast | 0.38 / 0.39 / 0.53 | +0.040 / **-0.061** / +0.054 | 0.75 / n/a / 0.82 |

- **Smoke makes the image brighter** (median grey level 127 to 186 on fifth against 97 clean), so the brightness trigger never fires there and is worse than random on P-CAM: it spends its duty on night, where the raw path's gain is smaller than in smoke. Adding the contrast cue recovers 93 % of the advantage at about 60 % duty.
- **A camera cue cannot tell smoke from rain.** Low contrast also fires on rain, snow and mud. On central the raw path is worse than the on-chip path over all rows (0.726 against 0.639 m, driven by rain and mud), so the two-cue trigger does worse than random there. Whether the raw path helps under radar weather is a radar-side question, and Explore A found that learned radar-side selectors key on the simulator.
- **How much room is left.** At the registered duty the per-frame oracle reaches 0.415 / 0.282 / 0.633 m on P-DN, better than always-raw (0.450 / 0.303 / 0.702) with a tenth of the frames. The brightness trigger captures 36 / 43 / 13 % of that gain. The oracle reads the scores; it is a ceiling, not a method.
- **C-lite (fifth, duty 1 by construction):** 0.455 m on P-DN (always raw 0.450, policy 0.462), 0.650 on P-CAM (always raw 0.542), 0.862 on P-ALL (always raw 0.960, on-chip 1.068). Its gate keeps the GRT stream at 1.000 on every row, so it gives no signal for switching the raw path off.

### 2.5 What this supports, and what it does not

- **Supported:** a darkness trigger with one fixed number separates the real day and night captures perfectly and picks the better radar path in both; in simulation it beats random duty cycling on every fold; at about 11 % duty the modelled link rate is 15 instead of 126 Mbit/s.
- **Not supported:** "most of the benefit at a fraction of the duty" as a general statement. It holds on central only. Mild night rows and the real dusk capture are invisible to mean brightness; smoke needs a second cue; radar weather and the daylight advantage on the bike fold are outside what any camera cue can see.
- **For the paper (my reading):** this is a framing paragraph and one figure for the discussion, with the limits above stated, not a contribution. The two real captures are the strongest part and they are two captures.

**Options for Po-Lin (nothing here is decided or changed).** (a) Use it as the discussion framing of the consolidated paper, with this figure. (b) Close it here. (c) A follow-up that would change the picture needs new data, not more analysis: a dusk-to-night capture on one route (the threshold's weak spot), which is Outreach and rig time, not Explore.

**Limits.** Occupancy Chamfer, not detection AP. Night is simulated by the same image change the cue reads, so K2 is partly circular; K1 is the only real check and has two conditions on different routes. The threshold comes from the other folds' test frames, not from training traces. `R` has a wide interval where the advantage is small (fifth). The oracle selection is fixed on the full sample. One seed. The interval of the fold mean was formed for `G` only.
