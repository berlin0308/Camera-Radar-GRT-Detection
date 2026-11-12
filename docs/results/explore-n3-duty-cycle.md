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

## 2. Results

(empty at the time of the pre-registration commit)
