# SAR coherence probe: does radar phase stay coherent across frames on I/Q-1M indoor?

Explore lane, branch `explore/sar-coherence`, 2026-12-16. **EXPLORATORY.** It uses two I/Q-1M indoor traces only, about 640 radar frames in all (about 0.5 GB read, never a whole trace copied). It ran on CPU only, about 3.3 h wall at nice 19 with 8 threads, with no GPU and no API. Final folds, Tartan and AOP data were never opened. Nothing formal was written. This is the M4 gate of the 11/06 direction list (Ray's SAR suggestion; `research_sar_ml.md` §4, §6). Kill criterion, set before the run: **FAIL if |γ| < 0.3 at a 250 ms lag** after ego-motion compensation.

## Verdict

**FAIL, with and without autofocus.**

- With pose compensation alone, the median |γ| at 250 ms is **0.13 (IQR 0.07 to 0.21)**. The sample is 232 static scatterers in 20 windows of 31 frames each, on two traces.
- With autofocus, the best variant reaches **0.15 (0.07 to 0.23)**. That is PGA common phase, leave-one-out. Per-frame 3-DoF position autofocus gives 0.14 (0.07 to 0.23).
- Both numbers sit at the no-coherence floor of this estimator: synthetic targets with random phase each frame give 0.17. Even one frame apart (50 ms) the median is only 0.36.
- The radar itself is not the cause. The rig-fixed TX→RX coupling peak keeps |γ| = 1.00 across 500 ms. A frame focused on its own data keeps 0.90 or more across its 49 ms.
- The cause is that the poses do not predict the target phase to a fraction of λ/4 ≈ 0.95 mm. A synthetic pose random walk of only 0.25 mm per frame per axis already drops |γ| at 250 ms to 0.24.

What this means for the plan:
- SAR becomes related work plus one discussion paragraph: multi-frame coherent processing on I/Q-1M is blocked by pose accuracy, not by the radar.
- The SAR-lite C+R channel is not unlocked.

![coherence vs lag](sar-coherence-assets/coherence_vs_lag.png)

*Left: median |γ| (IQR band) vs lag for pose compensation alone. Lags below 50 ms are chirp to chirp within a frame; lags of 50 ms and more are frame to frame. Right: autofocus variants and the two references (rig-fixed coupling; a frame focused on itself). Gray: the estimator's no-coherence floor from synthetic decoherent targets. Diamond: the kill line.*

## 1. Question and data

**Question.** After ego-motion compensation with the I/Q-1M poses, how fast does the phase of a static scatterer lose coherence from frame to frame? Is enough left at 250 ms (5 frames, about 25 cm of travel at 1 m/s) for multi-frame SAR-style processing?

**Traces.** Indoor only, both with constant walking (about 1.0 m/s):

| trace | frames | geometry | pose mask | calibration window (start frame, 11 frames) | evaluation windows (start frames, 31 frames each) |
|---|---|---|---|---|---|
| `indoor/gates/gates.3.lat` | 2,825 | lateral walk (broadside, the SAR geometry) | [17, 2800] | 77 | 277, 547, 817, 1087, 1357, 1628, 1898, 2168, 2438, 2709 |
| `indoor/baker/baker.1.fwd` | 9,945 | forward walk | [19, 9921] | 79 | 279, 1340, 2401, 3462, 4523, 5585, 6646, 7707, 8768, 9830 |

**Radar.** AWR1843Boost, TDM-MIMO 3 TX × 4 RX. The settings come from each trace's `config.yaml` (radar section), which is identical on the two traces:
- 77 GHz start, slope 67.012 MHz/µs, 5 Msps complex, 256 samples.
- 64 loops of 3 TX chirps; 259 µs per chirp, 777 µs per loop; 50 ms frame period.
- Centre of the ADC window: f_c = 79.09 GHz, so λ = 3.790 mm and range resolution 4.37 cm.

**Timestamps.**
- Host frame timestamps regressed onto the 50 ms period leave residuals of 0.14 / 0.16 ms rms (p99 0.50 / 0.60 ms).
- Period 0.0500007 / 0.0500008 s; no dropped frames (largest gap 50.9 / 51.4 ms).

**Stationary segments.** None. Both rigs move from the first valid pose. The rig-fixed coupling peak (range < 0.15 m) stands in as the radar's own phase-stability reference.

## 2. Method

Code: `explore/sar_coherence/core.py` (data-free math) and `run.py` (I/O, calibration, windows, report).

1. **Per-chirp matched filter.** Range FFT per chirp (Hann, 8× zero-pad). For a candidate point p, each chirp's response is the range spectrum sampled at the bistatic delay τ = (|p − P_tx| + |p − P_rx|) / c. It is multiplied by exp(−j 2π f_c τ), which removes the carrier phase 4π Δr / λ.
2. **Element positions per chirp.** The chirp time is the frame timestamp + δ + loop · 777 µs + TX · 259 µs + the ADC mid-point. TX chirp order follows the TX index (TDM).
   - Pose is interpolated to each chirp time: a cubic spline of `_radar/pose.npz` position and a rotation spline of its orientation.
   - Element positions follow from pose + R · (lever arm + virtual array offset). The array is the xwr AWR1843Boost layout: TX0 / TX2 in the azimuth row, TX1 raised by λ/2.
3. **Scatterers.** Up to 12 per window. They are range-Doppler peaks on the first frame, more than 30 dB over the median, one per range neighbourhood, between 0.8 and 9.5 m, excluding rig-fixed returns.
   - Each scatterer's 3D position is found by a hemisphere grid search on frame 0.
   - It is then refined by a coarse-to-fine aperture-growth fit (1 → 3 → 5 → 11 → 31 frames; grid + Nelder–Mead on the focus J(p) = Σ_channels |Σ_frames,chirps y|²).
   - The 12 channels are combined incoherently, so per-channel phase offsets cancel.
4. **Coherence.** For each scatterer, z_f is the per-frame coherent sum over chirps per channel. The coherence at lag L is |Σ z_f z*_{f+L}| / Σ |z_f||z_{f+L}|, pooled over frame pairs and channels. The table reports the median and IQR over scatterers.
   - Within a frame, the same statistic between chirps at loop lags 1, 4, 16, 32 and 63 (0.8 to 49 ms).
5. **Calibration** (on a separate 11-frame window per trace, objective: mean coherent-gain fraction J / E):
   - carrier sign and array-axis signs;
   - time offset δ between frame timestamp and pose time;
   - lever arm radar ← pose origin.
6. **Variants.**
   - main (smoothed pose, regressed timestamps, calibrated);
   - raw host timestamps;
   - raw 10 Hz SLAM trajectory (`_slam/trajectory.csv`) instead of `pose.npz`;
   - uncalibrated (δ = 0, lever 0);
   - no motion compensation (static pose);
   - two autofocus variants, both leave-one-out so a scatterer never corrects itself. **PGA common phase**: one phase per frame from the other scatterers. **3-DoF position autofocus**: a per-frame position correction from weighted ridge least squares on the other scatterers' wrapped lag-1 phase steps.
   - an extrapolation estimator: fit on frames 0 to 10, then test frame 10 against 10 + L.
7. **Synthetic controls.** The real geometry and pose of a window, with 6 synthetic point targets at 20 dB SNR, and the same pipeline:
   - ideal;
   - decoherent (random phase each frame: the estimator floor);
   - pose random walk of 0.1 / 0.25 / 0.5 / 1.0 mm per frame per axis.

## 3. Numbers

Median [IQR] over scatterers. Lag 50 ms = 1 frame.

| Curve | n scatterers | 50 ms | 250 ms | 500 ms |
|---|---|---|---|---|
| **Poses (smoothed, regressed ts, calibrated)** | 232 | 0.36 [0.21, 0.58] | **0.13 [0.07, 0.21]** | 0.11 [0.05, 0.22] |
| Raw host timestamps | 232 | 0.38 [0.26, 0.53] | 0.13 [0.07, 0.24] | 0.09 [0.05, 0.18] |
| Raw SLAM 10 Hz poses | 232 | 0.36 [0.25, 0.48] | 0.13 [0.07, 0.22] | 0.09 [0.04, 0.19] |
| No lever / time-offset calibration | 232 | 0.32 [0.19, 0.45] | 0.12 [0.07, 0.19] | 0.08 [0.04, 0.17] |
| No motion compensation | 232 | 0.28 [0.16, 0.41] | 0.08 [0.05, 0.14] | 0.07 [0.04, 0.13] |
| **+ autofocus: PGA common phase (leave-one-out)** | 232 | 0.43 [0.29, 0.60] | **0.15 [0.07, 0.23]** | 0.13 [0.06, 0.21] |
| + autofocus: per-frame 3-DoF position (leave-one-out) | 232 | 0.37 [0.25, 0.58] | 0.14 [0.07, 0.23] | 0.12 [0.05, 0.21] |
| Poses, gates.3.lat only | 116 | 0.36 [0.22, 0.57] | 0.17 [0.09, 0.28] | 0.15 [0.08, 0.27] |
| + 3-DoF autofocus, gates.3.lat only | 116 | 0.37 [0.26, 0.59] | 0.16 [0.10, 0.28] | 0.15 [0.07, 0.26] |
| Poses, baker.1.fwd only | 116 | 0.37 [0.20, 0.59] | 0.10 [0.05, 0.17] | 0.09 [0.04, 0.17] |
| + 3-DoF autofocus, baker.1.fwd only | 116 | 0.37 [0.24, 0.58] | 0.11 [0.06, 0.19] | 0.09 [0.04, 0.17] |
| Rig-fixed TX-RX coupling, no compensation (n = windows) | 20 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| Extrapolation: fit on first 0.55 s, predict ahead (pooled; 95 % CI over windows) | 232 | 0.09 [0.03, 0.18] | 0.11 [0.04, 0.22] | 0.04 [0.01, 0.15] |
| Synthetic, ideal (median of 6 targets) | 6 | 1.00 | 1.00 | 1.00 |
| Synthetic, decoherent = estimator floor | 6 | 0.18 | 0.17 | 0.24 |
| Synthetic, pose walk 0.1 mm / frame / axis | 6 | 0.93 | 0.84 | 0.77 |
| Synthetic, pose walk 0.25 mm / frame / axis | 6 | 0.66 | 0.24 | 0.29 |
| Synthetic, pose walk 0.5 mm / frame / axis | 6 | 0.27 | 0.21 | 0.14 |
| Synthetic, pose walk 1.0 mm / frame / axis | 6 | 0.22 | 0.23 | 0.30 |

Within a frame (chirp-to-chirp loop lags):

| Within-frame lag | 0.8 ms | 3.1 ms | 12.4 ms | 24.9 ms | 49.0 ms |
|---|---|---|---|---|---|
| Poses (31-frame window fit) | 0.94 [0.78, 0.97] | 0.71 [0.51, 0.82] | 0.27 [0.14, 0.40] | 0.19 [0.12, 0.31] | 0.19 [0.12, 0.28] |
| Frame focused on itself (upper reference) | 0.99 [0.95, 1.00] | 0.96 [0.89, 0.99] | 0.91 [0.80, 0.96] | 0.90 [0.75, 0.95] | 0.93 [0.79, 0.97] |
| Rig-fixed coupling | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |

Coherent-gain fraction J / E: the median over scatterers is 0.88 for one frame focused on itself, but only 0.02 over a 31-frame window.

**Calibration found** (per trace, on its calibration window):

| | carrier | s_az, s_el | δ (frame ts → pose time) | lever (x fwd, y left, z up) | J / E before → after |
|---|---|---|---|---|---|
| gates.3.lat | +1 | +1, +1 | +28 ms | (0.15, −0.08, 0.00) m | 0.073 → 0.179 |
| baker.1.fwd | +1 | −1, −1 | +34 ms | (0.20, +0.10, 0.00) m | 0.076 → 0.187 |

- Carrier sign +1 is clear on both traces: −1 drops J / E to 0.03 and 0.00.
- The array-axis signs are a coin toss (0.076 vs 0.077): incoherent channel combination makes them nearly irrelevant.
- δ agrees across traces at about 30 ms. That could be the frame timestamp being taken near the end of the 50 ms frame, or pose latency; it is not verified.
- The lever arm is poorly determined, and baker's x lever sits on the search bound (0.20 m).
- Calibration roughly doubles J / E, but it moves |γ| at 250 ms only from 0.12 to 0.13.

## 4. Reading the result

1. **The radar is phase-stable.**
   - The rig-fixed coupling peak needs no pose and holds |γ| = 1.00 across 500 ms on every window.
   - So there are no LO jumps, radar restarts or chirp-to-chirp phase noise at a level that matters.
2. **The scatterers are coherent over one frame.**
   - Fitting each frame on its own data keeps chirp-to-chirp |γ| ≥ 0.90 across the frame's 49 ms.
   - So the static returns behave like stable point targets over 50 ms.
3. **The poses are the bottleneck.**
   - Under the 31-frame window fit, chirp-to-chirp coherence already falls to 0.27 at 12 ms. Phase drift that fast means the predicted range rate is off by a few cm/s.
   - Frame to frame, every compensation variant ends at the estimator floor by 250 ms. That holds for smoothed or raw SLAM poses, regressed or raw timestamps, and calibrated or not.
   - The synthetic sweep puts the effective pose error at **≥ 0.25 to 0.5 mm per frame per axis** as a random walk. The poses are good to centimetres (the spline vs linear SLAM difference is 1 to 9 mm), which is about an order of magnitude too coarse for 79 GHz.
   - Timestamps are not the limit: regressing out the 0.14 ms host jitter changes nothing.
4. **Autofocus does not rescue it.**
   - Both leave-one-out autofocus variants add 0.01 to 0.07 at short lags and nothing past 150 ms.
   - With ≤ 12 scatterers, specular walls and a 3 × 4 array, there are not enough independent, point-like references to estimate a per-frame 3-DoF error to a fraction of a millimetre.
5. **Trace geometry.**
   - The lateral walk (gates.3.lat, the SAR-friendly geometry) is slightly better at 250 ms (0.17) than the forward walk (0.10).
   - Both are below the kill line, and gates is at the floor.

## 5. Caveats and unverified assumptions

- **No millimetre ground truth.** The failure can come from pose error or from the point-target model being wrong. Walls are specular and extended, and a person may cross the beam. The two cannot be separated here. The self-focus reference shows the targets are point-like *within* a frame; whether they stay so over 25 cm of travel is not tested.
- **`pose.npz` `smoothing=500`** is read as spline smoothing of the Cartographer trajectory, because its positions differ from linear interpolation of `_slam/trajectory.csv` by 1 to 9 mm (std). This is not documented by the dataset; ASSUMED.
- **Chirp timing.** The model assumes that the frame timestamp is the host time of the frame's first packet, that the TX order is the TX axis index, and that each chirp's phase centre is the ADC mid-point. The calibrated δ ≈ 30 ms absorbs a constant offset but not a drift.
- **Lever arm and δ** are fitted from data on short windows, and baker's lever x is on the search bound. A wrong lever matters mostly under rotation. The uncalibrated variant (lever 0, δ 0) changes |γ| at 250 ms by only 0.01, so the verdict does not depend on it.
- **Scatterer selection** uses the window's first frame only. Movers that are static on frame 0 would lower the numbers. With 232 scatterers over 20 windows, a few movers cannot shift the median by 0.17.
- **Estimator floor.** Pooled |γ| over 21 to 30 frame pairs is biased upward: the decoherent synthetic median is 0.13 to 0.24 across lags. Numbers in that band mean "no detectable coherence", not "13 % coherence".
- **Radar restarts.** No timestamp gap over 51.4 ms in either trace, so no restart inside the used ranges.
- **Two traces, indoor only.** Outdoor traces are faster, with larger range rates and longer ranges, and are not expected to do better with the same pose source. Not tested.

## 6. What a PASS would have unlocked, and what could still change the verdict

- A PASS would have allowed a SAR-lite C+R channel: coherent multi-frame focusing of the I/Q onto the BEV grid, as an extra radar input to fusion. That is now off the plan.
- Things that could still change the verdict. None was run; each needs Po-Lin's OK.
  - **IMU fusion.** I/Q-1M has a 100 Hz IMU (acc, angular velocity, Euler angles). A VIO-grade pose at sub-millimetre per-frame accuracy is unlikely from a consumer IMU, but it is the cheapest next probe.
  - **Refit after autofocus.** Iterate scatterer position ↔ per-frame correction, a full SAR autofocus loop. More CPU, same data.
  - **External data with mm ground truth.** For example ColoRadar with Vicon, to tell pose error from target-model error. Needs Po-Lin's OK (no external data without it).

## 7. Reproduce

All outputs go to `$IQ1M_DATA/explore/sar_coherence/` (logs, per-trace JSON, `synth.json`, `table.md`, figure); the figure and table are copied to `docs/explore/sar-coherence-assets/`. Each `trace` run resumes: calibration and windows whose JSON exists are skipped.

```bash
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=/home/nas/Personal/Andy/envs/grt/bin/python
nice -n 19 $PY explore/sar_coherence/run.py synth                                    # ~4 min
nice -n 19 $PY explore/sar_coherence/run.py trace --trace indoor/gates/gates.3.lat   # ~1.6 h
nice -n 19 $PY explore/sar_coherence/run.py trace --trace indoor/baker/baker.1.fwd   # ~1.6 h
nice -n 19 $PY explore/sar_coherence/run.py report --copy-table
```

Tests: `tests/test_sar_coherence.py`. It covers radar constants, a synthetic point target found to < 1 mm with |γ| > 0.99, the decoherent control, position autofocus removing a common pose walk, IIQQ decoding vs xwr, and that only indoor traces are accepted.
