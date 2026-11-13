# Radome capture: validation protocol (pre-registered)

Status: **Dropped 2026-11-08, not run** (Po-Lin; no radome capture will be made, so nothing below is executed and the weather model stays unvalidated by capture). Originally: written 2026-11-07 on `eng/radar-v32` (radar degradation protocol v3.2, `docs/experiments.md`), from §3(c) of the Research audit "Radar degradation audit vs sources" (Notion, https://app.notion.com/p/410503add8a68184a247f6ad89c38ad9). Po-Lin's decision of 2026-11-07: commit this before the capture. It must be on `master` before the Tianshu capture (before 11/20). The capture log names the commit of this file it followed.

## Principle: validation, not tuning

The capture **validates** the radar weather model (`augment/radar_degrade.py`, `configs/degradation.yaml`). It does not calibrate it.

- **Never edited from the capture:** any weather parameter: `rate_mm_h`, `eta_a`, `eta_b`, `k`, `alpha`, `cover_two_way_db`, `phase_error_deg`, `gamma_db_km`, for every condition and level. A disagreement is reported as a validation residual, in dB, next to the simulated level.
- **May be fixed once, by the rule declared below:** system terms only, the radar constant (`L_sys`, "Radar constant") and the noise-estimator definition ("Noise estimator check"). A fix is a new protocol version with its own `docs/experiments.md` entry and before / after rows, and needs Po-Lin's OK.
- Measurements, estimators, placement rule and tolerances are fixed here, before any capture frame is seen. A change after the first capture frame goes into "Deviations" at the end of this file, dated, with the reason; the text above it is not edited.

## Setup

- **Radar:** Po-Lin's red-rover AWR1843BOOST (rule 10: never AWR1843AOP / Tartan\* data), with the I/Q-1M chirp: 77 GHz start, 33.506 MHz/µs, 256 complex samples at 5 Msps, 64 loops × 3 TX × 4 RX. Same raw format as I/Q-1M, so `xwr.rsp.generic.iq_from_iiqq` reads it.
- **Rig:** static, radar about 1 m above the ground, tripod position marked.
- **Radome:** the 5 mm cover in front of the board, at a spacing measured and recorded (mm), material and thickness recorded. I/Q-1M was recorded without it, so it is an offset (measurement v), never a weather term.
- **Target:** a trihedral corner reflector of known edge a (for example 10 cm: σ = 4π a⁴ / (3 λ²) ≈ 14.5 dBsm at λ = 3.85 mm), on boresight at 2, 5 and 10 m (tape-measured to ± 2 cm). For each placement, one "empty" recording with the reflector removed.
- **Views:** (1) reflector placements; (2) one static-scene view; (3) one view towards open sky or absorber, for the noise floor.
- **Logged per recording:** time, air temperature, humidity, time since water or mud was applied, a photo of the radome, the applied mass (g, scale ± 0.1 g) and the wetted area (cm²).

## Conditions

Each condition: ≥ 30 s (about 600 frames), 3 repeats, order randomised within the constraint that mud dries in time order (wet → 5 min → 10 min after one application; a repeat is a new application).

| Condition | How | Compared with simulated |
|---|---|---|
| bare | no radome | — (reference for v) |
| dry | radome, dry | reference for every other row |
| spray | droplets from a spray bottle, no continuous film | rain cover, low levels |
| film | continuous water film; mass m over area A → equivalent thickness d = m / (ρ_w A) | rain cover levels (equivalent film 0.01–0.12 mm for 0.5–8 dB) |
| mud wet / 5 min / 10 min | Kang et al. 2025 recipe: 3 g Arizona-type dust + 1.5 mL water per plate area, about 2 mm | mud S3 / S2 / S1 |
| real rain (only if it happens) | rain gauge or disdrometer logged at the same time | rain clutter at the gauge rate |

## Measurements and estimators

All spectra: range FFT over the 256 samples, Doppler FFT over the 64 chirps, both unwindowed (as `augment/radar_degrade.py`). Virtual channels = 3 TX × 4 RX = 12. Frames are correlated in time, so every CI is a 95 % bootstrap over 1 s blocks of frames.

- **(i) Two-way loss ΔP.** Reflector cell: k_cr = the range bin with the largest Doppler-bin-0 power within ± 0.3 m of the tape-measured range, found once on the dry recording and kept for every condition at that placement. Reflector power P = mean over the 12 channels of Σ_{k = k_cr−1}^{k_cr+1} |Y[k, 0]|² / 64², minus the same quantity on the "empty" recording. ΔP = 10 log₁₀(P_dry / P_cond), median over frames, with CI. A placement whose empty power is within 20 dB of P_dry is flagged and left out of ΔP.
- **(ii) Thermal floor rise Δfloor.** `thermal_noise_floor` of `augment/radar_degrade.py` (v3.2: 25th percentile of |Y|²/64 over range bins 100–230, ÷ −ln 0.75), on the open-sky / absorber view: Δfloor = 10 log₁₀(N_cond / N_dry), median over frames.
- **(iii) Near-range floor rise.** The same estimator per range bin, for bins 4–34 (0.35–3 m); rise against dry, median over frames, reported per bin and as the medians over 0.35–1 m and 1–3 m. Also the change of the Doppler-bin-0 power in bins 0–3 (TX leakage and film reflection), reported, not compared with the model (the model does not cover the near field).
- **(iv) Phase change.** At the reflector cell (k_cr, Doppler 0), the phase of each channel relative to channel 0, minus the same on dry, wrapped to (−180°, 180°]; σ_φ = the standard deviation over the 12 channels, median over frames. Compared with `phase_error_deg` (σ of the simulated per-channel error).
- **(v) Radome insertion loss v.** ΔP of dry against bare. Reported as an offset; it enters nothing.

## Noise estimator check

On the open-sky / absorber view, dry: the 10th, 25th and 50th percentile versions of the estimator (each ÷ −ln(1 − q)) must agree within 1 dB if the cells are noise. If they do not, it is reported, and any change to the estimator is a new protocol version (Principle).

## Radar constant

On bare, at each reflector range r: measured SNR = P / N (P from (i), N from (ii) on the same recording, both per chirp and per range bin), against the code's radar equation SNR = Pt G² λ² σ / ((4π)³ r⁴ k T B F) with `configs/degradation.yaml` `radar.system` (Pt 12 dBm, G 10.5 dBi, NF 15 dB, B 19 531 Hz). L_sys = predicted − measured (dB), median over ranges and frames, with CI.

**Rule, declared now:** if |L_sys| ≤ 3 dB, nothing changes. If |L_sys| > 3 dB, main proposes to Po-Lin one system term `radar.system.loss_db = L_sys` (a single change, applied to the clutter scale only, new protocol version, before / after rows). η, the cover losses and the phase errors stay as they are either way.

## Placement rule

- **Cover conditions.** Each real condition goes to the simulated level of its own condition (film and spray → rain; mud → mud) whose `cover_two_way_db` is nearest to its measured ΔP, with the residual in dB (for example "film ≈ rain S3, residual +1.5 dB"). ΔP outside 0–60 dB is reported as out of range. The film thickness d gives a second, independent check: the ΔP expected from d at 28.4 dB/mm one way (Ehrnsperger et al. 2019) against the measured ΔP.
- **Phase.** σ_φ against the matched level's `phase_error_deg`, residual in degrees.
- **Real rain.** The measured near-range floor rise (iii) against the model's max(0, CNR(r)) at the gauge rain rate, after L_sys. **Pass** if the median residual over 1–5 m is within ± 3 dB; otherwise **fail**. A pass validates η × the radar constant. A fail is reported, not tuned away.

## Outputs

- One table per capture: condition, repeats, ΔP [CI], Δfloor, near-range rise, σ_φ, placed level and residual; v; L_sys; the noise-estimator check; the rain pass / fail if it rained.
- `docs/experiments.md` entry, a Notion **Real-world Captures** row and (main only) an Experiments Log row. In the paper: validation residuals next to the simulated levels, never a refit.
- Raw data under `data/iq1m/realworld/<name>` (`realworld/ingest.py` checks the format against I/Q-1M). The analysis script (`realworld/radome_check.py`, not written yet) implements exactly the estimators above and imports `thermal_noise_floor` from `augment/radar_degrade.py`; it is capstone code, never copied into the CP repo (rule 5).

## Deviations

None yet.
