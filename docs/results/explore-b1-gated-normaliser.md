# Explore B1: gated noise-floor normaliser inside C+R-GRT (EXPLORATORY)

**EXPLORATORY, not a claim.** Development folds only (fifth, shadyside.central, ptbreeze), simulated weather (radar protocol v3.2, ASSUMED radome film), seed 0, no training, 0.60 GPU-h (ledger line `explore`, stop 4.5; GPU 1). Final folds and Tartan/AOP never read. Specification (committed before any normalised map or score): `docs/designs/explore-classical-learned.md` section 9. Branch `explore/classical-learned`. Code: `explore/gate/b1_*.py`.

## 0. Summary

- **Pre-registered kill condition is met:** the gain at rain S3 does not reproduce on all three folds. B1 minus C+R-GRT at rain S3 (Chamfer m, 95% CI): fifth -0.116 [-0.202, -0.039], central **+0.046 [+0.028, +0.064] (worse)**, ptbreeze -1.377 [-1.528, -1.236]. The other half of the condition is not met: the clean cost is +0.0006 m (mean over the folds, CI [+0.0001, +0.0012]; limit 0.02 m).
- **Where it helps and where it does not.** The gate (threshold 8.47 dB, set from clean validation frames) switches the normaliser on for 100% of rain S2 and S3 frames, 95% of S4 and 59% of S1, and for 0-2% of every other row (false-gate rate on clean 0.9%). Inside Simple-BEV the repair is large where C+R-GRT is badly broken by rain (ptbreeze rain S3 -1.377 m), small on fifth (-0.12 at S3, -0.35 at S4) and negative on central at S1-S3 (+0.04 to +0.07 m; central's C+R-GRT loses little in rain, so the normaliser's distortion costs more than it repairs). Mean over the folds, B1 minus C+R-GRT: rain S1 -0.047, S2 -0.330, S3 -0.482, S4 -0.653 m.
- **Against C+R-CFAR** (mean over the folds, B1 minus C+R-CFAR; negative = B1 ahead): rain S1 +0.050, S2 +0.002, S3 -0.077, S4 -0.127 m. So B1 brings C+R-GRT roughly level with C+R-CFAR in rain on average (ahead at S3-S4, behind at S1), but by fold: ahead only on ptbreeze; on central still 0.09 m behind at S3.
- **mCE against C+R-CFAR** (C+R-GRT -> B1): fifth 0.872 -> 0.844, central 1.010 -> 1.021, ptbreeze 0.904 -> 0.776. **The worst row does not change** (mud S3 / S4: B1 never gates on mud, so mud is untouched; C+R-GRT stays 1.06 / 1.58 m behind C+R-CFAR on mud S3 / S4).
- **Real-world** (primary windows, descriptive): the gate is off on day 0.6%, dusk 0.0%, night 0.9% of the frames; B1 minus C+R-GRT: day +0.003 m, dusk +0.000 m, night +0.003 m. No rain in the captures, so this tests only that the gate does not fire on real data.
- **Extra, post-hoc (section 7):** A's cue selector already routes rain frames to C+R-CFAR, so B1 and A's selector are substitutes: with B1 as the GRT arm the selector's mean Chamfer is 1.002 (20 weather rows) either way. B1 improves C+R-GRT alone (1.172 -> 1.097 on the weather rows) but not the combination.

## 1. What was run

Exactly the specification of design section 9. Per radar frame the gate cue `g_near` (mean over range bins 8-63 of the per-bin noise-floor excess in dB over the frozen reference `ref.npz`, sha256 `f46769b0...3885b43`) is computed from the (degraded) I/Q; if `g_near > tau` the GRT map is replaced by GRT's map on the per-bin-normalised I/Q (the `bin` form of the 11/8-11/10 Explore, frozen reference, same on all folds), else the stored Track A map is kept. `tau` = 8.466 dB = the 99th percentile of `g_near` over the 141 clean validation frames of the reference set (recomputed; the median floor profile reproduces `ref.npz` to 0e+00; clean validation percentiles 0 / 50 / 90 / 99 / 100: -3.2 / 0.4 / 2.3 / 8.5 / 10.2 dB). The Track A C+R-GRT networks (seed 0, one per fold, unchanged weights, operating point `cd_min` of each fold) were forwarded on the gated frames only, with `--code-root MSCV-Capstone-trackA-code` (98b19dc, the code-hash guard passes); every ungated frame keeps its stored Track A record, so B1 differs from C+R-GRT only on gated frames. 37,876 gated frames were forwarded in all (22% of the frames of the 17 radar variants on the three folds; 97% of them in rain).

**Pipeline checks.**

- Maps: GRT's map recomputed on the GPU pipeline with the degradation but *without* the normaliser equals the stored v3.2 map to at most 1 uint8 level (rain S3 fold fifth, 64 gated rows; clean, 21 rows; 0.00% of cells differ by more than 0).
- Gate cue: the thermal floor recomputed from the I/Q read here equals the cue cache of experiment A (relative difference 0.0, 20 frames of clean and rain S3).
- **Control (forward noise):** the C+R-GRT network re-forwarded with the stored unnormalised maps on the 2,721 gated frames of fold fifth rain S3 does *not* reproduce the stored Track A records bit for bit (a different GPU, bf16): per-frame Chamfer |difference| mean 0.0063 m, max 0.624 m; mean 0.8599 against 0.8606 m stored (a difference of -0.0007 m on the mean); F@0.5 mean |difference| 0.0014. So differences of about 0.001-0.003 m on rows with 1% gated frames are forward noise, not an effect; the rain differences (0.04-1.5 m) are far above it.

## 2. Results per fold (Chamfer in m at each column's `cd_min`; F@0.5 differences beside it)

`gated frames` = share of the row's frames the gate switched on. Differences are paired 10 s block bootstrap (2,000 resamples, seed 0, the fold's shared weights, `sbev.report`); `*` = the CI excludes 0. Radar-absent is identical to C+R-GRT by construction (no radar input, never gated).

### Fold fifth

| row | gated frames | C+R-GRT | C+R-GRT+B1 | C+R-CFAR | B1 - C+R-GRT | B1 - C+R-CFAR | F@0.5: B1 - C+R-GRT | F@0.5: B1 - C+R-CFAR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 1% | 0.418 | 0.418 | 0.418 | +0.000 [-0.001, +0.001] | -0.000 [-0.022, +0.027] | -0.000 [-0.001, +0.000] | +0.015 [+0.010, +0.020]* |
| night_s1 | 1% | 0.420 | 0.420 | 0.442 | +0.000 [-0.001, +0.001] | -0.022 [-0.042, +0.001] | -0.000 [-0.001, +0.000] | +0.025 [+0.020, +0.031]* |
| night_s2 | 1% | 0.453 | 0.454 | 0.524 | +0.001 [+0.000, +0.002]* | -0.070 [-0.102, -0.035]* | -0.000 [-0.001, +0.000] | +0.050 [+0.042, +0.057]* |
| night_s3 | 1% | 0.586 | 0.587 | 0.786 | +0.001 [-0.000, +0.002] | -0.199 [-0.237, -0.162]* | -0.000 [-0.001, +0.000] | +0.105 [+0.096, +0.113]* |
| night_s4 | 1% | 0.726 | 0.727 | 1.101 | +0.001 [-0.001, +0.004] | -0.374 [-0.419, -0.326]* | -0.000 [-0.001, +0.001] | +0.171 [+0.162, +0.180]* |
| rain_s1 | 21% | 0.495 | 0.512 | 0.444 | +0.017 [+0.010, +0.025]* | +0.068 [+0.033, +0.113]* | -0.011 [-0.014, -0.008]* | -0.007 [-0.013, -0.001]* |
| rain_s2 | 100% | 0.673 | 0.673 | 0.528 | +0.000 [-0.063, +0.056] | +0.145 [+0.089, +0.212]* | -0.056 [-0.069, -0.042]* | -0.060 [-0.071, -0.048]* |
| rain_s3 | 100% | 0.876 | 0.760 | 0.713 | -0.116 [-0.202, -0.039]* | +0.047 [-0.004, +0.106] | -0.028 [-0.042, -0.013]* | -0.035 [-0.047, -0.023]* |
| rain_s4 | 86% | 1.650 | 1.304 | 1.334 | -0.346 [-0.437, -0.269]* | -0.030 [-0.117, +0.069] | +0.050 [+0.039, +0.061]* | +0.025 [+0.010, +0.038]* |
| snow_s1 | 1% | 0.465 | 0.467 | 0.482 | +0.001 [+0.000, +0.003]* | -0.015 [-0.047, +0.021] | -0.000 [-0.001, +0.000] | +0.017 [+0.010, +0.024]* |
| snow_s2 | 1% | 0.496 | 0.498 | 0.556 | +0.002 [+0.000, +0.004]* | -0.058 [-0.097, -0.012]* | -0.000 [-0.001, +0.000] | +0.027 [+0.019, +0.035]* |
| snow_s3 | 1% | 0.553 | 0.556 | 0.701 | +0.002 [-0.000, +0.006] | -0.146 [-0.202, -0.093]* | -0.000 [-0.001, +0.001] | +0.042 [+0.032, +0.053]* |
| snow_s4 | 0% | 0.719 | 0.722 | 1.055 | +0.002 [-0.000, +0.007] | -0.333 [-0.439, -0.243]* | -0.000 [-0.001, +0.000] | +0.074 [+0.058, +0.090]* |
| smoke_s1 | 1% | 0.488 | 0.489 | 0.607 | +0.001 [-0.001, +0.003] | -0.119 [-0.165, -0.068]* | -0.000 [-0.001, +0.000] | +0.054 [+0.044, +0.064]* |
| smoke_s2 | 1% | 0.541 | 0.543 | 1.045 | +0.002 [-0.001, +0.005] | -0.502 [-0.605, -0.416]* | -0.000 [-0.002, +0.001] | +0.151 [+0.136, +0.167]* |
| smoke_s3 | 1% | 0.571 | 0.573 | 1.530 | +0.002 [-0.000, +0.006] | -0.956 [-1.109, -0.832]* | -0.001 [-0.002, +0.000] | +0.238 [+0.219, +0.257]* |
| smoke_s4 | 1% | 0.676 | 0.678 | 1.746 | +0.003 [-0.001, +0.008] | -1.068 [-1.170, -0.978]* | -0.001 [-0.003, +0.001] | +0.370 [+0.353, +0.387]* |
| mud_s1 | 1% | 0.458 | 0.459 | 0.577 | +0.001 [-0.000, +0.002] | -0.119 [-0.158, -0.082]* | -0.000 [-0.001, +0.000] | +0.036 [+0.029, +0.042]* |
| mud_s2 | 0% | 0.883 | 0.883 | 1.274 | +0.000 [+0.000, +0.000] | -0.391 [-0.489, -0.293]* | +0.000 [+0.000, +0.000] | +0.079 [+0.066, +0.091]* |
| mud_s3 | 0% | 4.202 | 4.202 | 2.793 | +0.000 [+0.000, +0.000] | +1.410 [+1.207, +1.617]* | +0.000 [+0.000, +0.000] | -0.146 [-0.166, -0.127]* |
| mud_s4 | 0% | 3.808 | 3.808 | 3.779 | +0.000 [+0.000, +0.000] | +0.029 [-0.168, +0.223] | +0.000 [+0.000, +0.000] | +0.000 [-0.014, +0.014] |
| camera_absent | 1% | 0.864 | 0.866 | 1.543 | +0.002 [-0.000, +0.005] | -0.677 [-0.758, -0.600]* | -0.001 [-0.002, +0.000] | +0.321 [+0.305, +0.338]* |
| radar_absent | 0% | 3.139 | 3.139 | 2.305 | +0.000 [+0.000, +0.000] | +0.833 [+0.679, +1.003]* | +0.000 [+0.000, +0.000] | -0.197 [-0.219, -0.176]* |

### Fold central

| row | gated frames | C+R-GRT | C+R-GRT+B1 | C+R-CFAR | B1 - C+R-GRT | B1 - C+R-CFAR | F@0.5: B1 - C+R-GRT | F@0.5: B1 - C+R-CFAR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 2% | 0.289 | 0.291 | 0.285 | +0.002 [+0.000, +0.003]* | +0.006 [-0.000, +0.012] | -0.001 [-0.002, -0.001]* | -0.008 [-0.011, -0.004]* |
| night_s1 | 2% | 0.293 | 0.294 | 0.295 | +0.001 [-0.000, +0.003] | -0.001 [-0.007, +0.005] | -0.001 [-0.002, -0.001]* | -0.001 [-0.005, +0.002] |
| night_s2 | 2% | 0.311 | 0.313 | 0.339 | +0.002 [+0.001, +0.003]* | -0.027 [-0.039, -0.016]* | -0.001 [-0.001, -0.001]* | +0.017 [+0.012, +0.022]* |
| night_s3 | 2% | 0.366 | 0.367 | 0.463 | +0.001 [+0.000, +0.002]* | -0.096 [-0.115, -0.079]* | -0.001 [-0.001, -0.000]* | +0.062 [+0.056, +0.069]* |
| night_s4 | 2% | 0.404 | 0.406 | 0.628 | +0.002 [+0.001, +0.003]* | -0.222 [-0.246, -0.201]* | -0.001 [-0.002, -0.001]* | +0.139 [+0.133, +0.147]* |
| rain_s1 | 64% | 0.330 | 0.371 | 0.303 | +0.042 [+0.034, +0.050]* | +0.069 [+0.059, +0.080]* | -0.022 [-0.026, -0.018]* | -0.044 [-0.049, -0.039]* |
| rain_s2 | 100% | 0.399 | 0.473 | 0.365 | +0.074 [+0.059, +0.088]* | +0.108 [+0.088, +0.125]* | -0.032 [-0.039, -0.025]* | -0.060 [-0.067, -0.052]* |
| rain_s3 | 100% | 0.488 | 0.535 | 0.450 | +0.046 [+0.028, +0.064]* | +0.085 [+0.062, +0.106]* | -0.017 [-0.025, -0.009]* | -0.050 [-0.058, -0.041]* |
| rain_s4 | 99% | 0.808 | 0.725 | 0.724 | -0.083 [-0.121, -0.047]* | +0.002 [-0.043, +0.041] | +0.021 [+0.012, +0.031]* | -0.020 [-0.031, -0.008]* |
| snow_s1 | 4% | 0.329 | 0.333 | 0.337 | +0.005 [+0.003, +0.007]* | -0.004 [-0.015, +0.007] | -0.003 [-0.004, -0.002]* | -0.007 [-0.012, -0.002]* |
| snow_s2 | 4% | 0.355 | 0.359 | 0.384 | +0.004 [+0.002, +0.006]* | -0.025 [-0.040, -0.010]* | -0.002 [-0.003, -0.001]* | -0.002 [-0.009, +0.005] |
| snow_s3 | 2% | 0.393 | 0.394 | 0.456 | +0.001 [+0.000, +0.003]* | -0.062 [-0.082, -0.042]* | -0.001 [-0.001, -0.001]* | +0.003 [-0.006, +0.011] |
| snow_s4 | 0% | 0.467 | 0.468 | 0.618 | +0.000 [+0.000, +0.001]* | -0.150 [-0.187, -0.120]* | -0.000 [-0.001, -0.000]* | +0.011 [+0.002, +0.021]* |
| smoke_s1 | 2% | 0.331 | 0.333 | 0.427 | +0.001 [+0.001, +0.003]* | -0.095 [-0.117, -0.075]* | -0.001 [-0.001, -0.001]* | +0.038 [+0.030, +0.046]* |
| smoke_s2 | 2% | 0.351 | 0.353 | 0.622 | +0.002 [+0.001, +0.003]* | -0.269 [-0.311, -0.232]* | -0.001 [-0.001, -0.000]* | +0.097 [+0.086, +0.109]* |
| smoke_s3 | 2% | 0.360 | 0.362 | 0.799 | +0.002 [+0.001, +0.003]* | -0.437 [-0.502, -0.381]* | -0.001 [-0.001, -0.000]* | +0.123 [+0.109, +0.137]* |
| smoke_s4 | 2% | 0.394 | 0.395 | 1.247 | +0.002 [+0.001, +0.003]* | -0.851 [-0.936, -0.771]* | -0.001 [-0.002, -0.000]* | +0.222 [+0.208, +0.238]* |
| mud_s1 | 1% | 0.317 | 0.318 | 0.332 | +0.000 [-0.000, +0.001] | -0.014 [-0.023, -0.006]* | -0.000 [-0.001, -0.000]* | -0.004 [-0.008, +0.000] |
| mud_s2 | 0% | 0.565 | 0.565 | 0.595 | +0.000 [+0.000, +0.000] | -0.030 [-0.061, -0.002]* | +0.000 [+0.000, +0.000] | -0.005 [-0.013, +0.004] |
| mud_s3 | 0% | 2.346 | 2.346 | 1.568 | +0.000 [+0.000, +0.000] | +0.777 [+0.683, +0.869]* | +0.000 [+0.000, +0.000] | -0.092 [-0.106, -0.079]* |
| mud_s4 | 0% | 5.347 | 5.347 | 2.187 | +0.000 [+0.000, +0.000] | +3.160 [+2.921, +3.395]* | +0.000 [+0.000, +0.000] | -0.222 [-0.236, -0.208]* |
| camera_absent | 2% | 0.611 | 0.614 | 0.860 | +0.003 [+0.001, +0.005]* | -0.245 [-0.294, -0.198]* | -0.001 [-0.002, -0.001]* | +0.200 [+0.187, +0.212]* |
| radar_absent | 0% | 1.572 | 1.572 | 1.200 | +0.000 [+0.000, +0.000] | +0.372 [+0.313, +0.430]* | +0.000 [+0.000, +0.000] | -0.144 [-0.155, -0.133]* |

### Fold ptbreeze

| row | gated frames | C+R-GRT | C+R-GRT+B1 | C+R-CFAR | B1 - C+R-GRT | B1 - C+R-CFAR | F@0.5: B1 - C+R-GRT | F@0.5: B1 - C+R-CFAR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 0% | 0.641 | 0.641 | 0.736 | +0.000 [+0.000, +0.000] | -0.095 [-0.146, -0.040]* | -0.000 [-0.000, +0.000] | +0.024 [+0.016, +0.032]* |
| night_s1 | 0% | 0.665 | 0.665 | 0.801 | +0.000 [-0.000, +0.000] | -0.136 [-0.183, -0.090]* | -0.000 [-0.000, +0.000] | +0.041 [+0.032, +0.049]* |
| night_s2 | 0% | 0.718 | 0.718 | 0.959 | +0.000 [+0.000, +0.000] | -0.241 [-0.283, -0.197]* | -0.000 [-0.000, +0.000] | +0.080 [+0.072, +0.088]* |
| night_s3 | 0% | 0.934 | 0.934 | 1.280 | +0.000 [-0.000, +0.000] | -0.346 [-0.392, -0.301]* | -0.000 [-0.000, +0.000] | +0.147 [+0.136, +0.157]* |
| night_s4 | 0% | 1.220 | 1.220 | 1.613 | +0.000 [+0.000, +0.000] | -0.393 [-0.441, -0.347]* | -0.000 [-0.000, +0.000] | +0.197 [+0.186, +0.207]* |
| rain_s1 | 93% | 1.041 | 0.841 | 0.829 | -0.200 [-0.236, -0.167]* | +0.012 [-0.045, +0.073] | +0.033 [+0.028, +0.038]* | +0.004 [-0.005, +0.012] |
| rain_s2 | 100% | 2.079 | 1.015 | 1.263 | -1.064 [-1.198, -0.935]* | -0.248 [-0.305, -0.192]* | +0.121 [+0.111, +0.132]* | +0.040 [+0.030, +0.050]* |
| rain_s3 | 100% | 2.719 | 1.342 | 1.707 | -1.377 [-1.528, -1.236]* | -0.364 [-0.442, -0.294]* | +0.168 [+0.158, +0.178]* | +0.056 [+0.046, +0.067]* |
| rain_s4 | 100% | 3.884 | 2.355 | 2.708 | -1.529 [-1.635, -1.429]* | -0.354 [-0.432, -0.278]* | +0.177 [+0.167, +0.186]* | +0.056 [+0.045, +0.067]* |
| snow_s1 | 0% | 0.799 | 0.800 | 0.999 | +0.000 [+0.000, +0.001]* | -0.199 [-0.254, -0.149]* | -0.000 [-0.000, -0.000]* | +0.062 [+0.053, +0.072]* |
| snow_s2 | 0% | 0.885 | 0.885 | 1.314 | +0.000 [+0.000, +0.001]* | -0.428 [-0.498, -0.356]* | -0.000 [-0.000, -0.000]* | +0.105 [+0.093, +0.116]* |
| snow_s3 | 0% | 1.060 | 1.060 | 1.657 | +0.000 [+0.000, +0.000] | -0.598 [-0.692, -0.509]* | -0.000 [-0.000, +0.000] | +0.125 [+0.112, +0.137]* |
| snow_s4 | 0% | 1.494 | 1.494 | 2.195 | +0.000 [+0.000, +0.000] | -0.701 [-0.798, -0.612]* | -0.000 [-0.000, +0.000] | +0.123 [+0.110, +0.136]* |
| smoke_s1 | 0% | 0.766 | 0.767 | 1.259 | +0.000 [+0.000, +0.000] | -0.492 [-0.562, -0.422]* | -0.000 [-0.000, +0.000] | +0.129 [+0.117, +0.140]* |
| smoke_s2 | 0% | 0.861 | 0.862 | 1.977 | +0.000 [+0.000, +0.001] | -1.115 [-1.237, -1.000]* | -0.000 [-0.000, +0.000] | +0.227 [+0.214, +0.241]* |
| smoke_s3 | 0% | 0.995 | 0.995 | 2.980 | +0.000 [+0.000, +0.000] | -1.985 [-2.120, -1.842]* | -0.000 [-0.000, +0.000] | +0.323 [+0.306, +0.339]* |
| smoke_s4 | 0% | 1.347 | 1.347 | 4.083 | +0.000 [+0.000, +0.000] | -2.736 [-2.865, -2.596]* | -0.000 [-0.000, +0.000] | +0.445 [+0.431, +0.460]* |
| mud_s1 | 0% | 0.801 | 0.801 | 0.939 | +0.000 [+0.000, +0.000] | -0.138 [-0.192, -0.083]* | +0.000 [+0.000, +0.000] | +0.026 [+0.018, +0.034]* |
| mud_s2 | 0% | 1.824 | 1.824 | 1.959 | +0.000 [+0.000, +0.000] | -0.134 [-0.219, -0.049]* | +0.000 [+0.000, +0.000] | -0.007 [-0.018, +0.002] |
| mud_s3 | 0% | 4.979 | 4.979 | 3.976 | +0.000 [+0.000, +0.000] | +1.003 [+0.890, +1.117]* | +0.000 [+0.000, +0.000] | -0.096 [-0.107, -0.086]* |
| mud_s4 | 0% | 6.564 | 6.564 | 5.010 | +0.000 [+0.000, +0.000] | +1.554 [+1.429, +1.675]* | +0.000 [+0.000, +0.000] | -0.062 [-0.071, -0.054]* |
| camera_absent | 0% | 1.525 | 1.526 | 2.776 | +0.000 [+0.000, +0.001] | -1.251 [-1.343, -1.161]* | -0.000 [-0.000, +0.000] | +0.329 [+0.313, +0.347]* |
| radar_absent | 0% | 3.700 | 3.700 | 2.780 | +0.000 [+0.000, +0.000] | +0.920 [+0.815, +1.021]* | +0.000 [+0.000, +0.000] | -0.155 [-0.167, -0.142]* |

### Mean over the three folds (mean of the three fold differences; CI from the folds' mean draws)

| row | C+R-GRT | C+R-GRT+B1 | C+R-CFAR | B1 - C+R-GRT | B1 - C+R-CFAR | F@0.5: B1 - C+R-GRT | F@0.5: B1 - C+R-CFAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 0.449 | 0.450 | 0.480 | +0.001 [+0.000, +0.001]* | -0.030 [-0.049, -0.008]* | -0.001 [-0.001, -0.000]* | +0.011 [+0.007, +0.014]* |
| night_s1 | 0.459 | 0.460 | 0.513 | +0.000 [-0.000, +0.001] | -0.053 [-0.070, -0.035]* | -0.000 [-0.001, -0.000]* | +0.022 [+0.018, +0.025]* |
| night_s2 | 0.494 | 0.495 | 0.607 | +0.001 [+0.001, +0.001]* | -0.112 [-0.130, -0.093]* | -0.000 [-0.001, -0.000]* | +0.049 [+0.045, +0.053]* |
| night_s3 | 0.629 | 0.629 | 0.843 | +0.001 [+0.000, +0.001]* | -0.214 [-0.234, -0.192]* | -0.000 [-0.001, -0.000]* | +0.105 [+0.100, +0.110]* |
| night_s4 | 0.783 | 0.785 | 1.114 | +0.001 [+0.000, +0.002]* | -0.330 [-0.353, -0.305]* | -0.000 [-0.001, -0.000]* | +0.169 [+0.164, +0.174]* |
| rain_s1 | 0.622 | 0.575 | 0.525 | -0.047 [-0.059, -0.035]* | +0.050 [+0.028, +0.075]* | +0.000 [-0.002, +0.002] | -0.016 [-0.019, -0.012]* |
| rain_s2 | 1.050 | 0.720 | 0.719 | -0.330 [-0.380, -0.281]* | +0.002 [-0.026, +0.031] | +0.011 [+0.004, +0.017]* | -0.027 [-0.032, -0.021]* |
| rain_s3 | 1.361 | 0.879 | 0.956 | -0.482 [-0.539, -0.427]* | -0.077 [-0.109, -0.046]* | +0.041 [+0.035, +0.048]* | -0.010 [-0.016, -0.003]* |
| rain_s4 | 2.114 | 1.461 | 1.589 | -0.653 [-0.701, -0.609]* | -0.127 [-0.168, -0.084]* | +0.083 [+0.077, +0.088]* | +0.020 [+0.013, +0.027]* |
| snow_s1 | 0.531 | 0.533 | 0.606 | +0.002 [+0.001, +0.003]* | -0.073 [-0.093, -0.051]* | -0.001 [-0.001, -0.001]* | +0.024 [+0.020, +0.028]* |
| snow_s2 | 0.579 | 0.581 | 0.751 | +0.002 [+0.001, +0.003]* | -0.170 [-0.198, -0.142]* | -0.001 [-0.001, -0.001]* | +0.043 [+0.038, +0.048]* |
| snow_s3 | 0.669 | 0.670 | 0.938 | +0.001 [+0.000, +0.003]* | -0.268 [-0.302, -0.235]* | -0.000 [-0.001, -0.000]* | +0.057 [+0.050, +0.062]* |
| snow_s4 | 0.893 | 0.894 | 1.289 | +0.001 [+0.000, +0.003]* | -0.395 [-0.439, -0.349]* | -0.000 [-0.000, +0.000] | +0.069 [+0.062, +0.077]* |
| smoke_s1 | 0.529 | 0.529 | 0.764 | +0.001 [+0.000, +0.002]* | -0.235 [-0.263, -0.205]* | -0.000 [-0.001, -0.000]* | +0.073 [+0.068, +0.079]* |
| smoke_s2 | 0.584 | 0.586 | 1.214 | +0.001 [+0.000, +0.002]* | -0.629 [-0.681, -0.577]* | -0.000 [-0.001, -0.000]* | +0.159 [+0.151, +0.167]* |
| smoke_s3 | 0.642 | 0.643 | 1.770 | +0.001 [+0.000, +0.003]* | -1.126 [-1.196, -1.060]* | -0.001 [-0.001, -0.000]* | +0.228 [+0.218, +0.237]* |
| smoke_s4 | 0.805 | 0.807 | 2.359 | +0.001 [+0.000, +0.003]* | -1.552 [-1.612, -1.490]* | -0.001 [-0.001, -0.000]* | +0.346 [+0.337, +0.355]* |
| mud_s1 | 0.525 | 0.526 | 0.616 | +0.000 [+0.000, +0.001]* | -0.090 [-0.112, -0.069]* | -0.000 [-0.000, -0.000]* | +0.019 [+0.016, +0.023]* |
| mud_s2 | 1.091 | 1.091 | 1.276 | +0.000 [+0.000, +0.000] | -0.185 [-0.228, -0.142]* | +0.000 [+0.000, +0.000] | +0.022 [+0.016, +0.028]* |
| mud_s3 | 3.842 | 3.842 | 2.779 | +0.000 [+0.000, +0.000] | +1.063 [+0.981, +1.151]* | +0.000 [+0.000, +0.000] | -0.111 [-0.120, -0.103]* |
| mud_s4 | 5.240 | 5.240 | 3.659 | +0.000 [+0.000, +0.000] | +1.581 [+1.470, +1.694]* | +0.000 [+0.000, +0.000] | -0.095 [-0.102, -0.087]* |
| camera_absent | 1.000 | 1.002 | 1.726 | +0.002 [+0.001, +0.003]* | -0.724 [-0.767, -0.681]* | -0.001 [-0.001, -0.000]* | +0.283 [+0.274, +0.292]* |
| radar_absent | 2.804 | 2.804 | 2.095 | +0.000 [+0.000, +0.000] | +0.708 [+0.642, +0.777]* | +0.000 [+0.000, +0.000] | -0.165 [-0.174, -0.156]* |

### mCE against C+R-CFAR (reference = 1), worst row, per fold

| fold | mCE C+R-GRT | mCE C+R-GRT+B1 [95% CI] | worst row C+R-GRT (m) | worst row B1 (m) | B1 - C+R-GRT worst-row difference [CI] |
|---|---:|---:|---|---|---|
| fifth | 0.872 | 0.844 [0.806, 0.886] | 4.202 (mud_s3) | 4.202 (mud_s3) | -0.000 [+0.000, +0.000] |
| central | 1.010 | 1.021 [0.986, 1.055] | 5.347 (mud_s4) | 5.347 (mud_s4) | -0.000 [+0.000, +0.000] |
| ptbreeze | 0.904 | 0.776 [0.756, 0.796] | 6.564 (mud_s4) | 6.564 (mud_s4) | -0.000 [+0.000, +0.000] |

| fold | CE night: GRT / B1 | CE rain | CE snow | CE smoke | CE mud |
|---|---|---|---|---|---|
| fifth | 0.766 / 0.767 | 1.224 / 1.076 | 0.800 / 0.802 | 0.462 / 0.463 | 1.110 / 1.110 |
| central | 0.796 / 0.800 | 1.100 / 1.143 | 0.860 / 0.866 | 0.464 / 0.466 | 1.832 / 1.832 |
| ptbreeze | 0.760 / 0.760 | 1.494 / 0.853 | 0.687 / 0.687 | 0.385 / 0.385 | 1.192 / 1.192 |


## 3. The questions of the design, answered

1. **Does the S3 gain reproduce inside Simple-BEV on all three folds?** No: fifth and ptbreeze yes, central no (+0.046 m, worse). Kill condition met.
2. **Is B1 ahead of C+R-CFAR at rain S1-S4?** Not in general (section 2): ahead only on ptbreeze at S2-S4; on fifth within the CI at S3-S4 and behind at S1-S2; on central behind at S1-S3 and level at S4. Mean over the folds: rain_s1 +0.050, rain_s2 +0.002, rain_s3 -0.077, rain_s4 -0.127.
3. **Clean cost.** B1 minus C+R-GRT on clean: fifth +0.0004, central +0.0015, ptbreeze +0.0000 m (the gate fires on 0.9% of clean frames; the night rows share the clean radar). No row outside rain moves by more than 0.003 m (forward noise level).
4. **mCE and worst row.** Section 2 (mCE table). mCE improves on fifth and ptbreeze, is unchanged within its CI on central; the worst row (mud) is unchanged on every fold.

## 4. Real-world check (primary windows of the red-rover captures, descriptive)

Same gate (same `tau`), normaliser and reference; fold-fifth C+R-GRT checkpoint (Track A, unchanged); the capture store; per-capture `g_near` is the capture's own I/Q. Chamfer m / F@0.5; CIs by the 10 s block bootstrap of `realworld/v4_score.py`.

| condition (frames / blocks) | gated frames (primary windows) | C+R-GRT | C+R-GRT+B1 | C+R-CFAR | B1 - C+R-GRT | B1 - C+R-CFAR |
|---|---:|---:|---:|---:|---:|---:|
| day (790 / 71) | 5 (0.6%) | 0.861 / 0.684 | 0.864 / 0.682 | 0.657 / 0.693 | +0.003 [+0.000, +0.009] | +0.206 [+0.074, +0.364] |
| dusk (149 / 15) | 0 (0.0%) | 1.214 / 0.621 | 1.214 / 0.621 | 1.672 / 0.582 | +0.000 [+0.000, +0.000] | -0.458 [-0.907, -0.046] |
| night (588 / 51) | 5 (0.9%) | 0.714 / 0.691 | 0.716 / 0.689 | 1.289 / 0.498 | +0.003 [+0.000, +0.009] | -0.573 [-0.703, -0.457] |

Gate behaviour per capture (all test rows of the capture / of them in the primary windows): 2026-10-29.15-49-40: 77 of 1537 / 5 of 475; 2026-10-29.16-12-38: 0 of 739 / 0 of 227; 2026-10-29.16-27-55: 0 of 318 / 0 of 88; 2026-11-03.17-11-37: 56 of 507 / 0 of 149; 2026-11-05.19-11-08: 92 of 1613 / 5 of 588. The gated rows outside the primary windows are mostly the indoor and desk segments excluded by the window labels (near-range returns); inside the primary windows the gate is off on 99% of frames, and B1 equals C+R-GRT there up to forward noise. Real rain is not in the captures, so the real data neither confirms nor contradicts B1's gain.

## 5. What this says about the next step (exploratory read)

- B1 is a cheap partial repair of GRT's rain loss that depends on the ASSUMED radome film (a large part of GRT's simulated rain loss is film plus clutter, per the earlier Explore); it helps most where GRT is hurt most (ptbreeze) and can hurt where it is hurt least (central). A fixed gate on a near-range cue is not enough to say when the normaliser pays.
- It leaves the worst row, mud S3 / S4, and radar-absent untouched: those are the other half of the complementarity (GRT out of distribution under a blocked radar), and the cue-based selector of experiment A is what handles them (it sends them to CFAR).
- Combined with A's selector (section 7) B1 adds nothing: the selector already sends rain to CFAR.
- C / D-lite: see the note to main; the short version is that the row-level complementarity is already captured by a free selector and the remaining headroom is frame / cell level, where A found no cue signal.

## 6. Budget

GPU-h on the `explore` ledger line: **0.60** (stop 4.5; the estimate was 2.5-3). Steps (wall time x 1 GPU, failed steps included):

- 0.012 GPU-h: b1 maps pipeline check rain_s3 fifth 64 rows
- 0.213 GPU-h: b1 normalised GRT maps (gated rows)
- 0.004 GPU-h: b1 control: stored maps re-forwarded, rain_s3 fifth
- 0.004 GPU-h: b1 forward C+R-GRT on gated frames
- 0.032 GPU-h: b1 control: stored maps re-forwarded, rain_s3 fifth
- 0.308 GPU-h: b1 forward C+R-GRT on gated frames
- 0.014 GPU-h: b1 real-world normalised GRT maps (gated rows) [booked late: the driver wrote it to the capture store's ledger]
- 0.012 GPU-h: b1 real-world forward C+R-GRT fold fifth on gated frames [booked late, see above]

The real-world steps were first booked to the capture store's ledger by mistake (the budget CLI follows `IQ1M_DATA`); they were moved to the formal `explore` line and the stray file removed. `gpu_step.sh` now pins the ledger store.

## 7. Extra, post-hoc (not in the B1 specification): B1 as the GRT arm of A's selector

Added after seeing the B1 results, to size what is left for a trained gate. A's leave-one-fold-out selectors (S-ii radar cues, S-iii radar + camera cues; fitted in experiment A, never on a B1 number) choose C+R-GRT or C+R-CFAR per frame; here the same choice bits pick between B1 and C+R-CFAR instead. Mean Chamfer in m over the rows of the set; CIs of the paired differences on the test frames.

**weather (20 rows)** (mean Chamfer, m; best fixed = the better of the two arms in hindsight)

| | fifth | central | ptbreeze | mean over the folds |
|---|---:|---:|---:|---:|
| C+R-GRT | 0.987 | 0.748 | 1.782 | 1.172 |
| C+R-GRT+B1 | 0.966 | 0.753 | 1.573 | 1.097 |
| C+R-CFAR | 1.101 | 0.657 | 1.975 | 1.244 |
| best fixed of (C+R-GRT, C+R-CFAR) | 0.987 | 0.657 | 1.782 | 1.142 |
| best fixed of (B1, C+R-CFAR) | 0.966 | 0.657 | 1.573 | 1.065 |
| A's S-ii, GRT arm = C+R-GRT | 0.901 | 0.551 | 1.552 | 1.002 |
| A's S-ii, GRT arm = B1 | 0.902 | 0.558 | 1.545 | 1.002 |
| A's S-iii, GRT arm = C+R-GRT | 0.899 | 0.548 | 1.556 | 1.001 |
| A's S-iii, GRT arm = B1 | 0.900 | 0.550 | 1.549 | 1.000 |
| per-row oracle (C+R-GRT, C+R-CFAR) | 0.881 | 0.542 | 1.493 | 0.972 |
| per-row oracle (B1, C+R-CFAR) | 0.881 | 0.543 | 1.445 | 0.956 |
| per-frame oracle (C+R-GRT, C+R-CFAR) | 0.747 | 0.491 | 1.313 | 0.850 |
| per-frame oracle (B1, C+R-CFAR) | 0.737 | 0.488 | 1.246 | 0.823 |
| S-ii with B1 arm minus S-ii with C+R-GRT arm | +0.000 [+0.000, +0.001]* | +0.007 [+0.006, +0.008]* | -0.007 [-0.009, -0.006]* | +0.000 [-0.001, +0.001] |
| S-iii with B1 arm minus S-iii with C+R-GRT arm | +0.001 [-0.000, +0.001] | +0.001 [+0.000, +0.003]* | -0.007 [-0.008, -0.006]* | -0.002 [-0.002, -0.001]* |
| S-iii with B1 arm minus the better of (B1, C+R-CFAR) | -0.066 [-0.093, -0.041]* | -0.107 [-0.124, -0.093]* | -0.024 [-0.051, +0.007] | -0.066 [-0.079, -0.052]* |

**all 23 rows** (mean Chamfer, m; best fixed = the better of the two arms in hindsight)

| | fifth | central | ptbreeze | mean over the folds |
|---|---:|---:|---:|---:|
| C+R-GRT | 1.050 | 0.758 | 1.804 | 1.204 |
| C+R-GRT+B1 | 1.032 | 0.762 | 1.623 | 1.139 |
| C+R-CFAR | 1.143 | 0.673 | 1.991 | 1.269 |
| best fixed of (C+R-GRT, C+R-CFAR) | 1.050 | 0.673 | 1.804 | 1.176 |
| best fixed of (B1, C+R-CFAR) | 1.032 | 0.673 | 1.623 | 1.109 |
| A's S-ii, GRT arm = C+R-GRT | 0.940 | 0.571 | 1.565 | 1.025 |
| A's S-ii, GRT arm = B1 | 0.940 | 0.577 | 1.559 | 1.025 |
| A's S-iii, GRT arm = C+R-GRT | 0.938 | 0.568 | 1.570 | 1.025 |
| A's S-iii, GRT arm = B1 | 0.938 | 0.569 | 1.564 | 1.024 |
| per-row oracle (C+R-GRT, C+R-CFAR) | 0.922 | 0.562 | 1.513 | 0.999 |
| per-row oracle (B1, C+R-CFAR) | 0.922 | 0.563 | 1.472 | 0.986 |
| per-frame oracle (C+R-GRT, C+R-CFAR) | 0.777 | 0.504 | 1.331 | 0.871 |
| per-frame oracle (B1, C+R-CFAR) | 0.767 | 0.502 | 1.273 | 0.847 |
| S-ii with B1 arm minus S-ii with C+R-GRT arm | +0.001 [+0.000, +0.001]* | +0.006 [+0.005, +0.007]* | -0.006 [-0.008, -0.005]* | +0.000 [-0.001, +0.001] |
| S-iii with B1 arm minus S-iii with C+R-GRT arm | +0.001 [-0.000, +0.001] | +0.001 [+0.000, +0.003]* | -0.006 [-0.007, -0.005]* | -0.001 [-0.002, -0.001]* |
| S-iii with B1 arm minus the better of (B1, C+R-CFAR) | -0.094 [-0.119, -0.070]* | -0.104 [-0.120, -0.089]* | -0.059 [-0.085, -0.030]* | -0.086 [-0.099, -0.072]* |


## 8. Deviations and caveats

- No deviation from the specification of section 9. Two pipeline notes: the real-world GPU steps were booked to the wrong ledger store and corrected (section 6); the first attempts of the forward stages stopped on a missing `model_kind` in the Track A code root (a one-line `getattr` fix in `b1_forward.py`; failed steps are booked).
- Only gated frames were forwarded; the other frames are Track A's stored records. The control shows the re-forward is not bit-identical, so a B1 record on a gated frame carries the forward noise of section 1 (mean about 0.006 m per frame; averaged out in the means).
- Simulated weather; the film term of the rain model is ASSUMED, and the earlier Explore found that a large part of GRT's simulated rain loss depends on it. The reference `ref.npz` comes from clean validation frames of central and ptbreeze (label-free; for folds central and ptbreeze this overlaps their own traces' other rows). `tau` is the 99th percentile of 141 frames, so it is close to their maximum and, on the heavy tail of clean near-range returns, gates only 0-2% of non-rain frames but also only about 21% of rain S1 on fifth.
- Rain S1-S2 are gated partly (S1: 21% / 64% / 93% of frames by fold), so those rows mix normalised and unnormalised maps. Seed 0; one network per fold; mud, snow and smoke are essentially never gated by construction.

## 9. Reproduce

`explore/gate/run_b1_gate.sh` (gate cue, CPU), `python -m explore.gate.b1_gate tau`, `explore/gate/run_b1_gpu.sh maps | control | forward | rw-maps | rw-forward` (GPU 1, ledger via `gpu_step.sh`), `python -m sbev.score records` on the B1 store (`SCOREBOARD_ROOT=V4_ROOT=<OUT>/b1/v4`), `python -m explore.gate.b1_report`, `python -m explore.gate.b1_realworld records | report`, `python -m explore.gate.b1_doc`. Tests: `tests/test_explore_gate.py`.

