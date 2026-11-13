# Explore D-lite (fold fifth): anchored residual on C+R-CFAR, scaled by A's cue gate (EXPLORATORY)

**EXPLORATORY, not a claim.** Fold fifth only, simulated weather (radar protocol v3.2), seed 0, one head, CPU only, **0 GPU-h** (no forward of any network: the C+R-CFAR logits and GRT maps are the stored ones). Specification (committed before any D-lite training or score): `docs/designs/explore-classical-learned.md` section 11. Run on server5 (CPU). Every Simple-BEV column starts from the nuScenes camera encoder (non-commercial terms): not for the Oshkosh deliverable. Final folds never read.

## 1. Headline (mean Chamfer in m, every row equal; paired 10 s block bootstrap CIs)

| | 23 rows | 20 weather rows | clean | worst of the 21 rows |
|---|---:|---:|---:|---|
| **D-lite** | 1.055 | 1.014 | 0.379 | 3.809 (mud_s4) |
| D-lite ungated | 1.035 | 0.983 | 0.387 | 4.105 (mud_s4) |
| D-lite hard gate | 1.001 | 0.963 | 0.388 | 3.779 (mud_s4) |
| C+R-CFAR (base) | 1.143 | 1.101 | 0.418 | 3.779 (mud_s4) |
| C+R-GRT | 1.050 | 0.987 | 0.418 | 4.202 (mud_s3) |
| A's S-ii selector | 0.940 | 0.901 | 0.418 | 3.779 (mud_s4) |
| A's S-iii selector | 0.938 | 0.899 | 0.416 | 3.779 (mud_s4) |
| per-frame oracle (C+R-GRT, C+R-CFAR) | 0.777 | 0.747 | 0.328 | 3.103 (mud_s4) |

- D-lite minus C+R-CFAR (base), 23 rows: -0.087 [-0.096, -0.077] *
- D-lite minus C+R-CFAR (base), 20 weather rows: -0.087 [-0.095, -0.077] *
- D-lite minus C+R-GRT, 23 rows: +0.005 [-0.033, +0.041]
- D-lite minus C+R-GRT, 20 weather rows: +0.027 [-0.013, +0.064]
- D-lite minus A's S-ii selector, 23 rows: +0.116 [+0.097, +0.137] *
- D-lite minus A's S-ii selector, 20 weather rows: +0.113 [+0.095, +0.134] *
- D-lite minus A's S-iii selector, 23 rows: +0.118 [+0.098, +0.141] *
- D-lite minus A's S-iii selector, 20 weather rows: +0.115 [+0.095, +0.138] *

## 2. Per row: Chamfer (m) and F@0.5

| row | D-lite | C+R-CFAR | C+R-GRT | A's S-ii | D-lite - C+R-CFAR | D-lite - C+R-GRT | D-lite - S-ii | F@0.5 D-lite | F@0.5: D-lite - C+R-CFAR | mean gate g |
|---|---:|---:|---:|---:|---|---|---|---:|---|---:|
| clean | 0.379 | 0.418 | 0.418 | 0.418 | -0.040 [-0.058, -0.016]* | -0.039 [-0.062, -0.021]* | -0.039 [-0.062, -0.021]* | 0.843 | +0.026 [+0.023, +0.029]* | 0.71 |
| night_s1 | 0.393 | 0.442 | 0.420 | 0.421 | -0.049 [-0.061, -0.036]* | -0.027 [-0.046, -0.011]* | -0.028 [-0.047, -0.012]* | 0.832 | +0.028 [+0.026, +0.031]* | 0.71 |
| night_s2 | 0.459 | 0.524 | 0.453 | 0.454 | -0.065 [-0.077, -0.052]* | +0.006 [-0.019, +0.029] | +0.005 [-0.020, +0.028] | 0.799 | +0.038 [+0.035, +0.041]* | 0.71 |
| night_s3 | 0.660 | 0.786 | 0.586 | 0.589 | -0.126 [-0.140, -0.111]* | +0.074 [+0.046, +0.104]* | +0.071 [+0.044, +0.100]* | 0.719 | +0.060 [+0.057, +0.063]* | 0.71 |
| night_s4 | 0.935 | 1.101 | 0.726 | 0.732 | -0.166 [-0.181, -0.151]* | +0.209 [+0.165, +0.248]* | +0.203 [+0.160, +0.241]* | 0.621 | +0.077 [+0.074, +0.080]* | 0.71 |
| rain_s1 | 0.407 | 0.444 | 0.495 | 0.444 | -0.037 [-0.044, -0.028]* | -0.087 [-0.125, -0.057]* | -0.037 [-0.044, -0.028]* | 0.829 | +0.020 [+0.018, +0.022]* | 0.45 |
| rain_s2 | 0.500 | 0.528 | 0.673 | 0.528 | -0.028 [-0.034, -0.022]* | -0.173 [-0.254, -0.109]* | -0.028 [-0.034, -0.022]* | 0.799 | +0.018 [+0.016, +0.020]* | 0.35 |
| rain_s3 | 0.686 | 0.713 | 0.876 | 0.713 | -0.027 [-0.035, -0.017]* | -0.190 [-0.288, -0.104]* | -0.027 [-0.035, -0.017]* | 0.757 | +0.017 [+0.016, +0.019]* | 0.30 |
| rain_s4 | 1.332 | 1.334 | 1.650 | 1.334 | -0.001 [-0.011, +0.010] | -0.317 [-0.439, -0.206]* | -0.001 [-0.011, +0.010] | 0.608 | +0.011 [+0.010, +0.012]* | 0.23 |
| snow_s1 | 0.426 | 0.482 | 0.465 | 0.456 | -0.056 [-0.070, -0.040]* | -0.039 [-0.067, -0.015]* | -0.030 [-0.051, -0.012]* | 0.822 | +0.030 [+0.027, +0.033]* | 0.63 |
| snow_s2 | 0.488 | 0.556 | 0.496 | 0.491 | -0.068 [-0.087, -0.047]* | -0.008 [-0.043, +0.024] | -0.003 [-0.031, +0.022] | 0.804 | +0.035 [+0.032, +0.039]* | 0.59 |
| snow_s3 | 0.625 | 0.701 | 0.553 | 0.592 | -0.076 [-0.096, -0.053]* | +0.072 [+0.027, +0.120]* | +0.034 [+0.009, +0.060]* | 0.770 | +0.043 [+0.039, +0.046]* | 0.54 |
| snow_s4 | 0.947 | 1.055 | 0.719 | 0.957 | -0.108 [-0.124, -0.091]* | +0.227 [+0.144, +0.322]* | -0.010 [-0.030, +0.010] | 0.685 | +0.050 [+0.046, +0.055]* | 0.48 |
| smoke_s1 | 0.500 | 0.607 | 0.488 | 0.489 | -0.107 [-0.130, -0.081]* | +0.012 [-0.039, +0.055] | +0.011 [-0.041, +0.053] | 0.799 | +0.049 [+0.045, +0.053]* | 0.70 |
| smoke_s2 | 0.815 | 1.045 | 0.541 | 0.542 | -0.229 [-0.269, -0.196]* | +0.275 [+0.213, +0.349]* | +0.273 [+0.212, +0.348]* | 0.706 | +0.085 [+0.079, +0.092]* | 0.69 |
| smoke_s3 | 1.255 | 1.530 | 0.571 | 0.586 | -0.275 [-0.300, -0.249]* | +0.684 [+0.573, +0.819]* | +0.669 [+0.558, +0.803]* | 0.635 | +0.099 [+0.093, +0.106]* | 0.68 |
| smoke_s4 | 1.475 | 1.746 | 0.676 | 0.695 | -0.272 [-0.298, -0.247]* | +0.799 [+0.716, +0.892]* | +0.780 [+0.698, +0.876]* | 0.490 | +0.118 [+0.111, +0.126]* | 0.66 |
| mud_s1 | 0.505 | 0.577 | 0.458 | 0.463 | -0.072 [-0.084, -0.060]* | +0.047 [+0.009, +0.088]* | +0.041 [+0.005, +0.083]* | 0.820 | +0.037 [+0.034, +0.039]* | 0.67 |
| mud_s2 | 1.222 | 1.274 | 0.883 | 0.965 | -0.052 [-0.076, -0.026]* | +0.339 [+0.245, +0.441]* | +0.257 [+0.200, +0.320]* | 0.665 | +0.041 [+0.037, +0.045]* | 0.54 |
| mud_s3 | 2.846 | 2.793 | 4.202 | 2.793 | +0.053 [+0.041, +0.067]* | -1.357 [-1.569, -1.154]* | +0.053 [+0.041, +0.067]* | 0.283 | -0.005 [-0.006, -0.004]* | 0.20 |
| mud_s4 | 3.809 | 3.779 | 3.808 | 3.779 | +0.030 [+0.022, +0.040]* | +0.001 [-0.193, +0.200] | +0.030 [+0.022, +0.040]* | 0.083 | -0.002 [-0.002, -0.001]* | 0.08 |
| camera_absent | 1.247 | 1.543 | 0.864 | 0.864 | -0.295 [-0.319, -0.272]* | +0.383 [+0.302, +0.469]* | +0.384 [+0.302, +0.468]* | 0.469 | +0.132 [+0.126, +0.137]* | 0.71 |
| radar_absent | 2.362 | 2.305 | 3.139 | 2.305 | +0.056 [+0.018, +0.090]* | -0.777 [-0.945, -0.622]* | +0.056 [+0.018, +0.090]* | 0.411 | -0.008 [-0.009, -0.006]* | 0.21 |

### Per group

| group | D-lite | ungated | hard gate | C+R-CFAR | C+R-GRT | A's S-ii | per-frame oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 0.379 | 0.387 | 0.388 | 0.418 | 0.418 | 0.418 | 0.328 |
| night | 0.612 | 0.571 | 0.573 | 0.713 | 0.546 | 0.549 | 0.470 |
| rain | 0.732 | 0.750 | 0.755 | 0.755 | 0.923 | 0.755 | 0.618 |
| snow | 0.622 | 0.551 | 0.618 | 0.698 | 0.558 | 0.624 | 0.451 |
| smoke | 1.011 | 0.833 | 0.840 | 1.232 | 0.569 | 0.578 | 0.521 |
| mud | 2.095 | 2.210 | 2.031 | 2.106 | 2.338 | 2.000 | 1.676 |
| camera_absent | 1.247 | 1.060 | 1.067 | 1.543 | 0.864 | 0.864 | 0.800 |
| radar_absent | 2.362 | 2.702 | 2.305 | 2.305 | 3.139 | 2.305 | 1.788 |

## 3. mCE against C+R-CFAR (reference = 1) and worst row

| column | CE night | CE rain | CE snow | CE smoke | CE mud | mCE | worst row (m) |
|---|---:|---:|---:|---:|---:|---:|---|
| D-lite | 0.858 | 0.969 | 0.890 | 0.821 | 0.995 | 0.907 [0.893, 0.922] | 3.809 (mud_s4) |
| C+R-CFAR | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.779 (mud_s4) |
| C+R-GRT | 0.766 | 1.224 | 0.800 | 0.462 | 1.110 | 0.872 | 4.202 (mud_s3) |

## 4. Checks

- Base re-created from the stored logits (`z` alone, thresholded at -3.5 on the continuous logit) against the stored C+R-CFAR records, clean, first 400 frames: max |Chamfer difference| 0.00e+00 m, mean 0.00e+00; max |F@0.5 difference| 0.00e+00.
- Base re-created from the stored logits (`z` alone, thresholded at -3.5 on the continuous logit) against the stored C+R-CFAR records, rain_s3, first 400 frames: max |Chamfer difference| 0.00e+00 m, mean 0.00e+00; max |F@0.5 difference| 0.00e+00.
- Head: 781 training frames (shadyside.central, ptbreeze.back), early stopping on ptbreeze.out (332 frames): held-out BCE base 0.0228 -> best 0.0196; epochs run 30; 29 min on CPU.

## 5. What it learned (read; numbers from the tables above)

- **In distribution it helps.** On clean, D-lite is 0.379 m against 0.418 for both C+R-CFAR and C+R-GRT (-0.040 [-0.058, -0.016]), F@0.5 0.843 against 0.817: a 3,000-parameter head fitted on 781 held-out clean frames fuses the two radar maps cell by cell and beats both finished columns, which the selector of experiment A (0.418 on clean) cannot do.
- **The gate protects it where the radar is the problem.** Rain rows (0.732 against 0.755 for C+R-CFAR and 0.923 for C+R-GRT): the mean gate is 0.33, so the output stays at the classical one; mud S3-S4 and radar absent stay within 0.06 m of C+R-CFAR (mean gate 0.16). Without the gate (`ungated`) radar absent is 2.702 against 2.305 and mud 2.210 against 2.106: the gate is what keeps the fallback.
- **But an additive correction is not a switch.** Where the camera fails (night S3-S4, smoke, camera absent) the best action is to follow GRT (C+R-GRT 0.569 on smoke against 1.232 for C+R-CFAR), and A's hard selector does (0.578); D-lite only moves 0.22 m of the 0.66 m (smoke 1.011), because a head trained on clean frames, where the two radars tie, learns a mild correction, and the gate scales it by about 0.68. The ungated head gets 0.833 on smoke and the hard gate 0.840, still short of the selector. So the 23-row mean (1.055) is about C+R-GRT's (1.050) and well above A's selector (0.940); the hard-gate variant (1.001) is the best D-lite variant, ungated 1.035.
- **Read.** D-lite as specified is killed by condition (ii): it does not beat the free selector. Its one useful finding is the clean-regime gain of a fused correction: a selector between the finished columns gains nothing on clean data, a learned fusion gains 0.04 m there. That gain is real but small next to the selection gain (the selector's 0.11-0.12 m on the 23-row mean), and it would have to be kept while following GRT where the camera fails; that is what a head trained with degraded or dropped streams (C-lite) is for, not an additive correction trained on clean frames.

## 6. Pre-registered conditions (design section 11), evaluated as written

| condition | value | met |
|---|---|---|
| Kill (i): clean above C+R-CFAR's clean + 0.02 (0.438) | 0.379 | **not met** |
| Kill (ii): 20-weather-row mean not below A's S-ii with a CI excluding 0 | difference +0.113 [+0.095, +0.134] | **KILL** |
| Pass: worst of the 21 rows no worse than C+R-CFAR's 3.779 | 3.809 (mud_s4) | **no** |
| Pass: 23-row mean below A's S-iii with a CI excluding 0 | difference +0.118 [+0.098, +0.141] | **no** |

**Reading: KILL** (kill = either kill condition; pass = no kill and both pass lines; otherwise partial). A reading rule, not a test of a claim.

