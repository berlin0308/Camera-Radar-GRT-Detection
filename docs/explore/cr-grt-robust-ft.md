# C+R-GRT robust finetune on fifth: result (EXPLORATORY)

Exploratory: one fold, one seed, not a registered column, not in any table. Pre-registration: `docs/explore/cr-grt-robust-ft-prereg.md`
(written and pushed before any output; amendment 1 changed only the budget check, before any detection existed).
Approval: Po-Lin via main, 2026-11-22, "批准 3.5" (cap 3.5 GPU-h, hard stop 4.0, `explore` line).

## Verdict

**By the pre-registered rule: recovered.** On rain S3 and rain S4 (camera and radar degraded) the finetune gains on the clean-trained
C+R-GRT with intervals above 0, and lands above C+R-CFAR's point AP:

| Row | C+R-GRT | C+R-CFAR | finetuned | gain [95 % CI] | reading |
|---|---|---|---|---|---|
| rain_s3 | 0.687 | 0.745 | 0.790 | +0.104 [+0.055, +0.148] | recovered |
| rain_s4 | 0.510 | 0.589 | 0.640 | +0.130 [+0.050, +0.203] | recovered |

Beside it (not part of the verdict): snow S3 / S4 read recovered (0.716 to 0.863, 0.626 to 0.848); **mud S3 reads partial** (0.106 to
0.249, gain +0.143 [+0.082, +0.199], still 0.105 under C+R-CFAR's 0.354); **clean did not get worse** (0.854 to 0.860, +0.006
[-0.010, +0.023]); night S1-S3 did not either; **night S4 got worse** (0.481 to 0.401, -0.080 [-0.140, -0.022]).

**What the verdict does not show.** The pre-registered question was whether the frozen GRT maps still carry the information lost under
degraded radar. The rule compares the finetune with the clean-trained model on the degraded row only, and the finetune also saw degraded
camera frames and modality dropout. The same gain appears when the radar is clean: rain_s4_rc goes 0.619 to 0.753 (+0.134), close to
rain_s4's +0.130. A check that was **not pre-registered** (below) measures the cost of degraded radar, AP(row) - AP(row_rc), on the
same frames: on rain S3 and rain S4 the finetune does not reduce it (change +0.023 [-0.009, +0.052] and -0.004 [-0.054, +0.039]; rain S4
stays at -0.11, while C+R-CFAR's is 0.00). So on rain the gain is a camera-side / general gain and says nothing about GRT's maps. Mud S3
is the one row where the radar cost clearly narrows (-0.447 to -0.335, change +0.112 [+0.037, +0.181]), and snow S4 narrows a little
(+0.036 [+0.007, +0.065]); there the finetune did learn something from degraded GRT maps, without closing the gap to C+R-CFAR.

A null on the radar cost is weak, as the pre-registration says: 5,000 steps at a fifth of the training LR may be too short, and the
rain radar cost might shrink with longer training or a recipe that degrades radar alone.

Chart: `slide_figs/cr_grt_robust_ft/cr_grt_robust_ft_fifth_s0.png` (1920 x 1080; also `$IQ1M_DATA/explore/cr-grt-robust-ft/results/`),
made by `explore/robust_ft/chart.py`.

## Per row

VRU near AP, scoring S0, fold fifth, seed 0, labels `det-gt-v1-dev` (config sha256 `ceca7e99…`, strata `7757c245…`, v5 fingerprint
`384d484897ee`), NMS radius 1.0 m for every column (chosen on each column's validation rows). Paired 10 s block bootstrap of
eval/v5_score.py (219 blocks). C reads the full row on `_rc` rows. "Reading" applies the pre-registered rule mechanically to every row;
only rain_s3 and rain_s4 enter the verdict.

**Seen in the finetune (rain, snow S1-S2)**

| Row | Radar | AP C | AP C+R-GRT | AP C+R-CFAR | AP finetuned | finetuned - C+R-GRT [95 % CI] | finetuned - C+R-CFAR [95 % CI] | Reading |
|---|---|---|---|---|---|---|---|---|
| rain_s1 | degraded | 0.762 | 0.848 | 0.842 | 0.873 | +0.025 [-0.005, +0.056] | +0.031 [-0.010, +0.086] | not recovered |
| rain_s1_rc | clean | 0.762 | 0.850 | 0.842 | 0.856 | +0.006 [-0.016, +0.025] | +0.014 [-0.030, +0.076] | not recovered |
| rain_s2 | degraded | 0.732 | 0.785 | 0.813 | 0.849 | +0.064 [+0.025, +0.101] | +0.036 [-0.009, +0.083] | recovered |
| rain_s2_rc | clean | 0.732 | 0.806 | 0.806 | 0.845 | +0.038 [+0.004, +0.075] | +0.039 [-0.008, +0.097] | recovered |
| snow_s1 | degraded | 0.772 | 0.828 | 0.831 | 0.866 | +0.038 [-0.003, +0.088] | +0.035 [-0.014, +0.090] | not recovered |
| snow_s1_rc | clean | 0.772 | 0.823 | 0.830 | 0.858 | +0.035 [+0.001, +0.079] | +0.027 [-0.020, +0.089] | recovered |
| snow_s2 | degraded | 0.700 | 0.787 | 0.798 | 0.862 | +0.075 [+0.025, +0.141] | +0.064 [+0.007, +0.137] | recovered |
| snow_s2_rc | clean | 0.700 | 0.787 | 0.788 | 0.848 | +0.062 [+0.013, +0.122] | +0.060 [+0.002, +0.132] | recovered |

**Held-out severity (rain, snow S3-S4)**

| Row | Radar | AP C | AP C+R-GRT | AP C+R-CFAR | AP finetuned | finetuned - C+R-GRT [95 % CI] | finetuned - C+R-CFAR [95 % CI] | Reading |
|---|---|---|---|---|---|---|---|---|
| rain_s3 | degraded | 0.688 | 0.687 | 0.745 | 0.790 | +0.104 [+0.055, +0.148] | +0.045 [-0.011, +0.109] | recovered |
| rain_s3_rc | clean | 0.688 | 0.752 | 0.734 | 0.833 | +0.080 [+0.034, +0.127] | +0.099 [+0.041, +0.170] | recovered |
| rain_s4 | degraded | 0.409 | 0.510 | 0.589 | 0.640 | +0.130 [+0.050, +0.203] | +0.051 [-0.018, +0.120] | recovered |
| rain_s4_rc | clean | 0.409 | 0.619 | 0.589 | 0.753 | +0.134 [+0.076, +0.196] | +0.164 [+0.092, +0.240] | recovered |
| snow_s3 | degraded | 0.646 | 0.716 | 0.689 | 0.863 | +0.147 [+0.071, +0.231] | +0.174 [+0.095, +0.266] | recovered |
| snow_s3_rc | clean | 0.646 | 0.729 | 0.683 | 0.855 | +0.126 [+0.052, +0.204] | +0.172 [+0.098, +0.264] | recovered |
| snow_s4 | degraded | 0.569 | 0.626 | 0.488 | 0.848 | +0.222 [+0.126, +0.335] | +0.360 [+0.260, +0.465] | recovered |
| snow_s4_rc | clean | 0.569 | 0.649 | 0.493 | 0.835 | +0.186 [+0.098, +0.287] | +0.341 [+0.235, +0.453] | recovered |

**Held out: smoke**

| Row | Radar | AP C | AP C+R-GRT | AP C+R-CFAR | AP finetuned | finetuned - C+R-GRT [95 % CI] | finetuned - C+R-CFAR [95 % CI] | Reading |
|---|---|---|---|---|---|---|---|---|
| smoke_s1 | degraded | 0.712 | 0.787 | 0.794 | 0.858 | +0.071 [+0.017, +0.134] | +0.064 [+0.005, +0.136] | recovered |
| smoke_s1_rc | clean | 0.712 | 0.776 | 0.796 | 0.857 | +0.081 [+0.028, +0.137] | +0.061 [+0.005, +0.130] | recovered |
| smoke_s2 | degraded | 0.418 | 0.682 | 0.619 | 0.819 | +0.137 [+0.068, +0.208] | +0.200 [+0.115, +0.288] | recovered |
| smoke_s2_rc | clean | 0.418 | 0.682 | 0.618 | 0.824 | +0.142 [+0.072, +0.210] | +0.206 [+0.123, +0.290] | recovered |
| smoke_s3 | degraded | 0.201 | 0.534 | 0.280 | 0.714 | +0.180 [+0.125, +0.236] | +0.434 [+0.347, +0.528] | recovered |
| smoke_s3_rc | clean | 0.201 | 0.530 | 0.287 | 0.707 | +0.176 [+0.117, +0.244] | +0.419 [+0.329, +0.519] | recovered |
| smoke_s4 | degraded | 0.033 | 0.234 | 0.078 | 0.242 | +0.008 [-0.041, +0.054] | +0.164 [+0.098, +0.233] | not recovered |
| smoke_s4_rc | clean | 0.033 | 0.222 | 0.077 | 0.255 | +0.033 [-0.012, +0.077] | +0.177 [+0.106, +0.253] | not recovered |

**Held out: mud**

| Row | Radar | AP C | AP C+R-GRT | AP C+R-CFAR | AP finetuned | finetuned - C+R-GRT [95 % CI] | finetuned - C+R-CFAR [95 % CI] | Reading |
|---|---|---|---|---|---|---|---|---|
| mud_s1 | degraded | 0.719 | 0.824 | 0.789 | 0.835 | +0.011 [-0.016, +0.039] | +0.046 [-0.015, +0.115] | not recovered |
| mud_s1_rc | clean | 0.719 | 0.821 | 0.801 | 0.828 | +0.007 [-0.021, +0.037] | +0.027 [-0.021, +0.085] | not recovered |
| mud_s2 | degraded | 0.580 | 0.761 | 0.718 | 0.759 | -0.002 [-0.031, +0.026] | +0.042 [-0.014, +0.100] | not recovered |
| mud_s2_rc | clean | 0.580 | 0.790 | 0.743 | 0.790 | -0.000 [-0.028, +0.026] | +0.046 [-0.001, +0.103] | not recovered |
| mud_s3 | degraded | 0.284 | 0.106 | 0.354 | 0.249 | +0.143 [+0.082, +0.199] | -0.105 [-0.199, -0.016] | partial |
| mud_s3_rc | clean | 0.284 | 0.552 | 0.464 | 0.584 | +0.032 [-0.012, +0.077] | +0.119 [+0.060, +0.192] | not recovered |
| mud_s4 | degraded | 0.026 | 0.027 | 0.031 | 0.016 | -0.010 [-0.035, +0.007] | -0.014 [-0.042, +0.009] | not recovered |
| mud_s4_rc | clean | 0.026 | 0.237 | 0.120 | 0.224 | -0.013 [-0.063, +0.043] | +0.103 [+0.044, +0.168] | not recovered |

**Reference: clean and night (radar clean by construction)**

| Row | Radar | AP C | AP C+R-GRT | AP C+R-CFAR | AP finetuned | finetuned - C+R-GRT [95 % CI] | finetuned - C+R-CFAR [95 % CI] | Reading |
|---|---|---|---|---|---|---|---|---|
| clean | clean | 0.792 | 0.854 | 0.854 | 0.860 | +0.006 [-0.010, +0.023] | +0.006 [-0.039, +0.066] | not recovered |
| night_s1 | clean | 0.792 | 0.856 | 0.846 | 0.849 | -0.007 [-0.034, +0.023] | +0.003 [-0.047, +0.071] | not recovered |
| night_s2 | clean | 0.685 | 0.819 | 0.804 | 0.815 | -0.004 [-0.035, +0.025] | +0.011 [-0.043, +0.077] | not recovered |
| night_s3 | clean | 0.437 | 0.689 | 0.653 | 0.684 | -0.005 [-0.046, +0.034] | +0.031 [-0.036, +0.101] | not recovered |
| night_s4 | clean | 0.141 | 0.481 | 0.290 | 0.401 | -0.080 [-0.140, -0.022] | +0.111 [+0.032, +0.190] | not recovered |

**One sensor absent**

| Row | Radar | AP C | AP C+R-GRT | AP C+R-CFAR | AP finetuned | finetuned - C+R-GRT [95 % CI] | finetuned - C+R-CFAR [95 % CI] | Reading |
|---|---|---|---|---|---|---|---|---|
| camera_absent | clean | - | 0.015 | 0.000 | 0.112 | +0.097 [+0.046, +0.175] | +0.112 [+0.057, +0.198] | recovered |
| radar_absent | absent | 0.792 | 0.284 | 0.731 | 0.663 | +0.380 [+0.265, +0.492] | -0.068 [-0.152, +0.027] | partial |

## Radar cost (not pre-registered, descriptive)

Cost = AP(row) - AP(row_rc): the same frames and camera degradation, radar degraded vs clean. Same bootstrap weights as above.
`explore/robust_ft/gap.py`, output `results/radar_cost_fifth_s0.json`.

| Row | C+R-GRT cost [95 % CI] | finetuned cost [95 % CI] | C+R-CFAR cost [95 % CI] | change of cost, finetuned - C+R-GRT [95 % CI] |
|---|---|---|---|---|
| rain_s3 | -0.066 [-0.106, -0.030] | -0.042 [-0.081, -0.011] | +0.011 [-0.009, +0.032] | +0.023 [-0.009, +0.052] |
| rain_s4 | -0.109 [-0.165, -0.060] | -0.113 [-0.170, -0.068] | -0.000 [-0.031, +0.025] | -0.004 [-0.054, +0.039] |
| snow_s3 | -0.014 [-0.036, +0.008] | +0.008 [-0.020, +0.033] | +0.006 [+0.000, +0.015] | +0.022 [-0.005, +0.049] |
| snow_s4 | -0.023 [-0.051, +0.003] | +0.014 [-0.010, +0.034] | -0.005 [-0.028, +0.014] | +0.036 [+0.007, +0.065] |
| mud_s3 | -0.447 [-0.553, -0.341] | -0.335 [-0.433, -0.240] | -0.110 [-0.164, -0.064] | +0.112 [+0.037, +0.181] |
| smoke_s3 | +0.003 [-0.013, +0.020] | +0.008 [-0.012, +0.024] | -0.007 [-0.024, +0.003] | +0.004 [-0.022, +0.027] |

## What ran

- **Recipe** as pre-registered: start `$V5_ROOT/runs/cr_grt_fifth_s0/final.pt`, every weight of `SimpleBEVDet("grt")` trained, 5,000
  steps x 40 frames on fifth's 43,680 clean training frames under the v5r option C mixture (rain / snow S1-S2 for camera and radar
  together, clean p 0.25, modality dropout p 0.5), AdamW, LR 1e-4 OneCycle, bf16. Final weights sha256 `8c1eb323deed…`. Code: `explore/robust_ft/cr_grt_ft.py`
  (commit d01660ba), tests `tests/test_cr_grt_ft.py`.
- **Forwards** on fifth's validation label rows (NMS radius) and the test label rows of all 39 rows C+R-GRT has (106,275 frames).
- **Card and tenants.** GPU 2 (Blackwell), after cr_cfar central was trained and forwarded (P3 GPU 2 DONE, 12:54 CST). Quiet rule held at
  each start (foreign memory 2.9 GB, flat); memory cap 35 GB training / 45 GB forwards; the neighbour guard logged 159 samples, tenant memory
  at 2.88-2.91 GB except in the first minutes of a stage (as low as 0.2 GB while our own allocation was still being counted), **no
  neighbour stop**. Nothing formal was delayed or written: outputs are under
  `$IQ1M_DATA/explore/cr-grt-robust-ft/` only.
- **Times** (CST = UTC+8 / EST = UTC-5): first process 13:13-13:23 CST (00:13-00:23 EST), stopped by its rate check; amendment 1
  committed and pushed 13:26 CST (00:26 EST); training resumed from step 250 13:45-15:54 CST (00:45-02:54 EST); forwards 15:54-16:34 CST
  (02:54-03:34 EST); CPU scoring done 17:02 CST (04:02 EST).
- **GPU-h booked on `explore` under `cr-grt-robust-ft`: 2.97 of 3.5** (train 0.17 + 2.15, forward val 0.07, forward test 0.59). API $0.

### The rate-check stop (amendment 1)

The first process's check at step 250 measured 0.452 steps/s from the process start, including the loader warm-up (0.21 steps/s at step
50), and projected 3.77 GPU-h, so it stopped and saved `last.pt` as the rule says. Over steps 200-250 it ran at 0.63 steps/s. Amendment 1
(pre-registration, commit d01660ba) measures the rate over steps 150-250 of a process; the resumed process read 0.633 steps/s, projected
2.99 GPU-h, and the run ended at 2.97. The amendment changed only that check; `run_config.json` keeps both code hashes.

## Not shown

- No second seed, no other fold (ptbreeze and central were not approved); no C+R-CFAR finetune, so there is no like-for-like C+R-CFAR
  robust baseline. The C+R-CFAR column here is clean-trained.
- No recipe that degrades radar alone, which would isolate the GRT-map question the rain rows leave open.
- Vehicle class, far bucket and S1-S3 scorings were not read. Detection AP only; no Chamfer.
- The radar-cost table was not pre-registered.
- Not a comparable column: different schedule (5k extra steps at a lower LR) from the registered columns and the v5r design.
