# Robust C+R pair (v5r option C): C+R-GRT_r and C+R-CFAR_r, fifth, seed 0 (2026-11-25, Eng; interim, exploratory: one fold, one seed, robust-trained)

**Interim, exploratory (v5 section 17.5): one fold, one seed, robust-trained.** The clean-trained v5 tables stay primary. The pair and its reading rule were registered before any output of these columns (`docs/designs/v5-robust-train.md` section 0a, Po-Lin "批准 42", 2026-11-23 05:20 CST = 11/22 16:20 EST), and this table is scored by that rule unchanged. Amendment 2 (section 0b) changed only the training memory cap (45 GB), the card order and the resume after contention stops; no recipe, input, hash or reading rule.

- **Columns.** `cr_grt_v5r` (C+R-GRT_r: frozen GRT occupancy map, one frame) and `cr_cfar_v5r` (C+R-CFAR_r: CFAR meta, 5 sweeps). Each mirrors its clean-trained column (`cr_grt`, `cr_cfar`): the same network, released init, 25,000 steps, final weights and frame draws. Option C as for the C+L columns: seen conditions rain and snow S1, S2 with camera and radar degraded together, clean with p 0.25, one modality dropped with p 0.5.
- **Cell.** VRU near detection AP (det-v1 matching, 101-point AP), the S0 point, its 95 % interval (paired 10 s block bootstrap, 219 blocks) and the range of the S0 to S3 points. Margin 0.05; words only when S0 to S3 agree; skill guard at the prior's AP + 0.05 (VRU prior 0.003). NMS radius from `val_clean`: VRU 1.0, vehicle 2.0 for all four columns. Vehicle near is the secondary table.
- **Row classes.** Seen: rain, snow S1, S2 (and camera_absent, radar_absent). Held out, severity: rain, snow S3, S4. Held out, near family (weak): smoke S1 to S4. Held out, far family: mud S1 to S4. Reference only, not trained: clean, night S1 to S4. Descriptive: the `_rc` rows (radar clean).
- **What was scored.** `bash scripts/run_v5r_cr.sh score` (`scripts/v5r_cr_contrast.py`, CPU only) and `chart` (`eval/v5r_cr_chart.py`). Final folds (edgewood, shadyside.west) were not read.
- **Output files.** `$V5_ROOT/v5r/cr/results/v5r_cr_fifth_s0.json` (sha256 `6e4aa7dc9e993782…`), `.md` (`b6c9e8a495da33ad…`), `.png` (`d94ee0a82371840d…`, copied to `slide_figs/v5r_cr/`). The full table at the end is that `.md`.
- **Provenance.** Labels `det-gt-v1-dev` (MANIFEST `8c3c3f45…`, not provisional), config `ceca7e99…`, strata `7757c245…`, v5 fingerprint `384d484897ee`.

**Summary figure.** `slide_figs/v5r_cr/v5r_cr_fifth_s0.png` (1920 × 1080, outside the repo): top, GRT_r − CFAR_r per row with the clean-trained pair beside it; bottom, the radar cost of each column on the weather rows.

## Headlines (VRU near)

### (a) Primary: C+R-GRT_r minus C+R-CFAR_r

On the 12 held-out rows, robust training leaves **no row where GRT is needed**: 10 unresolved, 1 "CFAR good enough" (snow S4), 1 no skill (mud S4). Clean-trained, the same rows read 3 GRT needed (snow S4, smoke S3, smoke S4), 4 CFAR good enough, 4 unresolved, 1 no skill. The interval is above 0 on 2 robust rows (smoke S4 and mud S4, both near the floor), below the margin.

| Row | Class | AP GRT_r | AP CFAR_r | GRT_r − CFAR_r | Words | Clean-trained GRT − CFAR | Words |
|---|---|---|---|---|---|---|---|
| rain S3 | held out, severity | 0.774 | 0.750 | +0.024 [−0.029, +0.079] | unresolved | −0.058 [−0.112, +0.007] | CFAR good enough |
| rain S4 | held out, severity | 0.640 | 0.647 | −0.007 [−0.084, +0.069] | unresolved | −0.078 [−0.138, −0.006] | CFAR good enough |
| snow S3 | held out, severity | 0.834 | 0.797 | +0.037 [−0.016, +0.087] | unresolved | +0.027 [−0.032, +0.105] | unresolved |
| snow S4 | held out, severity | 0.799 | 0.822 | −0.023 [−0.071, +0.020] | CFAR good enough | +0.138 [+0.057, +0.227] | GRT needed |
| smoke S3 | held out, weak | 0.658 | 0.601 | +0.057 [−0.002, +0.120] | unresolved | +0.253 [+0.170, +0.346] | GRT needed |
| mud S3 | held out, far | 0.330 | 0.325 | +0.004 [−0.057, +0.061] | unresolved | −0.249 [−0.357, −0.139] | CFAR good enough |
| clean | reference | 0.831 | 0.820 | +0.011 [−0.044, +0.059] | unresolved | −0.000 [−0.054, +0.068] | unresolved |
| night S4 | reference | 0.047 | 0.048 | −0.001 [−0.027, +0.024] | no skill | +0.191 [+0.115, +0.274] | GRT needed |

- **Family means (S1 to S4, D2's form, not a D2 verdict).** Rain +0.011 [−0.020, +0.047] CFAR good enough; snow +0.006 [−0.040, +0.041] CFAR good enough; smoke +0.025 [−0.001, +0.048] unresolved; mud +0.023 [+0.000, +0.047] CFAR good enough. Clean-trained: −0.040, +0.038, +0.116 (GRT needed), −0.043.
- **Readings (applied mechanically, section 0a).** On no held-out family does GRT carry information CFAR lacks, is the gain the camera branch's, or is CFAR good enough by the family rule: every reading is "no".
- **Vehicle near (secondary).** "CFAR good enough" on all 12 held-out rows; the interval is below 0 on 4 (rain S4 −0.036, smoke S3 −0.071, mud S3 −0.059, mud S4 −0.122). Clean-trained, mud S3 and S4 read GRT needed (+0.161, +0.225).

### (b) Radar cost, AP(row) − AP(row_rc), descriptive

After robust training, degraded radar costs **neither column more than 0.021 AP on any weather row**; clean-trained, it cost C+R-GRT up to 0.447.

| Row | GRT_r | CFAR_r | GRT (clean-trained) | CFAR (clean-trained) |
|---|---|---|---|---|
| rain S3 | +0.002 [−0.014, +0.015] | −0.012 [−0.033, +0.001] | −0.066 [−0.106, −0.030] | +0.011 [−0.009, +0.032] |
| rain S4 | +0.019 [+0.001, +0.045] | −0.010 [−0.029, +0.004] | −0.109 [−0.165, −0.060] | −0.000 [−0.031, +0.025] |
| snow S3 | −0.002 [−0.015, +0.005] | −0.010 [−0.031, −0.001] | −0.014 [−0.036, +0.008] | +0.006 [+0.000, +0.015] |
| snow S4 | −0.001 [−0.017, +0.017] | −0.002 [−0.018, +0.005] | −0.023 [−0.051, +0.003] | −0.005 [−0.028, +0.014] |
| mud S3 | −0.000 [−0.013, +0.015] | +0.019 [−0.003, +0.052] | −0.447 [−0.553, −0.341] | −0.110 [−0.164, −0.064] |
| mud S4 | +0.005 [+0.000, +0.013] | +0.001 [−0.000, +0.005] | −0.210 [−0.287, −0.133] | −0.090 [−0.147, −0.047] |

- Change of cost from robust training: GRT rain S3 +0.067 [+0.036, +0.107], rain S4 +0.127 [+0.075, +0.187], mud S3 +0.446 [+0.342, +0.555], mud S4 +0.215 [+0.137, +0.294]; CFAR mud S3 +0.129, mud S4 +0.091.
- **What this means for the camera-branch question.** Robust GRT_r and CFAR_r score the same with degraded or clean radar, and on radar_absent they score as on clean (GRT_r 0.834 vs 0.831, CFAR_r 0.810 vs 0.820). So on VRU near the robust pair leans on the camera; robust training removed the radar's cost rather than adding radar information. Descriptive, not a registered statement.

### (c) Robust minus clean-trained, same column

| Row | GRT_r − GRT | Words | CFAR_r − CFAR | Words |
|---|---|---|---|---|
| rain S3 | +0.088 [+0.020, +0.154] | unresolved | +0.006 [−0.049, +0.070] | unresolved |
| rain S4 | +0.129 [+0.010, +0.250] | unresolved | +0.059 [+0.006, +0.124] | unresolved |
| snow S4 | +0.173 [+0.077, +0.272] | robust training helps | +0.334 [+0.237, +0.433] | robust training helps |
| smoke S3 | +0.124 [+0.053, +0.193] | robust training helps | +0.321 [+0.249, +0.404] | robust training helps |
| mud S3 | +0.224 [+0.140, +0.322] | robust training helps | −0.029 [−0.100, +0.057] | unresolved |
| clean | −0.023 [−0.086, +0.034] | no gain at the margin | −0.034 [−0.085, +0.021] | no gain at the margin |
| night S3 | −0.407 [−0.510, −0.276] | costs AP | −0.314 [−0.373, −0.236] | costs AP |
| night S4 | −0.434 [−0.541, −0.320] | costs AP | −0.242 [−0.330, −0.146] | costs AP |

- **Robust training costs AP on night S3 and S4 for both columns** (D3-form statement, under all of S0 to S3), as it did for the C+L columns (`docs/results/v5r-fifth-s0.md`); night S4 VRU AP falls to 0.047 / 0.048. Also on GRT_r smoke S4 (−0.148) and on the `_rc` mud rows. Cause not separated.
- The large gains on held-out rows are in both columns, CFAR's often larger (snow S4, smoke S2, S3), which is why (a) moves towards 0.
- camera_absent: +0.409 (GRT) and +0.498 (CFAR); radar_absent: +0.550 (GRT) and +0.079 (CFAR), from modality dropout.

## Runs and budget (ledger `v5rcr`: 25.95 GPU-h of 42, hard stop 42)

| Item | GPU-h |
|---|---|
| Smoke tests (both columns) | 0.32 |
| `cr_grt_v5r` training (4 segments: 35 GB cap to step 3000, 60 GB cap 2500 to 3500, 45 GB cap 3500 to 7650, 7500 to 25,000) | 12.80 |
| Validation-peak diagnostic | 0.05 |
| `cr_cfar_v5r` training (2 segments) | 11.49 |
| Forwards (val + test, both columns) | 1.29 |
| **Total** | **25.95** |

- `cr_grt_v5r`: rate-guard stop at 09:11 CST 11/23 under the 35 GB cap (slow validation, section 0b); resumed under 60 GB, then 45 GB on GPU 3; contention-watchdog stop at 13:10 CST 11/23 when GPU 3's tenant started computing (8.6 GB, up to 100 %); resumed from step 7500 on GPU 2 at 00:28 CST 11/24 by the waiter (section 0b item 5); trained 08:29 CST 11/24 (19:29 EST 11/23), last window 0.616 steps/s.
- `cr_cfar_v5r`: neighbour-guard stop on GPU 3 at 13:43 CST 11/24 (tenant grew from 7 MiB to 14 GB); resumed on GPU 2 at 15:45 CST; trained 02:09 CST 11/25 (13:09 EST 11/24), last window 0.619 steps/s. Peak memory 38.9 GB under the 45 GB cap.
- Final pair projection before the last forwards: 26.14 GPU-h (training stop 41.3).
- Steps lost to stops: 3000 to 2500 and 7650 to 7500 for `cr_grt_v5r`, 500 or fewer per stop otherwise. Resume runs the same code and draws; resume vs uninterrupted is not checked.

## Not checked
- Other folds and seeds; the equal-frame controls; robust GRT finetuning.
- Resume vs an uninterrupted run.
- The cause of the night cost of robust training.
- Whether the robust pair uses radar at all on VRU beyond what radar_absent suggests (no ablation was registered).

## Full table (`v5r_cr_fifth_s0.md`)

**Interim, exploratory: one fold, one seed, robust-trained (v5r option C, C+R).** Fold fifth, seed 0, near. Cells: S0 point [S0 95 % CI] (range of the S0-S3 points); words at margin 0.05 when S0-S3 agree (v5's cell rule, skill guard). VRU near is the rule; vehicle near is secondary.

### vru near (a): C+R-GRT_r - C+R-CFAR_r (prior 0.003)

| Class | Row | AP GRT_r | AP CFAR_r | GRT_r - CFAR_r | Words | AP GRT | AP CFAR | GRT - CFAR (clean-trained) | Words |
|---|---|---|---|---|---|---|---|---|---|
| not trained, reference | clean | 0.831 | 0.820 | +0.011 [-0.044, +0.059] (+0.011..+0.015) | unresolved | 0.854 | 0.854 | -0.000 [-0.054, +0.068] (-0.000..+0.011) | unresolved |
| not trained, reference | night_s1 | 0.835 | 0.796 | +0.039 [-0.003, +0.084] (+0.035..+0.039) | unresolved | 0.856 | 0.846 | +0.010 [-0.051, +0.086] (+0.010..+0.020) | unresolved |
| not trained, reference | night_s2 | 0.752 | 0.703 | +0.049 [-0.007, +0.118] (+0.047..+0.049) | unresolved | 0.819 | 0.804 | +0.015 [-0.046, +0.098] (+0.015..+0.022) | unresolved |
| not trained, reference | night_s3 | 0.283 | 0.339 | -0.057 [-0.130, +0.015] (-0.058..-0.057) | CFAR good enough | 0.689 | 0.653 | +0.036 [-0.041, +0.117] (+0.036..+0.038) | unresolved |
| not trained, reference | night_s4 | 0.047 | 0.048 | -0.001 [-0.027, +0.024] (-0.001..-0.000) | no skill | 0.481 | 0.290 | +0.191 [+0.115, +0.274] (+0.187..+0.191) | GRT needed |
| seen | rain_s1 | 0.838 | 0.824 | +0.014 [-0.014, +0.045] (+0.014..+0.017) | CFAR good enough | 0.848 | 0.842 | +0.006 [-0.052, +0.073] (+0.006..+0.013) | unresolved |
| seen | rain_s2 | 0.808 | 0.793 | +0.015 [-0.039, +0.069] (+0.015..+0.017) | unresolved | 0.785 | 0.813 | -0.028 [-0.081, +0.029] (-0.028..-0.027) | CFAR good enough |
| held out, severity | rain_s3 | 0.774 | 0.750 | +0.024 [-0.029, +0.079] (+0.024..+0.025) | unresolved | 0.687 | 0.745 | -0.058 [-0.112, +0.007] (-0.058..-0.058) | CFAR good enough |
| held out, severity | rain_s4 | 0.640 | 0.647 | -0.007 [-0.084, +0.069] (-0.008..-0.005) | unresolved | 0.510 | 0.589 | -0.078 [-0.138, -0.006] (-0.086..-0.078) | CFAR good enough |
| seen | snow_s1 | 0.819 | 0.836 | -0.017 [-0.083, +0.037] (-0.017..-0.012) | CFAR good enough | 0.828 | 0.831 | -0.003 [-0.065, +0.067] (-0.003..+0.005) | unresolved |
| seen | snow_s2 | 0.835 | 0.809 | +0.026 [-0.041, +0.085] (+0.026..+0.028) | unresolved | 0.787 | 0.798 | -0.011 [-0.058, +0.043] (-0.011..-0.006) | unresolved |
| held out, severity | snow_s3 | 0.834 | 0.797 | +0.037 [-0.016, +0.087] (+0.037..+0.039) | unresolved | 0.716 | 0.689 | +0.027 [-0.032, +0.105] (+0.027..+0.030) | unresolved |
| held out, severity | snow_s4 | 0.799 | 0.822 | -0.023 [-0.071, +0.020] (-0.023..-0.020) | CFAR good enough | 0.626 | 0.488 | +0.138 [+0.057, +0.227] (+0.138..+0.138) | GRT needed |
| held out, near family (weak) | smoke_s1 | 0.813 | 0.810 | +0.003 [-0.063, +0.054] (+0.003..+0.004) | unresolved | 0.787 | 0.794 | -0.007 [-0.048, +0.042] (-0.007..-0.002) | CFAR good enough |
| held out, near family (weak) | smoke_s2 | 0.777 | 0.769 | +0.008 [-0.040, +0.059] (+0.008..+0.017) | unresolved | 0.682 | 0.619 | +0.063 [+0.006, +0.134] (+0.063..+0.063) | unresolved |
| held out, near family (weak) | smoke_s3 | 0.658 | 0.601 | +0.057 [-0.002, +0.120] (+0.056..+0.057) | unresolved | 0.534 | 0.280 | +0.253 [+0.170, +0.346] (+0.249..+0.254) | GRT needed |
| held out, near family (weak) | smoke_s4 | 0.087 | 0.053 | +0.034 [+0.011, +0.058] (+0.033..+0.034) | unresolved | 0.234 | 0.078 | +0.156 [+0.087, +0.233] (+0.152..+0.156) | GRT needed |
| held out, far family | mud_s1 | 0.778 | 0.743 | +0.035 [-0.009, +0.083] (+0.035..+0.038) | unresolved | 0.824 | 0.789 | +0.035 [-0.029, +0.104] (+0.035..+0.038) | unresolved |
| held out, far family | mud_s2 | 0.658 | 0.630 | +0.028 [-0.018, +0.075] (+0.028..+0.029) | unresolved | 0.761 | 0.718 | +0.044 [-0.006, +0.098] (+0.035..+0.044) | unresolved |
| held out, far family | mud_s3 | 0.330 | 0.325 | +0.004 [-0.057, +0.061] (+0.004..+0.004) | unresolved | 0.106 | 0.354 | -0.249 [-0.357, -0.139] (-0.249..-0.243) | CFAR good enough |
| held out, far family | mud_s4 | 0.046 | 0.020 | +0.026 [+0.000, +0.051] (+0.026..+0.026) | no skill | 0.027 | 0.031 | -0.004 [-0.037, +0.029] (-0.004..-0.004) | no skill |
| seen (radar clean) | rain_s1_rc | 0.833 | 0.818 | +0.015 [-0.015, +0.048] (+0.015..+0.016) | CFAR good enough | 0.850 | 0.842 | +0.008 [-0.044, +0.078] (+0.008..+0.021) | unresolved |
| seen (radar clean) | rain_s2_rc | 0.807 | 0.814 | -0.007 [-0.054, +0.042] (-0.007..-0.005) | CFAR good enough | 0.806 | 0.806 | +0.001 [-0.056, +0.074] (+0.001..+0.009) | unresolved |
| held out, severity (radar clean) | rain_s3_rc | 0.773 | 0.763 | +0.010 [-0.044, +0.061] (+0.010..+0.010) | unresolved | 0.752 | 0.734 | +0.019 [-0.041, +0.091] (+0.018..+0.028) | unresolved |
| held out, severity (radar clean) | rain_s4_rc | 0.621 | 0.657 | -0.036 [-0.115, +0.042] (-0.036..-0.033) | CFAR good enough | 0.619 | 0.589 | +0.030 [-0.035, +0.101] (+0.030..+0.030) | unresolved |
| seen (radar clean) | snow_s1_rc | 0.821 | 0.828 | -0.007 [-0.071, +0.054] (-0.007..-0.003) | unresolved | 0.823 | 0.830 | -0.007 [-0.065, +0.070] (-0.007..+0.002) | unresolved |
| seen (radar clean) | snow_s2_rc | 0.833 | 0.814 | +0.019 [-0.063, +0.074] (+0.019..+0.023) | unresolved | 0.787 | 0.788 | -0.002 [-0.048, +0.056] (-0.002..+0.006) | unresolved |
| held out, severity (radar clean) | snow_s3_rc | 0.836 | 0.807 | +0.028 [-0.043, +0.086] (+0.028..+0.031) | unresolved | 0.729 | 0.683 | +0.047 [-0.012, +0.125] (+0.047..+0.053) | unresolved |
| held out, severity (radar clean) | snow_s4_rc | 0.801 | 0.824 | -0.023 [-0.075, +0.018] (-0.023..-0.022) | CFAR good enough | 0.649 | 0.493 | +0.155 [+0.072, +0.250] (+0.155..+0.159) | GRT needed |
| held out, near family (weak) (radar clean) | smoke_s1_rc | 0.810 | 0.819 | -0.009 [-0.072, +0.036] (-0.010..-0.009) | CFAR good enough | 0.776 | 0.796 | -0.020 [-0.062, +0.037] (-0.020..-0.013) | CFAR good enough |
| held out, near family (weak) (radar clean) | smoke_s2_rc | 0.771 | 0.768 | +0.003 [-0.046, +0.046] (+0.003..+0.011) | unresolved | 0.682 | 0.618 | +0.064 [+0.008, +0.135] (+0.064..+0.064) | unresolved |
| held out, near family (weak) (radar clean) | smoke_s3_rc | 0.664 | 0.586 | +0.077 [+0.009, +0.154] (+0.077..+0.077) | unresolved | 0.530 | 0.287 | +0.243 [+0.159, +0.337] (+0.238..+0.243) | GRT needed |
| held out, near family (weak) (radar clean) | smoke_s4_rc | 0.087 | 0.053 | +0.034 [+0.010, +0.058] (+0.033..+0.034) | unresolved | 0.222 | 0.077 | +0.144 [+0.081, +0.217] (+0.143..+0.145) | GRT needed |
| held out, far family (radar clean) | mud_s1_rc | 0.786 | 0.748 | +0.038 [-0.003, +0.081] (+0.038..+0.041) | unresolved | 0.821 | 0.801 | +0.020 [-0.038, +0.083] (+0.020..+0.025) | unresolved |
| held out, far family (radar clean) | mud_s2_rc | 0.657 | 0.643 | +0.014 [-0.024, +0.055] (+0.014..+0.017) | unresolved | 0.790 | 0.743 | +0.046 [+0.002, +0.107] (+0.046..+0.050) | unresolved |
| held out, far family (radar clean) | mud_s3_rc | 0.330 | 0.306 | +0.024 [-0.021, +0.070] (+0.023..+0.024) | unresolved | 0.552 | 0.464 | +0.088 [+0.027, +0.155] (+0.085..+0.088) | unresolved |
| held out, far family (radar clean) | mud_s4_rc | 0.041 | 0.020 | +0.022 [-0.002, +0.044] (+0.022..+0.022) | no skill | 0.237 | 0.120 | +0.117 [+0.052, +0.185] (+0.117..+0.117) | GRT needed |
| seen | camera_absent | 0.424 | 0.498 | -0.074 [-0.181, +0.019] (-0.084..-0.073) | CFAR good enough | 0.015 | 0.000 | +0.015 [+0.007, +0.033] (+0.015..+0.015) | no skill |
| seen | radar_absent | 0.834 | 0.810 | +0.024 [-0.021, +0.072] (+0.024..+0.028) | unresolved | 0.284 | 0.731 | -0.448 [-0.561, -0.321] (-0.448..-0.443) | CFAR good enough |

### vru near: families (held-out rows; the S1-S4 mean in D2's form, not a D2 verdict)

| Family | Held-out rows | (a) robust | (a) clean-trained | (c) GRT_r - GRT | (c) CFAR_r - CFAR | S1-S4 mean class | mean GRT_r - CFAR_r | Words | mean GRT - CFAR | Words |
|---|---|---|---|---|---|---|---|---|---|---|
| rain | rain_s3, rain_s4 | unresolved | CFAR good enough | unresolved | unresolved | mixed (S1, S2 seen; S3, S4 held out) | +0.011 [-0.020, +0.047] (+0.011..+0.013) | CFAR good enough | -0.040 [-0.085, +0.012] (-0.040..-0.039) | CFAR good enough |
| snow | snow_s3, snow_s4 | mixed (CFAR good enough 1, unresolved 1) | mixed (GRT needed 1, unresolved 1) | mixed (robust training helps 1, unresolved 1) | mixed (robust training helps 1, unresolved 1) | mixed (S1, S2 seen; S3, S4 held out) | +0.006 [-0.040, +0.041] (+0.006..+0.009) | CFAR good enough | +0.038 [-0.013, +0.097] (+0.038..+0.042) | unresolved |
| smoke | smoke_s1, smoke_s2, smoke_s3, smoke_s4 | unresolved | mixed (CFAR good enough 1, GRT needed 2, unresolved 1) | mixed (no gain at the margin 1, robust training helps 1, unresolved 2) | mixed (no gain at the margin 1, robust training helps 2, unresolved 1) | held out | +0.025 [-0.001, +0.048] (+0.025..+0.028) | unresolved | +0.116 [+0.070, +0.170] (+0.115..+0.116) | GRT needed |
| mud | mud_s1, mud_s2, mud_s3, mud_s4 | unresolved | mixed (CFAR good enough 1, no skill 1, unresolved 2) | mixed (no gain at the margin 2, no skill 1, robust training helps 1) | mixed (no gain at the margin 2, no skill 1, unresolved 1) | held out | +0.023 [+0.000, +0.047] (+0.023..+0.024) | CFAR good enough | -0.043 [-0.080, -0.003] (-0.043..-0.043) | CFAR good enough |

### vru near (b): radar cost AP(row) - AP(row_rc), S0 [95 %]; descriptive

| Class | Row | GRT_r | CFAR_r | GRT | CFAR | change GRT (r - clean) | change CFAR (r - clean) | GRT - CFAR cost, robust | GRT - CFAR cost, clean-trained |
|---|---|---|---|---|---|---|---|---|---|
| seen | rain_s1 | +0.005 [-0.001, +0.023] | +0.007 [+0.001, +0.021] | -0.002 [-0.041, +0.033] | -0.000 [-0.016, +0.013] | +0.007 [-0.028, +0.053] | +0.007 [-0.007, +0.029] | -0.001 [-0.018, +0.018] | -0.002 [-0.041, +0.031] |
| seen | rain_s2 | +0.001 [-0.001, +0.005] | -0.021 [-0.046, +0.001] | -0.022 [-0.068, +0.012] | +0.007 [-0.013, +0.024] | +0.023 [-0.012, +0.069] | -0.027 [-0.045, -0.008] | +0.022 [+0.000, +0.047] | -0.028 [-0.076, +0.012] |
| held out, severity | rain_s3 | +0.002 [-0.014, +0.015] | -0.012 [-0.033, +0.001] | -0.066 [-0.106, -0.030] | +0.011 [-0.009, +0.032] | +0.067 [+0.036, +0.107] | -0.023 [-0.050, +0.000] | +0.014 [-0.007, +0.040] | -0.077 [-0.114, -0.042] |
| held out, severity | rain_s4 | +0.019 [+0.001, +0.045] | -0.010 [-0.029, +0.004] | -0.109 [-0.165, -0.060] | -0.000 [-0.031, +0.025] | +0.127 [+0.075, +0.187] | -0.010 [-0.043, +0.027] | +0.028 [+0.003, +0.060] | -0.109 [-0.162, -0.053] |
| seen | snow_s1 | -0.002 [-0.006, -0.000] | +0.007 [-0.004, +0.035] | +0.005 [-0.025, +0.036] | +0.001 [-0.010, +0.012] | -0.007 [-0.038, +0.021] | +0.006 [-0.011, +0.035] | -0.010 [-0.038, +0.003] | +0.004 [-0.031, +0.043] |
| seen | snow_s2 | +0.002 [-0.010, +0.022] | -0.005 [-0.026, +0.005] | +0.001 [-0.027, +0.024] | +0.010 [-0.003, +0.028] | +0.001 [-0.023, +0.038] | -0.014 [-0.040, +0.004] | +0.007 [-0.010, +0.037] | -0.009 [-0.036, +0.014] |
| held out, severity | snow_s3 | -0.002 [-0.015, +0.005] | -0.010 [-0.031, -0.001] | -0.014 [-0.036, +0.008] | +0.006 [+0.000, +0.015] | +0.012 [-0.013, +0.035] | -0.016 [-0.039, -0.004] | +0.008 [-0.010, +0.033] | -0.020 [-0.044, +0.002] |
| held out, severity | snow_s4 | -0.001 [-0.017, +0.017] | -0.002 [-0.018, +0.005] | -0.023 [-0.051, +0.003] | -0.005 [-0.028, +0.014] | +0.021 [-0.007, +0.055] | +0.003 [-0.024, +0.027] | +0.001 [-0.015, +0.022] | -0.018 [-0.051, +0.015] |
| held out, near family (weak) | smoke_s1 | +0.002 [-0.000, +0.005] | -0.010 [-0.029, +0.001] | +0.011 [-0.001, +0.025] | -0.002 [-0.016, +0.014] | -0.009 [-0.024, +0.004] | -0.008 [-0.032, +0.009] | +0.012 [+0.000, +0.032] | +0.013 [-0.009, +0.032] |
| held out, near family (weak) | smoke_s2 | +0.006 [-0.020, +0.038] | +0.001 [-0.002, +0.005] | -0.000 [-0.007, +0.007] | +0.001 [-0.002, +0.004] | +0.007 [-0.020, +0.040] | +0.000 [-0.004, +0.005] | +0.005 [-0.021, +0.036] | -0.001 [-0.008, +0.006] |
| held out, near family (weak) | smoke_s3 | -0.005 [-0.022, +0.004] | +0.015 [-0.004, +0.046] | +0.003 [-0.013, +0.020] | -0.007 [-0.024, +0.003] | -0.009 [-0.029, +0.009] | +0.022 [-0.004, +0.069] | -0.021 [-0.054, +0.003] | +0.010 [-0.010, +0.033] |
| held out, near family (weak) | smoke_s4 | -0.000 [-0.001, +0.001] | -0.000 [-0.001, +0.000] | +0.013 [-0.010, +0.037] | +0.001 [-0.003, +0.006] | -0.013 [-0.038, +0.010] | -0.001 [-0.006, +0.002] | -0.000 [-0.001, +0.002] | +0.012 [-0.011, +0.037] |
| held out, far family | mud_s1 | -0.008 [-0.020, +0.002] | -0.005 [-0.010, +0.001] | +0.003 [-0.014, +0.022] | -0.012 [-0.031, +0.003] | -0.011 [-0.027, +0.008] | +0.007 [-0.008, +0.026] | -0.003 [-0.016, +0.009] | +0.015 [-0.006, +0.036] |
| held out, far family | mud_s2 | +0.001 [-0.012, +0.010] | -0.013 [-0.033, -0.000] | -0.028 [-0.068, -0.002] | -0.026 [-0.060, +0.003] | +0.029 [+0.002, +0.069] | +0.012 [-0.023, +0.052] | +0.014 [-0.006, +0.035] | -0.003 [-0.046, +0.037] |
| held out, far family | mud_s3 | -0.000 [-0.013, +0.015] | +0.019 [-0.003, +0.052] | -0.447 [-0.553, -0.341] | -0.110 [-0.164, -0.064] | +0.446 [+0.342, +0.555] | +0.129 [+0.074, +0.191] | -0.019 [-0.064, +0.013] | -0.336 [-0.447, -0.223] |
| held out, far family | mud_s4 | +0.005 [+0.000, +0.013] | +0.001 [-0.000, +0.005] | -0.210 [-0.287, -0.133] | -0.090 [-0.147, -0.047] | +0.215 [+0.137, +0.294] | +0.091 [+0.047, +0.149] | +0.004 [-0.000, +0.009] | -0.120 [-0.179, -0.062] |

### vru near (c): robust - clean-trained, same column

| Class | Row | GRT_r - GRT | Words | Cost words | CFAR_r - CFAR | Words | Cost words |
|---|---|---|---|---|---|---|---|
| not trained, reference | clean | -0.023 [-0.086, +0.034] (-0.037..-0.023) | no gain at the margin | unresolved | -0.034 [-0.085, +0.021] (-0.042..-0.034) | no gain at the margin | unresolved |
| not trained, reference | night_s1 | -0.021 [-0.096, +0.042] (-0.039..-0.021) | no gain at the margin | unresolved | -0.050 [-0.108, +0.007] (-0.054..-0.050) | no gain at the margin | unresolved |
| not trained, reference | night_s2 | -0.067 [-0.129, -0.004] (-0.081..-0.067) | no gain at the margin | unresolved | -0.101 [-0.175, -0.015] (-0.106..-0.101) | no gain at the margin | unresolved |
| not trained, reference | night_s3 | -0.407 [-0.510, -0.276] (-0.409..-0.405) | no gain at the margin | robust training costs AP | -0.314 [-0.373, -0.236] (-0.314..-0.310) | no gain at the margin | robust training costs AP |
| not trained, reference | night_s4 | -0.434 [-0.541, -0.320] (-0.434..-0.426) | no gain at the margin | robust training costs AP | -0.242 [-0.330, -0.146] (-0.242..-0.239) | no gain at the margin | robust training costs AP |
| seen | rain_s1 | -0.010 [-0.066, +0.046] (-0.024..-0.010) | no gain at the margin | unresolved | -0.017 [-0.063, +0.034] (-0.027..-0.017) | no gain at the margin | unresolved |
| seen | rain_s2 | +0.023 [-0.028, +0.079] (+0.016..+0.023) | unresolved | no loss at the margin | -0.019 [-0.060, +0.026] (-0.028..-0.019) | no gain at the margin | unresolved |
| held out, severity | rain_s3 | +0.088 [+0.020, +0.154] (+0.080..+0.088) | unresolved | no loss at the margin | +0.006 [-0.049, +0.070] (-0.003..+0.006) | unresolved | unresolved |
| held out, severity | rain_s4 | +0.129 [+0.010, +0.250] (+0.128..+0.129) | unresolved | no loss at the margin | +0.059 [+0.006, +0.124] (+0.048..+0.059) | unresolved | no loss at the margin |
| seen | snow_s1 | -0.009 [-0.072, +0.044] (-0.023..-0.009) | no gain at the margin | unresolved | +0.004 [-0.038, +0.054] (-0.006..+0.004) | unresolved | unresolved |
| seen | snow_s2 | +0.047 [-0.020, +0.113] (+0.035..+0.047) | unresolved | no loss at the margin | +0.011 [-0.066, +0.085] (+0.001..+0.011) | unresolved | unresolved |
| held out, severity | snow_s3 | +0.118 [+0.023, +0.210] (+0.106..+0.118) | unresolved | no loss at the margin | +0.109 [+0.036, +0.185] (+0.096..+0.109) | unresolved | no loss at the margin |
| held out, severity | snow_s4 | +0.173 [+0.077, +0.272] (+0.168..+0.173) | robust training helps | no loss at the margin | +0.334 [+0.237, +0.433] (+0.327..+0.334) | robust training helps | no loss at the margin |
| held out, near family (weak) | smoke_s1 | +0.025 [-0.076, +0.102] (+0.013..+0.025) | unresolved | unresolved | +0.015 [-0.055, +0.092] (+0.006..+0.015) | unresolved | unresolved |
| held out, near family (weak) | smoke_s2 | +0.095 [-0.003, +0.187] (+0.095..+0.102) | unresolved | no loss at the margin | +0.150 [+0.068, +0.241] (+0.148..+0.150) | robust training helps | no loss at the margin |
| held out, near family (weak) | smoke_s3 | +0.124 [+0.053, +0.193] (+0.124..+0.125) | robust training helps | no loss at the margin | +0.321 [+0.249, +0.404] (+0.318..+0.321) | robust training helps | no loss at the margin |
| held out, near family (weak) | smoke_s4 | -0.148 [-0.231, -0.067] (-0.148..-0.145) | no gain at the margin | robust training costs AP | -0.026 [-0.069, +0.013] (-0.026..-0.026) | no gain at the margin | unresolved |
| held out, far family | mud_s1 | -0.046 [-0.111, +0.015] (-0.052..-0.046) | no gain at the margin | unresolved | -0.046 [-0.100, +0.011] (-0.052..-0.046) | no gain at the margin | unresolved |
| held out, far family | mud_s2 | -0.104 [-0.169, -0.039] (-0.104..-0.101) | no gain at the margin | unresolved | -0.088 [-0.155, -0.021] (-0.095..-0.088) | no gain at the margin | unresolved |
| held out, far family | mud_s3 | +0.224 [+0.140, +0.322] (+0.221..+0.224) | robust training helps | no loss at the margin | -0.029 [-0.100, +0.057] (-0.029..-0.027) | unresolved | unresolved |
| held out, far family | mud_s4 | +0.019 [-0.019, +0.060] (+0.019..+0.020) | no skill | no loss at the margin | -0.010 [-0.034, +0.018] (-0.010..-0.010) | no skill | no loss at the margin |
| seen (radar clean) | rain_s1_rc | -0.017 [-0.076, +0.031] (-0.039..-0.017) | no gain at the margin | unresolved | -0.024 [-0.076, +0.031] (-0.034..-0.024) | no gain at the margin | unresolved |
| seen (radar clean) | rain_s2_rc | +0.001 [-0.053, +0.047] (-0.017..+0.001) | no gain at the margin | unresolved | +0.008 [-0.035, +0.056] (-0.002..+0.008) | unresolved | no loss at the margin |
| held out, severity (radar clean) | rain_s3_rc | +0.020 [-0.045, +0.085] (+0.003..+0.020) | unresolved | unresolved | +0.029 [-0.027, +0.097] (+0.022..+0.029) | unresolved | no loss at the margin |
| held out, severity (radar clean) | rain_s4_rc | +0.002 [-0.105, +0.117] (-0.000..+0.002) | unresolved | unresolved | +0.068 [+0.004, +0.137] (+0.063..+0.068) | unresolved | no loss at the margin |
| seen (radar clean) | snow_s1_rc | -0.002 [-0.058, +0.043] (-0.017..-0.002) | no gain at the margin | unresolved | -0.002 [-0.058, +0.054] (-0.011..-0.002) | unresolved | unresolved |
| seen (radar clean) | snow_s2_rc | +0.046 [-0.017, +0.099] (+0.030..+0.046) | unresolved | no loss at the margin | +0.025 [-0.048, +0.102] (+0.014..+0.025) | unresolved | unresolved |
| held out, severity (radar clean) | snow_s3_rc | +0.107 [+0.018, +0.192] (+0.092..+0.107) | unresolved | no loss at the margin | +0.125 [+0.047, +0.216] (+0.113..+0.125) | unresolved | no loss at the margin |
| held out, severity (radar clean) | snow_s4_rc | +0.152 [+0.054, +0.249] (+0.145..+0.152) | unresolved | no loss at the margin | +0.331 [+0.227, +0.438] (+0.325..+0.331) | robust training helps | no loss at the margin |
| held out, near family (weak) (radar clean) | smoke_s1_rc | +0.034 [-0.057, +0.103] (+0.018..+0.034) | unresolved | unresolved | +0.023 [-0.040, +0.098] (+0.015..+0.023) | unresolved | no loss at the margin |
| held out, near family (weak) (radar clean) | smoke_s2_rc | +0.089 [-0.010, +0.180] (+0.089..+0.094) | unresolved | no loss at the margin | +0.150 [+0.066, +0.240] (+0.147..+0.150) | robust training helps | no loss at the margin |
| held out, near family (weak) (radar clean) | smoke_s3_rc | +0.133 [+0.056, +0.207] (+0.132..+0.133) | robust training helps | no loss at the margin | +0.299 [+0.207, +0.392] (+0.294..+0.299) | robust training helps | no loss at the margin |
| held out, near family (weak) (radar clean) | smoke_s4_rc | -0.135 [-0.214, -0.061] (-0.135..-0.134) | no gain at the margin | robust training costs AP | -0.025 [-0.067, +0.013] (-0.025..-0.024) | no gain at the margin | unresolved |
| held out, far family (radar clean) | mud_s1_rc | -0.035 [-0.105, +0.021] (-0.044..-0.035) | no gain at the margin | unresolved | -0.053 [-0.107, -0.005] (-0.060..-0.053) | no gain at the margin | unresolved |
| held out, far family (radar clean) | mud_s2_rc | -0.132 [-0.200, -0.074] (-0.143..-0.132) | no gain at the margin | robust training costs AP | -0.100 [-0.174, -0.033] (-0.111..-0.100) | no gain at the margin | unresolved |
| held out, far family (radar clean) | mud_s3_rc | -0.222 [-0.296, -0.145] (-0.222..-0.218) | no gain at the margin | robust training costs AP | -0.158 [-0.221, -0.083] (-0.158..-0.156) | no gain at the margin | robust training costs AP |
| held out, far family (radar clean) | mud_s4_rc | -0.196 [-0.277, -0.121] (-0.196..-0.194) | no gain at the margin | robust training costs AP | -0.101 [-0.161, -0.047] (-0.101..-0.099) | no gain at the margin | unresolved |
| seen | camera_absent | +0.409 [+0.254, +0.565] (+0.404..+0.410) | robust training helps | no loss at the margin | +0.498 [+0.339, +0.665] (+0.498..+0.503) | robust training helps | no loss at the margin |
| seen | radar_absent | +0.550 [+0.437, +0.653] (+0.543..+0.550) | robust training helps | no loss at the margin | +0.079 [+0.011, +0.146] (+0.072..+0.079) | unresolved | no loss at the margin |

### vehicle near (a): C+R-GRT_r - C+R-CFAR_r (prior 0.077)

| Class | Row | AP GRT_r | AP CFAR_r | GRT_r - CFAR_r | Words | AP GRT | AP CFAR | GRT - CFAR (clean-trained) | Words |
|---|---|---|---|---|---|---|---|---|---|
| not trained, reference | clean | 0.944 | 0.950 | -0.006 [-0.024, +0.018] (-0.006..-0.005) | CFAR good enough | 0.914 | 0.910 | +0.004 [-0.024, +0.039] (+0.004..+0.004) | CFAR good enough |
| not trained, reference | night_s1 | 0.942 | 0.946 | -0.004 [-0.021, +0.019] (-0.004..-0.002) | CFAR good enough | 0.912 | 0.903 | +0.009 [-0.021, +0.033] (+0.009..+0.009) | CFAR good enough |
| not trained, reference | night_s2 | 0.913 | 0.926 | -0.013 [-0.046, +0.008] (-0.013..-0.012) | CFAR good enough | 0.893 | 0.870 | +0.023 [-0.010, +0.063] (+0.023..+0.023) | unresolved |
| not trained, reference | night_s3 | 0.852 | 0.869 | -0.017 [-0.044, +0.018] (-0.017..-0.017) | CFAR good enough | 0.851 | 0.825 | +0.026 [-0.005, +0.058] (+0.025..+0.026) | unresolved |
| not trained, reference | night_s4 | 0.524 | 0.671 | -0.147 [-0.198, -0.097] (-0.147..-0.147) | CFAR good enough | 0.586 | 0.484 | +0.102 [+0.048, +0.154] (+0.102..+0.102) | unresolved |
| seen | rain_s1 | 0.942 | 0.940 | +0.002 [-0.019, +0.016] (+0.002..+0.003) | CFAR good enough | 0.884 | 0.907 | -0.023 [-0.051, +0.009] (-0.023..-0.023) | CFAR good enough |
| seen | rain_s2 | 0.935 | 0.941 | -0.005 [-0.025, +0.011] (-0.005..-0.004) | CFAR good enough | 0.818 | 0.822 | -0.004 [-0.036, +0.028] (-0.004..-0.004) | CFAR good enough |
| held out, severity | rain_s3 | 0.931 | 0.936 | -0.004 [-0.021, +0.013] (-0.004..-0.003) | CFAR good enough | 0.680 | 0.724 | -0.043 [-0.088, -0.005] (-0.043..-0.043) | CFAR good enough |
| held out, severity | rain_s4 | 0.896 | 0.932 | -0.036 [-0.060, -0.011] (-0.036..-0.036) | CFAR good enough | 0.389 | 0.433 | -0.044 [-0.085, -0.006] (-0.044..-0.044) | CFAR good enough |
| seen | snow_s1 | 0.944 | 0.940 | +0.003 [-0.018, +0.022] (+0.003..+0.003) | CFAR good enough | 0.855 | 0.868 | -0.013 [-0.041, +0.012] (-0.013..-0.013) | CFAR good enough |
| seen | snow_s2 | 0.934 | 0.941 | -0.006 [-0.026, +0.013] (-0.006..-0.005) | CFAR good enough | 0.754 | 0.804 | -0.049 [-0.075, -0.017] (-0.049..-0.049) | CFAR good enough |
| held out, severity | snow_s3 | 0.937 | 0.938 | -0.002 [-0.024, +0.020] (-0.002..-0.002) | CFAR good enough | 0.609 | 0.688 | -0.079 [-0.117, -0.034] (-0.079..-0.079) | CFAR good enough |
| held out, severity | snow_s4 | 0.922 | 0.908 | +0.014 [-0.013, +0.033] (+0.014..+0.014) | CFAR good enough | 0.422 | 0.465 | -0.044 [-0.094, +0.012] (-0.044..-0.044) | CFAR good enough |
| held out, near family (weak) | smoke_s1 | 0.947 | 0.950 | -0.003 [-0.011, +0.010] (-0.003..-0.003) | CFAR good enough | 0.804 | 0.825 | -0.020 [-0.051, +0.006] (-0.020..-0.020) | CFAR good enough |
| held out, near family (weak) | smoke_s2 | 0.939 | 0.929 | +0.010 [-0.012, +0.021] (+0.010..+0.010) | CFAR good enough | 0.589 | 0.570 | +0.018 [-0.020, +0.057] (+0.018..+0.018) | unresolved |
| held out, near family (weak) | smoke_s3 | 0.794 | 0.865 | -0.071 [-0.099, -0.035] (-0.071..-0.071) | CFAR good enough | 0.214 | 0.230 | -0.016 [-0.057, +0.035] (-0.016..-0.016) | CFAR good enough |
| held out, near family (weak) | smoke_s4 | 0.182 | 0.191 | -0.009 [-0.049, +0.033] (-0.009..-0.009) | CFAR good enough | 0.073 | 0.010 | +0.064 [+0.033, +0.102] (+0.064..+0.064) | no skill |
| held out, far family | mud_s1 | 0.916 | 0.917 | -0.000 [-0.017, +0.027] (-0.000..+0.001) | CFAR good enough | 0.864 | 0.861 | +0.002 [-0.021, +0.033] (+0.002..+0.002) | CFAR good enough |
| held out, far family | mud_s2 | 0.773 | 0.788 | -0.016 [-0.047, +0.010] (-0.016..-0.016) | CFAR good enough | 0.660 | 0.645 | +0.014 [-0.019, +0.055] (+0.014..+0.014) | unresolved |
| held out, far family | mud_s3 | 0.546 | 0.605 | -0.059 [-0.102, -0.016] (-0.059..-0.059) | CFAR good enough | 0.422 | 0.261 | +0.161 [+0.112, +0.217] (+0.161..+0.161) | GRT needed |
| held out, far family | mud_s4 | 0.155 | 0.277 | -0.122 [-0.181, -0.065] (-0.122..-0.122) | CFAR good enough | 0.259 | 0.035 | +0.225 [+0.162, +0.280] (+0.225..+0.225) | GRT needed |
| seen (radar clean) | rain_s1_rc | 0.942 | 0.939 | +0.003 [-0.018, +0.017] (+0.003..+0.004) | CFAR good enough | 0.904 | 0.901 | +0.003 [-0.029, +0.034] (+0.003..+0.003) | CFAR good enough |
| seen (radar clean) | rain_s2_rc | 0.935 | 0.941 | -0.006 [-0.022, +0.017] (-0.006..-0.004) | CFAR good enough | 0.860 | 0.831 | +0.029 [-0.005, +0.059] (+0.029..+0.029) | unresolved |
| held out, severity (radar clean) | rain_s3_rc | 0.924 | 0.928 | -0.004 [-0.021, +0.015] (-0.004..-0.002) | CFAR good enough | 0.788 | 0.751 | +0.038 [+0.007, +0.081] (+0.038..+0.038) | unresolved |
| held out, severity (radar clean) | rain_s4_rc | 0.896 | 0.931 | -0.035 [-0.057, -0.015] (-0.035..-0.035) | CFAR good enough | 0.526 | 0.450 | +0.075 [+0.023, +0.122] (+0.075..+0.075) | unresolved |
| seen (radar clean) | snow_s1_rc | 0.936 | 0.940 | -0.004 [-0.020, +0.015] (-0.004..-0.004) | CFAR good enough | 0.873 | 0.868 | +0.004 [-0.024, +0.029] (+0.004..+0.004) | CFAR good enough |
| seen (radar clean) | snow_s2_rc | 0.934 | 0.940 | -0.006 [-0.028, +0.010] (-0.006..-0.006) | CFAR good enough | 0.789 | 0.804 | -0.015 [-0.045, +0.014] (-0.015..-0.015) | CFAR good enough |
| held out, severity (radar clean) | snow_s3_rc | 0.936 | 0.938 | -0.002 [-0.023, +0.019] (-0.002..-0.002) | CFAR good enough | 0.654 | 0.703 | -0.049 [-0.090, -0.012] (-0.049..-0.049) | CFAR good enough |
| held out, severity (radar clean) | snow_s4_rc | 0.921 | 0.908 | +0.014 [-0.012, +0.031] (+0.014..+0.014) | CFAR good enough | 0.463 | 0.481 | -0.018 [-0.072, +0.047] (-0.018..-0.018) | CFAR good enough |
| held out, near family (weak) (radar clean) | smoke_s1_rc | 0.947 | 0.950 | -0.002 [-0.015, +0.009] (-0.002..-0.002) | CFAR good enough | 0.796 | 0.816 | -0.020 [-0.049, +0.009] (-0.020..-0.020) | CFAR good enough |
| held out, near family (weak) (radar clean) | smoke_s2_rc | 0.932 | 0.929 | +0.003 [-0.013, +0.018] (+0.003..+0.003) | CFAR good enough | 0.602 | 0.570 | +0.032 [-0.009, +0.066] (+0.032..+0.032) | unresolved |
| held out, near family (weak) (radar clean) | smoke_s3_rc | 0.804 | 0.864 | -0.060 [-0.091, -0.028] (-0.060..-0.060) | CFAR good enough | 0.220 | 0.232 | -0.012 [-0.050, +0.037] (-0.012..-0.012) | CFAR good enough |
| held out, near family (weak) (radar clean) | smoke_s4_rc | 0.188 | 0.194 | -0.006 [-0.044, +0.036] (-0.006..-0.006) | CFAR good enough | 0.075 | 0.014 | +0.062 [+0.033, +0.098] (+0.062..+0.062) | no skill |
| held out, far family (radar clean) | mud_s1_rc | 0.916 | 0.918 | -0.002 [-0.024, +0.021] (-0.002..-0.001) | CFAR good enough | 0.863 | 0.870 | -0.007 [-0.036, +0.032] (-0.007..-0.007) | CFAR good enough |
| held out, far family (radar clean) | mud_s2_rc | 0.765 | 0.778 | -0.013 [-0.040, +0.015] (-0.013..-0.013) | CFAR good enough | 0.707 | 0.686 | +0.021 [-0.012, +0.046] (+0.021..+0.021) | CFAR good enough |
| held out, far family (radar clean) | mud_s3_rc | 0.547 | 0.604 | -0.057 [-0.101, -0.015] (-0.057..-0.057) | CFAR good enough | 0.494 | 0.367 | +0.127 [+0.078, +0.186] (+0.127..+0.127) | GRT needed |
| held out, far family (radar clean) | mud_s4_rc | 0.153 | 0.273 | -0.120 [-0.179, -0.066] (-0.120..-0.120) | CFAR good enough | 0.178 | 0.040 | +0.139 [+0.096, +0.176] (+0.139..+0.139) | GRT needed |
| seen | camera_absent | 0.860 | 0.799 | +0.061 [+0.007, +0.119] (+0.058..+0.061) | unresolved | 0.178 | 0.195 | -0.017 [-0.070, +0.033] (-0.017..-0.017) | CFAR good enough |
| seen | radar_absent | 0.943 | 0.950 | -0.006 [-0.022, +0.016] (-0.006..-0.005) | CFAR good enough | 0.820 | 0.846 | -0.026 [-0.067, +0.027] (-0.026..-0.026) | CFAR good enough |

### vehicle near: families (held-out rows; the S1-S4 mean in D2's form, not a D2 verdict)

| Family | Held-out rows | (a) robust | (a) clean-trained | (c) GRT_r - GRT | (c) CFAR_r - CFAR | S1-S4 mean class | mean GRT_r - CFAR_r | Words | mean GRT - CFAR | Words |
|---|---|---|---|---|---|---|---|---|---|---|
| rain | rain_s3, rain_s4 | CFAR good enough | CFAR good enough | robust training helps | robust training helps | mixed (S1, S2 seen; S3, S4 held out) | -0.011 [-0.027, +0.003] (-0.011..-0.010) | CFAR good enough | -0.028 [-0.052, -0.005] (-0.028..-0.028) | CFAR good enough |
| snow | snow_s3, snow_s4 | CFAR good enough | CFAR good enough | robust training helps | robust training helps | mixed (S1, S2 seen; S3, S4 held out) | +0.002 [-0.017, +0.018] (+0.002..+0.003) | CFAR good enough | -0.046 [-0.070, -0.019] (-0.046..-0.046) | CFAR good enough |
| smoke | smoke_s1, smoke_s2, smoke_s3, smoke_s4 | CFAR good enough | mixed (CFAR good enough 2, no skill 1, unresolved 1) | robust training helps | robust training helps | held out | -0.018 [-0.032, -0.004] (-0.018..-0.018) | CFAR good enough | +0.011 [-0.007, +0.033] (+0.011..+0.011) | CFAR good enough |
| mud | mud_s1, mud_s2, mud_s3, mud_s4 | CFAR good enough | mixed (CFAR good enough 1, GRT needed 2, unresolved 1) | mixed (no gain at the margin 1, robust training helps 2, unresolved 1) | robust training helps | held out | -0.049 [-0.070, -0.027] (-0.049..-0.049) | CFAR good enough | +0.100 [+0.075, +0.129] (+0.100..+0.100) | GRT needed |

### vehicle near (b): radar cost AP(row) - AP(row_rc), S0 [95 %]; descriptive

| Class | Row | GRT_r | CFAR_r | GRT | CFAR | change GRT (r - clean) | change CFAR (r - clean) | GRT - CFAR cost, robust | GRT - CFAR cost, clean-trained |
|---|---|---|---|---|---|---|---|---|---|
| seen | rain_s1 | -0.001 [-0.008, +0.000] | +0.000 [-0.008, +0.008] | -0.019 [-0.035, -0.003] | +0.006 [-0.005, +0.012] | +0.019 [+0.002, +0.030] | -0.006 [-0.016, +0.008] | -0.001 [-0.009, +0.008] | -0.025 [-0.041, -0.003] |
| seen | rain_s2 | +0.000 [-0.008, +0.000] | -0.000 [-0.001, +0.008] | -0.042 [-0.063, -0.025] | -0.008 [-0.024, -0.002] | +0.042 [+0.022, +0.062] | +0.008 [+0.003, +0.026] | +0.000 [-0.015, +0.001] | -0.033 [-0.053, -0.012] |
| held out, severity | rain_s3 | +0.007 [-0.001, +0.009] | +0.008 [-0.008, +0.010] | -0.108 [-0.147, -0.077] | -0.027 [-0.045, -0.006] | +0.115 [+0.078, +0.149] | +0.035 [+0.007, +0.048] | -0.000 [-0.009, +0.010] | -0.081 [-0.126, -0.046] |
| held out, severity | rain_s4 | +0.000 [-0.008, +0.009] | +0.001 [-0.007, +0.009] | -0.137 [-0.170, -0.103] | -0.018 [-0.038, +0.002] | +0.137 [+0.105, +0.172] | +0.018 [-0.001, +0.041] | -0.001 [-0.010, +0.014] | -0.119 [-0.159, -0.080] |
| seen | snow_s1 | +0.007 [-0.000, +0.008] | -0.000 [-0.009, +0.000] | -0.018 [-0.028, -0.007] | -0.000 [-0.010, +0.009] | +0.025 [+0.007, +0.034] | +0.000 [-0.016, +0.010] | +0.007 [-0.001, +0.016] | -0.017 [-0.029, -0.003] |
| seen | snow_s2 | +0.000 [-0.000, +0.009] | +0.000 [-0.000, +0.001] | -0.035 [-0.051, -0.016] | -0.000 [-0.014, +0.009] | +0.035 [+0.017, +0.053] | +0.001 [-0.009, +0.014] | +0.000 [-0.001, +0.009] | -0.034 [-0.053, -0.009] |
| held out, severity | snow_s3 | +0.001 [-0.008, +0.009] | +0.000 [-0.008, +0.009] | -0.044 [-0.067, -0.012] | -0.015 [-0.029, +0.000] | +0.045 [+0.012, +0.070] | +0.015 [-0.002, +0.032] | +0.000 [-0.009, +0.010] | -0.029 [-0.053, +0.005] |
| held out, severity | snow_s4 | +0.000 [-0.009, +0.009] | +0.000 [-0.000, +0.001] | -0.041 [-0.068, -0.018] | -0.015 [-0.031, +0.000] | +0.041 [+0.016, +0.070] | +0.015 [+0.000, +0.031] | -0.000 [-0.009, +0.008] | -0.025 [-0.055, -0.001] |
| held out, near family (weak) | smoke_s1 | -0.000 [-0.000, +0.008] | +0.000 [-0.009, +0.001] | +0.008 [-0.007, +0.009] | +0.008 [-0.001, +0.016] | -0.008 [-0.009, +0.008] | -0.008 [-0.018, +0.001] | -0.000 [-0.001, +0.016] | -0.000 [-0.016, +0.008] |
| held out, near family (weak) | smoke_s2 | +0.007 [-0.001, +0.008] | +0.000 [-0.000, +0.001] | -0.013 [-0.030, +0.009] | +0.000 [-0.014, +0.014] | +0.020 [-0.008, +0.032] | +0.000 [-0.013, +0.014] | +0.007 [-0.001, +0.008] | -0.014 [-0.035, +0.013] |
| held out, near family (weak) | smoke_s3 | -0.009 [-0.016, +0.002] | +0.001 [-0.006, +0.009] | -0.006 [-0.021, +0.013] | -0.001 [-0.012, +0.014] | -0.004 [-0.022, +0.019] | +0.003 [-0.014, +0.017] | -0.011 [-0.020, +0.006] | -0.004 [-0.025, +0.017] |
| held out, near family (weak) | smoke_s4 | -0.006 [-0.016, +0.001] | -0.004 [-0.008, +0.004] | -0.002 [-0.017, +0.016] | -0.004 [-0.009, +0.000] | -0.004 [-0.025, +0.013] | +0.000 [-0.007, +0.009] | -0.002 [-0.016, +0.006] | +0.002 [-0.016, +0.019] |
| held out, far family | mud_s1 | -0.000 [-0.001, +0.000] | -0.001 [-0.016, +0.000] | +0.000 [-0.016, +0.017] | -0.009 [-0.019, +0.001] | -0.000 [-0.017, +0.016] | +0.007 [-0.013, +0.017] | +0.001 [-0.001, +0.016] | +0.009 [-0.011, +0.027] |
| held out, far family | mud_s2 | +0.007 [-0.007, +0.010] | +0.010 [-0.002, +0.023] | -0.047 [-0.064, -0.019] | -0.041 [-0.066, -0.020] | +0.054 [+0.019, +0.068] | +0.051 [+0.026, +0.080] | -0.003 [-0.024, +0.009] | -0.006 [-0.035, +0.035] |
| held out, far family | mud_s3 | -0.000 [-0.006, +0.008] | +0.001 [-0.008, +0.009] | -0.073 [-0.117, -0.022] | -0.106 [-0.135, -0.079] | +0.072 [+0.020, +0.120] | +0.107 [+0.077, +0.137] | -0.001 [-0.012, +0.013] | +0.033 [-0.017, +0.090] |
| held out, far family | mud_s4 | +0.002 [-0.003, +0.008] | +0.004 [-0.003, +0.008] | +0.081 [+0.029, +0.131] | -0.005 [-0.025, +0.011] | -0.079 [-0.129, -0.027] | +0.009 [-0.010, +0.028] | -0.002 [-0.008, +0.007] | +0.086 [+0.035, +0.136] |

### vehicle near (c): robust - clean-trained, same column

| Class | Row | GRT_r - GRT | Words | Cost words | CFAR_r - CFAR | Words | Cost words |
|---|---|---|---|---|---|---|---|
| not trained, reference | clean | +0.030 [+0.009, +0.062] (+0.030..+0.031) | unresolved | no loss at the margin | +0.040 [+0.010, +0.079] (+0.040..+0.040) | unresolved | no loss at the margin |
| not trained, reference | night_s1 | +0.030 [+0.011, +0.058] (+0.030..+0.032) | unresolved | no loss at the margin | +0.043 [+0.008, +0.074] (+0.043..+0.043) | unresolved | no loss at the margin |
| not trained, reference | night_s2 | +0.020 [-0.014, +0.046] (+0.020..+0.021) | no gain at the margin | no loss at the margin | +0.056 [+0.021, +0.103] (+0.056..+0.056) | unresolved | no loss at the margin |
| not trained, reference | night_s3 | +0.002 [-0.032, +0.039] (+0.002..+0.002) | no gain at the margin | no loss at the margin | +0.044 [+0.013, +0.075] (+0.044..+0.044) | unresolved | no loss at the margin |
| not trained, reference | night_s4 | -0.062 [-0.117, -0.013] (-0.062..-0.062) | no gain at the margin | unresolved | +0.187 [+0.128, +0.239] (+0.187..+0.187) | robust training helps | no loss at the margin |
| seen | rain_s1 | +0.057 [+0.023, +0.093] (+0.057..+0.058) | unresolved | no loss at the margin | +0.033 [-0.001, +0.082] (+0.033..+0.033) | unresolved | no loss at the margin |
| seen | rain_s2 | +0.117 [+0.083, +0.161] (+0.117..+0.119) | robust training helps | no loss at the margin | +0.118 [+0.081, +0.168] (+0.118..+0.118) | robust training helps | no loss at the margin |
| held out, severity | rain_s3 | +0.251 [+0.196, +0.310] (+0.251..+0.253) | robust training helps | no loss at the margin | +0.212 [+0.161, +0.260] (+0.212..+0.212) | robust training helps | no loss at the margin |
| held out, severity | rain_s4 | +0.508 [+0.443, +0.576] (+0.508..+0.508) | robust training helps | no loss at the margin | +0.499 [+0.430, +0.569] (+0.499..+0.499) | robust training helps | no loss at the margin |
| seen | snow_s1 | +0.089 [+0.052, +0.129] (+0.089..+0.089) | robust training helps | no loss at the margin | +0.072 [+0.034, +0.113] (+0.072..+0.072) | unresolved | no loss at the margin |
| seen | snow_s2 | +0.180 [+0.132, +0.232] (+0.180..+0.181) | robust training helps | no loss at the margin | +0.137 [+0.098, +0.184] (+0.137..+0.137) | robust training helps | no loss at the margin |
| held out, severity | snow_s3 | +0.327 [+0.269, +0.386] (+0.327..+0.327) | robust training helps | no loss at the margin | +0.250 [+0.203, +0.308] (+0.250..+0.250) | robust training helps | no loss at the margin |
| held out, severity | snow_s4 | +0.500 [+0.429, +0.564] (+0.500..+0.500) | robust training helps | no loss at the margin | +0.442 [+0.373, +0.527] (+0.442..+0.442) | robust training helps | no loss at the margin |
| held out, near family (weak) | smoke_s1 | +0.143 [+0.101, +0.199] (+0.143..+0.143) | robust training helps | no loss at the margin | +0.125 [+0.087, +0.167] (+0.125..+0.125) | robust training helps | no loss at the margin |
| held out, near family (weak) | smoke_s2 | +0.350 [+0.291, +0.411] (+0.350..+0.350) | robust training helps | no loss at the margin | +0.359 [+0.302, +0.427] (+0.359..+0.359) | robust training helps | no loss at the margin |
| held out, near family (weak) | smoke_s3 | +0.580 [+0.522, +0.636] (+0.580..+0.580) | robust training helps | no loss at the margin | +0.635 [+0.563, +0.703] (+0.635..+0.635) | robust training helps | no loss at the margin |
| held out, near family (weak) | smoke_s4 | +0.109 [+0.057, +0.155] (+0.109..+0.109) | robust training helps | no loss at the margin | +0.181 [+0.133, +0.230] (+0.181..+0.181) | robust training helps | no loss at the margin |
| held out, far family | mud_s1 | +0.053 [+0.024, +0.088] (+0.053..+0.054) | unresolved | no loss at the margin | +0.055 [+0.024, +0.081] (+0.055..+0.055) | unresolved | no loss at the margin |
| held out, far family | mud_s2 | +0.113 [+0.074, +0.142] (+0.113..+0.113) | robust training helps | no loss at the margin | +0.143 [+0.099, +0.188] (+0.143..+0.143) | robust training helps | no loss at the margin |
| held out, far family | mud_s3 | +0.125 [+0.067, +0.176] (+0.125..+0.125) | robust training helps | no loss at the margin | +0.344 [+0.291, +0.401] (+0.344..+0.344) | robust training helps | no loss at the margin |
| held out, far family | mud_s4 | -0.104 [-0.171, -0.031] (-0.104..-0.104) | no gain at the margin | unresolved | +0.242 [+0.184, +0.299] (+0.242..+0.242) | robust training helps | no loss at the margin |
| seen (radar clean) | rain_s1_rc | +0.039 [+0.013, +0.067] (+0.039..+0.040) | unresolved | no loss at the margin | +0.038 [+0.005, +0.083] (+0.038..+0.038) | unresolved | no loss at the margin |
| seen (radar clean) | rain_s2_rc | +0.075 [+0.047, +0.118] (+0.075..+0.077) | unresolved | no loss at the margin | +0.110 [+0.071, +0.155] (+0.110..+0.110) | robust training helps | no loss at the margin |
| held out, severity (radar clean) | rain_s3_rc | +0.136 [+0.098, +0.181] (+0.136..+0.137) | robust training helps | no loss at the margin | +0.177 [+0.136, +0.234] (+0.177..+0.177) | robust training helps | no loss at the margin |
| held out, severity (radar clean) | rain_s4_rc | +0.370 [+0.307, +0.433] (+0.370..+0.370) | robust training helps | no loss at the margin | +0.481 [+0.406, +0.553] (+0.481..+0.481) | robust training helps | no loss at the margin |
| seen (radar clean) | snow_s1_rc | +0.064 [+0.037, +0.111] (+0.064..+0.064) | unresolved | no loss at the margin | +0.072 [+0.037, +0.115] (+0.072..+0.072) | unresolved | no loss at the margin |
| seen (radar clean) | snow_s2_rc | +0.145 [+0.100, +0.193] (+0.145..+0.146) | robust training helps | no loss at the margin | +0.136 [+0.095, +0.184] (+0.136..+0.137) | robust training helps | no loss at the margin |
| held out, severity (radar clean) | snow_s3_rc | +0.282 [+0.235, +0.342] (+0.282..+0.282) | robust training helps | no loss at the margin | +0.235 [+0.189, +0.293] (+0.235..+0.235) | robust training helps | no loss at the margin |
| held out, severity (radar clean) | snow_s4_rc | +0.459 [+0.387, +0.521] (+0.459..+0.459) | robust training helps | no loss at the margin | +0.427 [+0.361, +0.508] (+0.427..+0.427) | robust training helps | no loss at the margin |
| held out, near family (weak) (radar clean) | smoke_s1_rc | +0.151 [+0.100, +0.200] (+0.151..+0.151) | robust training helps | no loss at the margin | +0.133 [+0.092, +0.180] (+0.133..+0.133) | robust training helps | no loss at the margin |
| held out, near family (weak) (radar clean) | smoke_s2_rc | +0.330 [+0.279, +0.397] (+0.330..+0.330) | robust training helps | no loss at the margin | +0.359 [+0.303, +0.424] (+0.359..+0.359) | robust training helps | no loss at the margin |
| held out, near family (weak) (radar clean) | smoke_s3_rc | +0.583 [+0.524, +0.637] (+0.583..+0.583) | robust training helps | no loss at the margin | +0.632 [+0.562, +0.702] (+0.632..+0.632) | robust training helps | no loss at the margin |
| held out, near family (weak) (radar clean) | smoke_s4_rc | +0.113 [+0.060, +0.164] (+0.113..+0.113) | robust training helps | no loss at the margin | +0.181 [+0.131, +0.228] (+0.181..+0.181) | robust training helps | no loss at the margin |
| held out, far family (radar clean) | mud_s1_rc | +0.053 [+0.019, +0.087] (+0.053..+0.054) | unresolved | no loss at the margin | +0.048 [+0.021, +0.084] (+0.048..+0.048) | unresolved | no loss at the margin |
| held out, far family (radar clean) | mud_s2_rc | +0.059 [+0.030, +0.096] (+0.059..+0.059) | unresolved | no loss at the margin | +0.092 [+0.054, +0.133] (+0.092..+0.092) | robust training helps | no loss at the margin |
| held out, far family (radar clean) | mud_s3_rc | +0.052 [-0.002, +0.106] (+0.052..+0.052) | unresolved | no loss at the margin | +0.237 [+0.183, +0.291] (+0.237..+0.237) | robust training helps | no loss at the margin |
| held out, far family (radar clean) | mud_s4_rc | -0.025 [-0.072, +0.023] (-0.025..-0.025) | no gain at the margin | unresolved | +0.234 [+0.179, +0.289] (+0.234..+0.234) | robust training helps | no loss at the margin |
| seen | camera_absent | +0.682 [+0.606, +0.744] (+0.682..+0.683) | robust training helps | no loss at the margin | +0.603 [+0.531, +0.664] (+0.603..+0.607) | robust training helps | no loss at the margin |
| seen | radar_absent | +0.123 [+0.091, +0.162] (+0.123..+0.125) | robust training helps | no loss at the margin | +0.104 [+0.065, +0.156] (+0.104..+0.104) | robust training helps | no loss at the margin |

### Readings of the outcome table (VRU near, held-out families; applied mechanically)

| Family | GRT carries information CFAR lacks | Gain is the camera branch's | CFAR good enough |
|---|---|---|---|
| rain | no | no | no |
| snow | no | no | no |
| smoke | no | no | no |
| mud | no | no | no |

Robust training costs AP on clean or night: C+R-GRT_r: night_s3, night_s4; C+R-CFAR_r: night_s3, night_s4.
