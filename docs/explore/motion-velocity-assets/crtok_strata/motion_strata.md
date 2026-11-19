# Motion strata (DESCRIPTIVE; explore/motion_strata.py)

Outcome words (supported: DiD_M upper bound < 0, i.e. CFAR's Doppler side gains more on movers; contradicted: lower bound > 0) are given only for the two registered pairs and only where the fold is eligible; other pairs show the interval only.

## VRU near: counted S0 truths in the evaluation region, boxes (10 s blocks)

| fold | reading | moving | stopped | unknown | unknown share | H_M eligible |
|---|---|---|---|---|---|---|
| fifth | auto | 95 (25) | 33 (8) | 56 | 0.30 | no |
| fifth | v5 | 103 (26) | 43 (10) | 38 | 0.21 | no |
| central | auto | 312 (67) | 144 (33) | 215 | 0.32 | yes |
| central | v5 | 321 (67) | 185 (34) | 165 | 0.25 | yes |
| ptbreeze | auto | 285 (58) | 153 (24) | 348 | 0.44 | no |
| ptbreeze | v5 | 358 (71) | 163 (26) | 265 | 0.34 | yes |

### VRU near AP by motion (S0, clean, seed 0; 10 s block bootstrap)

| fold | column | moving, auto | stopped, auto | moving, v5 | stopped, v5 |
|---|---|---|---|---|---|
| fifth | C | 0.88 [0.80, 0.95] | 0.61 [0.38, 0.82] | 0.89 [0.80, 0.95] | 0.64 [0.42, 0.80] |
| fifth | C+R-GRT | 0.95 [0.91, 0.98] | 0.46 [0.27, 0.68] | 0.96 [0.92, 0.98] | 0.51 [0.34, 0.70] |
| fifth | C+R-CFAR | 0.91 [0.84, 0.96] | 0.75 [0.53, 0.88] | 0.92 [0.85, 0.96] | 0.77 [0.57, 0.88] |
| fifth | C+R-CFAR-1 | 0.95 [0.90, 0.98] | 0.81 [0.58, 0.93] | 0.94 [0.89, 0.97] | 0.80 [0.60, 0.90] |
| fifth | C+R-tok | 0.95 [0.91, 0.99] | 0.47 [0.24, 0.66] | 0.96 [0.92, 0.99] | 0.49 [0.28, 0.67] |
| fifth | R-GRT head | 0.28 [0.14, 0.45] | 0.01 [0.00, 0.03] | 0.25 [0.13, 0.42] | 0.01 [0.00, 0.03] |
| fifth | R-CFAR-5 head | 0.50 [0.37, 0.61] | 0.01 [0.00, 0.03] | 0.47 [0.35, 0.59] | 0.01 [0.00, 0.03] |
| fifth | R-CFAR occ-only | 0.25 [0.15, 0.36] | 0.01 [0.00, 0.02] | 0.25 [0.15, 0.37] | 0.01 [0.00, 0.02] |
| central | R-GRT head | 0.29 [0.21, 0.38] | 0.01 [0.01, 0.02] | 0.29 [0.21, 0.38] | 0.01 [0.01, 0.02] |
| central | R-CFAR-5 head | 0.27 [0.20, 0.34] | 0.01 [0.00, 0.01] | 0.27 [0.21, 0.34] | 0.01 [0.00, 0.01] |
| central | R-CFAR occ-only | 0.09 [0.06, 0.13] | 0.00 [0.00, 0.01] | 0.10 [0.06, 0.14] | 0.00 [0.00, 0.01] |
| ptbreeze | R-GRT head | 0.10 [0.06, 0.16] | 0.02 [0.01, 0.05] | 0.14 [0.09, 0.21] | 0.02 [0.01, 0.06] |
| ptbreeze | R-CFAR-5 head | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] |
| ptbreeze | R-CFAR occ-only | 0.03 [0.01, 0.05] | 0.00 [0.00, 0.00] | 0.02 [0.01, 0.04] | 0.00 [0.00, 0.00] |

### VRU near: paired AP differences by motion, DiD_M = delta(moving) - delta(stopped)

| fold | difference | reading | moving | stopped | DiD_M (words: registered pairs, eligible folds) |
|---|---|---|---|---|---|
| fifth | C+R-GRT - C+R-CFAR (fusion pair) | auto | +0.04 [-0.01, +0.12] | -0.29 [-0.44, -0.06] | +0.33 [+0.12, +0.47] descriptive |
| fifth | C+R-GRT - C+R-CFAR (fusion pair) | v5 | +0.03 [-0.01, +0.11] | -0.26 [-0.37, -0.07] | +0.29 [+0.12, +0.40] descriptive |
| fifth | C+R-GRT - C (fusion gain over C) | auto | +0.07 [+0.01, +0.14] | -0.15 [-0.31, +0.05] | +0.22 [+0.02, +0.36] |
| fifth | C+R-GRT - C (fusion gain over C) | v5 | +0.07 [+0.01, +0.15] | -0.13 [-0.25, +0.06] | +0.19 [+0.01, +0.31] |
| fifth | C+R-CFAR-1 - C (CFAR-1 fusion gain over C) | auto | +0.06 [-0.00, +0.13] | +0.20 [-0.08, +0.42] | -0.14 [-0.34, +0.11] |
| fifth | C+R-CFAR-1 - C (CFAR-1 fusion gain over C) | v5 | +0.05 [-0.01, +0.12] | +0.16 [-0.03, +0.33] | -0.10 [-0.26, +0.05] |
| fifth | R-GRT head - R-CFAR-5 head (radar-only pair) | auto | -0.22 [-0.39, -0.06] | +0.00 [-0.03, +0.03] | -0.22 [-0.39, -0.06] descriptive |
| fifth | R-GRT head - R-CFAR-5 head (radar-only pair) | v5 | -0.22 [-0.38, -0.06] | +0.01 [-0.02, +0.03] | -0.23 [-0.38, -0.06] descriptive |
| fifth | R-CFAR-5 head - R-CFAR occ-only (attribution: Doppler + power) | auto | +0.25 [+0.12, +0.37] | +0.00 [-0.01, +0.02] | +0.25 [+0.12, +0.37] |
| fifth | R-CFAR-5 head - R-CFAR occ-only (attribution: Doppler + power) | v5 | +0.22 [+0.10, +0.33] | +0.00 [-0.01, +0.02] | +0.22 [+0.10, +0.33] |
| fifth | C+R-tok - C+R-CFAR-1 (token fusion vs CFAR-1 fusion) | auto | +0.00 [-0.04, +0.06] | -0.33 [-0.50, -0.16] | +0.34 [+0.18, +0.50] |
| fifth | C+R-tok - C+R-CFAR-1 (token fusion vs CFAR-1 fusion) | v5 | +0.02 [-0.02, +0.06] | -0.30 [-0.42, -0.16] | +0.32 [+0.19, +0.43] |
| fifth | C+R-tok - C+R-CFAR (token fusion vs CFAR fusion) | auto | +0.04 [-0.01, +0.11] | -0.27 [-0.42, -0.11] | +0.32 [+0.17, +0.47] |
| fifth | C+R-tok - C+R-CFAR (token fusion vs CFAR fusion) | v5 | +0.04 [-0.01, +0.10] | -0.28 [-0.41, -0.13] | +0.31 [+0.18, +0.45] |
| fifth | C+R-tok - C (token fusion gain over C) | auto | +0.07 [+0.00, +0.15] | -0.14 [-0.33, +0.02] | +0.20 [+0.08, +0.37] |
| fifth | C+R-tok - C (token fusion gain over C) | v5 | +0.07 [+0.00, +0.16] | -0.15 [-0.31, +0.00] | +0.22 [+0.08, +0.35] |
| fifth | C+R-tok - C+R-GRT (token fusion vs occupancy-map fusion) | auto | +0.00 [-0.03, +0.03] | +0.02 [-0.15, +0.11] | -0.01 [-0.10, +0.14] |
| fifth | C+R-tok - C+R-GRT (token fusion vs occupancy-map fusion) | v5 | +0.00 [-0.03, +0.03] | -0.02 [-0.16, +0.08] | +0.02 [-0.07, +0.15] |
| central | R-GRT head - R-CFAR-5 head (radar-only pair) | auto | +0.02 [-0.07, +0.10] | +0.01 [-0.00, +0.02] | +0.01 [-0.07, +0.09] unresolved |
| central | R-GRT head - R-CFAR-5 head (radar-only pair) | v5 | +0.02 [-0.06, +0.10] | +0.01 [-0.00, +0.02] | +0.01 [-0.07, +0.09] unresolved |
| central | R-CFAR-5 head - R-CFAR occ-only (attribution: Doppler + power) | auto | +0.18 [+0.12, +0.23] | +0.00 [-0.00, +0.01] | +0.17 [+0.12, +0.23] |
| central | R-CFAR-5 head - R-CFAR occ-only (attribution: Doppler + power) | v5 | +0.18 [+0.12, +0.23] | +0.00 [-0.00, +0.01] | +0.17 [+0.12, +0.23] |
| ptbreeze | R-GRT head - R-CFAR-5 head (radar-only pair) | auto | +0.10 [+0.06, +0.16] | +0.02 [+0.01, +0.05] | +0.08 [+0.03, +0.14] descriptive |
| ptbreeze | R-GRT head - R-CFAR-5 head (radar-only pair) | v5 | +0.14 [+0.09, +0.20] | +0.02 [+0.01, +0.05] | +0.12 [+0.05, +0.18] contradicted |
| ptbreeze | R-CFAR-5 head - R-CFAR occ-only (attribution: Doppler + power) | auto | -0.02 [-0.05, -0.01] | +0.00 [-0.00, +0.00] | -0.02 [-0.05, -0.01] |
| ptbreeze | R-CFAR-5 head - R-CFAR occ-only (attribution: Doppler + power) | v5 | -0.02 [-0.04, -0.01] | +0.00 [-0.00, +0.00] | -0.02 [-0.04, -0.01] |

## VEHICLE near: counted S0 truths in the evaluation region, boxes (10 s blocks)

| fold | reading | moving | stopped | unknown | unknown share | H_M eligible |
|---|---|---|---|---|---|---|
| fifth | auto | 234 (73) | 38 (18) | 186 | 0.41 | no |
| fifth | v5 | 322 (106) | 45 (21) | 91 | 0.20 | yes |
| central | auto | 1132 (208) | 585 (159) | 560 | 0.25 | yes |
| central | v5 | 1140 (209) | 755 (174) | 382 | 0.17 | yes |
| ptbreeze | auto | 1291 (226) | 282 (58) | 585 | 0.27 | yes |
| ptbreeze | v5 | 1350 (238) | 326 (86) | 482 | 0.22 | yes |

### VEHICLE near AP by motion (S0, clean, seed 0; 10 s block bootstrap)

| fold | column | moving, auto | stopped, auto | moving, v5 | stopped, v5 |
|---|---|---|---|---|---|
| fifth | C | 0.88 [0.80, 0.95] | 0.77 [0.60, 0.95] | 0.89 [0.83, 0.94] | 0.75 [0.58, 0.89] |
| fifth | C+R-GRT | 0.92 [0.87, 0.96] | 0.77 [0.57, 0.95] | 0.92 [0.89, 0.95] | 0.76 [0.57, 0.91] |
| fifth | C+R-CFAR | 0.90 [0.81, 0.96] | 0.80 [0.57, 0.98] | 0.93 [0.86, 0.97] | 0.79 [0.57, 0.95] |
| fifth | C+R-CFAR-1 | 0.90 [0.83, 0.96] | 0.83 [0.63, 0.98] | 0.92 [0.87, 0.96] | 0.81 [0.63, 0.95] |
| fifth | C+R-tok | 0.90 [0.80, 0.97] | 0.78 [0.55, 0.96] | 0.91 [0.84, 0.96] | 0.79 [0.59, 0.95] |
| fifth | R-GRT head | 0.51 [0.40, 0.60] | 0.27 [0.10, 0.45] | 0.55 [0.45, 0.62] | 0.27 [0.11, 0.44] |
| fifth | R-CFAR-5 head | 0.22 [0.13, 0.33] | 0.29 [0.10, 0.52] | 0.22 [0.14, 0.32] | 0.33 [0.14, 0.54] |
| fifth | R-CFAR occ-only | 0.12 [0.08, 0.18] | 0.08 [0.05, 0.16] | 0.13 [0.09, 0.19] | 0.09 [0.06, 0.18] |
| central | R-GRT head | 0.60 [0.56, 0.64] | 0.51 [0.46, 0.57] | 0.60 [0.56, 0.64] | 0.54 [0.49, 0.59] |
| central | R-CFAR-5 head | 0.28 [0.25, 0.31] | 0.15 [0.12, 0.20] | 0.28 [0.25, 0.31] | 0.17 [0.14, 0.21] |
| central | R-CFAR occ-only | 0.38 [0.34, 0.42] | 0.33 [0.28, 0.39] | 0.38 [0.34, 0.42] | 0.36 [0.31, 0.41] |
| ptbreeze | R-GRT head | 0.85 [0.83, 0.88] | 0.29 [0.20, 0.40] | 0.86 [0.84, 0.88] | 0.34 [0.25, 0.43] |
| ptbreeze | R-CFAR-5 head | 0.22 [0.19, 0.26] | 0.12 [0.05, 0.20] | 0.22 [0.19, 0.26] | 0.11 [0.05, 0.18] |
| ptbreeze | R-CFAR occ-only | 0.61 [0.57, 0.65] | 0.07 [0.04, 0.11] | 0.61 [0.57, 0.65] | 0.10 [0.06, 0.14] |

### VEHICLE near: paired AP differences by motion, DiD_M = delta(moving) - delta(stopped)

| fold | difference | reading | moving | stopped | DiD_M (words: registered pairs, eligible folds) |
|---|---|---|---|---|---|
| fifth | C+R-GRT - C+R-CFAR (fusion pair) | auto | +0.02 [-0.02, +0.08] | -0.03 [-0.09, +0.03] | +0.06 [-0.02, +0.13] descriptive |
| fifth | C+R-GRT - C+R-CFAR (fusion pair) | v5 | -0.00 [-0.04, +0.05] | -0.03 [-0.10, +0.03] | +0.03 [-0.04, +0.10] unresolved |
| fifth | C+R-GRT - C (fusion gain over C) | auto | +0.04 [+0.00, +0.09] | -0.01 [-0.09, +0.08] | +0.05 [-0.05, +0.15] |
| fifth | C+R-GRT - C (fusion gain over C) | v5 | +0.03 [-0.00, +0.08] | +0.01 [-0.04, +0.08] | +0.02 [-0.06, +0.09] |
| fifth | C+R-CFAR-1 - C (CFAR-1 fusion gain over C) | auto | +0.02 [-0.00, +0.05] | +0.05 [-0.01, +0.12] | -0.03 [-0.10, +0.04] |
| fifth | C+R-CFAR-1 - C (CFAR-1 fusion gain over C) | v5 | +0.03 [+0.00, +0.05] | +0.06 [+0.00, +0.13] | -0.03 [-0.11, +0.03] |
| fifth | R-GRT head - R-CFAR-5 head (radar-only pair) | auto | +0.29 [+0.16, +0.41] | -0.02 [-0.24, +0.17] | +0.31 [+0.09, +0.55] descriptive |
| fifth | R-GRT head - R-CFAR-5 head (radar-only pair) | v5 | +0.33 [+0.22, +0.42] | -0.06 [-0.26, +0.13] | +0.38 [+0.18, +0.60] contradicted |
| fifth | R-CFAR-5 head - R-CFAR occ-only (attribution: Doppler + power) | auto | +0.10 [+0.02, +0.17] | +0.21 [+0.03, +0.40] | -0.11 [-0.32, +0.08] |
| fifth | R-CFAR-5 head - R-CFAR occ-only (attribution: Doppler + power) | v5 | +0.09 [+0.03, +0.14] | +0.23 [+0.06, +0.40] | -0.15 [-0.32, +0.03] |
| fifth | C+R-tok - C+R-CFAR-1 (token fusion vs CFAR-1 fusion) | auto | -0.01 [-0.05, +0.02] | -0.05 [-0.12, +0.06] | +0.04 [-0.08, +0.11] |
| fifth | C+R-tok - C+R-CFAR-1 (token fusion vs CFAR-1 fusion) | v5 | -0.01 [-0.04, +0.02] | -0.02 [-0.10, +0.10] | +0.01 [-0.11, +0.09] |
| fifth | C+R-tok - C+R-CFAR (token fusion vs CFAR fusion) | auto | -0.00 [-0.04, +0.02] | -0.02 [-0.09, +0.07] | +0.02 [-0.07, +0.08] |
| fifth | C+R-tok - C+R-CFAR (token fusion vs CFAR fusion) | v5 | -0.01 [-0.04, +0.01] | -0.00 [-0.06, +0.10] | -0.01 [-0.12, +0.05] |
| fifth | C+R-tok - C (token fusion gain over C) | auto | +0.01 [-0.01, +0.04] | +0.00 [-0.08, +0.10] | +0.01 [-0.09, +0.09] |
| fifth | C+R-tok - C (token fusion gain over C) | v5 | +0.02 [-0.01, +0.04] | +0.04 [-0.04, +0.15] | -0.02 [-0.14, +0.06] |
| fifth | C+R-tok - C+R-GRT (token fusion vs occupancy-map fusion) | auto | -0.03 [-0.09, +0.02] | +0.01 [-0.05, +0.10] | -0.04 [-0.15, +0.05] |
| fifth | C+R-tok - C+R-GRT (token fusion vs occupancy-map fusion) | v5 | -0.01 [-0.07, +0.02] | +0.03 [-0.04, +0.14] | -0.04 [-0.16, +0.04] |
| central | R-GRT head - R-CFAR-5 head (radar-only pair) | auto | +0.32 [+0.28, +0.36] | +0.36 [+0.31, +0.41] | -0.04 [-0.10, +0.01] unresolved |
| central | R-GRT head - R-CFAR-5 head (radar-only pair) | v5 | +0.32 [+0.28, +0.36] | +0.37 [+0.32, +0.41] | -0.05 [-0.10, +0.00] unresolved |
| central | R-CFAR-5 head - R-CFAR occ-only (attribution: Doppler + power) | auto | -0.10 [-0.13, -0.06] | -0.18 [-0.23, -0.12] | +0.08 [+0.02, +0.13] |
| central | R-CFAR-5 head - R-CFAR occ-only (attribution: Doppler + power) | v5 | -0.10 [-0.13, -0.06] | -0.19 [-0.24, -0.14] | +0.09 [+0.04, +0.14] |
| ptbreeze | R-GRT head - R-CFAR-5 head (radar-only pair) | auto | +0.63 [+0.60, +0.66] | +0.17 [+0.07, +0.28] | +0.46 [+0.35, +0.57] contradicted |
| ptbreeze | R-GRT head - R-CFAR-5 head (radar-only pair) | v5 | +0.63 [+0.60, +0.67] | +0.23 [+0.13, +0.33] | +0.40 [+0.30, +0.51] contradicted |
| ptbreeze | R-CFAR-5 head - R-CFAR occ-only (attribution: Doppler + power) | auto | -0.39 [-0.44, -0.34] | +0.05 [-0.03, +0.12] | -0.44 [-0.53, -0.35] |
| ptbreeze | R-CFAR-5 head - R-CFAR occ-only (attribution: Doppler + power) | v5 | -0.39 [-0.43, -0.34] | +0.02 [-0.07, +0.09] | -0.40 [-0.49, -0.31] |

