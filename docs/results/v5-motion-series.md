# v5 motion series on the frozen motion-v5 (Table v5-5 and the radar-only motion cells), dev folds, seed 0

Eng, 2026-11-18. This is the formal Phase 1 re-derivation of `docs/explore/motion-audit.md` §4b, run on Po-Lin's go ("好，重算", 11/18 about 13:00 CST, via main). Dev folds only (fifth, central, ptbreeze), so every result here is exploratory (v5 §17.5). Final folds were not opened. CPU only, about 13 min.

**Labels.**
- The labels are `det-gt-v1-dev` (verified) and `motion-v5`, loaded with `detect/motion_v5.load()` (hash-checked; labels.json sha256 `5460969c…`).
- The 6.1 audit bar passed **only after Po-Lin's post-hoc adjudication**:
  - Raw: VRU **FAILS** at 18/24 = 0.750 [0.551, 0.880]; vehicle passes at 23/25.
  - Adjudicated: VRU 24/24 [0.862, 1.000], vehicle 24/25 [0.805, 0.993].
  - The adjudication changes no label (see the freeze entry in v5 §6.1).
- Every cell is read twice: **auto** (Amendment A only) and **motion** (automatic + motion-v5).

**Method.**
- Scored with the v5 scorer pieces (`eval/v5_score.Fold`): det-v1 matching, each column's NMS radius chosen on its validation rows, and the paired 10 s block bootstrap (2,000 resamples).
- Scorings S0 to S3, clean rows, near bucket inside the evaluation region.
- A stratum keeps the counted truths of its motion; the other counted truths become ignore regions (as Amendment A).
- Cell words are those of §4.2: at 0.05, stated only if S0 to S3 agree, and "n too small" below 40 boxes in 15 blocks.
- H_M words are given only for the registered pairs, on folds that pass the eligibility rule, and only if S0 to S3 agree. An ineligible fold is shown and marked, not dropped.
- **Seeds:** only seed 0 has forwards. Fifth's seed 1 is deferred (§17.8), so no seed check is possible.
- Script: `scripts/v5_motion_series.py`. Output: `$V5_ROOT/results/motion/motion_series_s0.{json,md}`.

## Headline cells (S0 point [95 % CI]; S0 to S3 agree in every cell)

| cell | auto | motion | words |
|---|---|---|---|
| fifth VRU stopped, C+R-GRT − C+R-CFAR | −0.29 [−0.44, −0.06] | −0.26 [−0.37, −0.07] | n too small (43 boxes in 10 blocks) |
| fifth VRU DiD_M, C+R-GRT − C+R-CFAR | +0.33 [+0.12, +0.47] | +0.29 [+0.12, +0.40] | descriptive: fifth VRU is ineligible in both readings (stopped is below 40 boxes / 15 blocks) |
| fifth VRU moving, R-GRT − R-CFAR-5 | −0.22 [−0.39, −0.06] | −0.22 [−0.38, −0.06] | good enough (CFAR at least as good) |
| central vehicle stopped, R-GRT − R-CFAR-5 | +0.36 [+0.31, +0.41] | +0.37 [+0.32, +0.41] | GRT needed |
| ptbreeze vehicle stopped, R-GRT − R-CFAR-5 | +0.17 [+0.07, +0.28] | +0.23 [+0.13, +0.33] | GRT needed |

**H_M** (DiD_M < 0, "Doppler helps movers"; never a claim):
- **VRU, registered:**
  - central: unresolved in both readings.
  - ptbreeze: **contradicted** under motion; descriptive under auto (unknown share 0.44 > 0.40).
  - fifth: descriptive (ineligible).
- **Vehicle, secondary, no bar:**
  - fifth: contradicted (radar-only) and unresolved (fusion) under motion; ineligible under auto.
  - central: unresolved.
  - ptbreeze: contradicted.
- **Totals:** supported on no eligible cell. Contradicted on 3 eligible cells under motion (ptbreeze VRU, fifth vehicle, ptbreeze vehicle) and on 1 under auto (ptbreeze vehicle).

**Against the exploratory run** (`docs/explore/motion-audit-assets/motion_strata.json`, S0):
- **No cell differs.** Every S0 point estimate is identical (largest difference 0.000), and so are eligibility and the H_M words.
- The labels are the same: the frozen set equals the pinned inputs. The scorer pieces and NMS radii are the same too (validation-chosen radii equal the explore run's precomputed ones).
- What the formal run adds:
  - S1 to S3, which agree with S0 on every word (largest spread of a delta over S0 to S3: 0.016).
  - The §4.2 cell words.
  - The "n too small" marking: fifth VRU stopped, both readings; fifth vehicle stopped under auto.
- **Still not possible:** a seed check, which needs fifth seed 1 (deferred).

**Not done:**
- Seed 1 (no forwards).
- Degraded rows: §6 registers clean only.
- R-GRT-5 mean / max and R-CFAR-1 motion cells (§7 heads, not in the registered motion pairs).
- nuScenes-style AP by motion.

## Full tables (generated)

Labels det-gt-v1-dev (MANIFEST sha256 8c3c3f452da1), motion-v5 labels.json sha256 5460969cea45. Clean, seed 0, near, paired 10 s block bootstrap (2,000). Deltas: S0 point [95 % CI] (range of the point over S0-S3). Outcome words of 4.2 at 0.05 (stated only if S0-S3 agree). H_M words only for the registered pairs on eligible folds, and only if S0-S3 agree.

## VRU near

Support: S0 counted truths in the evaluation region, boxes (10 s blocks).

| fold | reading | moving | stopped | unknown | unknown share | eligible |
|---|---|---|---|---|---|---|
| fifth | auto | 95 (25) | 33 (8) | 56 | 0.30 | **no** |
| fifth | motion | 103 (26) | 43 (10) | 38 | 0.21 | **no** |
| central | auto | 312 (67) | 144 (33) | 215 | 0.32 | yes |
| central | motion | 321 (67) | 185 (34) | 165 | 0.25 | yes |
| ptbreeze | auto | 285 (58) | 153 (24) | 348 | 0.44 | **no** |
| ptbreeze | motion | 358 (71) | 163 (26) | 265 | 0.34 | yes |

AP by motion (S0):

| fold | column | moving, auto | stopped, auto | moving, motion | stopped, motion |
|---|---|---|---|---|---|
| fifth | C | 0.88 [0.80, 0.95] | 0.61 [0.38, 0.82] | 0.89 [0.80, 0.95] | 0.64 [0.42, 0.80] |
| fifth | C+R-GRT | 0.95 [0.91, 0.98] | 0.46 [0.27, 0.68] | 0.96 [0.92, 0.98] | 0.51 [0.34, 0.70] |
| fifth | C+R-CFAR | 0.91 [0.84, 0.96] | 0.75 [0.53, 0.88] | 0.92 [0.85, 0.96] | 0.77 [0.57, 0.88] |
| fifth | C+R-CFAR-1 | 0.95 [0.90, 0.98] | 0.81 [0.58, 0.93] | 0.94 [0.89, 0.97] | 0.80 [0.60, 0.90] |
| fifth | R-GRT head | 0.28 [0.14, 0.45] | 0.01 [0.00, 0.03] | 0.25 [0.13, 0.42] | 0.01 [0.00, 0.03] |
| fifth | R-CFAR-5 head | 0.50 [0.37, 0.61] | 0.01 [0.00, 0.03] | 0.47 [0.35, 0.59] | 0.01 [0.00, 0.03] |
| fifth | R-CFAR occ-only head | 0.25 [0.15, 0.36] | 0.01 [0.00, 0.02] | 0.25 [0.15, 0.37] | 0.01 [0.00, 0.02] |
| central | R-GRT head | 0.29 [0.21, 0.38] | 0.01 [0.01, 0.02] | 0.29 [0.21, 0.38] | 0.01 [0.01, 0.02] |
| central | R-CFAR-5 head | 0.27 [0.20, 0.34] | 0.01 [0.00, 0.01] | 0.27 [0.21, 0.34] | 0.01 [0.00, 0.01] |
| central | R-CFAR occ-only head | 0.09 [0.06, 0.13] | 0.00 [0.00, 0.01] | 0.10 [0.06, 0.14] | 0.00 [0.00, 0.01] |
| ptbreeze | R-GRT head | 0.10 [0.06, 0.16] | 0.02 [0.01, 0.05] | 0.14 [0.09, 0.21] | 0.02 [0.01, 0.06] |
| ptbreeze | R-CFAR-5 head | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] |
| ptbreeze | R-CFAR occ-only head | 0.03 [0.01, 0.05] | 0.00 [0.00, 0.00] | 0.02 [0.01, 0.04] | 0.00 [0.00, 0.00] |

Paired differences, DiD_M = delta(moving) - delta(stopped):

| fold | difference | reading | delta moving | delta stopped | DiD_M (S0) | H_M |
|---|---|---|---|---|---|---|
| fifth | C+R-GRT - C+R-CFAR (fusion pair) | auto | +0.04 [-0.01, +0.12] (+0.04..+0.05) unresolved | -0.29 [-0.44, -0.06] (-0.29..-0.29) n too small | +0.33 [+0.12, +0.47] | descriptive (ineligible) |
| fifth | C+R-GRT - C+R-CFAR (fusion pair) | motion | +0.03 [-0.01, +0.11] (+0.03..+0.04) unresolved | -0.26 [-0.37, -0.07] (-0.26..-0.26) n too small | +0.29 [+0.12, +0.40] | descriptive (ineligible) |
| fifth | R-GRT head - R-CFAR-5 head (radar-only pair) | auto | -0.22 [-0.39, -0.06] (-0.22..-0.22) good_enough | +0.00 [-0.03, +0.03] (+0.00..+0.00) n too small | -0.22 [-0.39, -0.06] | descriptive (ineligible) |
| fifth | R-GRT head - R-CFAR-5 head (radar-only pair) | motion | -0.22 [-0.38, -0.06] (-0.22..-0.22) good_enough | +0.01 [-0.02, +0.03] (+0.01..+0.01) n too small | -0.23 [-0.38, -0.06] | descriptive (ineligible) |
| fifth | R-CFAR-5 head - R-CFAR occ-only head (attribution: Doppler + power) | auto | +0.25 [+0.12, +0.37] (+0.25..+0.25) | +0.00 [-0.01, +0.02] (+0.00..+0.00) | +0.25 [+0.12, +0.37] |  |
| fifth | R-CFAR-5 head - R-CFAR occ-only head (attribution: Doppler + power) | motion | +0.22 [+0.10, +0.33] (+0.22..+0.22) | +0.00 [-0.01, +0.02] (+0.00..+0.00) | +0.22 [+0.10, +0.33] |  |
| fifth | C+R-GRT - C (fusion gain over C) | auto | +0.07 [+0.01, +0.14] (+0.07..+0.08) | -0.15 [-0.31, +0.05] (-0.15..-0.15) | +0.22 [+0.02, +0.36] |  |
| fifth | C+R-GRT - C (fusion gain over C) | motion | +0.07 [+0.01, +0.15] (+0.07..+0.08) | -0.13 [-0.25, +0.06] (-0.13..-0.13) | +0.19 [+0.01, +0.31] |  |
| fifth | C+R-CFAR-1 - C (CFAR-1 fusion gain over C) | auto | +0.06 [-0.00, +0.13] (+0.06..+0.06) | +0.20 [-0.08, +0.42] (+0.20..+0.20) | -0.14 [-0.34, +0.11] |  |
| fifth | C+R-CFAR-1 - C (CFAR-1 fusion gain over C) | motion | +0.05 [-0.01, +0.12] (+0.05..+0.06) | +0.16 [-0.03, +0.33] (+0.16..+0.16) | -0.10 [-0.26, +0.05] |  |
| central | R-GRT head - R-CFAR-5 head (radar-only pair) | auto | +0.02 [-0.07, +0.10] (+0.02..+0.02) unresolved | +0.01 [-0.00, +0.02] (+0.01..+0.01) good_enough | +0.01 [-0.07, +0.09] | unresolved |
| central | R-GRT head - R-CFAR-5 head (radar-only pair) | motion | +0.02 [-0.06, +0.10] (+0.02..+0.02) unresolved | +0.01 [-0.00, +0.02] (+0.01..+0.01) good_enough | +0.01 [-0.07, +0.09] | unresolved |
| central | R-CFAR-5 head - R-CFAR occ-only head (attribution: Doppler + power) | auto | +0.18 [+0.12, +0.23] (+0.17..+0.18) | +0.00 [-0.00, +0.01] (+0.00..+0.00) | +0.17 [+0.12, +0.23] |  |
| central | R-CFAR-5 head - R-CFAR occ-only head (attribution: Doppler + power) | motion | +0.18 [+0.12, +0.23] (+0.18..+0.18) | +0.00 [-0.00, +0.01] (+0.00..+0.00) | +0.17 [+0.12, +0.23] |  |
| ptbreeze | R-GRT head - R-CFAR-5 head (radar-only pair) | auto | +0.10 [+0.06, +0.16] (+0.10..+0.10) grt_needed | +0.02 [+0.01, +0.05] (+0.02..+0.03) unresolved | +0.08 [+0.03, +0.14] | descriptive (ineligible) |
| ptbreeze | R-GRT head - R-CFAR-5 head (radar-only pair) | motion | +0.14 [+0.09, +0.20] (+0.14..+0.14) grt_needed | +0.02 [+0.01, +0.05] (+0.02..+0.03) unresolved | +0.12 [+0.05, +0.18] | contradicted |
| ptbreeze | R-CFAR-5 head - R-CFAR occ-only head (attribution: Doppler + power) | auto | -0.02 [-0.05, -0.01] (-0.02..-0.02) | +0.00 [-0.00, +0.00] (+0.00..+0.00) | -0.02 [-0.05, -0.01] |  |
| ptbreeze | R-CFAR-5 head - R-CFAR occ-only head (attribution: Doppler + power) | motion | -0.02 [-0.04, -0.01] (-0.02..-0.02) | +0.00 [-0.00, +0.00] (+0.00..+0.00) | -0.02 [-0.04, -0.01] |  |

## VEHICLE near (secondary: no bar)

Support: S0 counted truths in the evaluation region, boxes (10 s blocks).

| fold | reading | moving | stopped | unknown | unknown share | eligible |
|---|---|---|---|---|---|---|
| fifth | auto | 234 (73) | 38 (18) | 186 | 0.41 | **no** |
| fifth | motion | 322 (106) | 45 (21) | 91 | 0.20 | yes |
| central | auto | 1132 (208) | 585 (159) | 560 | 0.25 | yes |
| central | motion | 1140 (209) | 755 (174) | 382 | 0.17 | yes |
| ptbreeze | auto | 1291 (226) | 282 (58) | 585 | 0.27 | yes |
| ptbreeze | motion | 1350 (238) | 326 (86) | 482 | 0.22 | yes |

AP by motion (S0):

| fold | column | moving, auto | stopped, auto | moving, motion | stopped, motion |
|---|---|---|---|---|---|
| fifth | C | 0.88 [0.80, 0.95] | 0.77 [0.60, 0.95] | 0.89 [0.83, 0.94] | 0.75 [0.58, 0.89] |
| fifth | C+R-GRT | 0.92 [0.87, 0.96] | 0.77 [0.57, 0.95] | 0.92 [0.89, 0.95] | 0.76 [0.57, 0.91] |
| fifth | C+R-CFAR | 0.90 [0.81, 0.96] | 0.80 [0.57, 0.98] | 0.93 [0.86, 0.97] | 0.79 [0.57, 0.95] |
| fifth | C+R-CFAR-1 | 0.90 [0.83, 0.96] | 0.83 [0.63, 0.98] | 0.92 [0.87, 0.96] | 0.81 [0.63, 0.95] |
| fifth | R-GRT head | 0.51 [0.40, 0.60] | 0.27 [0.10, 0.45] | 0.55 [0.45, 0.62] | 0.27 [0.11, 0.44] |
| fifth | R-CFAR-5 head | 0.22 [0.13, 0.33] | 0.29 [0.10, 0.52] | 0.22 [0.14, 0.32] | 0.33 [0.14, 0.54] |
| fifth | R-CFAR occ-only head | 0.12 [0.08, 0.18] | 0.08 [0.05, 0.16] | 0.13 [0.09, 0.19] | 0.09 [0.06, 0.18] |
| central | R-GRT head | 0.60 [0.56, 0.64] | 0.51 [0.46, 0.57] | 0.60 [0.56, 0.64] | 0.54 [0.49, 0.59] |
| central | R-CFAR-5 head | 0.28 [0.25, 0.31] | 0.15 [0.12, 0.20] | 0.28 [0.25, 0.31] | 0.17 [0.14, 0.21] |
| central | R-CFAR occ-only head | 0.38 [0.34, 0.42] | 0.33 [0.28, 0.39] | 0.38 [0.34, 0.42] | 0.36 [0.31, 0.41] |
| ptbreeze | R-GRT head | 0.85 [0.83, 0.88] | 0.29 [0.20, 0.40] | 0.86 [0.84, 0.88] | 0.34 [0.25, 0.43] |
| ptbreeze | R-CFAR-5 head | 0.22 [0.19, 0.26] | 0.12 [0.05, 0.20] | 0.22 [0.19, 0.26] | 0.11 [0.05, 0.18] |
| ptbreeze | R-CFAR occ-only head | 0.61 [0.57, 0.65] | 0.07 [0.04, 0.11] | 0.61 [0.57, 0.65] | 0.10 [0.06, 0.14] |

Paired differences, DiD_M = delta(moving) - delta(stopped):

| fold | difference | reading | delta moving | delta stopped | DiD_M (S0) | H_M |
|---|---|---|---|---|---|---|
| fifth | C+R-GRT - C+R-CFAR (fusion pair) | auto | +0.02 [-0.02, +0.08] (+0.02..+0.02) unresolved | -0.03 [-0.09, +0.03] (-0.03..-0.03) n too small | +0.06 [-0.02, +0.13] | descriptive (ineligible) |
| fifth | C+R-GRT - C+R-CFAR (fusion pair) | motion | -0.00 [-0.04, +0.05] (-0.00..-0.00) good_enough | -0.03 [-0.10, +0.03] (-0.03..-0.03) good_enough | +0.03 [-0.04, +0.10] | unresolved |
| fifth | R-GRT head - R-CFAR-5 head (radar-only pair) | auto | +0.29 [+0.16, +0.41] (+0.29..+0.29) grt_needed | -0.02 [-0.24, +0.17] (-0.02..-0.02) n too small | +0.31 [+0.09, +0.55] | descriptive (ineligible) |
| fifth | R-GRT head - R-CFAR-5 head (radar-only pair) | motion | +0.33 [+0.22, +0.42] (+0.33..+0.33) grt_needed | -0.06 [-0.26, +0.13] (-0.06..-0.06) unresolved | +0.38 [+0.18, +0.60] | contradicted |
| fifth | R-CFAR-5 head - R-CFAR occ-only head (attribution: Doppler + power) | auto | +0.10 [+0.02, +0.17] (+0.10..+0.10) | +0.21 [+0.03, +0.40] (+0.21..+0.21) | -0.11 [-0.32, +0.08] |  |
| fifth | R-CFAR-5 head - R-CFAR occ-only head (attribution: Doppler + power) | motion | +0.09 [+0.03, +0.14] (+0.09..+0.09) | +0.23 [+0.06, +0.40] (+0.23..+0.23) | -0.15 [-0.32, +0.03] |  |
| fifth | C+R-GRT - C (fusion gain over C) | auto | +0.04 [+0.00, +0.09] (+0.04..+0.04) | -0.01 [-0.09, +0.08] (-0.01..-0.01) | +0.05 [-0.05, +0.15] |  |
| fifth | C+R-GRT - C (fusion gain over C) | motion | +0.03 [-0.00, +0.08] (+0.03..+0.03) | +0.01 [-0.04, +0.08] (+0.01..+0.01) | +0.02 [-0.06, +0.09] |  |
| fifth | C+R-CFAR-1 - C (CFAR-1 fusion gain over C) | auto | +0.02 [-0.00, +0.05] (+0.02..+0.02) | +0.05 [-0.01, +0.12] (+0.05..+0.06) | -0.03 [-0.10, +0.04] |  |
| fifth | C+R-CFAR-1 - C (CFAR-1 fusion gain over C) | motion | +0.03 [+0.00, +0.05] (+0.03..+0.03) | +0.06 [+0.00, +0.13] (+0.06..+0.07) | -0.03 [-0.11, +0.03] |  |
| central | R-GRT head - R-CFAR-5 head (radar-only pair) | auto | +0.32 [+0.28, +0.36] (+0.32..+0.32) grt_needed | +0.36 [+0.31, +0.41] (+0.36..+0.36) grt_needed | -0.04 [-0.10, +0.01] | unresolved |
| central | R-GRT head - R-CFAR-5 head (radar-only pair) | motion | +0.32 [+0.28, +0.36] (+0.32..+0.32) grt_needed | +0.37 [+0.32, +0.41] (+0.37..+0.37) grt_needed | -0.05 [-0.10, +0.00] | unresolved |
| central | R-CFAR-5 head - R-CFAR occ-only head (attribution: Doppler + power) | auto | -0.10 [-0.13, -0.06] (-0.10..-0.10) | -0.18 [-0.23, -0.12] (-0.18..-0.18) | +0.08 [+0.02, +0.13] |  |
| central | R-CFAR-5 head - R-CFAR occ-only head (attribution: Doppler + power) | motion | -0.10 [-0.13, -0.06] (-0.10..-0.10) | -0.19 [-0.24, -0.14] (-0.19..-0.19) | +0.09 [+0.04, +0.14] |  |
| ptbreeze | R-GRT head - R-CFAR-5 head (radar-only pair) | auto | +0.63 [+0.60, +0.66] (+0.63..+0.63) grt_needed | +0.17 [+0.07, +0.28] (+0.17..+0.18) grt_needed | +0.46 [+0.35, +0.57] | contradicted |
| ptbreeze | R-GRT head - R-CFAR-5 head (radar-only pair) | motion | +0.63 [+0.60, +0.67] (+0.63..+0.63) grt_needed | +0.23 [+0.13, +0.33] (+0.23..+0.23) grt_needed | +0.40 [+0.30, +0.51] | contradicted |
| ptbreeze | R-CFAR-5 head - R-CFAR occ-only head (attribution: Doppler + power) | auto | -0.39 [-0.44, -0.34] (-0.39..-0.39) | +0.05 [-0.03, +0.12] (+0.05..+0.05) | -0.44 [-0.53, -0.35] |  |
| ptbreeze | R-CFAR-5 head - R-CFAR occ-only head (attribution: Doppler + power) | motion | -0.39 [-0.43, -0.34] (-0.39..-0.39) | +0.02 [-0.07, +0.09] (+0.01..+0.02) | -0.40 [-0.49, -0.31] |  |

## Against the exploratory run (explore/motion_strata.py, S0, seed 0; its reading 'v5' = 'motion')

Cells whose S0 point estimate moved by more than 0.02, or whose eligibility or H_M words changed (exploratory words were read on S0 alone).

None.

