# v5 extra 2, C+L+R-GRT (occupancy-map variant) − C+L, fifth, seed 0 (2026-11-18, Eng; interim: one fold, one seed, descriptive outcome words)

**C+L+R here is C+L+R-GRT, the occupancy-map variant.** Its radar input is GRT's occupancy probability map, the same map C+R-GRT uses, not the decoder tokens. The front-end rule was fixed before either result was seen (`docs/designs/v5-extra-lidar.md` §2.3): C+R-tok's clean VRU near S0 AP on fifth seed 0 was 0.850, not above C+R-GRT's 0.854, so `cl_r_grt` was used (`$V5_ROOT/v5x/results/frontend.json`, 2026-11-18 03:39 CST). That choice was made on the same development fold this table reports. The token variant (`cl_r_tok`) was not trained (an option, §4, which needs its own approval).

- **Quantity.** AP(C+L+R-GRT) − AP(C+L), VRU near and vehicle near, per row. The cell gives the S0 point, its S0 95 % CI (paired 10 s block bootstrap, 219 blocks) and the range of the S0–S3 points.
- **Words.** v5's cell rule at margin 0.05 (`eval/v5_score.compare`; S0–S3 must agree; skill guard at the prior's AP + 0.05):
  - "radar needed": lower bound ≥ 0.05;
  - "C+L good enough": upper bound < 0.05;
  - "unresolved"; "no skill".
  - These are descriptive outcome words on one fold and one seed, not a registered claim.
  - "C+L good enough" also covers rows where C+L+R-GRT is clearly *below* C+L. The headlines count those rows separately.
- **Rows.** Claim rows (LiDAR degraded): rain, snow, smoke and mud S1–S4, full_dropout, sector30, sector60. The radar-clean `_rc` variants are descriptive. Clean and night S1–S4 are reference only (rule 1: the GT is LiDAR).
- **Reference columns.** C, C+R-GRT and C+R-tok read no LiDAR, so on full_dropout and the sector rows they read their clean row.
- **What was scored.** `scripts/v5x_lidar_contrast.py --clr cl_r_grt --fold fifth --seed 0`, with `eval/v5_score.py`'s `Fold` as a library: det-v1 matching, 101-point AP, each column's validation-chosen NMS radius. The script and `eval/` were byte-identical to master `9f582668`.
- **Labels and provenance.** `det-gt-v1-dev` (MANIFEST sha256 `8c3c3f45…`), config sha256 `ceca7e99…`, strata sha256 `7757c245…`, v5 fingerprint `384d484897ee`, not provisional.
- **Compute.** Score: CPU only on server5 (nice 19, ≤ 8 threads, ≤ 8 GB; rule 15), 11/18 14:01 to 19:29 CST, exit 0. Final folds were not read.
- **Output files.** `$V5_ROOT/v5x/results/cl_fifth_s0.json` (sha256 `d5005559…`) and `.md` (sha256 `3ec59156…`). The full table at the end is the `.md`, with its separator rows fixed.

## Headlines (descriptive)

### Outcome words over the rows (S0–S3 agree)

| Class | Rows | radar needed | C+L good enough | unresolved | no skill | CI above 0 (all of S0–S3) | CI below 0 (all of S0–S3) |
|---|---|---|---|---|---|---|---|
| VRU near | 19 claim rows | 2 | 6 | 10 | 1 | 6 | 1 |
| VRU near | 16 `_rc` rows | 2 | 5 | 9 | 0 | 4 | 0 |
| vehicle near | 19 claim rows | 0 | 18 | 1 | 0 | 1 | **12** |
| vehicle near | 16 `_rc` rows | 0 | 14 | 2 | 0 | 0 | 8 |

### VRU near
- **"radar needed"** on full_dropout, +0.379 [+0.269, +0.492] (C+L 0.117, C+L+R-GRT 0.496), and on sector60, +0.128 [+0.072, +0.193].
- **Point above 0.05 but unresolved:** mud S1 +0.081 [+0.046, +0.123], mud S2 +0.100 [+0.043, +0.160], smoke S4 +0.094 [+0.039, +0.165] and sector30 +0.061 [+0.030, +0.092]. Their lower bounds are above 0, below the margin.
- **No skill:** mud S4, where every column is near 0.02–0.03.
- **CI below 0:** mud S4 only, −0.006 [−0.029, −0.001].

### Vehicle near
C+L+R-GRT is **below C+L on 12 of the 19 claim rows** (CI below 0 under every scoring). Its CI is above 0 only on full_dropout, +0.081 [+0.035, +0.128], which is unresolved. The largest drops are in smoke and snow:

| Row | C+L | C+L+R-GRT | C+L+R-GRT − C+L |
|---|---|---|---|
| smoke S2 | 0.737 | 0.564 | −0.172 [−0.216, −0.125] |
| smoke S3 | 0.455 | 0.210 | −0.246 [−0.314, −0.195] |
| smoke S4 | 0.248 | 0.089 | −0.158 [−0.217, −0.109] |
| snow S4 | 0.625 | 0.492 | −0.133 [−0.170, −0.089] |
| rain S4 | 0.608 | 0.538 | −0.070 [−0.111, −0.025] |

### Against the camera-radar columns (S0 AP; mean and worst case over the 19 claim rows)
The camera-radar columns read clean on full_dropout and the sector rows, so this is a description, not a contrast.

| Class | C+L | C+L+R-GRT | C | C+R-GRT | C+R-tok |
|---|---|---|---|---|---|
| VRU near, mean | 0.526 | 0.572 | 0.559 | 0.648 | 0.660 |
| VRU near, worst row | 0.024 (smoke S4) | 0.022 (mud S4) | 0.026 (mud S4) | 0.027 (mud S4) | 0.023 (mud S4) |
| vehicle near, mean | 0.688 | 0.633 | 0.619 | 0.634 | 0.682 |
| vehicle near, worst row | 0.185 (mud S4) | 0.089 (smoke S4) | 0.010 (smoke S4) | 0.073 (smoke S4) | 0.028 (mud S4) |

- On VRU near, C+L+R-GRT's mean is above C+L's but below C+R-GRT's and C+R-tok's. On full_dropout it reaches 0.496, against C+R-GRT's 0.854 on the same (LiDAR-free) inputs.
- On vehicle near, C+L+R-GRT's mean matches C+R-GRT's and is below C+L's.
- The worst rows are near 0 for every column on VRU (mud S4), so the worst case does not separate the columns there.
- **Not tested here:** why. One candidate is the recipe: C+L+R-GRT trained on clean frames only (clean LiDAR, which is the GT source) and without modality dropout (`docs/designs/v5-extra-lidar.md` §2.2), so it may lean on the LiDAR channel and lose more than C+L when that channel degrades. That is a hypothesis, not a result.

### Reference only (rule 1)
Clean C+L+R-GRT − C+L: VRU +0.002 [−0.025, +0.030], vehicle −0.006 [−0.032, +0.014]. Night S3 VRU is +0.050 [+0.001, +0.089].

## Not done
- Other folds and seed 1; the token front end (`cl_r_tok`); modality dropout; filtered LiDAR; Hahner fog (`docs/designs/v5-extra-lidar.md` §6).
- Far and all buckets: `v5x_lidar_contrast.py` scores near only.

## Full table (`cl_fifth_s0.md`, verbatim except the two separator rows: the script writes 8 cells for 9 columns)

**Interim: one fold, one seed.** Fold fifth, seed 0, near, C+L+R-GRT - C+L. S0 point [S0 95 % CI] (range of S0-S3 points); words at margin 0.05 when S0-S3 agree. Clean and night are reference only (rule 1).

### vru near (prior 0.003)

| Kind | Row | AP C+L | AP C+L+R-GRT | AP C | AP C+R-GRT | AP C+R-tok | C+L+R-GRT - C+L | Words |
|---|---|---|---|---|---|---|---|---|
| claim (LiDAR degraded) | rain_s1 | 0.870 | 0.883 | 0.762 | 0.848 | 0.854 | +0.013 [-0.021, +0.041] (+0.013..+0.014) | C+L good enough |
| claim (LiDAR degraded) | rain_s2 | 0.823 | 0.818 | 0.732 | 0.785 | 0.786 | -0.006 [-0.040, +0.023] (-0.006..-0.002) | C+L good enough |
| claim (LiDAR degraded) | rain_s3 | 0.737 | 0.744 | 0.688 | 0.687 | 0.729 | +0.007 [-0.052, +0.050] (+0.006..+0.011) | unresolved |
| claim (LiDAR degraded) | rain_s4 | 0.585 | 0.615 | 0.409 | 0.510 | 0.536 | +0.030 [-0.025, +0.073] (+0.026..+0.030) | unresolved |
| claim (LiDAR degraded) | snow_s1 | 0.828 | 0.830 | 0.772 | 0.828 | 0.848 | +0.001 [-0.041, +0.033] (+0.001..+0.002) | C+L good enough |
| claim (LiDAR degraded) | snow_s2 | 0.744 | 0.777 | 0.700 | 0.787 | 0.809 | +0.032 [-0.008, +0.068] (+0.032..+0.036) | unresolved |
| claim (LiDAR degraded) | snow_s3 | 0.682 | 0.665 | 0.646 | 0.716 | 0.737 | -0.018 [-0.111, +0.063] (-0.022..-0.018) | unresolved |
| claim (LiDAR degraded) | snow_s4 | 0.554 | 0.525 | 0.569 | 0.626 | 0.664 | -0.029 [-0.097, +0.039] (-0.029..-0.025) | C+L good enough |
| claim (LiDAR degraded) | smoke_s1 | 0.768 | 0.779 | 0.712 | 0.787 | 0.801 | +0.011 [-0.033, +0.049] (+0.008..+0.011) | C+L good enough |
| claim (LiDAR degraded) | smoke_s2 | 0.552 | 0.554 | 0.418 | 0.682 | 0.682 | +0.001 [-0.067, +0.057] (+0.001..+0.005) | unresolved |
| claim (LiDAR degraded) | smoke_s3 | 0.248 | 0.231 | 0.201 | 0.534 | 0.460 | -0.017 [-0.106, +0.073] (-0.017..-0.017) | unresolved |
| claim (LiDAR degraded) | smoke_s4 | 0.024 | 0.118 | 0.033 | 0.234 | 0.399 | +0.094 [+0.039, +0.165] (+0.092..+0.094) | unresolved |
| claim (LiDAR degraded) | mud_s1 | 0.684 | 0.765 | 0.719 | 0.824 | 0.834 | +0.081 [+0.046, +0.123] (+0.081..+0.085) | unresolved |
| claim (LiDAR degraded) | mud_s2 | 0.446 | 0.546 | 0.580 | 0.761 | 0.723 | +0.100 [+0.043, +0.160] (+0.097..+0.100) | unresolved |
| claim (LiDAR degraded) | mud_s3 | 0.074 | 0.080 | 0.284 | 0.106 | 0.116 | +0.006 [-0.021, +0.034] (+0.006..+0.007) | C+L good enough |
| claim (LiDAR degraded) | mud_s4 | 0.028 | 0.022 | 0.026 | 0.027 | 0.023 | -0.006 [-0.029, -0.001] (-0.006..-0.006) | no skill |
| claim (LiDAR degraded) | full_dropout | 0.117 | 0.496 | 0.792 | 0.854 | 0.850 | +0.379 [+0.269, +0.492] (+0.379..+0.385) | radar needed |
| claim (LiDAR degraded) | sector30 | 0.732 | 0.793 | 0.792 | 0.854 | 0.850 | +0.061 [+0.030, +0.092] (+0.061..+0.061) | unresolved |
| claim (LiDAR degraded) | sector60 | 0.505 | 0.633 | 0.792 | 0.854 | 0.850 | +0.128 [+0.072, +0.193] (+0.128..+0.133) | radar needed |
| descriptive (LiDAR degraded, radar clean) | rain_s1_rc | 0.870 | 0.880 | 0.762 | 0.850 | 0.861 | +0.010 [-0.023, +0.038] (+0.010..+0.012) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | rain_s2_rc | 0.823 | 0.818 | 0.732 | 0.806 | 0.824 | -0.005 [-0.036, +0.021] (-0.005..-0.002) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | rain_s3_rc | 0.737 | 0.746 | 0.688 | 0.752 | 0.798 | +0.009 [-0.048, +0.052] (+0.009..+0.014) | unresolved |
| descriptive (LiDAR degraded, radar clean) | rain_s4_rc | 0.585 | 0.627 | 0.409 | 0.619 | 0.677 | +0.042 [-0.019, +0.090] (+0.037..+0.042) | unresolved |
| descriptive (LiDAR degraded, radar clean) | snow_s1_rc | 0.828 | 0.825 | 0.772 | 0.823 | 0.847 | -0.004 [-0.044, +0.028] (-0.004..-0.002) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | snow_s2_rc | 0.744 | 0.780 | 0.700 | 0.787 | 0.822 | +0.035 [-0.007, +0.074] (+0.035..+0.040) | unresolved |
| descriptive (LiDAR degraded, radar clean) | snow_s3_rc | 0.682 | 0.663 | 0.646 | 0.729 | 0.749 | -0.019 [-0.107, +0.058] (-0.022..-0.019) | unresolved |
| descriptive (LiDAR degraded, radar clean) | snow_s4_rc | 0.554 | 0.521 | 0.569 | 0.649 | 0.671 | -0.033 [-0.099, +0.036] (-0.033..-0.027) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | smoke_s1_rc | 0.768 | 0.775 | 0.712 | 0.776 | 0.793 | +0.008 [-0.037, +0.047] (+0.004..+0.008) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | smoke_s2_rc | 0.552 | 0.554 | 0.418 | 0.682 | 0.687 | +0.002 [-0.064, +0.058] (+0.001..+0.006) | unresolved |
| descriptive (LiDAR degraded, radar clean) | smoke_s3_rc | 0.248 | 0.241 | 0.201 | 0.530 | 0.475 | -0.007 [-0.090, +0.078] (-0.007..-0.006) | unresolved |
| descriptive (LiDAR degraded, radar clean) | smoke_s4_rc | 0.024 | 0.117 | 0.033 | 0.222 | 0.401 | +0.093 [+0.036, +0.166] (+0.092..+0.095) | unresolved |
| descriptive (LiDAR degraded, radar clean) | mud_s1_rc | 0.684 | 0.763 | 0.719 | 0.821 | 0.835 | +0.079 [+0.044, +0.119] (+0.079..+0.081) | unresolved |
| descriptive (LiDAR degraded, radar clean) | mud_s2_rc | 0.446 | 0.567 | 0.580 | 0.790 | 0.792 | +0.121 [+0.061, +0.187] (+0.121..+0.122) | radar needed |
| descriptive (LiDAR degraded, radar clean) | mud_s3_rc | 0.074 | 0.214 | 0.284 | 0.552 | 0.574 | +0.140 [+0.065, +0.231] (+0.137..+0.141) | radar needed |
| descriptive (LiDAR degraded, radar clean) | mud_s4_rc | 0.028 | 0.060 | 0.026 | 0.237 | 0.360 | +0.032 [-0.001, +0.083] (+0.032..+0.033) | unresolved |
| reference only (rule 1) | clean | 0.887 | 0.889 | 0.792 | 0.854 | 0.850 | +0.002 [-0.025, +0.030] (+0.002..+0.006) | C+L good enough |
| reference only (rule 1) | night_s1 | 0.891 | 0.887 | 0.792 | 0.856 | 0.849 | -0.004 [-0.031, +0.022] (-0.004..-0.003) | C+L good enough |
| reference only (rule 1) | night_s2 | 0.866 | 0.871 | 0.685 | 0.819 | 0.824 | +0.005 [-0.032, +0.040] (+0.005..+0.006) | C+L good enough |
| reference only (rule 1) | night_s3 | 0.766 | 0.816 | 0.437 | 0.689 | 0.755 | +0.050 [+0.001, +0.089] (+0.046..+0.050) | unresolved |
| reference only (rule 1) | night_s4 | 0.644 | 0.663 | 0.141 | 0.481 | 0.613 | +0.019 [-0.038, +0.062] (+0.019..+0.021) | unresolved |

### vehicle near (prior 0.077)

| Kind | Row | AP C+L | AP C+L+R-GRT | AP C | AP C+R-GRT | AP C+R-tok | C+L+R-GRT - C+L | Words |
|---|---|---|---|---|---|---|---|---|
| claim (LiDAR degraded) | rain_s1 | 0.896 | 0.878 | 0.888 | 0.884 | 0.892 | -0.018 [-0.047, +0.004] (-0.018..-0.018) | C+L good enough |
| claim (LiDAR degraded) | rain_s2 | 0.846 | 0.834 | 0.823 | 0.818 | 0.838 | -0.012 [-0.038, +0.007] (-0.012..-0.011) | C+L good enough |
| claim (LiDAR degraded) | rain_s3 | 0.788 | 0.749 | 0.694 | 0.680 | 0.737 | -0.039 [-0.074, -0.014] (-0.039..-0.039) | C+L good enough |
| claim (LiDAR degraded) | rain_s4 | 0.608 | 0.538 | 0.418 | 0.389 | 0.444 | -0.070 [-0.111, -0.025] (-0.070..-0.068) | C+L good enough |
| claim (LiDAR degraded) | snow_s1 | 0.866 | 0.839 | 0.841 | 0.855 | 0.879 | -0.027 [-0.053, -0.012] (-0.027..-0.026) | C+L good enough |
| claim (LiDAR degraded) | snow_s2 | 0.816 | 0.780 | 0.754 | 0.754 | 0.853 | -0.035 [-0.065, -0.012] (-0.035..-0.034) | C+L good enough |
| claim (LiDAR degraded) | snow_s3 | 0.746 | 0.698 | 0.651 | 0.609 | 0.781 | -0.048 [-0.089, -0.017] (-0.048..-0.047) | C+L good enough |
| claim (LiDAR degraded) | snow_s4 | 0.625 | 0.492 | 0.438 | 0.422 | 0.632 | -0.133 [-0.170, -0.089] (-0.133..-0.133) | C+L good enough |
| claim (LiDAR degraded) | smoke_s1 | 0.836 | 0.796 | 0.799 | 0.804 | 0.865 | -0.040 [-0.071, -0.013] (-0.040..-0.038) | C+L good enough |
| claim (LiDAR degraded) | smoke_s2 | 0.737 | 0.564 | 0.609 | 0.589 | 0.799 | -0.172 [-0.216, -0.125] (-0.172..-0.172) | C+L good enough |
| claim (LiDAR degraded) | smoke_s3 | 0.455 | 0.210 | 0.245 | 0.214 | 0.553 | -0.246 [-0.314, -0.195] (-0.246..-0.246) | C+L good enough |
| claim (LiDAR degraded) | smoke_s4 | 0.248 | 0.089 | 0.010 | 0.073 | 0.286 | -0.158 [-0.217, -0.109] (-0.158..-0.158) | C+L good enough |
| claim (LiDAR degraded) | mud_s1 | 0.846 | 0.855 | 0.848 | 0.864 | 0.883 | +0.008 [-0.014, +0.034] (+0.008..+0.008) | C+L good enough |
| claim (LiDAR degraded) | mud_s2 | 0.713 | 0.695 | 0.685 | 0.660 | 0.634 | -0.018 [-0.061, +0.019] (-0.018..-0.018) | C+L good enough |
| claim (LiDAR degraded) | mud_s3 | 0.392 | 0.327 | 0.360 | 0.422 | 0.142 | -0.065 [-0.127, -0.013] (-0.065..-0.065) | C+L good enough |
| claim (LiDAR degraded) | mud_s4 | 0.185 | 0.123 | 0.054 | 0.259 | 0.028 | -0.062 [-0.121, -0.009] (-0.062..-0.062) | C+L good enough |
| claim (LiDAR degraded) | full_dropout | 0.733 | 0.814 | 0.881 | 0.914 | 0.903 | +0.081 [+0.035, +0.128] (+0.081..+0.081) | unresolved |
| claim (LiDAR degraded) | sector30 | 0.886 | 0.885 | 0.881 | 0.914 | 0.903 | -0.001 [-0.027, +0.018] (-0.001..-0.001) | C+L good enough |
| claim (LiDAR degraded) | sector60 | 0.849 | 0.865 | 0.881 | 0.914 | 0.903 | +0.016 [-0.019, +0.044] (+0.016..+0.016) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | rain_s1_rc | 0.896 | 0.878 | 0.888 | 0.904 | 0.894 | -0.018 [-0.045, +0.007] (-0.018..-0.017) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | rain_s2_rc | 0.846 | 0.836 | 0.823 | 0.860 | 0.879 | -0.011 [-0.038, +0.011] (-0.011..-0.009) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | rain_s3_rc | 0.788 | 0.766 | 0.694 | 0.788 | 0.815 | -0.023 [-0.058, +0.003] (-0.023..-0.022) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | rain_s4_rc | 0.608 | 0.577 | 0.418 | 0.526 | 0.640 | -0.031 [-0.074, +0.007] (-0.031..-0.029) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | snow_s1_rc | 0.866 | 0.838 | 0.841 | 0.873 | 0.890 | -0.028 [-0.054, -0.011] (-0.028..-0.026) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | snow_s2_rc | 0.816 | 0.780 | 0.754 | 0.789 | 0.851 | -0.036 [-0.058, -0.013] (-0.036..-0.035) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | snow_s3_rc | 0.746 | 0.708 | 0.651 | 0.654 | 0.795 | -0.038 [-0.079, -0.006] (-0.038..-0.037) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | snow_s4_rc | 0.625 | 0.508 | 0.438 | 0.463 | 0.662 | -0.117 [-0.153, -0.076] (-0.117..-0.117) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | smoke_s1_rc | 0.836 | 0.797 | 0.799 | 0.796 | 0.866 | -0.039 [-0.067, -0.011] (-0.039..-0.037) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | smoke_s2_rc | 0.737 | 0.563 | 0.609 | 0.602 | 0.770 | -0.174 [-0.219, -0.128] (-0.174..-0.174) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | smoke_s3_rc | 0.455 | 0.201 | 0.245 | 0.220 | 0.547 | -0.255 [-0.313, -0.201] (-0.255..-0.255) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | smoke_s4_rc | 0.248 | 0.089 | 0.010 | 0.075 | 0.296 | -0.158 [-0.208, -0.099] (-0.158..-0.158) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | mud_s1_rc | 0.846 | 0.856 | 0.848 | 0.863 | 0.881 | +0.010 [-0.017, +0.031] (+0.010..+0.010) | C+L good enough |
| descriptive (LiDAR degraded, radar clean) | mud_s2_rc | 0.713 | 0.725 | 0.685 | 0.707 | 0.757 | +0.011 [-0.041, +0.051] (+0.011..+0.011) | unresolved |
| descriptive (LiDAR degraded, radar clean) | mud_s3_rc | 0.392 | 0.414 | 0.360 | 0.494 | 0.557 | +0.022 [-0.047, +0.080] (+0.022..+0.022) | unresolved |
| descriptive (LiDAR degraded, radar clean) | mud_s4_rc | 0.185 | 0.133 | 0.054 | 0.178 | 0.288 | -0.052 [-0.109, +0.002] (-0.052..-0.052) | C+L good enough |
| reference only (rule 1) | clean | 0.902 | 0.895 | 0.881 | 0.914 | 0.903 | -0.006 [-0.032, +0.014] (-0.006..-0.005) | C+L good enough |
| reference only (rule 1) | night_s1 | 0.906 | 0.895 | 0.880 | 0.912 | 0.904 | -0.011 [-0.024, +0.011] (-0.011..-0.010) | C+L good enough |
| reference only (rule 1) | night_s2 | 0.898 | 0.894 | 0.856 | 0.893 | 0.894 | -0.005 [-0.036, +0.022] (-0.005..-0.004) | C+L good enough |
| reference only (rule 1) | night_s3 | 0.869 | 0.861 | 0.762 | 0.851 | 0.869 | -0.008 [-0.039, +0.023] (-0.008..-0.008) | C+L good enough |
| reference only (rule 1) | night_s4 | 0.725 | 0.692 | 0.305 | 0.586 | 0.696 | -0.032 [-0.090, +0.011] (-0.032..-0.032) | C+L good enough |
