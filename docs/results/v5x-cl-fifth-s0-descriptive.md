# v5 extra 2, C+L alone, fifth, seed 0 (2026-11-17, Eng; interim: one fold, one seed, descriptive, AP points only)

C+L (camera + LiDAR, `docs/designs/v5-extra-lidar.md`) beside the camera-radar columns. It was scored now at Po-Lin's request (via main) instead of waiting for C+L+R. The pre-registered C+L+R − C+L cells, with CIs and words, come from `scripts/v5x_lidar_contrast.py` once C+L+R is trained. **There are no contrasts, CIs or outcome words here.**

- **What was scored.** `scripts/v5x_cl_descriptive.py`, with `eval/v5_score.py`'s `Fold` as a library: det-v1 matching, 101-point AP, NMS radius chosen per column on validation (every column: VRU 1.0 m, vehicle 2.0 m). Classes VRU and vehicle; buckets near (0–10 m), far (10–22.37 m) and all (0–22.37 m), from `configs/det_protocol.yaml`. The tables use S0; the near tables also give C+L's S0–S3 range.
- **Rows.** `scripts/v5x_lidar_contrast.py`'s 40 rows.
  - Claim rows (LiDAR degraded): rain, snow, smoke and mud S1–S4, full_dropout, sector30 and sector60.
  - Their radar-clean variants are descriptive.
  - Clean and night S1–S4 are reference only (rule 1: the GT is LiDAR).
  - The camera-radar columns read no LiDAR, so on full_dropout and the sector rows they read their clean row, and C reads the full row on `_rc` rows.
- **Checks.** The 370 near AP values of C, C+R-GRT, C+R-CFAR, C+R-CFAR-1 and C+R-tok equal those of `cr_tok_fifth_s0.json` exactly, with identical provenance.
- **Labels and provenance.** `det-gt-v1-dev` (MANIFEST sha256 `8c3c3f45…`), config sha256 `ceca7e99…`, strata sha256 `7757c245…`, v5 fingerprint `384d484897ee`. Track A fingerprint unchanged.
- **Compute.** CPU only on server5: nice 19, 4 processes × 2 threads, 3.3 GB, 24 min (rule 15). Final folds were not read (`refuse_final`).
- **Output files.** `$V5_ROOT/v5x/results/cl_fifth_s0_descriptive.json` (sha256 `6658ff6d…`) and `.md` (sha256 `212caa47…`). The full table at the end is the `.md` verbatim.

## Headlines (descriptive)

### Mean AP over the 19 LiDAR-degraded claim rows (S0; descriptive, unweighted; on full_dropout and the sector rows the camera-radar columns read clean, so this mean is not a contrast)

| Class | Bucket | C+L | C | C+R-GRT | C+R-CFAR-1 | C+R-tok |
|---|---|---|---|---|---|---|
| VRU | near | 0.526 | 0.559 | 0.648 | 0.636 | 0.660 |
| VRU | far | 0.267 | 0.198 | 0.295 | 0.286 | 0.334 |
| VRU | all | 0.382 | 0.382 | 0.465 | 0.456 | 0.492 |
| vehicle | near | 0.688 | 0.619 | 0.634 | 0.649 | 0.682 |
| vehicle | far | 0.300 | 0.301 | 0.291 | 0.294 | 0.332 |
| vehicle | all | 0.509 | 0.473 | 0.476 | 0.488 | 0.523 |

### Selected rows (S0 AP; clean is reference only, rule 1)


**VRU** (near / far / all)

| Row | C+L | C | C+R-GRT | C+R-CFAR-1 | C+R-tok |
|---|---|---|---|---|---|
| clean | 0.887 / 0.549 / 0.727 | 0.792 / 0.331 / 0.578 | 0.854 / 0.554 / 0.702 | 0.878 / 0.454 / 0.670 | 0.850 / 0.586 / 0.714 |
| rain_s4 | 0.585 / 0.315 / 0.419 | 0.409 / 0.141 / 0.269 | 0.510 / 0.143 / 0.306 | 0.571 / 0.231 / 0.394 | 0.536 / 0.166 / 0.338 |
| snow_s4 | 0.554 / 0.267 / 0.369 | 0.569 / 0.152 / 0.353 | 0.626 / 0.237 / 0.428 | 0.582 / 0.205 / 0.382 | 0.664 / 0.311 / 0.483 |
| smoke_s4 | 0.024 / 0.000 / 0.012 | 0.033 / 0.000 / 0.018 | 0.234 / 0.002 / 0.101 | 0.125 / 0.001 / 0.052 | 0.399 / 0.079 / 0.238 |
| mud_s4 | 0.028 / 0.001 / 0.012 | 0.026 / 0.012 / 0.016 | 0.027 / 0.000 / 0.005 | 0.041 / 0.010 / 0.020 | 0.023 / 0.000 / 0.001 |
| full_dropout | 0.117 / 0.009 / 0.043 | 0.792 / 0.331 / 0.578 | 0.854 / 0.554 / 0.702 | 0.878 / 0.454 / 0.670 | 0.850 / 0.586 / 0.714 |
| sector60 | 0.505 / 0.210 / 0.351 | 0.792 / 0.331 / 0.578 | 0.854 / 0.554 / 0.702 | 0.878 / 0.454 / 0.670 | 0.850 / 0.586 / 0.714 |

**Vehicle** (near / far / all)

| Row | C+L | C | C+R-GRT | C+R-CFAR-1 | C+R-tok |
|---|---|---|---|---|---|
| clean | 0.902 / 0.548 / 0.750 | 0.881 / 0.477 / 0.706 | 0.914 / 0.483 / 0.725 | 0.910 / 0.456 / 0.709 | 0.903 / 0.505 / 0.731 |
| rain_s4 | 0.608 / 0.283 / 0.456 | 0.418 / 0.212 / 0.313 | 0.389 / 0.185 / 0.295 | 0.448 / 0.221 / 0.340 | 0.444 / 0.211 / 0.335 |
| snow_s4 | 0.625 / 0.244 / 0.448 | 0.438 / 0.227 / 0.339 | 0.422 / 0.183 / 0.308 | 0.488 / 0.223 / 0.363 | 0.632 / 0.283 / 0.469 |
| smoke_s4 | 0.248 / 0.010 / 0.137 | 0.010 / 0.002 / 0.003 | 0.073 / 0.001 / 0.015 | 0.047 / 0.000 / 0.019 | 0.286 / 0.136 / 0.215 |
| mud_s4 | 0.185 / 0.019 / 0.067 | 0.054 / 0.046 / 0.042 | 0.259 / 0.021 / 0.136 | 0.053 / 0.042 / 0.045 | 0.028 / 0.029 / 0.024 |
| full_dropout | 0.733 / 0.214 / 0.488 | 0.881 / 0.477 / 0.706 | 0.914 / 0.483 / 0.725 | 0.910 / 0.456 / 0.709 | 0.903 / 0.505 / 0.731 |
| sector60 | 0.849 / 0.404 / 0.650 | 0.881 / 0.477 / 0.706 | 0.914 / 0.483 / 0.725 | 0.910 / 0.456 / 0.709 | 0.903 / 0.505 / 0.731 |

## Full table

**interim: one fold, one seed, descriptive (AP points only).** Fold fifth, seed 0, labels det-gt-v1-dev. S0 AP; near: C+L's S0-S3 range in brackets. Clean and night are reference only (rule 1). No contrast or CI here: the C+L+R - C+L table follows once C+L+R is trained.

### vru near (prior AP 0.003)

| Kind | Row | AP C+L | AP C | AP C+R-GRT | AP C+R-CFAR | AP C+R-CFAR-1 | AP C+R-tok |
|---|---|---|---|---|---|---|---|
| claim (LiDAR degraded) | rain_s1 | 0.870 (0.870..0.870) | 0.762 | 0.848 | 0.842 | 0.875 | 0.854 |
| claim (LiDAR degraded) | rain_s2 | 0.823 (0.823..0.824) | 0.732 | 0.785 | 0.813 | 0.822 | 0.786 |
| claim (LiDAR degraded) | rain_s3 | 0.737 (0.737..0.738) | 0.688 | 0.687 | 0.745 | 0.726 | 0.729 |
| claim (LiDAR degraded) | rain_s4 | 0.585 (0.584..0.585) | 0.409 | 0.510 | 0.589 | 0.571 | 0.536 |
| claim (LiDAR degraded) | snow_s1 | 0.828 (0.828..0.830) | 0.772 | 0.828 | 0.831 | 0.840 | 0.848 |
| claim (LiDAR degraded) | snow_s2 | 0.744 (0.743..0.744) | 0.700 | 0.787 | 0.798 | 0.801 | 0.809 |
| claim (LiDAR degraded) | snow_s3 | 0.682 (0.682..0.686) | 0.646 | 0.716 | 0.689 | 0.714 | 0.737 |
| claim (LiDAR degraded) | snow_s4 | 0.554 (0.548..0.554) | 0.569 | 0.626 | 0.488 | 0.582 | 0.664 |
| claim (LiDAR degraded) | smoke_s1 | 0.768 (0.767..0.768) | 0.712 | 0.787 | 0.794 | 0.768 | 0.801 |
| claim (LiDAR degraded) | smoke_s2 | 0.552 (0.546..0.553) | 0.418 | 0.682 | 0.619 | 0.516 | 0.682 |
| claim (LiDAR degraded) | smoke_s3 | 0.248 (0.244..0.248) | 0.201 | 0.534 | 0.280 | 0.199 | 0.460 |
| claim (LiDAR degraded) | smoke_s4 | 0.024 (0.024..0.024) | 0.033 | 0.234 | 0.078 | 0.125 | 0.399 |
| claim (LiDAR degraded) | mud_s1 | 0.684 (0.684..0.684) | 0.719 | 0.824 | 0.789 | 0.820 | 0.834 |
| claim (LiDAR degraded) | mud_s2 | 0.446 (0.445..0.446) | 0.580 | 0.761 | 0.718 | 0.717 | 0.723 |
| claim (LiDAR degraded) | mud_s3 | 0.074 (0.072..0.074) | 0.284 | 0.106 | 0.354 | 0.324 | 0.116 |
| claim (LiDAR degraded) | mud_s4 | 0.028 (0.028..0.028) | 0.026 | 0.027 | 0.031 | 0.041 | 0.023 |
| claim (LiDAR degraded) | full_dropout | 0.117 (0.114..0.117) | 0.792 | 0.854 | 0.854 | 0.878 | 0.850 |
| claim (LiDAR degraded) | sector30 | 0.732 (0.732..0.735) | 0.792 | 0.854 | 0.854 | 0.878 | 0.850 |
| claim (LiDAR degraded) | sector60 | 0.505 (0.505..0.506) | 0.792 | 0.854 | 0.854 | 0.878 | 0.850 |
| descriptive (LiDAR degraded, radar clean) | rain_s1_rc | 0.870 (0.870..0.870) | 0.762 | 0.850 | 0.842 | 0.869 | 0.861 |
| descriptive (LiDAR degraded, radar clean) | rain_s2_rc | 0.823 (0.823..0.824) | 0.732 | 0.806 | 0.806 | 0.827 | 0.824 |
| descriptive (LiDAR degraded, radar clean) | rain_s3_rc | 0.737 (0.737..0.738) | 0.688 | 0.752 | 0.734 | 0.724 | 0.798 |
| descriptive (LiDAR degraded, radar clean) | rain_s4_rc | 0.585 (0.584..0.585) | 0.409 | 0.619 | 0.589 | 0.549 | 0.677 |
| descriptive (LiDAR degraded, radar clean) | snow_s1_rc | 0.828 (0.828..0.830) | 0.772 | 0.823 | 0.830 | 0.840 | 0.847 |
| descriptive (LiDAR degraded, radar clean) | snow_s2_rc | 0.744 (0.743..0.744) | 0.700 | 0.787 | 0.788 | 0.794 | 0.822 |
| descriptive (LiDAR degraded, radar clean) | snow_s3_rc | 0.682 (0.682..0.686) | 0.646 | 0.729 | 0.683 | 0.701 | 0.749 |
| descriptive (LiDAR degraded, radar clean) | snow_s4_rc | 0.554 (0.548..0.554) | 0.569 | 0.649 | 0.493 | 0.596 | 0.671 |
| descriptive (LiDAR degraded, radar clean) | smoke_s1_rc | 0.768 (0.767..0.768) | 0.712 | 0.776 | 0.796 | 0.770 | 0.793 |
| descriptive (LiDAR degraded, radar clean) | smoke_s2_rc | 0.552 (0.546..0.553) | 0.418 | 0.682 | 0.618 | 0.528 | 0.687 |
| descriptive (LiDAR degraded, radar clean) | smoke_s3_rc | 0.248 (0.244..0.248) | 0.201 | 0.530 | 0.287 | 0.209 | 0.475 |
| descriptive (LiDAR degraded, radar clean) | smoke_s4_rc | 0.024 (0.024..0.024) | 0.033 | 0.222 | 0.077 | 0.126 | 0.401 |
| descriptive (LiDAR degraded, radar clean) | mud_s1_rc | 0.684 (0.684..0.684) | 0.719 | 0.821 | 0.801 | 0.821 | 0.835 |
| descriptive (LiDAR degraded, radar clean) | mud_s2_rc | 0.446 (0.445..0.446) | 0.580 | 0.790 | 0.743 | 0.740 | 0.792 |
| descriptive (LiDAR degraded, radar clean) | mud_s3_rc | 0.074 (0.072..0.074) | 0.284 | 0.552 | 0.464 | 0.404 | 0.574 |
| descriptive (LiDAR degraded, radar clean) | mud_s4_rc | 0.028 (0.028..0.028) | 0.026 | 0.237 | 0.120 | 0.117 | 0.360 |
| reference only (rule 1) | clean | 0.887 (0.884..0.887) | 0.792 | 0.854 | 0.854 | 0.878 | 0.850 |
| reference only (rule 1) | night_s1 | 0.891 (0.891..0.891) | 0.792 | 0.856 | 0.846 | 0.860 | 0.849 |
| reference only (rule 1) | night_s2 | 0.866 (0.866..0.866) | 0.685 | 0.819 | 0.804 | 0.798 | 0.824 |
| reference only (rule 1) | night_s3 | 0.766 (0.765..0.767) | 0.437 | 0.689 | 0.653 | 0.628 | 0.755 |
| reference only (rule 1) | night_s4 | 0.644 (0.640..0.644) | 0.141 | 0.481 | 0.290 | 0.282 | 0.613 |

### vru far (prior AP 0.001)

| Kind | Row | AP C+L | AP C | AP C+R-GRT | AP C+R-CFAR | AP C+R-CFAR-1 | AP C+R-tok |
|---|---|---|---|---|---|---|---|
| claim (LiDAR degraded) | rain_s1 | 0.536 | 0.297 | 0.429 | 0.497 | 0.444 | 0.433 |
| claim (LiDAR degraded) | rain_s2 | 0.492 | 0.250 | 0.335 | 0.423 | 0.415 | 0.359 |
| claim (LiDAR degraded) | rain_s3 | 0.464 | 0.253 | 0.263 | 0.362 | 0.374 | 0.297 |
| claim (LiDAR degraded) | rain_s4 | 0.315 | 0.141 | 0.143 | 0.187 | 0.231 | 0.166 |
| claim (LiDAR degraded) | snow_s1 | 0.490 | 0.309 | 0.440 | 0.471 | 0.407 | 0.487 |
| claim (LiDAR degraded) | snow_s2 | 0.457 | 0.262 | 0.383 | 0.399 | 0.384 | 0.434 |
| claim (LiDAR degraded) | snow_s3 | 0.390 | 0.197 | 0.315 | 0.327 | 0.329 | 0.405 |
| claim (LiDAR degraded) | snow_s4 | 0.267 | 0.152 | 0.237 | 0.190 | 0.205 | 0.311 |
| claim (LiDAR degraded) | smoke_s1 | 0.421 | 0.238 | 0.390 | 0.365 | 0.350 | 0.462 |
| claim (LiDAR degraded) | smoke_s2 | 0.233 | 0.102 | 0.186 | 0.140 | 0.154 | 0.316 |
| claim (LiDAR degraded) | smoke_s3 | 0.009 | 0.002 | 0.022 | 0.011 | 0.008 | 0.077 |
| claim (LiDAR degraded) | smoke_s4 | 0.000 | 0.000 | 0.002 | 0.000 | 0.001 | 0.079 |
| claim (LiDAR degraded) | mud_s1 | 0.293 | 0.248 | 0.519 | 0.445 | 0.413 | 0.520 |
| claim (LiDAR degraded) | mud_s2 | 0.165 | 0.231 | 0.270 | 0.292 | 0.302 | 0.249 |
| claim (LiDAR degraded) | mud_s3 | 0.000 | 0.074 | 0.006 | 0.052 | 0.043 | 0.000 |
| claim (LiDAR degraded) | mud_s4 | 0.001 | 0.012 | 0.000 | 0.000 | 0.010 | 0.000 |
| claim (LiDAR degraded) | full_dropout | 0.009 | 0.331 | 0.554 | 0.501 | 0.454 | 0.586 |
| claim (LiDAR degraded) | sector30 | 0.319 | 0.331 | 0.554 | 0.501 | 0.454 | 0.586 |
| claim (LiDAR degraded) | sector60 | 0.210 | 0.331 | 0.554 | 0.501 | 0.454 | 0.586 |
| descriptive (LiDAR degraded, radar clean) | rain_s1_rc | 0.536 | 0.297 | 0.529 | 0.485 | 0.444 | 0.576 |
| descriptive (LiDAR degraded, radar clean) | rain_s2_rc | 0.492 | 0.250 | 0.441 | 0.436 | 0.429 | 0.538 |
| descriptive (LiDAR degraded, radar clean) | rain_s3_rc | 0.464 | 0.253 | 0.383 | 0.382 | 0.374 | 0.490 |
| descriptive (LiDAR degraded, radar clean) | rain_s4_rc | 0.315 | 0.141 | 0.244 | 0.204 | 0.240 | 0.361 |
| descriptive (LiDAR degraded, radar clean) | snow_s1_rc | 0.490 | 0.309 | 0.450 | 0.463 | 0.417 | 0.535 |
| descriptive (LiDAR degraded, radar clean) | snow_s2_rc | 0.457 | 0.262 | 0.411 | 0.402 | 0.384 | 0.512 |
| descriptive (LiDAR degraded, radar clean) | snow_s3_rc | 0.390 | 0.197 | 0.357 | 0.325 | 0.340 | 0.470 |
| descriptive (LiDAR degraded, radar clean) | snow_s4_rc | 0.267 | 0.152 | 0.287 | 0.185 | 0.202 | 0.376 |
| descriptive (LiDAR degraded, radar clean) | smoke_s1_rc | 0.421 | 0.238 | 0.392 | 0.364 | 0.359 | 0.461 |
| descriptive (LiDAR degraded, radar clean) | smoke_s2_rc | 0.233 | 0.102 | 0.196 | 0.149 | 0.156 | 0.313 |
| descriptive (LiDAR degraded, radar clean) | smoke_s3_rc | 0.009 | 0.002 | 0.033 | 0.011 | 0.006 | 0.078 |
| descriptive (LiDAR degraded, radar clean) | smoke_s4_rc | 0.000 | 0.000 | 0.003 | 0.000 | 0.002 | 0.084 |
| descriptive (LiDAR degraded, radar clean) | mud_s1_rc | 0.293 | 0.248 | 0.484 | 0.459 | 0.412 | 0.520 |
| descriptive (LiDAR degraded, radar clean) | mud_s2_rc | 0.165 | 0.231 | 0.458 | 0.401 | 0.377 | 0.490 |
| descriptive (LiDAR degraded, radar clean) | mud_s3_rc | 0.000 | 0.074 | 0.240 | 0.191 | 0.139 | 0.276 |
| descriptive (LiDAR degraded, radar clean) | mud_s4_rc | 0.001 | 0.012 | 0.043 | 0.005 | 0.012 | 0.111 |
| reference only (rule 1) | clean | 0.549 | 0.331 | 0.554 | 0.501 | 0.454 | 0.586 |
| reference only (rule 1) | night_s1 | 0.542 | 0.317 | 0.547 | 0.519 | 0.454 | 0.586 |
| reference only (rule 1) | night_s2 | 0.513 | 0.255 | 0.523 | 0.503 | 0.415 | 0.574 |
| reference only (rule 1) | night_s3 | 0.403 | 0.137 | 0.334 | 0.321 | 0.267 | 0.450 |
| reference only (rule 1) | night_s4 | 0.297 | 0.026 | 0.149 | 0.103 | 0.079 | 0.307 |

### vru all (prior AP 0.002)

| Kind | Row | AP C+L | AP C | AP C+R-GRT | AP C+R-CFAR | AP C+R-CFAR-1 | AP C+R-tok |
|---|---|---|---|---|---|---|---|
| claim (LiDAR degraded) | rain_s1 | 0.708 | 0.548 | 0.639 | 0.669 | 0.661 | 0.644 |
| claim (LiDAR degraded) | rain_s2 | 0.649 | 0.505 | 0.555 | 0.619 | 0.617 | 0.568 |
| claim (LiDAR degraded) | rain_s3 | 0.578 | 0.472 | 0.468 | 0.550 | 0.544 | 0.506 |
| claim (LiDAR degraded) | rain_s4 | 0.419 | 0.269 | 0.306 | 0.380 | 0.394 | 0.338 |
| claim (LiDAR degraded) | snow_s1 | 0.652 | 0.555 | 0.634 | 0.648 | 0.624 | 0.670 |
| claim (LiDAR degraded) | snow_s2 | 0.578 | 0.490 | 0.582 | 0.595 | 0.586 | 0.625 |
| claim (LiDAR degraded) | snow_s3 | 0.500 | 0.421 | 0.508 | 0.496 | 0.511 | 0.564 |
| claim (LiDAR degraded) | snow_s4 | 0.369 | 0.353 | 0.428 | 0.319 | 0.382 | 0.483 |
| claim (LiDAR degraded) | smoke_s1 | 0.572 | 0.483 | 0.587 | 0.577 | 0.551 | 0.626 |
| claim (LiDAR degraded) | smoke_s2 | 0.355 | 0.251 | 0.424 | 0.373 | 0.328 | 0.493 |
| claim (LiDAR degraded) | smoke_s3 | 0.118 | 0.090 | 0.252 | 0.122 | 0.097 | 0.265 |
| claim (LiDAR degraded) | smoke_s4 | 0.012 | 0.018 | 0.101 | 0.039 | 0.052 | 0.238 |
| claim (LiDAR degraded) | mud_s1 | 0.486 | 0.484 | 0.667 | 0.617 | 0.613 | 0.673 |
| claim (LiDAR degraded) | mud_s2 | 0.302 | 0.402 | 0.513 | 0.504 | 0.505 | 0.478 |
| claim (LiDAR degraded) | mud_s3 | 0.025 | 0.172 | 0.052 | 0.197 | 0.171 | 0.036 |
| claim (LiDAR degraded) | mud_s4 | 0.012 | 0.016 | 0.005 | 0.015 | 0.020 | 0.001 |
| claim (LiDAR degraded) | full_dropout | 0.043 | 0.578 | 0.702 | 0.679 | 0.670 | 0.714 |
| claim (LiDAR degraded) | sector30 | 0.525 | 0.578 | 0.702 | 0.679 | 0.670 | 0.714 |
| claim (LiDAR degraded) | sector60 | 0.351 | 0.578 | 0.702 | 0.679 | 0.670 | 0.714 |
| descriptive (LiDAR degraded, radar clean) | rain_s1_rc | 0.708 | 0.548 | 0.691 | 0.661 | 0.659 | 0.717 |
| descriptive (LiDAR degraded, radar clean) | rain_s2_rc | 0.649 | 0.505 | 0.626 | 0.619 | 0.625 | 0.677 |
| descriptive (LiDAR degraded, radar clean) | rain_s3_rc | 0.578 | 0.472 | 0.563 | 0.552 | 0.544 | 0.639 |
| descriptive (LiDAR degraded, radar clean) | rain_s4_rc | 0.419 | 0.269 | 0.419 | 0.390 | 0.388 | 0.509 |
| descriptive (LiDAR degraded, radar clean) | snow_s1_rc | 0.652 | 0.555 | 0.638 | 0.646 | 0.628 | 0.692 |
| descriptive (LiDAR degraded, radar clean) | snow_s2_rc | 0.578 | 0.490 | 0.599 | 0.592 | 0.584 | 0.668 |
| descriptive (LiDAR degraded, radar clean) | snow_s3_rc | 0.500 | 0.421 | 0.540 | 0.492 | 0.507 | 0.603 |
| descriptive (LiDAR degraded, radar clean) | snow_s4_rc | 0.369 | 0.353 | 0.461 | 0.321 | 0.388 | 0.515 |
| descriptive (LiDAR degraded, radar clean) | smoke_s1_rc | 0.572 | 0.483 | 0.582 | 0.578 | 0.557 | 0.619 |
| descriptive (LiDAR degraded, radar clean) | smoke_s2_rc | 0.355 | 0.251 | 0.431 | 0.377 | 0.335 | 0.491 |
| descriptive (LiDAR degraded, radar clean) | smoke_s3_rc | 0.118 | 0.090 | 0.260 | 0.123 | 0.101 | 0.270 |
| descriptive (LiDAR degraded, radar clean) | smoke_s4_rc | 0.012 | 0.018 | 0.098 | 0.039 | 0.053 | 0.243 |
| descriptive (LiDAR degraded, radar clean) | mud_s1_rc | 0.486 | 0.484 | 0.650 | 0.631 | 0.614 | 0.676 |
| descriptive (LiDAR degraded, radar clean) | mud_s2_rc | 0.302 | 0.402 | 0.620 | 0.568 | 0.551 | 0.634 |
| descriptive (LiDAR degraded, radar clean) | mud_s3_rc | 0.025 | 0.172 | 0.383 | 0.320 | 0.263 | 0.412 |
| descriptive (LiDAR degraded, radar clean) | mud_s4_rc | 0.012 | 0.016 | 0.123 | 0.060 | 0.062 | 0.218 |
| reference only (rule 1) | clean | 0.727 | 0.578 | 0.702 | 0.679 | 0.670 | 0.714 |
| reference only (rule 1) | night_s1 | 0.726 | 0.570 | 0.699 | 0.682 | 0.661 | 0.711 |
| reference only (rule 1) | night_s2 | 0.695 | 0.469 | 0.664 | 0.647 | 0.602 | 0.690 |
| reference only (rule 1) | night_s3 | 0.582 | 0.272 | 0.501 | 0.479 | 0.442 | 0.585 |
| reference only (rule 1) | night_s4 | 0.447 | 0.077 | 0.306 | 0.189 | 0.174 | 0.448 |

### vehicle near (prior AP 0.077)

| Kind | Row | AP C+L | AP C | AP C+R-GRT | AP C+R-CFAR | AP C+R-CFAR-1 | AP C+R-tok |
|---|---|---|---|---|---|---|---|
| claim (LiDAR degraded) | rain_s1 | 0.896 (0.896..0.896) | 0.888 | 0.884 | 0.907 | 0.901 | 0.892 |
| claim (LiDAR degraded) | rain_s2 | 0.846 (0.846..0.846) | 0.823 | 0.818 | 0.822 | 0.847 | 0.838 |
| claim (LiDAR degraded) | rain_s3 | 0.788 (0.788..0.788) | 0.694 | 0.680 | 0.724 | 0.765 | 0.737 |
| claim (LiDAR degraded) | rain_s4 | 0.608 (0.608..0.608) | 0.418 | 0.389 | 0.433 | 0.448 | 0.444 |
| claim (LiDAR degraded) | snow_s1 | 0.866 (0.866..0.866) | 0.841 | 0.855 | 0.868 | 0.887 | 0.879 |
| claim (LiDAR degraded) | snow_s2 | 0.816 (0.816..0.816) | 0.754 | 0.754 | 0.804 | 0.806 | 0.853 |
| claim (LiDAR degraded) | snow_s3 | 0.746 (0.746..0.746) | 0.651 | 0.609 | 0.688 | 0.693 | 0.781 |
| claim (LiDAR degraded) | snow_s4 | 0.625 (0.625..0.625) | 0.438 | 0.422 | 0.465 | 0.488 | 0.632 |
| claim (LiDAR degraded) | smoke_s1 | 0.836 (0.836..0.836) | 0.799 | 0.804 | 0.825 | 0.836 | 0.865 |
| claim (LiDAR degraded) | smoke_s2 | 0.737 (0.737..0.737) | 0.609 | 0.589 | 0.570 | 0.628 | 0.799 |
| claim (LiDAR degraded) | smoke_s3 | 0.455 (0.455..0.455) | 0.245 | 0.214 | 0.230 | 0.300 | 0.553 |
| claim (LiDAR degraded) | smoke_s4 | 0.248 (0.248..0.248) | 0.010 | 0.073 | 0.010 | 0.047 | 0.286 |
| claim (LiDAR degraded) | mud_s1 | 0.846 (0.846..0.846) | 0.848 | 0.864 | 0.861 | 0.864 | 0.883 |
| claim (LiDAR degraded) | mud_s2 | 0.713 (0.713..0.713) | 0.685 | 0.660 | 0.645 | 0.672 | 0.634 |
| claim (LiDAR degraded) | mud_s3 | 0.392 (0.392..0.392) | 0.360 | 0.422 | 0.261 | 0.362 | 0.142 |
| claim (LiDAR degraded) | mud_s4 | 0.185 (0.185..0.185) | 0.054 | 0.259 | 0.035 | 0.053 | 0.028 |
| claim (LiDAR degraded) | full_dropout | 0.733 (0.733..0.733) | 0.881 | 0.914 | 0.910 | 0.910 | 0.903 |
| claim (LiDAR degraded) | sector30 | 0.886 (0.886..0.886) | 0.881 | 0.914 | 0.910 | 0.910 | 0.903 |
| claim (LiDAR degraded) | sector60 | 0.849 (0.849..0.849) | 0.881 | 0.914 | 0.910 | 0.910 | 0.903 |
| descriptive (LiDAR degraded, radar clean) | rain_s1_rc | 0.896 (0.896..0.896) | 0.888 | 0.904 | 0.901 | 0.901 | 0.894 |
| descriptive (LiDAR degraded, radar clean) | rain_s2_rc | 0.846 (0.846..0.846) | 0.823 | 0.860 | 0.831 | 0.853 | 0.879 |
| descriptive (LiDAR degraded, radar clean) | rain_s3_rc | 0.788 (0.788..0.788) | 0.694 | 0.788 | 0.751 | 0.769 | 0.815 |
| descriptive (LiDAR degraded, radar clean) | rain_s4_rc | 0.608 (0.608..0.608) | 0.418 | 0.526 | 0.450 | 0.480 | 0.640 |
| descriptive (LiDAR degraded, radar clean) | snow_s1_rc | 0.866 (0.866..0.866) | 0.841 | 0.873 | 0.868 | 0.879 | 0.890 |
| descriptive (LiDAR degraded, radar clean) | snow_s2_rc | 0.816 (0.816..0.816) | 0.754 | 0.789 | 0.804 | 0.815 | 0.851 |
| descriptive (LiDAR degraded, radar clean) | snow_s3_rc | 0.746 (0.746..0.746) | 0.651 | 0.654 | 0.703 | 0.694 | 0.795 |
| descriptive (LiDAR degraded, radar clean) | snow_s4_rc | 0.625 (0.625..0.625) | 0.438 | 0.463 | 0.481 | 0.484 | 0.662 |
| descriptive (LiDAR degraded, radar clean) | smoke_s1_rc | 0.836 (0.836..0.836) | 0.799 | 0.796 | 0.816 | 0.836 | 0.866 |
| descriptive (LiDAR degraded, radar clean) | smoke_s2_rc | 0.737 (0.737..0.737) | 0.609 | 0.602 | 0.570 | 0.632 | 0.770 |
| descriptive (LiDAR degraded, radar clean) | smoke_s3_rc | 0.455 (0.455..0.455) | 0.245 | 0.220 | 0.232 | 0.300 | 0.547 |
| descriptive (LiDAR degraded, radar clean) | smoke_s4_rc | 0.248 (0.248..0.248) | 0.010 | 0.075 | 0.014 | 0.048 | 0.296 |
| descriptive (LiDAR degraded, radar clean) | mud_s1_rc | 0.846 (0.846..0.846) | 0.848 | 0.863 | 0.870 | 0.866 | 0.881 |
| descriptive (LiDAR degraded, radar clean) | mud_s2_rc | 0.713 (0.713..0.713) | 0.685 | 0.707 | 0.686 | 0.710 | 0.757 |
| descriptive (LiDAR degraded, radar clean) | mud_s3_rc | 0.392 (0.392..0.392) | 0.360 | 0.494 | 0.367 | 0.440 | 0.557 |
| descriptive (LiDAR degraded, radar clean) | mud_s4_rc | 0.185 (0.185..0.185) | 0.054 | 0.178 | 0.040 | 0.085 | 0.288 |
| reference only (rule 1) | clean | 0.902 (0.902..0.902) | 0.881 | 0.914 | 0.910 | 0.910 | 0.903 |
| reference only (rule 1) | night_s1 | 0.906 (0.906..0.906) | 0.880 | 0.912 | 0.903 | 0.902 | 0.904 |
| reference only (rule 1) | night_s2 | 0.898 (0.898..0.898) | 0.856 | 0.893 | 0.870 | 0.890 | 0.894 |
| reference only (rule 1) | night_s3 | 0.869 (0.869..0.869) | 0.762 | 0.851 | 0.825 | 0.833 | 0.869 |
| reference only (rule 1) | night_s4 | 0.725 (0.725..0.725) | 0.305 | 0.586 | 0.484 | 0.490 | 0.696 |

### vehicle far (prior AP 0.014)

| Kind | Row | AP C+L | AP C | AP C+R-GRT | AP C+R-CFAR | AP C+R-CFAR-1 | AP C+R-tok |
|---|---|---|---|---|---|---|---|
| claim (LiDAR degraded) | rain_s1 | 0.524 | 0.460 | 0.439 | 0.456 | 0.450 | 0.470 |
| claim (LiDAR degraded) | rain_s2 | 0.448 | 0.391 | 0.384 | 0.381 | 0.388 | 0.399 |
| claim (LiDAR degraded) | rain_s3 | 0.392 | 0.320 | 0.323 | 0.324 | 0.308 | 0.350 |
| claim (LiDAR degraded) | rain_s4 | 0.283 | 0.212 | 0.185 | 0.201 | 0.221 | 0.211 |
| claim (LiDAR degraded) | snow_s1 | 0.461 | 0.409 | 0.415 | 0.384 | 0.421 | 0.474 |
| claim (LiDAR degraded) | snow_s2 | 0.402 | 0.377 | 0.342 | 0.333 | 0.390 | 0.434 |
| claim (LiDAR degraded) | snow_s3 | 0.357 | 0.311 | 0.279 | 0.281 | 0.313 | 0.379 |
| claim (LiDAR degraded) | snow_s4 | 0.244 | 0.227 | 0.183 | 0.176 | 0.223 | 0.283 |
| claim (LiDAR degraded) | smoke_s1 | 0.408 | 0.387 | 0.445 | 0.339 | 0.397 | 0.458 |
| claim (LiDAR degraded) | smoke_s2 | 0.199 | 0.211 | 0.184 | 0.142 | 0.207 | 0.239 |
| claim (LiDAR degraded) | smoke_s3 | 0.006 | 0.014 | 0.013 | 0.017 | 0.027 | 0.061 |
| claim (LiDAR degraded) | smoke_s4 | 0.010 | 0.002 | 0.001 | 0.076 | 0.000 | 0.136 |
| claim (LiDAR degraded) | mud_s1 | 0.439 | 0.422 | 0.434 | 0.426 | 0.402 | 0.473 |
| claim (LiDAR degraded) | mud_s2 | 0.285 | 0.297 | 0.288 | 0.252 | 0.257 | 0.314 |
| claim (LiDAR degraded) | mud_s3 | 0.114 | 0.192 | 0.141 | 0.165 | 0.173 | 0.085 |
| claim (LiDAR degraded) | mud_s4 | 0.019 | 0.046 | 0.021 | 0.033 | 0.042 | 0.029 |
| claim (LiDAR degraded) | full_dropout | 0.214 | 0.477 | 0.483 | 0.486 | 0.456 | 0.505 |
| claim (LiDAR degraded) | sector30 | 0.491 | 0.477 | 0.483 | 0.486 | 0.456 | 0.505 |
| claim (LiDAR degraded) | sector60 | 0.404 | 0.477 | 0.483 | 0.486 | 0.456 | 0.505 |
| descriptive (LiDAR degraded, radar clean) | rain_s1_rc | 0.524 | 0.460 | 0.486 | 0.460 | 0.452 | 0.490 |
| descriptive (LiDAR degraded, radar clean) | rain_s2_rc | 0.448 | 0.391 | 0.432 | 0.386 | 0.390 | 0.443 |
| descriptive (LiDAR degraded, radar clean) | rain_s3_rc | 0.392 | 0.320 | 0.362 | 0.320 | 0.321 | 0.384 |
| descriptive (LiDAR degraded, radar clean) | rain_s4_rc | 0.283 | 0.212 | 0.242 | 0.213 | 0.234 | 0.275 |
| descriptive (LiDAR degraded, radar clean) | snow_s1_rc | 0.461 | 0.409 | 0.451 | 0.382 | 0.417 | 0.479 |
| descriptive (LiDAR degraded, radar clean) | snow_s2_rc | 0.402 | 0.377 | 0.374 | 0.336 | 0.393 | 0.440 |
| descriptive (LiDAR degraded, radar clean) | snow_s3_rc | 0.357 | 0.311 | 0.298 | 0.282 | 0.316 | 0.399 |
| descriptive (LiDAR degraded, radar clean) | snow_s4_rc | 0.244 | 0.227 | 0.198 | 0.178 | 0.214 | 0.307 |
| descriptive (LiDAR degraded, radar clean) | smoke_s1_rc | 0.408 | 0.387 | 0.437 | 0.339 | 0.401 | 0.463 |
| descriptive (LiDAR degraded, radar clean) | smoke_s2_rc | 0.199 | 0.211 | 0.195 | 0.144 | 0.199 | 0.237 |
| descriptive (LiDAR degraded, radar clean) | smoke_s3_rc | 0.006 | 0.014 | 0.019 | 0.016 | 0.026 | 0.051 |
| descriptive (LiDAR degraded, radar clean) | smoke_s4_rc | 0.010 | 0.002 | 0.002 | 0.075 | 0.000 | 0.131 |
| descriptive (LiDAR degraded, radar clean) | mud_s1_rc | 0.439 | 0.422 | 0.416 | 0.427 | 0.405 | 0.455 |
| descriptive (LiDAR degraded, radar clean) | mud_s2_rc | 0.285 | 0.297 | 0.328 | 0.284 | 0.285 | 0.347 |
| descriptive (LiDAR degraded, radar clean) | mud_s3_rc | 0.114 | 0.192 | 0.221 | 0.213 | 0.214 | 0.252 |
| descriptive (LiDAR degraded, radar clean) | mud_s4_rc | 0.019 | 0.046 | 0.042 | 0.045 | 0.043 | 0.092 |
| reference only (rule 1) | clean | 0.548 | 0.477 | 0.483 | 0.486 | 0.456 | 0.505 |
| reference only (rule 1) | night_s1 | 0.547 | 0.480 | 0.482 | 0.491 | 0.455 | 0.505 |
| reference only (rule 1) | night_s2 | 0.552 | 0.465 | 0.513 | 0.486 | 0.479 | 0.516 |
| reference only (rule 1) | night_s3 | 0.559 | 0.457 | 0.509 | 0.451 | 0.467 | 0.518 |
| reference only (rule 1) | night_s4 | 0.409 | 0.221 | 0.278 | 0.234 | 0.260 | 0.349 |

### vehicle all (prior AP 0.048)

| Kind | Row | AP C+L | AP C | AP C+R-GRT | AP C+R-CFAR | AP C+R-CFAR-1 | AP C+R-tok |
|---|---|---|---|---|---|---|---|
| claim (LiDAR degraded) | rain_s1 | 0.730 | 0.696 | 0.686 | 0.708 | 0.704 | 0.707 |
| claim (LiDAR degraded) | rain_s2 | 0.665 | 0.624 | 0.620 | 0.622 | 0.642 | 0.638 |
| claim (LiDAR degraded) | rain_s3 | 0.608 | 0.522 | 0.519 | 0.543 | 0.554 | 0.561 |
| claim (LiDAR degraded) | rain_s4 | 0.456 | 0.313 | 0.295 | 0.323 | 0.340 | 0.335 |
| claim (LiDAR degraded) | snow_s1 | 0.688 | 0.647 | 0.655 | 0.652 | 0.680 | 0.700 |
| claim (LiDAR degraded) | snow_s2 | 0.626 | 0.582 | 0.572 | 0.590 | 0.620 | 0.666 |
| claim (LiDAR degraded) | snow_s3 | 0.567 | 0.498 | 0.453 | 0.498 | 0.519 | 0.596 |
| claim (LiDAR degraded) | snow_s4 | 0.448 | 0.339 | 0.308 | 0.327 | 0.363 | 0.469 |
| claim (LiDAR degraded) | smoke_s1 | 0.639 | 0.615 | 0.637 | 0.600 | 0.636 | 0.679 |
| claim (LiDAR degraded) | smoke_s2 | 0.489 | 0.427 | 0.404 | 0.368 | 0.436 | 0.539 |
| claim (LiDAR degraded) | smoke_s3 | 0.254 | 0.130 | 0.119 | 0.123 | 0.169 | 0.324 |
| claim (LiDAR degraded) | smoke_s4 | 0.137 | 0.003 | 0.015 | 0.040 | 0.019 | 0.215 |
| claim (LiDAR degraded) | mud_s1 | 0.663 | 0.658 | 0.675 | 0.671 | 0.656 | 0.702 |
| claim (LiDAR degraded) | mud_s2 | 0.516 | 0.505 | 0.490 | 0.466 | 0.484 | 0.487 |
| claim (LiDAR degraded) | mud_s3 | 0.255 | 0.274 | 0.288 | 0.216 | 0.271 | 0.109 |
| claim (LiDAR degraded) | mud_s4 | 0.067 | 0.042 | 0.136 | 0.033 | 0.045 | 0.024 |
| claim (LiDAR degraded) | full_dropout | 0.488 | 0.706 | 0.725 | 0.723 | 0.709 | 0.731 |
| claim (LiDAR degraded) | sector30 | 0.715 | 0.706 | 0.725 | 0.723 | 0.709 | 0.731 |
| claim (LiDAR degraded) | sector60 | 0.650 | 0.706 | 0.725 | 0.723 | 0.709 | 0.731 |
| descriptive (LiDAR degraded, radar clean) | rain_s1_rc | 0.730 | 0.696 | 0.722 | 0.711 | 0.704 | 0.722 |
| descriptive (LiDAR degraded, radar clean) | rain_s2_rc | 0.665 | 0.624 | 0.666 | 0.633 | 0.642 | 0.681 |
| descriptive (LiDAR degraded, radar clean) | rain_s3_rc | 0.608 | 0.522 | 0.595 | 0.551 | 0.566 | 0.619 |
| descriptive (LiDAR degraded, radar clean) | rain_s4_rc | 0.456 | 0.313 | 0.386 | 0.339 | 0.366 | 0.471 |
| descriptive (LiDAR degraded, radar clean) | snow_s1_rc | 0.688 | 0.647 | 0.682 | 0.652 | 0.673 | 0.706 |
| descriptive (LiDAR degraded, radar clean) | snow_s2_rc | 0.626 | 0.582 | 0.599 | 0.591 | 0.623 | 0.667 |
| descriptive (LiDAR degraded, radar clean) | snow_s3_rc | 0.567 | 0.498 | 0.482 | 0.506 | 0.520 | 0.611 |
| descriptive (LiDAR degraded, radar clean) | snow_s4_rc | 0.448 | 0.339 | 0.339 | 0.333 | 0.355 | 0.496 |
| descriptive (LiDAR degraded, radar clean) | smoke_s1_rc | 0.639 | 0.615 | 0.636 | 0.599 | 0.636 | 0.681 |
| descriptive (LiDAR degraded, radar clean) | smoke_s2_rc | 0.489 | 0.427 | 0.411 | 0.369 | 0.434 | 0.528 |
| descriptive (LiDAR degraded, radar clean) | smoke_s3_rc | 0.254 | 0.130 | 0.120 | 0.122 | 0.168 | 0.316 |
| descriptive (LiDAR degraded, radar clean) | smoke_s4_rc | 0.137 | 0.003 | 0.015 | 0.042 | 0.021 | 0.213 |
| descriptive (LiDAR degraded, radar clean) | mud_s1_rc | 0.663 | 0.658 | 0.665 | 0.674 | 0.662 | 0.689 |
| descriptive (LiDAR degraded, radar clean) | mud_s2_rc | 0.516 | 0.505 | 0.535 | 0.504 | 0.514 | 0.568 |
| descriptive (LiDAR degraded, radar clean) | mud_s3_rc | 0.255 | 0.274 | 0.359 | 0.295 | 0.335 | 0.408 |
| descriptive (LiDAR degraded, radar clean) | mud_s4_rc | 0.067 | 0.042 | 0.111 | 0.040 | 0.062 | 0.191 |
| reference only (rule 1) | clean | 0.750 | 0.706 | 0.725 | 0.723 | 0.709 | 0.731 |
| reference only (rule 1) | night_s1 | 0.753 | 0.704 | 0.718 | 0.723 | 0.707 | 0.725 |
| reference only (rule 1) | night_s2 | 0.747 | 0.682 | 0.727 | 0.702 | 0.707 | 0.725 |
| reference only (rule 1) | night_s3 | 0.736 | 0.625 | 0.700 | 0.653 | 0.666 | 0.711 |
| reference only (rule 1) | night_s4 | 0.565 | 0.255 | 0.446 | 0.365 | 0.377 | 0.539 |

The camera-radar columns read their own rows (full_dropout and sector rows: clean; C on `_rc` rows: the full row); C has no camera_absent row.
