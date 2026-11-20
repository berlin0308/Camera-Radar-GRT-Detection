# v5 robust training (v5r, option C): C+L_r and C+L+R-GRT_r, fifth, seed 0 (2026-11-20, Eng; interim: one fold, one seed, robust-trained)

**Interim: one fold, one seed, robust-trained (v5r option C).** The clean-trained table stays primary. The plan was frozen before any v5r training (`docs/designs/v5-robust-train.md` §0, 2026-11-19 ~03:00 CST = 11/18 14:00 EST), and this table is scored by it unchanged.

- **Columns.** `c_l_v5r` (C+L_r) and `cl_r_grt_v5r` (C+L+R-GRT_r, the occupancy-map radar input). Each mirrors its clean-trained column (`c_l`, `cl_r_grt`): the same networks, recipe, init, 25,000 steps, final weights and frame draws. Only what each draw reads changes:
  - seen conditions rain S1–S2 and snow S1–S2, degrading all sensors together, balanced over the 43,680 training frames;
  - used clean with p = 0.25;
  - then one modality dropped with p = 0.5.
- **Contrasts (§6, contrasts 1–3).**
  1. Robust − clean, same column. "robust training helps" when the lower bound ≥ 0.05; "no gain at the margin" when the upper bound < 0.05; else "unresolved"; or "no skill". Words on the claim rows only.
  2. C+L+R-GRT_r − C+L_r. The clean-trained contrast's words ("radar needed", "C+L good enough", "unresolved", "no skill"), on held-out rows only. Seen rows carry no words.
  3. DiD = (C+L+R_r − C+L_r) − (C+L+R − C+L). S0 point and 95 % interval over the same bootstrap weights; no words.
- **Cell.** The S0 point, its S0 95 % CI (paired 10 s block bootstrap, 219 blocks), and the range of the S0–S3 points. Margin 0.05; words only when S0–S3 agree; skill guard at the prior's AP + 0.05. "No gain at the margin" and "C+L good enough" also cover rows that are clearly *below*: the counts give CI below 0 separately.
- **Rows (option C classes).**

| Class | Rows |
|---|---|
| seen | rain S1, S2; snow S1, S2; full_dropout |
| held out, severity | rain S3, S4; snow S3, S4 |
| held out, near family | smoke S1–S4; sector30, sector60 |
| held out, far family | mud S1–S4 |
| descriptive | the `_rc` rows |
| reference only (rule 1) | clean, night S1–S4 |

  Smoke and the sector rows are a weak hold-out: they share a mechanism with seen conditions (§2).
- **What was scored.** `scripts/v5r_contrast.py --fold fifth --seed 0` (`bash scripts/run_v5r.sh score`), with `eval/v5_score.py`'s `Fold`: det-v1 matching, 101-point AP, NMS radius chosen on validation. The radius is VRU 1.0 and vehicle 2.0 for all four columns. The script and `eval/` are byte-identical to master `17d05dc6`.
- **Labels and provenance.** `det-gt-v1-dev` (MANIFEST sha256 `8c3c3f45…`), config `ceca7e99…`, strata `7757c245…`, v5 fingerprint `384d484897ee`, not provisional. Priors: VRU 0.003, vehicle 0.077.
- **Output files.** `$V5_ROOT/v5r/results/v5r_fifth_s0.json` (sha256 `6a786b7b4714e388…`) and `.md` (sha256 `34861eaee7adc016…`). The full table at the end is that `.md`.

## Headlines

### Outcome words over the rows (S0–S3 agree)

| Contrast | Group | Rows | helps / radar needed | no gain / C+L good enough | unresolved | no skill | CI above 0 (all S0–S3) | CI below 0 (all S0–S3) |
|---|---|---|---|---|---|---|---|---|
| C+L_r − C+L | VRU near | 19 claim | 11 | 0 | 7 | 1 | 16 | 0 |
| C+L+R-GRT_r − C+L+R-GRT | VRU near | 19 claim | 12 | 0 | 6 | 1 | 17 | 0 |
| C+L+R-GRT_r − C+L_r | VRU near | 14 held out | 0 | 5 | 8 | 1 | 6 | 0 |
| C+L_r − C+L | vehicle near | 19 claim | 14 | 1 | 4 | 0 | 17 | **1** (smoke S4) |
| C+L+R-GRT_r − C+L+R-GRT | vehicle near | 19 claim | 15 | 0 | 4 | 0 | 19 | 0 |
| C+L+R-GRT_r − C+L_r | vehicle near | 14 held out | 0 | 11 | 3 | 0 | 1 | 5 |

### 1. Robust training helps both columns on most claim rows, held-out ones included
- **Mean S0 AP over the 19 claim rows** (C+L / C+L_r / C+L+R-GRT / C+L+R-GRT_r):
  - VRU 0.526 / 0.725 / 0.572 / 0.749;
  - vehicle 0.688 / 0.833 / 0.633 / 0.828.
- **Over the 14 held-out rows:** VRU 0.473 / 0.676 / 0.505 / 0.700; vehicle 0.637 / 0.793 / 0.563 / 0.791.
- **Largest gains** come on held-out rows:
  - VRU smoke S3: +0.457 [+0.364, +0.540] (C+L) and +0.548 [+0.443, +0.645] (C+L+R-GRT);
  - VRU snow S4: +0.327 and +0.345;
  - vehicle smoke S3: +0.351 and +0.598.
- **Far family (mud).** Gains on mud S1–S3 in both columns. Mud S4 VRU is "no skill" for every column.
- **The one loss.** Vehicle smoke S4, C+L: −0.129 [−0.169, −0.089] (0.248 → 0.118). The words say "no gain at the margin" because the CI is below 0. C+L+R-GRT_r on the same row: +0.053, unresolved.
- **Seen rows.** Rain S1 and S1-level snow are mostly unresolved: the clean-trained columns are already near 0.83–0.90 there.

### 2. After robust training, no held-out row reads "radar needed"
- **VRU near.** 0 "radar needed", 5 "C+L good enough" (rain S4, snow S3, snow S4, smoke S1, mud S3), 8 unresolved, 1 no skill (mud S4).
  - The CI is above 0 on 6 held-out rows, every one below the margin: smoke S3 +0.074, smoke S4 +0.099, mud S1 +0.058, mud S2 +0.066, sector30 +0.044, sector60 +0.076.
  - Mud S3: −0.103 [−0.226, +0.002], "C+L good enough".
- **Vehicle near.** 0 "radar needed", 11 "C+L good enough", 3 unresolved. The CI is below 0 on 5 rows (rain S3, snow S3, mud S1, sector30, sector60; all ≥ −0.026) and above 0 on 1 (mud S4, +0.069 [+0.023, +0.129]).
- **The seen full_dropout row** (no words) is VRU +0.085 [+0.022, +0.152] (C+L_r 0.755, C+L+R-GRT_r 0.840). Clean-trained, it was +0.379 [+0.269, +0.492], "radar needed".

### 3. DiD: robust training closes most of the clean-trained radar gap where C+L had no dropout training, and opens part of it on vehicles (descriptive)
- **VRU full_dropout:** −0.294 [−0.417, −0.175]. Most of the clean-trained radar advantage on full LiDAR loss came from C+L never having seen a missing LiDAR.
  - Sector60 −0.052 [−0.100, +0.006] and mud S3 −0.109 [−0.227, −0.007] go the same way.
  - Every other VRU claim-row DiD has a CI that contains 0.
- **Vehicle.** DiD is positive with a CI above 0 on smoke S2 +0.162, S3 +0.246, S4 +0.182; snow S4 +0.134; rain S4 +0.070; mud S3 +0.088 and S4 +0.131.
  - These are the rows where C+L+R-GRT was clearly below C+L when clean-trained (`docs/results/v5x-clr-fifth-s0.md`). Robust training brings C+L+R-GRT_r level with C+L_r there.
  - Negative on full_dropout −0.075, sector60 −0.030 and mud S1 −0.031.

### Cost on the reference rows (rule 1: reference only, no claim)
- **Clean.** VRU C+L −0.001, C+L+R-GRT +0.021 (CI touches 0). Vehicle +0.051 [+0.025, +0.079] and +0.035 [+0.010, +0.067].
- **Night S3–S4: robust training costs the camera-dependent night rows.**
  - VRU night S4: C+L 0.644 → 0.358 (−0.286 [−0.391, −0.189]); C+L+R-GRT 0.663 → 0.418 (−0.245).
  - VRU night S3: −0.073 and −0.121.
  - Vehicle night S4: −0.189 and −0.075.
  - Night was not among the seen conditions, and both columns trained with camera drops and camera degradation.
  - These rows are reference only (the GT is LiDAR and L is clean there), so this is a cost reading, not a claim.

## Runs, timing and compute
Times are Taipei (CST, UTC+8), with EST (UTC−5) in brackets.

| Run | GPU | Segment 1 | Neighbour stop (kept ckpt) | Segment 2 (resume) | Trained | Forwards done |
|---|---|---|---|---|---|---|
| `cl_r_grt_v5r` | 2 | 11/19 06:40 [11/18 17:40] | 11/19 14:06 [01:06], log step 9,000 (ckpt 8,500) | 11/19 19:01 [06:01] | 11/20 08:06 [11/19 19:06] | 11/20 08:53 [19:53] |
| `c_l_v5r` | 3 | 11/19 07:09 [11/18 18:09] | 11/19 15:04 [02:04], log step 10,000 (ckpt 9,500) | 11/19 23:34 [10:34] | 11/20 06:35 [11/19 17:35] | 11/20 07:01 [18:01] |

- **Neighbour stops.** Both runs were stopped by the v5r neighbour guard when another tenant arrived on the card: 30–35 GB at 100 % util on GPU 2, and 21–26 GB at 85–100 % on GPU 3. The guard stopped our process as designed; no other tenant's process was touched, and no OOM or crash of another tenant was seen in our logs.
  - Each column resumed from its last checkpoint by `resume_v5r.sh` (`$V5_ROOT/v5r/logs`), and only on a card quiet by main's rule: ≥ 50 GB free, ≤ 10 % util, and foreign memory ≤ 4 GB and flat over a 15 min window.
  - The resume continues train_v5's draw order and the v5r schedule at the global draw index. About 500 steps per column were recomputed.
- **Step rate.** 0.26–0.37 steps/s. Both runs slowed at their own step ~1,000, with GPU util ~0 % and host load ~57 on 64 cores from other containers: a host-side bottleneck. Its cause is not pinned. The v5r rate guard (stop below 0.25 steps/s over 2 h) did not fire.
- **Forward hash check.** v5x_equiv's audited map rewrote today's `detect/rtok.py` hash and refused the smoke forward. `sbev/forward_v5r.py` now checks the recorded weight hashes against today's exactly (commit `467c755f`, in this PR; PR #87 was merged before it was pushed). The smoke run was then repeated (11/19 06:22 CST).
- **Radar store check (§4).** v5r's `rain_s1` radar rows on `outdoor/shadyside.central` against v5's rebuilt rows: 64 rows, max |diff| 1 (uint8 level), 3.1e-5 of cells differing. Not bit-exact, within one quantisation level.
- **Ledger, line `v5r`: 41.65 GPU-h of the approved 56 (hard stop 62).**

| Stage | GPU-h |
|---|---|
| build (radar 0.99, depth 3.86) | 4.85 |
| smoke | 0.15 |
| train `cl_r_grt_v5r` (7.44 + 13.08) | 20.52 |
| train `c_l_v5r` (7.91 + 7.02) | 14.93 |
| forwards (val + test, both columns) | 1.20 |

- **Score.** CPU only, nice 19, 8 threads, 11/20 08:57–13:38 CST [11/19 19:57–00:38 EST], exit 0. No GPU. Final folds were not read.

## What was not checked
- **One fold, one seed.** No seed or fold replication. The final folds are untouched.
- **Resume equivalence.** The resumed runs were not compared against an uninterrupted run (it was not trained). The resume restores the last checkpoint and the draw position; whether it is bit-identical to an uninterrupted run was not tested.
- **Night cost cause.** Not separated between camera dropout and camera degradation (no ablation).
- **Hold-out strength.** Smoke and the sector rows share a mechanism with seen conditions; only mud is a far family.
- **Not run (out of scope, §0).** Robust training of C, C+R-tok and L-only; the extended set; contrast 4.
- **The step-rate drop.** Its cause is not pinned.

## Full table
**Interim: one fold, one seed, robust-trained (v5r option C).** Fold fifth, seed 0, near. S0 point [S0 95 % CI] (range of S0-S3 points); words at margin 0.05 when S0-S3 agree. Radar words on held-out rows only; clean and night are reference only (rule 1).

#### vru near: C+L+R-GRT_r - C+L_r (prior 0.003)

| Class | Row | AP C+L_r | AP C+L+R-GRT_r | C+L+R-GRT_r - C+L_r | Words | AP C+L | AP C+L+R-GRT | DiD (r - clean) [95 %] |
|---|---|---|---|---|---|---|---|---|
| seen | rain_s1 | 0.891 | 0.907 | +0.016 [-0.009, +0.045] (+0.016..+0.018) | seen | 0.870 | 0.883 | +0.003 [-0.040, +0.055] |
| seen | rain_s2 | 0.883 | 0.883 | -0.000 [-0.028, +0.030] (-0.001..-0.000) | seen | 0.823 | 0.818 | +0.005 [-0.042, +0.058] |
| held out, severity | rain_s3 | 0.855 | 0.885 | +0.030 [-0.000, +0.062] (+0.029..+0.030) | unresolved | 0.737 | 0.744 | +0.023 [-0.031, +0.090] |
| held out, severity | rain_s4 | 0.831 | 0.818 | -0.013 [-0.053, +0.025] (-0.013..-0.011) | C+L good enough | 0.585 | 0.615 | -0.043 [-0.086, +0.011] |
| seen | snow_s1 | 0.894 | 0.904 | +0.010 [-0.011, +0.035] (+0.010..+0.010) | seen | 0.828 | 0.830 | +0.009 [-0.031, +0.055] |
| seen | snow_s2 | 0.893 | 0.898 | +0.005 [-0.017, +0.029] (+0.005..+0.008) | seen | 0.744 | 0.777 | -0.027 [-0.073, +0.031] |
| held out, severity | snow_s3 | 0.889 | 0.884 | -0.004 [-0.026, +0.023] (-0.004..-0.002) | C+L good enough | 0.682 | 0.665 | +0.014 [-0.068, +0.102] |
| held out, severity | snow_s4 | 0.881 | 0.870 | -0.011 [-0.043, +0.023] (-0.012..-0.011) | C+L good enough | 0.554 | 0.525 | +0.018 [-0.050, +0.088] |
| held out, near family | smoke_s1 | 0.891 | 0.902 | +0.012 [-0.014, +0.044] (+0.012..+0.013) | C+L good enough | 0.768 | 0.779 | +0.000 [-0.050, +0.062] |
| held out, near family | smoke_s2 | 0.854 | 0.876 | +0.022 [-0.024, +0.073] (+0.022..+0.026) | unresolved | 0.552 | 0.554 | +0.021 [-0.054, +0.111] |
| held out, near family | smoke_s3 | 0.705 | 0.779 | +0.074 [+0.011, +0.149] (+0.074..+0.075) | unresolved | 0.248 | 0.231 | +0.091 [-0.017, +0.205] |
| held out, near family | smoke_s4 | 0.169 | 0.268 | +0.099 [+0.020, +0.188] (+0.097..+0.099) | unresolved | 0.024 | 0.118 | +0.005 [-0.071, +0.079] |
| held out, far family | mud_s1 | 0.807 | 0.865 | +0.058 [+0.022, +0.107] (+0.058..+0.061) | unresolved | 0.684 | 0.765 | -0.023 [-0.062, +0.019] |
| held out, far family | mud_s2 | 0.662 | 0.728 | +0.066 [+0.017, +0.127] (+0.064..+0.066) | unresolved | 0.446 | 0.546 | -0.034 [-0.090, +0.031] |
| held out, far family | mud_s3 | 0.271 | 0.168 | -0.103 [-0.226, +0.002] (-0.103..-0.101) | C+L good enough | 0.074 | 0.080 | -0.109 [-0.227, -0.007] |
| held out, far family | mud_s4 | 0.034 | 0.021 | -0.013 [-0.050, +0.014] (-0.013..-0.013) | no skill | 0.028 | 0.022 | -0.007 [-0.042, +0.029] |
| seen | full_dropout | 0.755 | 0.840 | +0.085 [+0.022, +0.152] (+0.085..+0.094) | seen | 0.117 | 0.496 | -0.294 [-0.417, -0.175] |
| held out, near family | sector30 | 0.844 | 0.888 | +0.044 [+0.014, +0.079] (+0.044..+0.045) | unresolved | 0.732 | 0.793 | -0.016 [-0.049, +0.019] |
| held out, near family | sector60 | 0.773 | 0.849 | +0.076 [+0.032, +0.146] (+0.076..+0.084) | unresolved | 0.505 | 0.633 | -0.052 [-0.100, +0.006] |
| descriptive (radar clean) | rain_s1_rc | 0.891 | 0.908 | +0.017 [-0.006, +0.044] (+0.017..+0.020) | descriptive (radar clean) | 0.870 | 0.880 | +0.007 [-0.035, +0.057] |
| descriptive (radar clean) | rain_s2_rc | 0.883 | 0.887 | +0.004 [-0.018, +0.030] (+0.004..+0.005) | descriptive (radar clean) | 0.823 | 0.818 | +0.009 [-0.030, +0.056] |
| descriptive (radar clean) | rain_s3_rc | 0.855 | 0.888 | +0.033 [+0.004, +0.064] (+0.033..+0.034) | descriptive (radar clean) | 0.737 | 0.746 | +0.024 [-0.031, +0.087] |
| descriptive (radar clean) | rain_s4_rc | 0.831 | 0.843 | +0.012 [-0.011, +0.038] (+0.012..+0.012) | descriptive (radar clean) | 0.585 | 0.627 | -0.030 [-0.081, +0.030] |
| descriptive (radar clean) | snow_s1_rc | 0.894 | 0.909 | +0.016 [-0.008, +0.044] (+0.016..+0.018) | descriptive (radar clean) | 0.828 | 0.825 | +0.019 [-0.022, +0.070] |
| descriptive (radar clean) | snow_s2_rc | 0.893 | 0.902 | +0.010 [-0.012, +0.034] (+0.010..+0.012) | descriptive (radar clean) | 0.744 | 0.780 | -0.026 [-0.075, +0.033] |
| descriptive (radar clean) | snow_s3_rc | 0.889 | 0.891 | +0.002 [-0.023, +0.032] (+0.002..+0.004) | descriptive (radar clean) | 0.682 | 0.663 | +0.021 [-0.063, +0.109] |
| descriptive (radar clean) | snow_s4_rc | 0.881 | 0.875 | -0.007 [-0.037, +0.027] (-0.007..-0.007) | descriptive (radar clean) | 0.554 | 0.521 | +0.026 [-0.046, +0.100] |
| descriptive (radar clean) | smoke_s1_rc | 0.891 | 0.902 | +0.012 [-0.014, +0.045] (+0.012..+0.014) | descriptive (radar clean) | 0.768 | 0.775 | +0.004 [-0.049, +0.070] |
| descriptive (radar clean) | smoke_s2_rc | 0.854 | 0.878 | +0.024 [-0.022, +0.076] (+0.024..+0.027) | descriptive (radar clean) | 0.552 | 0.554 | +0.022 [-0.052, +0.111] |
| descriptive (radar clean) | smoke_s3_rc | 0.705 | 0.774 | +0.069 [+0.001, +0.153] (+0.069..+0.069) | descriptive (radar clean) | 0.248 | 0.241 | +0.076 [-0.027, +0.196] |
| descriptive (radar clean) | smoke_s4_rc | 0.169 | 0.271 | +0.102 [+0.024, +0.188] (+0.101..+0.102) | descriptive (radar clean) | 0.024 | 0.117 | +0.009 [-0.075, +0.087] |
| descriptive (radar clean) | mud_s1_rc | 0.807 | 0.867 | +0.060 [+0.021, +0.107] (+0.060..+0.062) | descriptive (radar clean) | 0.684 | 0.763 | -0.019 [-0.060, +0.025] |
| descriptive (radar clean) | mud_s2_rc | 0.662 | 0.764 | +0.102 [+0.042, +0.175] (+0.102..+0.103) | descriptive (radar clean) | 0.446 | 0.567 | -0.020 [-0.074, +0.045] |
| descriptive (radar clean) | mud_s3_rc | 0.271 | 0.546 | +0.276 [+0.165, +0.388] (+0.274..+0.276) | descriptive (radar clean) | 0.074 | 0.214 | +0.135 [-0.002, +0.261] |
| descriptive (radar clean) | mud_s4_rc | 0.034 | 0.141 | +0.107 [+0.053, +0.161] (+0.105..+0.107) | descriptive (radar clean) | 0.028 | 0.060 | +0.074 [+0.002, +0.130] |
| reference only (rule 1) | clean | 0.887 | 0.910 | +0.023 [-0.001, +0.053] (+0.023..+0.025) | reference only (rule 1) | 0.887 | 0.889 | +0.021 [-0.022, +0.066] |
| reference only (rule 1) | night_s1 | 0.882 | 0.904 | +0.023 [-0.002, +0.052] (+0.023..+0.025) | reference only (rule 1) | 0.891 | 0.887 | +0.026 [-0.012, +0.072] |
| reference only (rule 1) | night_s2 | 0.838 | 0.876 | +0.038 [+0.006, +0.077] (+0.038..+0.038) | reference only (rule 1) | 0.866 | 0.871 | +0.033 [-0.013, +0.087] |
| reference only (rule 1) | night_s3 | 0.693 | 0.695 | +0.002 [-0.052, +0.061] (+0.002..+0.007) | reference only (rule 1) | 0.766 | 0.816 | -0.048 [-0.120, +0.039] |
| reference only (rule 1) | night_s4 | 0.358 | 0.418 | +0.060 [-0.013, +0.141] (+0.060..+0.063) | reference only (rule 1) | 0.644 | 0.663 | +0.041 [-0.055, +0.158] |

#### vru near: robust - clean, same column

| Class | Row | C+L_r - C+L | Words | C+L+R-GRT_r - C+L+R-GRT | Words |
|---|---|---|---|---|---|
| seen | rain_s1 | +0.021 [-0.019, +0.062] (+0.016..+0.021) | unresolved | +0.024 [-0.001, +0.052] (+0.019..+0.024) | unresolved |
| seen | rain_s2 | +0.060 [+0.011, +0.108] (+0.054..+0.060) | unresolved | +0.065 [+0.023, +0.113] (+0.055..+0.065) | unresolved |
| held out, severity | rain_s3 | +0.118 [+0.043, +0.196] (+0.113..+0.118) | unresolved | +0.141 [+0.075, +0.217] (+0.132..+0.141) | robust training helps |
| held out, severity | rain_s4 | +0.246 [+0.147, +0.357] (+0.240..+0.246) | robust training helps | +0.203 [+0.102, +0.315] (+0.203..+0.203) | robust training helps |
| seen | snow_s1 | +0.065 [+0.008, +0.124] (+0.059..+0.065) | unresolved | +0.074 [+0.025, +0.133] (+0.067..+0.075) | unresolved |
| seen | snow_s2 | +0.148 [+0.072, +0.236] (+0.143..+0.148) | robust training helps | +0.121 [+0.060, +0.189] (+0.115..+0.122) | robust training helps |
| held out, severity | snow_s3 | +0.206 [+0.111, +0.320] (+0.198..+0.206) | robust training helps | +0.220 [+0.128, +0.321] (+0.217..+0.220) | robust training helps |
| held out, severity | snow_s4 | +0.327 [+0.214, +0.442] (+0.327..+0.328) | robust training helps | +0.345 [+0.242, +0.442] (+0.341..+0.345) | robust training helps |
| held out, near family | smoke_s1 | +0.123 [+0.037, +0.204] (+0.116..+0.123) | unresolved | +0.123 [+0.059, +0.190] (+0.122..+0.123) | robust training helps |
| held out, near family | smoke_s2 | +0.301 [+0.174, +0.419] (+0.299..+0.301) | robust training helps | +0.323 [+0.217, +0.427] (+0.320..+0.323) | robust training helps |
| held out, near family | smoke_s3 | +0.457 [+0.364, +0.540] (+0.449..+0.457) | robust training helps | +0.548 [+0.443, +0.645] (+0.541..+0.548) | robust training helps |
| held out, near family | smoke_s4 | +0.145 [+0.099, +0.200] (+0.142..+0.145) | robust training helps | +0.150 [+0.074, +0.225] (+0.146..+0.150) | robust training helps |
| held out, far family | mud_s1 | +0.123 [+0.060, +0.187] (+0.115..+0.124) | unresolved | +0.100 [+0.055, +0.155] (+0.091..+0.102) | unresolved |
| held out, far family | mud_s2 | +0.216 [+0.130, +0.305] (+0.210..+0.216) | robust training helps | +0.182 [+0.102, +0.269] (+0.177..+0.182) | robust training helps |
| held out, far family | mud_s3 | +0.197 [+0.077, +0.343] (+0.193..+0.197) | robust training helps | +0.088 [+0.025, +0.163] (+0.085..+0.088) | unresolved |
| held out, far family | mud_s4 | +0.006 [-0.028, +0.061] (+0.006..+0.006) | no skill | -0.001 [-0.014, +0.033] (-0.001..-0.001) | no skill |
| seen | full_dropout | +0.637 [+0.541, +0.721] (+0.628..+0.637) | robust training helps | +0.343 [+0.260, +0.420] (+0.337..+0.344) | robust training helps |
| held out, near family | sector30 | +0.112 [+0.054, +0.170] (+0.105..+0.112) | unresolved | +0.096 [+0.050, +0.153] (+0.087..+0.096) | unresolved |
| held out, near family | sector60 | +0.267 [+0.176, +0.358] (+0.256..+0.267) | robust training helps | +0.216 [+0.141, +0.296] (+0.208..+0.216) | robust training helps |
| descriptive (radar clean) | rain_s1_rc | +0.021 [-0.019, +0.062] (+0.016..+0.021) | descriptive (radar clean) | +0.028 [+0.002, +0.055] (+0.023..+0.028) | descriptive (radar clean) |
| descriptive (radar clean) | rain_s2_rc | +0.060 [+0.011, +0.108] (+0.054..+0.060) | descriptive (radar clean) | +0.069 [+0.029, +0.112] (+0.060..+0.069) | descriptive (radar clean) |
| descriptive (radar clean) | rain_s3_rc | +0.118 [+0.043, +0.196] (+0.113..+0.118) | descriptive (radar clean) | +0.142 [+0.077, +0.214] (+0.132..+0.142) | descriptive (radar clean) |
| descriptive (radar clean) | rain_s4_rc | +0.246 [+0.147, +0.357] (+0.240..+0.246) | descriptive (radar clean) | +0.216 [+0.125, +0.316] (+0.215..+0.216) | descriptive (radar clean) |
| descriptive (radar clean) | snow_s1_rc | +0.065 [+0.008, +0.124] (+0.059..+0.065) | descriptive (radar clean) | +0.085 [+0.036, +0.145] (+0.078..+0.085) | descriptive (radar clean) |
| descriptive (radar clean) | snow_s2_rc | +0.148 [+0.072, +0.236] (+0.143..+0.148) | descriptive (radar clean) | +0.122 [+0.066, +0.186] (+0.115..+0.123) | descriptive (radar clean) |
| descriptive (radar clean) | snow_s3_rc | +0.206 [+0.111, +0.320] (+0.198..+0.206) | descriptive (radar clean) | +0.227 [+0.137, +0.325] (+0.224..+0.227) | descriptive (radar clean) |
| descriptive (radar clean) | snow_s4_rc | +0.327 [+0.214, +0.442] (+0.327..+0.328) | descriptive (radar clean) | +0.353 [+0.251, +0.452] (+0.348..+0.353) | descriptive (radar clean) |
| descriptive (radar clean) | smoke_s1_rc | +0.123 [+0.037, +0.204] (+0.116..+0.123) | descriptive (radar clean) | +0.127 [+0.063, +0.192] (+0.126..+0.127) | descriptive (radar clean) |
| descriptive (radar clean) | smoke_s2_rc | +0.301 [+0.174, +0.419] (+0.299..+0.301) | descriptive (radar clean) | +0.323 [+0.218, +0.430] (+0.320..+0.324) | descriptive (radar clean) |
| descriptive (radar clean) | smoke_s3_rc | +0.457 [+0.364, +0.540] (+0.449..+0.457) | descriptive (radar clean) | +0.533 [+0.433, +0.635] (+0.524..+0.533) | descriptive (radar clean) |
| descriptive (radar clean) | smoke_s4_rc | +0.145 [+0.099, +0.200] (+0.142..+0.145) | descriptive (radar clean) | +0.154 [+0.070, +0.234] (+0.150..+0.154) | descriptive (radar clean) |
| descriptive (radar clean) | mud_s1_rc | +0.123 [+0.060, +0.187] (+0.115..+0.124) | descriptive (radar clean) | +0.105 [+0.057, +0.159] (+0.096..+0.106) | descriptive (radar clean) |
| descriptive (radar clean) | mud_s2_rc | +0.216 [+0.130, +0.305] (+0.210..+0.216) | descriptive (radar clean) | +0.197 [+0.103, +0.297] (+0.191..+0.197) | descriptive (radar clean) |
| descriptive (radar clean) | mud_s3_rc | +0.197 [+0.077, +0.343] (+0.193..+0.197) | descriptive (radar clean) | +0.332 [+0.224, +0.445] (+0.329..+0.332) | descriptive (radar clean) |
| descriptive (radar clean) | mud_s4_rc | +0.006 [-0.028, +0.061] (+0.006..+0.006) | descriptive (radar clean) | +0.081 [+0.015, +0.148] (+0.080..+0.081) | descriptive (radar clean) |
| reference only (rule 1) | clean | -0.001 [-0.033, +0.033] (-0.003..-0.001) | reference only (rule 1) | +0.021 [-0.000, +0.042] (+0.016..+0.021) | reference only (rule 1) |
| reference only (rule 1) | night_s1 | -0.009 [-0.045, +0.024] (-0.014..-0.009) | reference only (rule 1) | +0.017 [+0.000, +0.037] (+0.014..+0.017) | reference only (rule 1) |
| reference only (rule 1) | night_s2 | -0.028 [-0.077, +0.018] (-0.032..-0.028) | reference only (rule 1) | +0.004 [-0.020, +0.031] (-0.000..+0.005) | reference only (rule 1) |
| reference only (rule 1) | night_s3 | -0.073 [-0.150, -0.005] (-0.084..-0.073) | reference only (rule 1) | -0.121 [-0.182, -0.057] (-0.123..-0.121) | reference only (rule 1) |
| reference only (rule 1) | night_s4 | -0.286 [-0.391, -0.189] (-0.289..-0.286) | reference only (rule 1) | -0.245 [-0.337, -0.149] (-0.247..-0.245) | reference only (rule 1) |

#### vehicle near: C+L+R-GRT_r - C+L_r (prior 0.077)

| Class | Row | AP C+L_r | AP C+L+R-GRT_r | C+L+R-GRT_r - C+L_r | Words | AP C+L | AP C+L+R-GRT | DiD (r - clean) [95 %] |
|---|---|---|---|---|---|---|---|---|
| seen | rain_s1 | 0.954 | 0.931 | -0.023 [-0.055, -0.002] (-0.023..-0.023) | seen | 0.896 | 0.878 | -0.005 [-0.031, +0.020] |
| seen | rain_s2 | 0.941 | 0.922 | -0.019 [-0.050, +0.001] (-0.019..-0.018) | seen | 0.846 | 0.834 | -0.007 [-0.040, +0.023] |
| held out, severity | rain_s3 | 0.936 | 0.910 | -0.026 [-0.059, -0.001] (-0.026..-0.026) | C+L good enough | 0.788 | 0.749 | +0.013 [-0.022, +0.051] |
| held out, severity | rain_s4 | 0.909 | 0.909 | -0.000 [-0.019, +0.015] (-0.000..-0.000) | C+L good enough | 0.608 | 0.538 | +0.070 [+0.023, +0.110] |
| seen | snow_s1 | 0.941 | 0.931 | -0.010 [-0.037, +0.009] (-0.010..-0.010) | seen | 0.866 | 0.839 | +0.018 [-0.011, +0.049] |
| seen | snow_s2 | 0.946 | 0.922 | -0.025 [-0.049, -0.002] (-0.025..-0.025) | seen | 0.816 | 0.780 | +0.010 [-0.021, +0.049] |
| held out, severity | snow_s3 | 0.935 | 0.916 | -0.019 [-0.038, -0.002] (-0.019..-0.019) | C+L good enough | 0.746 | 0.698 | +0.028 [-0.009, +0.075] |
| held out, severity | snow_s4 | 0.918 | 0.919 | +0.001 [-0.012, +0.018] (+0.001..+0.001) | C+L good enough | 0.625 | 0.492 | +0.134 [+0.091, +0.174] |
| held out, near family | smoke_s1 | 0.950 | 0.924 | -0.026 [-0.046, +0.000] (-0.026..-0.026) | C+L good enough | 0.836 | 0.796 | +0.014 [-0.016, +0.056] |
| held out, near family | smoke_s2 | 0.929 | 0.919 | -0.010 [-0.027, +0.006] (-0.010..-0.010) | C+L good enough | 0.737 | 0.564 | +0.162 [+0.114, +0.208] |
| held out, near family | smoke_s3 | 0.807 | 0.807 | +0.000 [-0.023, +0.028] (+0.000..+0.001) | C+L good enough | 0.455 | 0.210 | +0.246 [+0.199, +0.316] |
| held out, near family | smoke_s4 | 0.118 | 0.142 | +0.024 [-0.021, +0.067] (+0.024..+0.026) | unresolved | 0.248 | 0.089 | +0.182 [+0.129, +0.244] |
| held out, far family | mud_s1 | 0.945 | 0.923 | -0.022 [-0.050, -0.004] (-0.022..-0.022) | C+L good enough | 0.846 | 0.855 | -0.031 [-0.068, -0.005] |
| held out, far family | mud_s2 | 0.832 | 0.837 | +0.005 [-0.030, +0.038] (+0.005..+0.005) | C+L good enough | 0.713 | 0.695 | +0.023 [-0.015, +0.068] |
| held out, far family | mud_s3 | 0.659 | 0.682 | +0.023 [-0.019, +0.060] (+0.023..+0.023) | unresolved | 0.392 | 0.327 | +0.088 [+0.013, +0.169] |
| held out, far family | mud_s4 | 0.240 | 0.309 | +0.069 [+0.023, +0.129] (+0.069..+0.069) | unresolved | 0.185 | 0.123 | +0.131 [+0.063, +0.207] |
| seen | full_dropout | 0.941 | 0.947 | +0.006 [-0.022, +0.018] (+0.006..+0.007) | seen | 0.733 | 0.814 | -0.075 [-0.128, -0.038] |
| held out, near family | sector30 | 0.957 | 0.933 | -0.024 [-0.045, -0.002] (-0.024..-0.024) | C+L good enough | 0.886 | 0.885 | -0.023 [-0.045, +0.010] |
| held out, near family | sector60 | 0.960 | 0.945 | -0.015 [-0.042, -0.002] (-0.015..-0.014) | C+L good enough | 0.849 | 0.865 | -0.030 [-0.060, -0.006] |
| descriptive (radar clean) | rain_s1_rc | 0.954 | 0.931 | -0.022 [-0.053, +0.001] (-0.023..-0.022) | descriptive (radar clean) | 0.896 | 0.878 | -0.004 [-0.034, +0.023] |
| descriptive (radar clean) | rain_s2_rc | 0.941 | 0.924 | -0.017 [-0.048, +0.002] (-0.017..-0.017) | descriptive (radar clean) | 0.846 | 0.836 | -0.007 [-0.037, +0.023] |
| descriptive (radar clean) | rain_s3_rc | 0.936 | 0.919 | -0.017 [-0.045, +0.005] (-0.017..-0.017) | descriptive (radar clean) | 0.788 | 0.766 | +0.006 [-0.030, +0.047] |
| descriptive (radar clean) | rain_s4_rc | 0.909 | 0.910 | +0.001 [-0.022, +0.017] (+0.001..+0.001) | descriptive (radar clean) | 0.608 | 0.577 | +0.032 [-0.010, +0.075] |
| descriptive (radar clean) | snow_s1_rc | 0.941 | 0.923 | -0.018 [-0.044, +0.009] (-0.018..-0.018) | descriptive (radar clean) | 0.866 | 0.838 | +0.010 [-0.016, +0.047] |
| descriptive (radar clean) | snow_s2_rc | 0.946 | 0.922 | -0.024 [-0.050, -0.002] (-0.024..-0.024) | descriptive (radar clean) | 0.816 | 0.780 | +0.012 [-0.022, +0.045] |
| descriptive (radar clean) | snow_s3_rc | 0.935 | 0.920 | -0.014 [-0.033, -0.001] (-0.014..-0.014) | descriptive (radar clean) | 0.746 | 0.708 | +0.023 [-0.013, +0.064] |
| descriptive (radar clean) | snow_s4_rc | 0.918 | 0.920 | +0.003 [-0.015, +0.015] (+0.003..+0.003) | descriptive (radar clean) | 0.625 | 0.508 | +0.120 [+0.078, +0.153] |
| descriptive (radar clean) | smoke_s1_rc | 0.950 | 0.932 | -0.017 [-0.045, +0.003] (-0.017..-0.017) | descriptive (radar clean) | 0.836 | 0.797 | +0.021 [-0.016, +0.057] |
| descriptive (radar clean) | smoke_s2_rc | 0.929 | 0.911 | -0.018 [-0.032, +0.002] (-0.018..-0.018) | descriptive (radar clean) | 0.737 | 0.563 | +0.155 [+0.114, +0.205] |
| descriptive (radar clean) | smoke_s3_rc | 0.807 | 0.815 | +0.008 [-0.021, +0.028] (+0.008..+0.008) | descriptive (radar clean) | 0.455 | 0.201 | +0.263 [+0.207, +0.319] |
| descriptive (radar clean) | smoke_s4_rc | 0.118 | 0.139 | +0.020 [-0.024, +0.059] (+0.020..+0.023) | descriptive (radar clean) | 0.248 | 0.089 | +0.179 [+0.119, +0.229] |
| descriptive (radar clean) | mud_s1_rc | 0.945 | 0.921 | -0.025 [-0.056, -0.003] (-0.025..-0.025) | descriptive (radar clean) | 0.846 | 0.856 | -0.035 [-0.066, -0.004] |
| descriptive (radar clean) | mud_s2_rc | 0.832 | 0.854 | +0.022 [-0.015, +0.063] (+0.022..+0.022) | descriptive (radar clean) | 0.713 | 0.725 | +0.011 [-0.031, +0.068] |
| descriptive (radar clean) | mud_s3_rc | 0.659 | 0.689 | +0.030 [-0.010, +0.075] (+0.030..+0.030) | descriptive (radar clean) | 0.392 | 0.414 | +0.008 [-0.057, +0.088] |
| descriptive (radar clean) | mud_s4_rc | 0.240 | 0.325 | +0.084 [+0.038, +0.137] (+0.084..+0.084) | descriptive (radar clean) | 0.185 | 0.133 | +0.136 [+0.067, +0.214] |
| reference only (rule 1) | clean | 0.953 | 0.931 | -0.022 [-0.047, +0.001] (-0.022..-0.022) | reference only (rule 1) | 0.902 | 0.895 | -0.016 [-0.047, +0.017] |
| reference only (rule 1) | night_s1 | 0.945 | 0.924 | -0.021 [-0.046, -0.001] (-0.021..-0.021) | reference only (rule 1) | 0.906 | 0.895 | -0.010 [-0.044, +0.012] |
| reference only (rule 1) | night_s2 | 0.928 | 0.907 | -0.021 [-0.054, +0.003] (-0.021..-0.021) | reference only (rule 1) | 0.898 | 0.894 | -0.016 [-0.043, +0.007] |
| reference only (rule 1) | night_s3 | 0.883 | 0.867 | -0.017 [-0.041, +0.013] (-0.017..-0.015) | reference only (rule 1) | 0.869 | 0.861 | -0.009 [-0.038, +0.025] |
| reference only (rule 1) | night_s4 | 0.535 | 0.618 | +0.083 [+0.035, +0.129] (+0.083..+0.083) | reference only (rule 1) | 0.725 | 0.692 | +0.115 [+0.051, +0.192] |

#### vehicle near: robust - clean, same column

| Class | Row | C+L_r - C+L | Words | C+L+R-GRT_r - C+L+R-GRT | Words |
|---|---|---|---|---|---|
| seen | rain_s1 | +0.058 [+0.033, +0.089] (+0.058..+0.058) | unresolved | +0.053 [+0.031, +0.081] (+0.053..+0.053) | unresolved |
| seen | rain_s2 | +0.094 [+0.065, +0.137] (+0.094..+0.094) | robust training helps | +0.087 [+0.063, +0.124] (+0.087..+0.087) | robust training helps |
| held out, severity | rain_s3 | +0.147 [+0.105, +0.184] (+0.147..+0.148) | robust training helps | +0.161 [+0.120, +0.203] (+0.161..+0.161) | robust training helps |
| held out, severity | rain_s4 | +0.301 [+0.244, +0.355] (+0.301..+0.301) | robust training helps | +0.370 [+0.302, +0.430] (+0.369..+0.370) | robust training helps |
| seen | snow_s1 | +0.075 [+0.045, +0.115] (+0.075..+0.075) | unresolved | +0.093 [+0.066, +0.130] (+0.092..+0.093) | robust training helps |
| seen | snow_s2 | +0.131 [+0.090, +0.169] (+0.131..+0.131) | robust training helps | +0.141 [+0.108, +0.181] (+0.141..+0.141) | robust training helps |
| held out, severity | snow_s3 | +0.189 [+0.145, +0.232] (+0.189..+0.189) | robust training helps | +0.218 [+0.175, +0.267] (+0.217..+0.218) | robust training helps |
| held out, severity | snow_s4 | +0.293 [+0.239, +0.354] (+0.293..+0.293) | robust training helps | +0.427 [+0.365, +0.491] (+0.427..+0.427) | robust training helps |
| held out, near family | smoke_s1 | +0.114 [+0.080, +0.154] (+0.114..+0.114) | robust training helps | +0.128 [+0.101, +0.174] (+0.127..+0.128) | robust training helps |
| held out, near family | smoke_s2 | +0.193 [+0.146, +0.245] (+0.193..+0.193) | robust training helps | +0.355 [+0.296, +0.415] (+0.355..+0.355) | robust training helps |
| held out, near family | smoke_s3 | +0.351 [+0.279, +0.418] (+0.351..+0.352) | robust training helps | +0.598 [+0.529, +0.673] (+0.598..+0.598) | robust training helps |
| held out, near family | smoke_s4 | -0.129 [-0.169, -0.089] (-0.129..-0.129) | no gain at the margin | +0.053 [+0.006, +0.105] (+0.053..+0.055) | unresolved |
| held out, far family | mud_s1 | +0.099 [+0.069, +0.134] (+0.099..+0.099) | robust training helps | +0.068 [+0.033, +0.097] (+0.068..+0.068) | unresolved |
| held out, far family | mud_s2 | +0.119 [+0.079, +0.160] (+0.119..+0.119) | robust training helps | +0.142 [+0.102, +0.187] (+0.142..+0.142) | robust training helps |
| held out, far family | mud_s3 | +0.268 [+0.197, +0.333] (+0.268..+0.268) | robust training helps | +0.355 [+0.299, +0.415] (+0.355..+0.355) | robust training helps |
| held out, far family | mud_s4 | +0.055 [-0.016, +0.120] (+0.055..+0.055) | unresolved | +0.186 [+0.122, +0.256] (+0.186..+0.186) | robust training helps |
| seen | full_dropout | +0.208 [+0.170, +0.256] (+0.208..+0.208) | robust training helps | +0.133 [+0.095, +0.166] (+0.133..+0.133) | robust training helps |
| held out, near family | sector30 | +0.071 [+0.043, +0.103] (+0.071..+0.071) | unresolved | +0.048 [+0.024, +0.086] (+0.048..+0.048) | unresolved |
| held out, near family | sector60 | +0.111 [+0.078, +0.148] (+0.111..+0.111) | robust training helps | +0.081 [+0.050, +0.111] (+0.081..+0.081) | robust training helps |
| descriptive (radar clean) | rain_s1_rc | +0.058 [+0.033, +0.089] (+0.058..+0.058) | descriptive (radar clean) | +0.053 [+0.029, +0.084] (+0.053..+0.053) | descriptive (radar clean) |
| descriptive (radar clean) | rain_s2_rc | +0.094 [+0.065, +0.137] (+0.094..+0.094) | descriptive (radar clean) | +0.088 [+0.066, +0.123] (+0.087..+0.088) | descriptive (radar clean) |
| descriptive (radar clean) | rain_s3_rc | +0.147 [+0.105, +0.184] (+0.147..+0.148) | descriptive (radar clean) | +0.153 [+0.115, +0.191] (+0.153..+0.153) | descriptive (radar clean) |
| descriptive (radar clean) | rain_s4_rc | +0.301 [+0.244, +0.355] (+0.301..+0.301) | descriptive (radar clean) | +0.333 [+0.270, +0.395] (+0.331..+0.333) | descriptive (radar clean) |
| descriptive (radar clean) | snow_s1_rc | +0.075 [+0.045, +0.115] (+0.075..+0.075) | descriptive (radar clean) | +0.085 [+0.066, +0.125] (+0.084..+0.085) | descriptive (radar clean) |
| descriptive (radar clean) | snow_s2_rc | +0.131 [+0.090, +0.169] (+0.131..+0.131) | descriptive (radar clean) | +0.143 [+0.105, +0.177] (+0.142..+0.143) | descriptive (radar clean) |
| descriptive (radar clean) | snow_s3_rc | +0.189 [+0.145, +0.232] (+0.189..+0.189) | descriptive (radar clean) | +0.213 [+0.168, +0.257] (+0.212..+0.213) | descriptive (radar clean) |
| descriptive (radar clean) | snow_s4_rc | +0.293 [+0.239, +0.354] (+0.293..+0.293) | descriptive (radar clean) | +0.412 [+0.351, +0.473] (+0.412..+0.413) | descriptive (radar clean) |
| descriptive (radar clean) | smoke_s1_rc | +0.114 [+0.080, +0.154] (+0.114..+0.114) | descriptive (radar clean) | +0.135 [+0.102, +0.174] (+0.134..+0.135) | descriptive (radar clean) |
| descriptive (radar clean) | smoke_s2_rc | +0.193 [+0.146, +0.245] (+0.193..+0.193) | descriptive (radar clean) | +0.348 [+0.293, +0.416] (+0.348..+0.348) | descriptive (radar clean) |
| descriptive (radar clean) | smoke_s3_rc | +0.351 [+0.279, +0.418] (+0.351..+0.352) | descriptive (radar clean) | +0.614 [+0.538, +0.673] (+0.614..+0.615) | descriptive (radar clean) |
| descriptive (radar clean) | smoke_s4_rc | -0.129 [-0.169, -0.089] (-0.129..-0.129) | descriptive (radar clean) | +0.049 [-0.003, +0.088] (+0.049..+0.052) | descriptive (radar clean) |
| descriptive (radar clean) | mud_s1_rc | +0.099 [+0.069, +0.134] (+0.099..+0.099) | descriptive (radar clean) | +0.064 [+0.031, +0.100] (+0.064..+0.064) | descriptive (radar clean) |
| descriptive (radar clean) | mud_s2_rc | +0.119 [+0.079, +0.160] (+0.119..+0.119) | descriptive (radar clean) | +0.130 [+0.093, +0.185] (+0.130..+0.130) | descriptive (radar clean) |
| descriptive (radar clean) | mud_s3_rc | +0.268 [+0.197, +0.333] (+0.268..+0.268) | descriptive (radar clean) | +0.276 [+0.231, +0.328] (+0.276..+0.276) | descriptive (radar clean) |
| descriptive (radar clean) | mud_s4_rc | +0.055 [-0.016, +0.120] (+0.055..+0.055) | descriptive (radar clean) | +0.192 [+0.130, +0.254] (+0.192..+0.192) | descriptive (radar clean) |
| reference only (rule 1) | clean | +0.051 [+0.025, +0.079] (+0.051..+0.051) | reference only (rule 1) | +0.035 [+0.010, +0.067] (+0.034..+0.035) | reference only (rule 1) |
| reference only (rule 1) | night_s1 | +0.039 [+0.019, +0.074] (+0.039..+0.039) | reference only (rule 1) | +0.029 [+0.009, +0.053] (+0.028..+0.029) | reference only (rule 1) |
| reference only (rule 1) | night_s2 | +0.029 [+0.014, +0.058] (+0.029..+0.029) | reference only (rule 1) | +0.013 [+0.001, +0.035] (+0.013..+0.013) | reference only (rule 1) |
| reference only (rule 1) | night_s3 | +0.015 [-0.011, +0.039] (+0.014..+0.015) | reference only (rule 1) | +0.006 [-0.018, +0.030] (+0.006..+0.008) | reference only (rule 1) |
| reference only (rule 1) | night_s4 | -0.189 [-0.250, -0.135] (-0.189..-0.189) | reference only (rule 1) | -0.075 [-0.120, -0.020] (-0.075..-0.075) | reference only (rule 1) |
