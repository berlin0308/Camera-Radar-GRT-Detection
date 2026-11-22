# v5 Phase 2 core and the C+R-CFAR tranche: three dev folds, seed 0 (2026-11-22, Eng, branch `eng/v5-phase2`)

Phase 2 core (C and C+R-GRT on central and ptbreeze; Po-Lin "提到 65", cap 65 GPU-h) and the C+R-CFAR tranche (5-sweep C+R-CFAR on central and
ptbreeze; Po-Lin "批准 39", cap 39, hard stop 43), scored with fifth's Phase 1 columns. **Development folds: every result here is exploratory
(section 17.5).** Seed 0 only. Detection AP only; no Chamfer.

## Summary

- **D1 (clean VRU near, C+R-GRT vs C+R-CFAR): NOT DECIDED.** Per fold: fifth -0.000 [-0.054, +0.068] unresolved, and the radar-used
  guard fails (the guard needs, for C+R-GRT or C+R-CFAR, the lower bound of AP(C+R) - AP(C) on clean at the 0.05 margin under every
  scoring; fifth's lower bounds are -0.008 and +0.002); central +0.045 [+0.014, +0.076] unresolved;
  ptbreeze -0.004 [-0.030, +0.031] good enough, but it depends on the GT source (OpenBox good enough, VoxelNeXt unresolved).
- **D2 (degraded families, three folds): NOT DECIDED.** GRT needed on no family on all three folds; good enough on two (rain, mud), one short
  of the 3 of 5 the rule needs. Smoke reads GRT needed on fifth and central and unresolved on ptbreeze; snow and night are split.
- **D3 (C+R-GRT vs its best single sensor, 21 rows): NOT DECIDED** under the registered max rule (ok rows 18 / 17 / 16, PASS needs 19 on every
  fold; worse rows 1 / 1 / 1, KILL needs 3). The min-rule sensitivity reads PASS.
- **Section 17.3 estimate (clean C+R-GRT - C+R-CFAR, VRU near):** fifth -0.000, central +0.045, ptbreeze -0.004; **mean of the folds +0.014
  [-0.009, +0.041]** (S0; S1-S3 +0.011 to +0.018). Sampling interval only: no seed term, since fifth seed 1 is not trained. No outcome word.
- **Section 17.2 headline (descriptive):** with clean radar, C+R-GRT sits above its best single sensor on most camera-degraded rows on every
  fold; with camera and radar degraded, C+R-CFAR holds up better on ptbreeze (C+R-GRT - C+R-CFAR below 0 on 10 of 16 rows there).

### Which statements stay undecided, and why

| Statement | Undecided because | What would decide it | Approved? |
|---|---|---|---|
| D1 PASS or KILL | fifth seed 1 is missing (section 17.8); fifth fails the radar-used guard; ptbreeze depends on the GT source; central reads unresolved at seed 0 | PASS needs GRT needed on every fold and on fifth seed 1. KILL needs good enough on every fold and seed 1, **and** the equal-frame controls (`cr_cfar_1`, `cr_grt_5`) on every fold; they exist only on fifth (both read unresolved there) | No: seed 1, cr_cfar_1 and cr_grt_5 on central / ptbreeze are not approved |
| D2 | the outcomes split: 2 families good enough on all three folds, 0 GRT needed | Not a missing run: D2 has its three folds. Only a different outcome on snow, smoke or night would change it | - |
| D3 | 16-18 ok rows per fold, under the 19 bar; 1 worse row per fold, under the 3 bar | Not a missing run either (the rule takes seed 0 on the three folds) | - |

Even with fifth seed 1 and the controls trained, D1 would stay NOT DECIDED unless central's clean cell moved out of "unresolved"
(+0.045 [+0.014, +0.076] lies between the 0.05 margin and 0) and the fifth guard and the ptbreeze GT-source split were resolved.
Per section 17.4 the write-up says "not resolved on the development folds" and gives the 17.3 estimate; it does not say "equal", "no
advantage" or "comparable".

## Section 17.2 headline per fold (counts; full tables in the appendix)

VRU near, S0. Rows whose 95 % CI lies above 0 / below 0. "best" = max(C, R_F) per resample, R_F the network's own radar-only head.

| Regime (rows) | Contrast | fifth | central | ptbreeze |
|---|---|---|---|---|
| clean (1) | C+R-GRT - best | +0.062, CI incl. 0 | +0.105 above | +0.142 above |
| clean (1) | C+R-CFAR - best | +0.062 above | +0.060 above | +0.146 above |
| clean (1) | C+R-GRT - C+R-CFAR | -0.000 | +0.045 above | -0.004 |
| camera degraded, radar clean (20) | C+R-GRT - best | 12 / 0 | 17 / 0 | 18 / 0 |
| camera degraded, radar clean (20) | C+R-CFAR - best | 12 / 3 | 10 / 3 | 20 / 0 |
| camera degraded, radar clean (20) | C+R-GRT - C+R-CFAR | 8 / 0 | 19 / 0 | 7 / 1 |
| camera and radar degraded (16) | C+R-GRT - best | 7 / 1 | 6 / 2 | 8 / 3 |
| camera and radar degraded (16) | C+R-CFAR - best | 9 / 2 | 6 / 3 | 14 / 1 |
| camera and radar degraded (16) | C+R-GRT - C+R-CFAR | 4 / 2 | 8 / 5 | 3 / 10 |
| radar absent | C+R-GRT - C / C+R-CFAR - C | -0.508 / -0.061 | -0.397 / -0.133 | -0.374 / -0.160 |
| camera absent | C+R-GRT - R-GRT / C+R-CFAR - R-CFAR-5 | -0.186 / -0.311 | -0.196 / -0.190 | -0.140 / -0.006 |

Both C+R networks were trained on clean frames without modality dropout, so the absent rows show how far each leans on the missing sensor.

## Registered scoring (`eval/v5_score.py score`), rendered verbatim (`registered_s0.md`)

**Registered scoring (eval/v5_score.py score, seed 0).** C+R-GRT minus C+R-CFAR (5-sweep), VRU near; S0 point [S0 95 % CI] (range of S0-S3 points); the statement holds only if every scoring agrees.

### D1 and the section 17.3 estimate: clean, per fold

| Fold | AP(C+R-GRT) - AP(C+R-CFAR), clean | statement | radar used (C+R-GRT, C+R-CFAR) | GT source (OpenBox, VoxelNeXt) |
|---|---|---|---|---|
| fifth | -0.000 [-0.054, +0.068] (-0.000..+0.011) | **unresolved** (margin 0.025: unresolved, 0.1: good_enough) | False, False | unresolved, n too small |
| central | +0.045 [+0.014, +0.076] (+0.036..+0.046) | **unresolved** (margin 0.025: unresolved, 0.1: good_enough) | True, False | unresolved, unresolved |
| ptbreeze | -0.004 [-0.030, +0.031] (-0.004..-0.002) | **good_enough** (margin 0.025: unresolved, 0.1: good_enough) | True, True | good_enough, unresolved |

D1 verdict: **NOT DECIDED**; reasons: fifth: radar not used by the network; ptbreeze: depends on the GT source {'openbox': 'good_enough', 'voxelnext': 'unresolved'}; fifth seed 1 missing; not every fold / seed scored. Controls scored: {'fifth': {'vs_cfar_1': 'unresolved', 'grt_5_vs_cfar': 'unresolved'}}.

### D2: degraded families (mean over S1-S4), per fold

| Family | fifth | central | ptbreeze |
|---|---|---|---|
| night | +0.063 [+0.009, +0.128] (+0.063..+0.067) **unresolved** (margin 0.025: unresolved, 0.1: unresolved) | +0.077 [+0.047, +0.109] (+0.069..+0.077) **unresolved** (margin 0.025: grt_needed, 0.1: unresolved) | +0.084 [+0.048, +0.125] (+0.084..+0.086) **unresolved** (margin 0.025: grt_needed, 0.1: unresolved) |
| rain | -0.040 [-0.085, +0.012] (-0.040..-0.039) **good_enough** (margin 0.025: good_enough, 0.1: good_enough) | -0.067 [-0.095, -0.039] (-0.070..-0.065) **good_enough** (margin 0.025: good_enough, 0.1: good_enough) | -0.202 [-0.249, -0.151] (-0.202..-0.201) **good_enough** (margin 0.025: good_enough, 0.1: good_enough) |
| snow | +0.038 [-0.013, +0.097] (+0.038..+0.042) **unresolved** (margin 0.025: unresolved, 0.1: unresolved) | +0.076 [+0.039, +0.108] (+0.075..+0.077) **unresolved** (margin 0.025: grt_needed, 0.1: unresolved) | -0.105 [-0.149, -0.053] (-0.105..-0.102) **good_enough** (margin 0.025: good_enough, 0.1: good_enough) |
| smoke | +0.116 [+0.070, +0.170] (+0.115..+0.116) **grt_needed** (margin 0.025: grt_needed, 0.1: unresolved) | +0.129 [+0.093, +0.162] (+0.128..+0.131) **grt_needed** (margin 0.025: grt_needed, 0.1: unresolved) | +0.069 [+0.024, +0.122] (+0.069..+0.074) **unresolved** (margin 0.025: unresolved, 0.1: unresolved) |
| mud | -0.043 [-0.080, -0.003] (-0.043..-0.043) **good_enough** (margin 0.025: good_enough, 0.1: good_enough) | -0.043 [-0.063, -0.023] (-0.048..-0.042) **good_enough** (margin 0.025: good_enough, 0.1: good_enough) | -0.077 [-0.104, -0.047] (-0.077..-0.076) **good_enough** (margin 0.025: good_enough, 0.1: good_enough) |

D2 verdict: **NOT DECIDED** (needs >= 3 of 5 families with one outcome on all three folds); GRT needed: none; good enough: ['mud', 'rain'].

### D3

D3 verdict (max): **NOT DECIDED**; ok rows {'fifth': 18, 'central': 17, 'ptbreeze': 16}, worse rows {'fifth': 1, 'central': 1, 'ptbreeze': 1}; sensitivity (min): PASS.

### Table A (descriptive): clean, C+R-GRT minus C+R-CFAR by class group and distance

| Cell | fifth | central | ptbreeze |
|---|---|---|---|
| vru_near | -0.000 [-0.054, +0.068] (-0.000..+0.011) **unresolved** (margin 0.025: unresolved, 0.1: good_enough) | +0.045 [+0.014, +0.076] (+0.036..+0.046) **unresolved** (margin 0.025: unresolved, 0.1: good_enough) | -0.004 [-0.030, +0.031] (-0.004..-0.002) **good_enough** (margin 0.025: unresolved, 0.1: good_enough) |
| vru_far | +0.054 [-0.017, +0.141] (+0.051..+0.055) **unresolved** (margin 0.025: unresolved, 0.1: unresolved) | +0.071 [+0.013, +0.122] (+0.059..+0.073) **unresolved** (margin 0.025: unresolved, 0.1: unresolved) | +0.167 [+0.111, +0.223] (+0.137..+0.172) **grt_needed** (margin 0.025: grt_needed, 0.1: unresolved) |
| vehicle_near | +0.004 [-0.024, +0.039] (+0.004..+0.004) **good_enough** (margin 0.025: unresolved, 0.1: good_enough) | -0.003 [-0.006, +0.009] (-0.003..-0.003) **good_enough** (margin 0.025: good_enough, 0.1: good_enough) | +0.017 [+0.007, +0.026] (+0.017..+0.017) **good_enough** (margin 0.025: unresolved, 0.1: good_enough) |
| vehicle_far | -0.002 [-0.043, +0.036] (-0.002..+0.003) **good_enough** (margin 0.025: unresolved, 0.1: good_enough) | +0.010 [-0.016, +0.039] (+0.010..+0.010) **good_enough** (margin 0.025: unresolved, 0.1: good_enough) | +0.067 [+0.039, +0.098] (+0.065..+0.067) **unresolved** (margin 0.025: grt_needed, 0.1: good_enough) |

## Section 17.3 estimate (`scripts/v5_p2_contrast.py estimate`), verbatim (`estimate_s0.md`)

**Section 17.3: clean C+R-GRT - C+R-CFAR (5-sweep), VRU near, seed 0, as an estimate.** Point [95 % sampling interval of the paired 10 s block bootstrap]. Fold mean: mean of the fold points; interval of the mean of the folds' draws, folds resampled independently. No seed term (fifth seed 1 not trained, section 17.8), so the interval carries no seed variation and is a lower limit on the uncertainty. No outcome word; the 0.05 margin is a reference only.

| Fold | S0 | S1 | S2 | S3 |
|---|---|---|---|---|
| fifth | -0.000 [-0.054, +0.068] | +0.011 [-0.050, +0.084] | -0.000 [-0.054, +0.068] | -0.000 [-0.054, +0.068] |
| central | +0.045 [+0.014, +0.076] | +0.046 [+0.016, +0.077] | +0.036 [+0.005, +0.066] | +0.044 [+0.014, +0.076] |
| ptbreeze | -0.004 [-0.030, +0.031] | -0.002 [-0.028, +0.031] | -0.004 [-0.030, +0.030] | -0.003 [-0.030, +0.032] |
| **mean of the folds** | +0.014 [-0.009, +0.041] | +0.018 [-0.005, +0.047] | +0.011 [-0.011, +0.038] | +0.014 [-0.008, +0.041] |

## Runs, budget and operations

- **Runs.** Phase 2: `c` and `cr_grt` on central and ptbreeze (train 25,000 steps, forward val + test), recipe and code as Phase 1 (fifth).
  Tranche: `cr_cfar` (5-sweep) on ptbreeze (GPU 3, 11/21 06:30-19:20 CST = 11/20 17:30 - 11/21 06:20 EST) and central (GPU 2, 11/22
  00:26-12:54 CST = 11/21 11:26-23:54 EST). Every run trained and forwarded; Blackwells only (GPUs 2-3), under the quiet rule, memory cap
  and neighbour guard.
- **Ledger `v5`** (`data_s4/scoreboard_v4/ledger/v5.jsonl`): 170.61 GPU-h on the line, combined stop 195.25 = 87.25 (Phase 1) + 65 (Phase 2)
  + 43 (tranche hard stop). **Phase 2 booked 59.29 of 65; tranche booked 24.06 of 39** (cr_cfar ptbreeze 12.23, central 11.84). `budget show`
  still prints the default "approved 157; stop 150.0"; the stops used were the drivers' own.
- **Cap changes (outside git).** Phase 2 cap 52 -> 65 in `$V5_ROOT/logs/phase2/p2_project.py` (sha256 `c85b42fc…`; earlier versions kept as
  `p2_project.py.52.bak` and `.65a.bak`) and in `p2b.sh` (`462bbf85…`). Tranche cap 39 / hard stop 43 in `$V5_ROOT/logs/phase3/p3.sh`
  (`575f02b9…`) and `p3_project.py` (`0aa57701…`).
- **The p2c line-check fix.** `p2b.sh` checked the line against a stop frozen at 152.25 GPU-h. The tranche books on the same `v5` line, so
  that check would have refused cr_grt ptbreeze's forwards after training. `p2c.sh` (`33055c1b…`), a forwards-only follow-on started by
  `p2c_wait.sh` once p2b's worker exited, checks the line against 195.25 and keeps the Phase 2 guard (Phase 2 booked + 0.6 <= 65). It ran
  the forwards on GPU 2 on 11/21 23:01 CST (10:01 EST) and finished 11/22 00:06 CST (11/21 11:06 EST).
- **Neighbour stops.** One: cr_grt central training on GPU 2, 11/20 18:17 CST (05:17 EST), free 36,338 MiB with the tenant at 26,583 MiB
  (started at 2,904). It resumed from its checkpoint on a quiet card at 19:58 CST (06:58 EST) and finished (the ledger shows both stages,
  9.06 + 6.24 GPU-h). None in the tranche.
- **Scoring.** CPU only (nice 19, 8 threads, no GPU): central fold 11/22 12:58-~17:00 CST; `eval/v5_score.py score` 12:58-17:57 CST
  (23:58-04:57 EST); 17.3 estimate 17:18-17:25 CST. Final folds were not read (`refuse_final`).
- **Provenance.** Labels `det-gt-v1-dev` (MANIFEST `8c3c3f45…`), config `ceca7e99…`, strata `7757c245…`, v5 fingerprint `384d484897ee`.
  Results in `$V5_ROOT/results/phase2/`: `v5_score_s0.json` `a6d748bb…`, `registered_s0.md` `b2903c32…`, `estimate_s0.json` `8890f965…`,
  `phase2_s0.json` `836f282a…`, `phase2_s0.md` `f672d4f9…`, `fold_{fifth,central,ptbreeze}_s0.json` `8a0edec0…` / `ee3dbc29…` / `ea173168…`.

## Not checked

- Seed variation (fifth seed 1 not trained; the 17.3 interval has no seed term).
- The equal-frame controls on central and ptbreeze (`cr_cfar_1`, `cr_grt_5`), and C+R-tok on these folds. Not approved.
- Why fifth fails the radar-used guard on clean (C+R - C is +0.062 for both networks, but fifth's wide intervals keep the lower bounds
  under the 0.05 margin; fifth is the fold labelled underpowered in Phase 0).
- Robust-trained columns (`docs/designs/v5-robust-train.md`): cost estimate only, sent to main on 11/22. The exploratory C+R-GRT robust
  finetune on fifth is on its own branch (`explore/cr-grt-robust-ft`, `docs/explore/cr-grt-robust-ft.md`) and is not part of this result.
- Final folds (edgewood, shadyside.west): untouched.

## Appendix: section 17.2 headline and D3 cross-check (`scripts/v5_p2_contrast.py combine`), verbatim (`phase2_s0.md`)

**Phase 2 core: one seed, three dev folds.** Seed 0, VRU near. S0 point [S0 95 % CI] (range of S0-S3 points). Descriptive headline (section 17.2), no word; D3 as registered.

### D3 (registered, section 4.3): rows ok / worse / neither of 21, per fold

| Fold | rule | ok | worse | neither |
|---|---|---|---|---|
| fifth | max | 18 | 1 | 2 |
| fifth | min | 21 | 0 | 0 |
| central | max | 17 | 1 | 3 |
| central | min | 21 | 0 | 0 |
| ptbreeze | max | 16 | 1 | 4 |
| ptbreeze | min | 21 | 0 | 0 |

D3 verdict (max): **NOT DECIDED**; sensitivity (min): PASS (cross-check of eval/v5_score.py score, which reports D1 to D3 as registered).

### fifth (prior 0.003, skill floor 0.053; 219 blocks)

| Regime | Row | AP C | AP C+R-GRT | AP C+R-CFAR | AP R-GRT | AP R-CFAR-5 | C+R-GRT - max(C, R-GRT) | C+R-CFAR - max(C, R-CFAR-5) | C+R-GRT - C | C+R-CFAR - C | C+R-GRT - C+R-CFAR | D3 row (max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | clean | 0.792 | 0.854 | 0.854 | 0.201 | 0.311 | +0.062 [-0.008, +0.136] (+0.062..+0.075) | +0.062 [+0.002, +0.119] (+0.062..+0.065) | +0.062 [-0.008, +0.136] (+0.062..+0.075) | +0.062 [+0.002, +0.119] (+0.062..+0.065) | -0.000 [-0.054, +0.068] (-0.000..+0.011) | ok |
| camera degraded, radar clean | night_s1 | 0.792 | 0.856 | 0.846 | 0.201 | 0.311 | +0.064 [-0.011, +0.153] (+0.064..+0.079) | +0.054 [-0.008, +0.119] (+0.054..+0.059) | +0.064 [-0.011, +0.153] (+0.064..+0.079) | +0.054 [-0.008, +0.119] (+0.054..+0.059) | +0.010 [-0.051, +0.086] (+0.010..+0.020) | ok |
| camera degraded, radar clean | night_s2 | 0.685 | 0.819 | 0.804 | 0.201 | 0.311 | +0.134 [+0.038, +0.241] (+0.134..+0.148) | +0.119 [+0.023, +0.210] (+0.119..+0.126) | +0.134 [+0.038, +0.241] (+0.134..+0.148) | +0.119 [+0.023, +0.210] (+0.119..+0.126) | +0.015 [-0.046, +0.098] (+0.015..+0.022) | ok |
| camera degraded, radar clean | night_s3 | 0.437 | 0.689 | 0.653 | 0.201 | 0.311 | +0.252 [+0.139, +0.363] (+0.252..+0.254) | +0.216 [+0.130, +0.291] (+0.215..+0.216) | +0.252 [+0.139, +0.366] (+0.252..+0.254) | +0.216 [+0.131, +0.299] (+0.215..+0.216) | +0.036 [-0.041, +0.117] (+0.036..+0.038) | ok |
| camera degraded, radar clean | night_s4 | 0.141 | 0.481 | 0.290 | 0.201 | 0.311 | +0.280 [+0.114, +0.394] (+0.268..+0.280) | -0.021 [-0.176, +0.119] (-0.029..-0.021) | +0.340 [+0.245, +0.437] (+0.333..+0.340) | +0.149 [+0.080, +0.222] (+0.147..+0.149) | +0.191 [+0.115, +0.274] (+0.187..+0.191) | ok |
| camera degraded, radar clean | rain_s1_rc | 0.762 | 0.850 | 0.842 | 0.201 | 0.311 | +0.087 [+0.012, +0.172] (+0.087..+0.109) | +0.079 [+0.014, +0.147] (+0.079..+0.088) | +0.087 [+0.012, +0.172] (+0.087..+0.109) | +0.079 [+0.014, +0.147] (+0.079..+0.088) | +0.008 [-0.044, +0.078] (+0.008..+0.021) | - |
| camera degraded, radar clean | rain_s2_rc | 0.732 | 0.806 | 0.806 | 0.201 | 0.311 | +0.075 [+0.006, +0.157] (+0.075..+0.085) | +0.074 [+0.011, +0.138] (+0.074..+0.075) | +0.075 [+0.006, +0.157] (+0.075..+0.085) | +0.074 [+0.011, +0.138] (+0.074..+0.075) | +0.001 [-0.056, +0.074] (+0.001..+0.009) | - |
| camera degraded, radar clean | rain_s3_rc | 0.688 | 0.752 | 0.734 | 0.201 | 0.311 | +0.064 [-0.014, +0.138] (+0.064..+0.092) | +0.045 [-0.017, +0.099] (+0.045..+0.064) | +0.064 [-0.014, +0.138] (+0.064..+0.092) | +0.045 [-0.017, +0.099] (+0.045..+0.064) | +0.019 [-0.041, +0.091] (+0.018..+0.028) | - |
| camera degraded, radar clean | rain_s4_rc | 0.409 | 0.619 | 0.589 | 0.201 | 0.311 | +0.210 [+0.131, +0.295] (+0.210..+0.211) | +0.179 [+0.117, +0.231] (+0.179..+0.181) | +0.210 [+0.133, +0.296] (+0.210..+0.211) | +0.179 [+0.120, +0.240] (+0.179..+0.181) | +0.030 [-0.035, +0.101] (+0.030..+0.030) | - |
| camera degraded, radar clean | snow_s1_rc | 0.772 | 0.823 | 0.830 | 0.201 | 0.311 | +0.051 [-0.017, +0.133] (+0.051..+0.068) | +0.058 [+0.007, +0.117] (+0.058..+0.066) | +0.051 [-0.017, +0.133] (+0.051..+0.068) | +0.058 [+0.007, +0.117] (+0.058..+0.066) | -0.007 [-0.065, +0.070] (-0.007..+0.002) | - |
| camera degraded, radar clean | snow_s2_rc | 0.700 | 0.787 | 0.788 | 0.201 | 0.311 | +0.086 [+0.014, +0.173] (+0.086..+0.101) | +0.088 [+0.030, +0.152] (+0.088..+0.095) | +0.086 [+0.014, +0.173] (+0.086..+0.101) | +0.088 [+0.030, +0.152] (+0.088..+0.095) | -0.002 [-0.048, +0.056] (-0.002..+0.006) | - |
| camera degraded, radar clean | snow_s3_rc | 0.646 | 0.729 | 0.683 | 0.201 | 0.311 | +0.083 [-0.005, +0.184] (+0.083..+0.095) | +0.036 [-0.033, +0.094] (+0.036..+0.042) | +0.083 [-0.005, +0.184] (+0.083..+0.095) | +0.036 [-0.033, +0.094] (+0.036..+0.042) | +0.047 [-0.012, +0.125] (+0.047..+0.053) | - |
| camera degraded, radar clean | snow_s4_rc | 0.569 | 0.649 | 0.493 | 0.201 | 0.311 | +0.080 [-0.017, +0.192] (+0.080..+0.082) | -0.076 [-0.141, -0.016] (-0.077..-0.076) | +0.080 [-0.017, +0.192] (+0.080..+0.082) | -0.076 [-0.141, -0.016] (-0.077..-0.076) | +0.155 [+0.072, +0.250] (+0.155..+0.159) | - |
| camera degraded, radar clean | smoke_s1_rc | 0.712 | 0.776 | 0.796 | 0.201 | 0.311 | +0.064 [-0.010, +0.149] (+0.064..+0.075) | +0.084 [+0.023, +0.145] (+0.084..+0.089) | +0.064 [-0.010, +0.149] (+0.064..+0.075) | +0.084 [+0.023, +0.145] (+0.084..+0.089) | -0.020 [-0.062, +0.037] (-0.020..-0.013) | - |
| camera degraded, radar clean | smoke_s2_rc | 0.418 | 0.682 | 0.618 | 0.201 | 0.311 | +0.264 [+0.173, +0.356] (+0.261..+0.264) | +0.200 [+0.125, +0.269] (+0.197..+0.200) | +0.264 [+0.173, +0.356] (+0.261..+0.264) | +0.200 [+0.125, +0.273] (+0.197..+0.200) | +0.064 [+0.008, +0.135] (+0.064..+0.064) | - |
| camera degraded, radar clean | smoke_s3_rc | 0.201 | 0.530 | 0.287 | 0.201 | 0.311 | +0.329 [+0.198, +0.393] (+0.316..+0.330) | -0.024 [-0.159, +0.089] (-0.033..-0.024) | +0.329 [+0.237, +0.415] (+0.322..+0.330) | +0.086 [+0.030, +0.133] (+0.084..+0.086) | +0.243 [+0.159, +0.337] (+0.238..+0.243) | - |
| camera degraded, radar clean | smoke_s4_rc | 0.033 | 0.222 | 0.077 | 0.201 | 0.311 | +0.021 [-0.116, +0.137] (+0.015..+0.021) | -0.234 [-0.357, -0.123] (-0.239..-0.234) | +0.189 [+0.114, +0.275] (+0.186..+0.189) | +0.044 [+0.011, +0.089] (+0.043..+0.044) | +0.144 [+0.081, +0.217] (+0.143..+0.145) | - |
| camera degraded, radar clean | mud_s1_rc | 0.719 | 0.821 | 0.801 | 0.201 | 0.311 | +0.102 [+0.017, +0.198] (+0.102..+0.107) | +0.082 [+0.025, +0.150] (+0.082..+0.082) | +0.102 [+0.017, +0.198] (+0.102..+0.107) | +0.082 [+0.025, +0.150] (+0.082..+0.082) | +0.020 [-0.038, +0.083] (+0.020..+0.025) | - |
| camera degraded, radar clean | mud_s2_rc | 0.580 | 0.790 | 0.743 | 0.201 | 0.311 | +0.209 [+0.124, +0.315] (+0.209..+0.218) | +0.163 [+0.097, +0.248] (+0.163..+0.169) | +0.209 [+0.124, +0.315] (+0.209..+0.218) | +0.163 [+0.097, +0.248] (+0.163..+0.169) | +0.046 [+0.002, +0.107] (+0.046..+0.050) | - |
| camera degraded, radar clean | mud_s3_rc | 0.284 | 0.552 | 0.464 | 0.201 | 0.311 | +0.268 [+0.198, +0.338] (+0.262..+0.268) | +0.153 [+0.018, +0.226] (+0.140..+0.153) | +0.268 [+0.198, +0.341] (+0.262..+0.268) | +0.180 [+0.108, +0.246] (+0.177..+0.180) | +0.088 [+0.027, +0.155] (+0.085..+0.088) | - |
| camera degraded, radar clean | mud_s4_rc | 0.026 | 0.237 | 0.120 | 0.201 | 0.311 | +0.036 [-0.101, +0.150] (+0.031..+0.036) | -0.191 [-0.317, -0.076] (-0.197..-0.191) | +0.211 [+0.130, +0.304] (+0.209..+0.211) | +0.094 [+0.051, +0.157] (+0.092..+0.094) | +0.117 [+0.052, +0.185] (+0.117..+0.117) | - |
| camera and radar degraded | rain_s1 | 0.762 | 0.848 | 0.842 | 0.061 | 0.289 | +0.085 [+0.003, +0.171] (+0.085..+0.102) | +0.079 [+0.016, +0.143] (+0.079..+0.088) | +0.085 [+0.003, +0.171] (+0.085..+0.102) | +0.079 [+0.016, +0.143] (+0.079..+0.088) | +0.006 [-0.052, +0.073] (+0.006..+0.013) | ok |
| camera and radar degraded | rain_s2 | 0.732 | 0.785 | 0.813 | 0.044 | 0.220 | +0.053 [-0.018, +0.125] (+0.053..+0.053) | +0.081 [+0.024, +0.139] (+0.080..+0.081) | +0.053 [-0.018, +0.125] (+0.053..+0.053) | +0.081 [+0.024, +0.139] (+0.080..+0.081) | -0.028 [-0.081, +0.029] (-0.028..-0.027) | ok |
| camera and radar degraded | rain_s3 | 0.688 | 0.687 | 0.745 | 0.023 | 0.220 | -0.002 [-0.077, +0.073] (-0.002..+0.017) | +0.056 [-0.007, +0.111] (+0.056..+0.075) | -0.002 [-0.077, +0.073] (-0.002..+0.017) | +0.056 [-0.007, +0.111] (+0.056..+0.075) | -0.058 [-0.112, +0.007] (-0.058..-0.058) | neither |
| camera and radar degraded | rain_s4 | 0.409 | 0.510 | 0.589 | 0.012 | 0.145 | +0.101 [+0.024, +0.182] (+0.101..+0.101) | +0.179 [+0.117, +0.242] (+0.179..+0.187) | +0.101 [+0.024, +0.182] (+0.101..+0.101) | +0.179 [+0.117, +0.242] (+0.179..+0.187) | -0.078 [-0.138, -0.006] (-0.086..-0.078) | ok |
| camera and radar degraded | snow_s1 | 0.772 | 0.828 | 0.831 | 0.135 | 0.323 | +0.056 [-0.028, +0.147] (+0.056..+0.071) | +0.059 [+0.013, +0.112] (+0.059..+0.067) | +0.056 [-0.028, +0.147] (+0.056..+0.071) | +0.059 [+0.013, +0.112] (+0.059..+0.067) | -0.003 [-0.065, +0.067] (-0.003..+0.005) | ok |
| camera and radar degraded | snow_s2 | 0.700 | 0.787 | 0.798 | 0.118 | 0.327 | +0.087 [+0.005, +0.175] (+0.087..+0.098) | +0.098 [+0.039, +0.164] (+0.098..+0.104) | +0.087 [+0.005, +0.175] (+0.087..+0.098) | +0.098 [+0.039, +0.164] (+0.098..+0.104) | -0.011 [-0.058, +0.043] (-0.011..-0.006) | ok |
| camera and radar degraded | snow_s3 | 0.646 | 0.716 | 0.689 | 0.104 | 0.308 | +0.069 [-0.018, +0.168] (+0.069..+0.079) | +0.042 [-0.023, +0.100] (+0.042..+0.049) | +0.069 [-0.018, +0.168] (+0.069..+0.079) | +0.042 [-0.023, +0.100] (+0.042..+0.049) | +0.027 [-0.032, +0.105] (+0.027..+0.030) | ok |
| camera and radar degraded | snow_s4 | 0.569 | 0.626 | 0.488 | 0.096 | 0.345 | +0.057 [-0.041, +0.167] (+0.057..+0.057) | -0.081 [-0.146, -0.020] (-0.081..-0.081) | +0.057 [-0.041, +0.167] (+0.057..+0.057) | -0.081 [-0.146, -0.020] (-0.081..-0.081) | +0.138 [+0.057, +0.227] (+0.138..+0.138) | ok |
| camera and radar degraded | smoke_s1 | 0.712 | 0.787 | 0.794 | 0.199 | 0.307 | +0.075 [-0.002, +0.161] (+0.075..+0.085) | +0.082 [+0.022, +0.143] (+0.082..+0.088) | +0.075 [-0.002, +0.161] (+0.075..+0.085) | +0.082 [+0.022, +0.143] (+0.082..+0.088) | -0.007 [-0.048, +0.042] (-0.007..-0.002) | ok |
| camera and radar degraded | smoke_s2 | 0.418 | 0.682 | 0.619 | 0.213 | 0.337 | +0.264 [+0.172, +0.357] (+0.261..+0.264) | +0.201 [+0.126, +0.262] (+0.198..+0.201) | +0.264 [+0.172, +0.358] (+0.261..+0.264) | +0.201 [+0.127, +0.273] (+0.198..+0.201) | +0.063 [+0.006, +0.134] (+0.063..+0.063) | ok |
| camera and radar degraded | smoke_s3 | 0.201 | 0.534 | 0.280 | 0.203 | 0.321 | +0.331 [+0.200, +0.388] (+0.316..+0.331) | -0.040 [-0.190, +0.086] (-0.049..-0.040) | +0.333 [+0.242, +0.420] (+0.324..+0.333) | +0.079 [+0.024, +0.123] (+0.075..+0.079) | +0.253 [+0.170, +0.346] (+0.249..+0.254) | ok |
| camera and radar degraded | smoke_s4 | 0.033 | 0.234 | 0.078 | 0.171 | 0.380 | +0.063 [-0.053, +0.166] (+0.053..+0.064) | -0.302 [-0.438, -0.174] (-0.311..-0.302) | +0.201 [+0.121, +0.294] (+0.197..+0.202) | +0.045 [+0.012, +0.092] (+0.045..+0.045) | +0.156 [+0.087, +0.233] (+0.152..+0.156) | neither |
| camera and radar degraded | mud_s1 | 0.719 | 0.824 | 0.789 | 0.203 | 0.366 | +0.104 [+0.021, +0.199] (+0.104..+0.109) | +0.070 [+0.014, +0.141] (+0.070..+0.070) | +0.104 [+0.021, +0.199] (+0.104..+0.109) | +0.070 [+0.014, +0.141] (+0.070..+0.070) | +0.035 [-0.029, +0.104] (+0.035..+0.038) | ok |
| camera and radar degraded | mud_s2 | 0.580 | 0.761 | 0.718 | 0.178 | 0.208 | +0.181 [+0.097, +0.278] (+0.177..+0.181) | +0.138 [+0.072, +0.213] (+0.138..+0.142) | +0.181 [+0.097, +0.278] (+0.177..+0.181) | +0.138 [+0.072, +0.213] (+0.138..+0.142) | +0.044 [-0.006, +0.098] (+0.035..+0.044) | ok |
| camera and radar degraded | mud_s3 | 0.284 | 0.106 | 0.354 | 0.005 | 0.001 | -0.178 [-0.279, -0.091] (-0.178..-0.176) | +0.070 [-0.005, +0.131] (+0.067..+0.070) | -0.178 [-0.279, -0.091] (-0.178..-0.176) | +0.070 [-0.005, +0.131] (+0.067..+0.070) | -0.249 [-0.357, -0.139] (-0.249..-0.243) | worse |
| camera and radar degraded | mud_s4 * | 0.026 | 0.027 | 0.031 | 0.020 | 0.000 | +0.001 [-0.033, +0.039] (+0.000..+0.001) | +0.004 [-0.010, +0.026] (+0.004..+0.004) | +0.001 [-0.033, +0.042] (+0.000..+0.001) | +0.004 [-0.010, +0.026] (+0.004..+0.004) | -0.004 [-0.037, +0.029] (-0.004..-0.004) | ok |
| one sensor absent | camera_absent | - | 0.015 | 0.000 | 0.201 | 0.311 | -0.186 [-0.319, -0.089] (-0.189..-0.186) | -0.311 [-0.441, -0.199] (-0.315..-0.311) | - | - | +0.015 [+0.007, +0.033] (+0.015..+0.015) | - |
| one sensor absent | radar_absent | 0.792 | 0.284 | 0.731 | - | - | - | - | -0.508 [-0.625, -0.391] (-0.508..-0.503) | -0.061 [-0.115, -0.014] (-0.061..-0.060) | -0.448 [-0.561, -0.321] (-0.448..-0.443) | - |

### central (prior 0.004, skill floor 0.054; 248 blocks)

| Regime | Row | AP C | AP C+R-GRT | AP C+R-CFAR | AP R-GRT | AP R-CFAR-5 | C+R-GRT - max(C, R-GRT) | C+R-CFAR - max(C, R-CFAR-5) | C+R-GRT - C | C+R-CFAR - C | C+R-GRT - C+R-CFAR | D3 row (max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | clean | 0.668 | 0.773 | 0.728 | 0.197 | 0.190 | +0.105 [+0.069, +0.138] (+0.104..+0.107) | +0.060 [+0.020, +0.098] (+0.060..+0.072) | +0.105 [+0.069, +0.138] (+0.104..+0.107) | +0.060 [+0.020, +0.098] (+0.060..+0.072) | +0.045 [+0.014, +0.076] (+0.036..+0.046) | ok |
| camera degraded, radar clean | night_s1 | 0.657 | 0.752 | 0.711 | 0.197 | 0.190 | +0.095 [+0.059, +0.132] (+0.095..+0.098) | +0.054 [+0.016, +0.095] (+0.054..+0.074) | +0.095 [+0.059, +0.132] (+0.095..+0.098) | +0.054 [+0.016, +0.095] (+0.054..+0.074) | +0.041 [+0.006, +0.076] (+0.022..+0.042) | ok |
| camera degraded, radar clean | night_s2 | 0.577 | 0.674 | 0.631 | 0.197 | 0.190 | +0.097 [+0.054, +0.144] (+0.096..+0.097) | +0.054 [+0.011, +0.101] (+0.053..+0.065) | +0.097 [+0.054, +0.144] (+0.096..+0.097) | +0.054 [+0.011, +0.101] (+0.053..+0.065) | +0.043 [+0.012, +0.074] (+0.030..+0.043) | ok |
| camera degraded, radar clean | night_s3 | 0.330 | 0.504 | 0.393 | 0.197 | 0.190 | +0.173 [+0.114, +0.227] (+0.170..+0.173) | +0.062 [+0.016, +0.105] (+0.061..+0.062) | +0.173 [+0.114, +0.227] (+0.170..+0.173) | +0.062 [+0.016, +0.105] (+0.061..+0.062) | +0.111 [+0.055, +0.167] (+0.110..+0.112) | ok |
| camera degraded, radar clean | night_s4 | 0.049 | 0.265 | 0.151 | 0.197 | 0.190 | +0.068 [+0.018, +0.118] (+0.066..+0.069) | -0.038 [-0.104, +0.019] (-0.038..-0.037) | +0.216 [+0.162, +0.272] (+0.214..+0.219) | +0.103 [+0.067, +0.134] (+0.101..+0.106) | +0.114 [+0.066, +0.170] (+0.113..+0.114) | ok |
| camera degraded, radar clean | rain_s1_rc | 0.634 | 0.716 | 0.680 | 0.197 | 0.190 | +0.082 [+0.043, +0.120] (+0.081..+0.084) | +0.045 [+0.010, +0.082] (+0.045..+0.051) | +0.082 [+0.043, +0.120] (+0.081..+0.084) | +0.045 [+0.010, +0.082] (+0.045..+0.051) | +0.036 [+0.007, +0.065] (+0.030..+0.038) | - |
| camera degraded, radar clean | rain_s2_rc | 0.517 | 0.621 | 0.585 | 0.197 | 0.190 | +0.104 [+0.070, +0.139] (+0.103..+0.104) | +0.068 [+0.030, +0.105] (+0.067..+0.071) | +0.104 [+0.070, +0.139] (+0.103..+0.104) | +0.068 [+0.030, +0.105] (+0.067..+0.071) | +0.036 [+0.001, +0.071] (+0.033..+0.036) | - |
| camera degraded, radar clean | rain_s3_rc | 0.450 | 0.572 | 0.520 | 0.197 | 0.190 | +0.121 [+0.081, +0.162] (+0.119..+0.124) | +0.070 [+0.030, +0.109] (+0.068..+0.071) | +0.121 [+0.081, +0.162] (+0.119..+0.124) | +0.070 [+0.030, +0.109] (+0.068..+0.071) | +0.052 [+0.017, +0.084] (+0.051..+0.053) | - |
| camera degraded, radar clean | rain_s4_rc | 0.257 | 0.453 | 0.373 | 0.197 | 0.190 | +0.196 [+0.146, +0.246] (+0.192..+0.199) | +0.116 [+0.075, +0.155] (+0.113..+0.118) | +0.196 [+0.148, +0.248] (+0.192..+0.199) | +0.116 [+0.076, +0.156] (+0.113..+0.118) | +0.080 [+0.045, +0.114] (+0.079..+0.081) | - |
| camera degraded, radar clean | snow_s1_rc | 0.577 | 0.629 | 0.603 | 0.197 | 0.190 | +0.052 [+0.016, +0.087] (+0.049..+0.052) | +0.026 [-0.010, +0.062] (+0.025..+0.028) | +0.052 [+0.016, +0.087] (+0.049..+0.052) | +0.026 [-0.010, +0.062] (+0.025..+0.028) | +0.025 [-0.005, +0.055] (+0.023..+0.025) | - |
| camera degraded, radar clean | snow_s2_rc | 0.521 | 0.579 | 0.507 | 0.197 | 0.190 | +0.058 [+0.019, +0.098] (+0.058..+0.060) | -0.014 [-0.052, +0.029] (-0.014..-0.012) | +0.058 [+0.019, +0.098] (+0.058..+0.060) | -0.014 [-0.052, +0.029] (-0.014..-0.012) | +0.072 [+0.031, +0.105] (+0.071..+0.073) | - |
| camera degraded, radar clean | snow_s3_rc | 0.422 | 0.538 | 0.412 | 0.197 | 0.190 | +0.116 [+0.070, +0.162] (+0.115..+0.118) | -0.009 [-0.058, +0.040] (-0.010..-0.009) | +0.116 [+0.070, +0.162] (+0.115..+0.118) | -0.009 [-0.058, +0.040] (-0.010..-0.009) | +0.125 [+0.078, +0.177] (+0.125..+0.128) | - |
| camera degraded, radar clean | snow_s4_rc | 0.273 | 0.438 | 0.278 | 0.197 | 0.190 | +0.164 [+0.116, +0.211] (+0.164..+0.168) | +0.005 [-0.035, +0.044] (+0.005..+0.005) | +0.164 [+0.116, +0.213] (+0.164..+0.168) | +0.005 [-0.034, +0.044] (+0.005..+0.005) | +0.160 [+0.110, +0.208] (+0.158..+0.163) | - |
| camera degraded, radar clean | smoke_s1_rc | 0.540 | 0.563 | 0.518 | 0.197 | 0.190 | +0.023 [-0.017, +0.061] (+0.023..+0.024) | -0.022 [-0.062, +0.019] (-0.025..-0.021) | +0.023 [-0.017, +0.061] (+0.023..+0.024) | -0.022 [-0.062, +0.019] (-0.025..-0.021) | +0.045 [+0.008, +0.079] (+0.044..+0.049) | - |
| camera degraded, radar clean | smoke_s2_rc | 0.286 | 0.432 | 0.291 | 0.197 | 0.190 | +0.147 [+0.098, +0.198] (+0.146..+0.147) | +0.005 [-0.038, +0.048] (+0.003..+0.005) | +0.147 [+0.098, +0.198] (+0.146..+0.147) | +0.005 [-0.038, +0.049] (+0.003..+0.005) | +0.141 [+0.087, +0.189] (+0.141..+0.144) | - |
| camera degraded, radar clean | smoke_s3_rc | 0.085 | 0.286 | 0.093 | 0.197 | 0.190 | +0.089 [+0.051, +0.124] (+0.087..+0.091) | -0.097 [-0.157, -0.041] (-0.098..-0.095) | +0.201 [+0.152, +0.251] (+0.201..+0.203) | +0.008 [-0.015, +0.031] (+0.008..+0.009) | +0.193 [+0.147, +0.239] (+0.192..+0.195) | - |
| camera degraded, radar clean | smoke_s4_rc | 0.021 | 0.177 | 0.030 | 0.197 | 0.190 | -0.020 [-0.066, +0.021] (-0.023..-0.018) | -0.159 [-0.215, -0.109] (-0.161..-0.156) | +0.156 [+0.118, +0.199] (+0.156..+0.157) | +0.009 [+0.000, +0.027] (+0.009..+0.010) | +0.146 [+0.109, +0.183] (+0.146..+0.147) | - |
| camera degraded, radar clean | mud_s1_rc | 0.596 | 0.730 | 0.667 | 0.197 | 0.190 | +0.134 [+0.097, +0.175] (+0.133..+0.134) | +0.071 [+0.033, +0.109] (+0.071..+0.081) | +0.134 [+0.097, +0.175] (+0.133..+0.134) | +0.071 [+0.033, +0.109] (+0.071..+0.081) | +0.063 [+0.031, +0.097] (+0.052..+0.063) | - |
| camera degraded, radar clean | mud_s2_rc | 0.458 | 0.611 | 0.569 | 0.197 | 0.190 | +0.153 [+0.105, +0.200] (+0.150..+0.157) | +0.111 [+0.063, +0.160] (+0.108..+0.118) | +0.153 [+0.105, +0.200] (+0.150..+0.157) | +0.111 [+0.063, +0.160] (+0.108..+0.118) | +0.042 [+0.009, +0.070] (+0.038..+0.042) | - |
| camera degraded, radar clean | mud_s3_rc | 0.259 | 0.403 | 0.347 | 0.197 | 0.190 | +0.144 [+0.107, +0.178] (+0.143..+0.144) | +0.088 [+0.057, +0.122] (+0.088..+0.092) | +0.144 [+0.108, +0.179] (+0.143..+0.144) | +0.088 [+0.058, +0.122] (+0.088..+0.092) | +0.056 [+0.019, +0.089] (+0.052..+0.056) | - |
| camera degraded, radar clean | mud_s4_rc | 0.033 | 0.182 | 0.071 | 0.197 | 0.190 | -0.015 [-0.062, +0.030] (-0.017..-0.012) | -0.118 [-0.170, -0.075] (-0.118..-0.116) | +0.150 [+0.111, +0.192] (+0.150..+0.150) | +0.039 [+0.020, +0.057] (+0.038..+0.040) | +0.111 [+0.080, +0.148] (+0.110..+0.111) | - |
| camera and radar degraded | rain_s1 | 0.634 | 0.669 | 0.679 | 0.102 | 0.161 | +0.035 [-0.006, +0.078] (+0.033..+0.040) | +0.044 [+0.007, +0.083] (+0.044..+0.052) | +0.035 [-0.006, +0.078] (+0.033..+0.040) | +0.044 [+0.007, +0.083] (+0.044..+0.052) | -0.010 [-0.039, +0.022] (-0.018..-0.005) | ok |
| camera and radar degraded | rain_s2 | 0.517 | 0.524 | 0.597 | 0.050 | 0.124 | +0.007 [-0.028, +0.042] (+0.007..+0.008) | +0.080 [+0.040, +0.119] (+0.079..+0.084) | +0.007 [-0.028, +0.042] (+0.007..+0.008) | +0.080 [+0.040, +0.119] (+0.079..+0.084) | -0.073 [-0.110, -0.035] (-0.076..-0.072) | ok |
| camera and radar degraded | rain_s3 | 0.450 | 0.441 | 0.519 | 0.027 | 0.103 | -0.009 [-0.051, +0.031] (-0.010..-0.007) | +0.068 [+0.030, +0.107] (+0.068..+0.070) | -0.009 [-0.051, +0.031] (-0.010..-0.007) | +0.068 [+0.030, +0.107] (+0.068..+0.070) | -0.078 [-0.113, -0.041] (-0.078..-0.077) | neither |
| camera and radar degraded | rain_s4 | 0.257 | 0.258 | 0.365 | 0.013 | 0.084 | +0.000 [-0.055, +0.059] (-0.002..+0.001) | +0.107 [+0.067, +0.149] (+0.104..+0.110) | +0.000 [-0.055, +0.059] (-0.002..+0.001) | +0.107 [+0.067, +0.149] (+0.104..+0.110) | -0.107 [-0.153, -0.059] (-0.109..-0.106) | neither |
| camera and radar degraded | snow_s1 | 0.577 | 0.621 | 0.597 | 0.183 | 0.182 | +0.044 [+0.007, +0.079] (+0.042..+0.044) | +0.020 [-0.018, +0.057] (+0.019..+0.022) | +0.044 [+0.007, +0.079] (+0.042..+0.044) | +0.020 [-0.018, +0.057] (+0.019..+0.022) | +0.024 [-0.009, +0.054] (+0.022..+0.024) | ok |
| camera and radar degraded | snow_s2 | 0.521 | 0.559 | 0.511 | 0.161 | 0.174 | +0.038 [-0.002, +0.077] (+0.038..+0.040) | -0.010 [-0.048, +0.031] (-0.010..-0.009) | +0.038 [-0.002, +0.077] (+0.038..+0.040) | -0.010 [-0.048, +0.031] (-0.010..-0.009) | +0.048 [+0.007, +0.082] (+0.047..+0.050) | ok |
| camera and radar degraded | snow_s3 | 0.422 | 0.519 | 0.408 | 0.137 | 0.190 | +0.097 [+0.050, +0.140] (+0.096..+0.100) | -0.014 [-0.063, +0.036] (-0.014..-0.014) | +0.097 [+0.050, +0.140] (+0.096..+0.100) | -0.014 [-0.063, +0.036] (-0.014..-0.014) | +0.111 [+0.062, +0.158] (+0.110..+0.114) | ok |
| camera and radar degraded | snow_s4 | 0.273 | 0.395 | 0.275 | 0.137 | 0.172 | +0.122 [+0.074, +0.170] (+0.120..+0.124) | +0.002 [-0.037, +0.041] (+0.002..+0.003) | +0.122 [+0.074, +0.170] (+0.120..+0.124) | +0.002 [-0.037, +0.041] (+0.002..+0.003) | +0.119 [+0.071, +0.167] (+0.117..+0.122) | ok |
| camera and radar degraded | smoke_s1 | 0.540 | 0.561 | 0.515 | 0.192 | 0.192 | +0.021 [-0.018, +0.058] (+0.021..+0.021) | -0.026 [-0.065, +0.016] (-0.028..-0.024) | +0.021 [-0.018, +0.058] (+0.021..+0.021) | -0.026 [-0.065, +0.016] (-0.028..-0.024) | +0.046 [+0.010, +0.080] (+0.045..+0.050) | ok |
| camera and radar degraded | smoke_s2 | 0.286 | 0.427 | 0.291 | 0.205 | 0.184 | +0.141 [+0.094, +0.188] (+0.140..+0.142) | +0.005 [-0.039, +0.050] (+0.003..+0.006) | +0.141 [+0.094, +0.189] (+0.140..+0.142) | +0.005 [-0.039, +0.050] (+0.003..+0.006) | +0.136 [+0.081, +0.183] (+0.134..+0.138) | ok |
| camera and radar degraded | smoke_s3 | 0.085 | 0.284 | 0.092 | 0.196 | 0.201 | +0.087 [+0.048, +0.119] (+0.085..+0.089) | -0.109 [-0.173, -0.057] (-0.110..-0.108) | +0.199 [+0.149, +0.250] (+0.199..+0.200) | +0.007 [-0.016, +0.029] (+0.007..+0.007) | +0.192 [+0.147, +0.240] (+0.192..+0.194) | ok |
| camera and radar degraded | smoke_s4 | 0.021 | 0.170 | 0.028 | 0.194 | 0.181 | -0.024 [-0.075, +0.020] (-0.027..-0.021) | -0.153 [-0.209, -0.104] (-0.155..-0.149) | +0.149 [+0.111, +0.196] (+0.149..+0.151) | +0.007 [-0.001, +0.025] (+0.007..+0.009) | +0.142 [+0.103, +0.182] (+0.142..+0.143) | neither |
| camera and radar degraded | mud_s1 | 0.596 | 0.715 | 0.662 | 0.196 | 0.198 | +0.119 [+0.080, +0.164] (+0.118..+0.119) | +0.066 [+0.028, +0.106] (+0.066..+0.075) | +0.119 [+0.080, +0.164] (+0.118..+0.119) | +0.066 [+0.028, +0.106] (+0.066..+0.075) | +0.053 [+0.021, +0.091] (+0.042..+0.053) | ok |
| camera and radar degraded | mud_s2 | 0.458 | 0.466 | 0.542 | 0.117 | 0.065 | +0.007 [-0.041, +0.054] (+0.007..+0.010) | +0.084 [+0.037, +0.129] (+0.080..+0.091) | +0.007 [-0.041, +0.054] (+0.007..+0.010) | +0.084 [+0.037, +0.129] (+0.080..+0.091) | -0.076 [-0.118, -0.033] (-0.081..-0.073) | ok |
| camera and radar degraded | mud_s3 | 0.259 | 0.067 | 0.200 | 0.003 | 0.002 | -0.192 [-0.244, -0.139] (-0.194..-0.189) | -0.059 [-0.096, -0.021] (-0.059..-0.057) | -0.192 [-0.244, -0.139] (-0.194..-0.189) | -0.059 [-0.096, -0.021] (-0.059..-0.057) | -0.133 [-0.174, -0.095] (-0.137..-0.131) | worse |
| camera and radar degraded | mud_s4 * | 0.033 | 0.008 | 0.022 | 0.020 | 0.000 | -0.025 [-0.041, -0.012] (-0.026..-0.025) | -0.010 [-0.024, +0.001] (-0.011..-0.010) | -0.025 [-0.041, -0.012] (-0.026..-0.025) | -0.010 [-0.024, +0.001] (-0.011..-0.010) | -0.015 [-0.034, +0.001] (-0.015..-0.015) | ok |
| one sensor absent | camera_absent | - | 0.001 | 0.000 | 0.197 | 0.190 | -0.196 [-0.258, -0.142] (-0.200..-0.193) | -0.190 [-0.248, -0.140] (-0.192..-0.187) | - | - | +0.001 [+0.001, +0.002] (+0.001..+0.001) | - |
| one sensor absent | radar_absent | 0.668 | 0.271 | 0.535 | - | - | - | - | -0.397 [-0.458, -0.329] (-0.400..-0.388) | -0.133 [-0.172, -0.092] (-0.135..-0.131) | -0.264 [-0.317, -0.205] (-0.265..-0.256) | - |

### ptbreeze (prior 0.013, skill floor 0.063; 346 blocks)

| Regime | Row | AP C | AP C+R-GRT | AP C+R-CFAR | AP R-GRT | AP R-CFAR-5 | C+R-GRT - max(C, R-GRT) | C+R-CFAR - max(C, R-CFAR-5) | C+R-GRT - C | C+R-CFAR - C | C+R-GRT - C+R-CFAR | D3 row (max) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | clean | 0.721 | 0.863 | 0.866 | 0.151 | 0.006 | +0.142 [+0.108, +0.177] (+0.142..+0.143) | +0.146 [+0.112, +0.177] (+0.145..+0.147) | +0.142 [+0.108, +0.177] (+0.142..+0.143) | +0.146 [+0.112, +0.177] (+0.145..+0.147) | -0.004 [-0.030, +0.031] (-0.004..-0.002) | ok |
| camera degraded, radar clean | night_s1 | 0.727 | 0.858 | 0.853 | 0.151 | 0.006 | +0.130 [+0.093, +0.167] (+0.130..+0.135) | +0.125 [+0.088, +0.159] (+0.125..+0.127) | +0.130 [+0.093, +0.167] (+0.130..+0.135) | +0.125 [+0.088, +0.159] (+0.125..+0.127) | +0.005 [-0.026, +0.041] (+0.005..+0.008) | ok |
| camera degraded, radar clean | night_s2 | 0.672 | 0.835 | 0.812 | 0.151 | 0.006 | +0.163 [+0.115, +0.217] (+0.163..+0.164) | +0.140 [+0.097, +0.179] (+0.139..+0.142) | +0.163 [+0.115, +0.217] (+0.163..+0.164) | +0.140 [+0.097, +0.179] (+0.139..+0.142) | +0.023 [-0.014, +0.068] (+0.022..+0.024) | ok |
| camera degraded, radar clean | night_s3 | 0.374 | 0.738 | 0.635 | 0.151 | 0.006 | +0.364 [+0.294, +0.439] (+0.354..+0.366) | +0.261 [+0.200, +0.314] (+0.250..+0.262) | +0.364 [+0.294, +0.439] (+0.354..+0.366) | +0.261 [+0.200, +0.314] (+0.250..+0.262) | +0.104 [+0.061, +0.156] (+0.104..+0.104) | ok |
| camera degraded, radar clean | night_s4 | 0.082 | 0.519 | 0.313 | 0.151 | 0.006 | +0.368 [+0.302, +0.430] (+0.368..+0.368) | +0.231 [+0.179, +0.274] (+0.227..+0.232) | +0.436 [+0.352, +0.514] (+0.436..+0.437) | +0.231 [+0.179, +0.274] (+0.227..+0.232) | +0.205 [+0.138, +0.273] (+0.205..+0.209) | ok |
| camera degraded, radar clean | rain_s1_rc | 0.704 | 0.854 | 0.853 | 0.151 | 0.006 | +0.150 [+0.121, +0.185] (+0.150..+0.152) | +0.150 [+0.124, +0.180] (+0.149..+0.151) | +0.150 [+0.121, +0.185] (+0.150..+0.152) | +0.150 [+0.124, +0.180] (+0.149..+0.151) | +0.001 [-0.025, +0.033] (+0.001..+0.002) | - |
| camera degraded, radar clean | rain_s2_rc | 0.602 | 0.760 | 0.766 | 0.151 | 0.006 | +0.158 [+0.116, +0.204] (+0.154..+0.159) | +0.163 [+0.127, +0.196] (+0.161..+0.164) | +0.158 [+0.116, +0.204] (+0.154..+0.159) | +0.163 [+0.127, +0.196] (+0.161..+0.164) | -0.005 [-0.037, +0.035] (-0.007..-0.005) | - |
| camera degraded, radar clean | rain_s3_rc | 0.496 | 0.687 | 0.690 | 0.151 | 0.006 | +0.191 [+0.145, +0.245] (+0.188..+0.193) | +0.194 [+0.147, +0.242] (+0.189..+0.195) | +0.191 [+0.145, +0.245] (+0.188..+0.193) | +0.194 [+0.147, +0.242] (+0.189..+0.195) | -0.003 [-0.036, +0.040] (-0.003..-0.001) | - |
| camera degraded, radar clean | rain_s4_rc | 0.248 | 0.517 | 0.465 | 0.151 | 0.006 | +0.269 [+0.220, +0.323] (+0.266..+0.270) | +0.217 [+0.169, +0.258] (+0.217..+0.220) | +0.269 [+0.220, +0.323] (+0.266..+0.270) | +0.217 [+0.169, +0.258] (+0.217..+0.220) | +0.052 [+0.008, +0.106] (+0.046..+0.053) | - |
| camera degraded, radar clean | snow_s1_rc | 0.649 | 0.774 | 0.804 | 0.151 | 0.006 | +0.125 [+0.082, +0.167] (+0.122..+0.126) | +0.155 [+0.116, +0.192] (+0.154..+0.156) | +0.125 [+0.082, +0.167] (+0.122..+0.126) | +0.155 [+0.116, +0.192] (+0.154..+0.156) | -0.030 [-0.059, +0.001] (-0.032..-0.029) | - |
| camera degraded, radar clean | snow_s2_rc | 0.549 | 0.704 | 0.735 | 0.151 | 0.006 | +0.155 [+0.109, +0.200] (+0.152..+0.156) | +0.185 [+0.143, +0.229] (+0.185..+0.187) | +0.155 [+0.109, +0.200] (+0.152..+0.156) | +0.185 [+0.143, +0.229] (+0.185..+0.187) | -0.030 [-0.064, +0.008] (-0.033..-0.029) | - |
| camera degraded, radar clean | snow_s3_rc | 0.457 | 0.578 | 0.655 | 0.151 | 0.006 | +0.120 [+0.073, +0.168] (+0.119..+0.121) | +0.198 [+0.150, +0.240] (+0.198..+0.200) | +0.120 [+0.073, +0.168] (+0.119..+0.121) | +0.198 [+0.150, +0.240] (+0.198..+0.200) | -0.078 [-0.125, -0.030] (-0.081..-0.077) | - |
| camera degraded, radar clean | snow_s4_rc | 0.279 | 0.459 | 0.483 | 0.151 | 0.006 | +0.179 [+0.125, +0.243] (+0.179..+0.182) | +0.203 [+0.153, +0.248] (+0.203..+0.206) | +0.179 [+0.125, +0.243] (+0.179..+0.182) | +0.203 [+0.153, +0.248] (+0.203..+0.206) | -0.024 [-0.084, +0.051] (-0.024..-0.022) | - |
| camera degraded, radar clean | smoke_s1_rc | 0.534 | 0.694 | 0.705 | 0.151 | 0.006 | +0.160 [+0.102, +0.222] (+0.156..+0.161) | +0.171 [+0.123, +0.220] (+0.169..+0.172) | +0.160 [+0.102, +0.222] (+0.156..+0.161) | +0.171 [+0.123, +0.220] (+0.169..+0.172) | -0.011 [-0.048, +0.035] (-0.013..-0.010) | - |
| camera degraded, radar clean | smoke_s2_rc | 0.171 | 0.482 | 0.383 | 0.151 | 0.006 | +0.311 [+0.236, +0.370] (+0.311..+0.314) | +0.212 [+0.148, +0.264] (+0.212..+0.214) | +0.311 [+0.238, +0.379] (+0.311..+0.314) | +0.212 [+0.148, +0.264] (+0.212..+0.214) | +0.099 [+0.019, +0.192] (+0.099..+0.101) | - |
| camera degraded, radar clean | smoke_s3_rc | 0.060 | 0.244 | 0.132 | 0.151 | 0.006 | +0.093 [+0.027, +0.155] (+0.093..+0.101) | +0.072 [+0.033, +0.108] (+0.072..+0.077) | +0.184 [+0.130, +0.239] (+0.184..+0.195) | +0.072 [+0.033, +0.108] (+0.072..+0.077) | +0.112 [+0.052, +0.180] (+0.112..+0.118) | - |
| camera degraded, radar clean | smoke_s4_rc | 0.020 | 0.128 | 0.072 | 0.151 | 0.006 | -0.023 [-0.079, +0.037] (-0.024..-0.014) | +0.052 [+0.025, +0.089] (+0.052..+0.056) | +0.108 [+0.066, +0.153] (+0.108..+0.123) | +0.052 [+0.027, +0.089] (+0.052..+0.056) | +0.056 [+0.016, +0.093] (+0.056..+0.067) | - |
| camera degraded, radar clean | mud_s1_rc | 0.625 | 0.778 | 0.765 | 0.151 | 0.006 | +0.153 [+0.115, +0.194] (+0.153..+0.155) | +0.141 [+0.107, +0.171] (+0.140..+0.142) | +0.153 [+0.115, +0.194] (+0.153..+0.155) | +0.141 [+0.107, +0.171] (+0.140..+0.142) | +0.013 [-0.017, +0.048] (+0.013..+0.014) | - |
| camera degraded, radar clean | mud_s2_rc | 0.450 | 0.664 | 0.637 | 0.151 | 0.006 | +0.213 [+0.165, +0.266] (+0.205..+0.214) | +0.187 [+0.141, +0.230] (+0.181..+0.187) | +0.213 [+0.165, +0.266] (+0.205..+0.214) | +0.187 [+0.141, +0.230] (+0.181..+0.187) | +0.027 [-0.010, +0.067] (+0.024..+0.027) | - |
| camera degraded, radar clean | mud_s3_rc | 0.241 | 0.436 | 0.430 | 0.151 | 0.006 | +0.195 [+0.145, +0.249] (+0.195..+0.204) | +0.189 [+0.139, +0.238] (+0.189..+0.198) | +0.195 [+0.145, +0.249] (+0.195..+0.204) | +0.189 [+0.139, +0.238] (+0.189..+0.198) | +0.006 [-0.034, +0.050] (+0.006..+0.008) | - |
| camera degraded, radar clean | mud_s4_rc | 0.028 | 0.159 | 0.105 | 0.151 | 0.006 | +0.008 [-0.053, +0.073] (+0.007..+0.009) | +0.077 [+0.039, +0.132] (+0.077..+0.085) | +0.131 [+0.082, +0.185] (+0.131..+0.137) | +0.077 [+0.039, +0.132] (+0.077..+0.085) | +0.055 [+0.014, +0.088] (+0.052..+0.055) | - |
| camera and radar degraded | rain_s1 | 0.704 | 0.769 | 0.848 | 0.063 | 0.007 | +0.066 [+0.024, +0.110] (+0.065..+0.069) | +0.144 [+0.118, +0.172] (+0.144..+0.145) | +0.066 [+0.024, +0.110] (+0.065..+0.069) | +0.144 [+0.118, +0.172] (+0.144..+0.145) | -0.078 [-0.125, -0.032] (-0.078..-0.076) | ok |
| camera and radar degraded | rain_s2 | 0.602 | 0.579 | 0.761 | 0.030 | 0.006 | -0.023 [-0.081, +0.037] (-0.024..-0.021) | +0.159 [+0.124, +0.192] (+0.157..+0.160) | -0.023 [-0.081, +0.037] (-0.024..-0.021) | +0.159 [+0.124, +0.192] (+0.157..+0.160) | -0.182 [-0.241, -0.124] (-0.182..-0.180) | neither |
| camera and radar degraded | rain_s3 | 0.496 | 0.439 | 0.692 | 0.018 | 0.007 | -0.057 [-0.122, +0.012] (-0.057..-0.054) | +0.196 [+0.151, +0.246] (+0.191..+0.197) | -0.057 [-0.122, +0.012] (-0.057..-0.054) | +0.196 [+0.151, +0.246] (+0.191..+0.197) | -0.253 [-0.310, -0.194] (-0.253..-0.246) | neither |
| camera and radar degraded | rain_s4 | 0.248 | 0.177 | 0.473 | 0.003 | 0.006 | -0.071 [-0.122, -0.014] (-0.073..-0.070) | +0.224 [+0.178, +0.262] (+0.224..+0.229) | -0.071 [-0.122, -0.014] (-0.073..-0.070) | +0.224 [+0.178, +0.262] (+0.224..+0.229) | -0.295 [-0.347, -0.225] (-0.303..-0.295) | neither |
| camera and radar degraded | snow_s1 | 0.649 | 0.739 | 0.807 | 0.118 | 0.006 | +0.090 [+0.042, +0.135] (+0.087..+0.093) | +0.158 [+0.118, +0.193] (+0.155..+0.159) | +0.090 [+0.042, +0.135] (+0.087..+0.093) | +0.158 [+0.118, +0.193] (+0.155..+0.159) | -0.068 [-0.107, -0.028] (-0.068..-0.066) | ok |
| camera and radar degraded | snow_s2 | 0.549 | 0.651 | 0.730 | 0.104 | 0.007 | +0.102 [+0.051, +0.155] (+0.101..+0.103) | +0.181 [+0.140, +0.223] (+0.179..+0.182) | +0.102 [+0.051, +0.155] (+0.101..+0.103) | +0.181 [+0.140, +0.223] (+0.179..+0.182) | -0.079 [-0.121, -0.033] (-0.079..-0.078) | ok |
| camera and radar degraded | snow_s3 | 0.457 | 0.506 | 0.661 | 0.099 | 0.006 | +0.049 [-0.011, +0.110] (+0.049..+0.053) | +0.203 [+0.154, +0.247] (+0.203..+0.203) | +0.049 [-0.011, +0.110] (+0.049..+0.053) | +0.203 [+0.154, +0.247] (+0.203..+0.203) | -0.154 [-0.207, -0.097] (-0.154..-0.150) | ok |
| camera and radar degraded | snow_s4 | 0.279 | 0.368 | 0.487 | 0.088 | 0.006 | +0.089 [+0.026, +0.162] (+0.089..+0.099) | +0.208 [+0.157, +0.254] (+0.208..+0.211) | +0.089 [+0.026, +0.162] (+0.089..+0.099) | +0.208 [+0.157, +0.254] (+0.208..+0.211) | -0.119 [-0.191, -0.033] (-0.119..-0.112) | ok |
| camera and radar degraded | smoke_s1 | 0.534 | 0.691 | 0.707 | 0.153 | 0.006 | +0.157 [+0.099, +0.222] (+0.154..+0.158) | +0.173 [+0.124, +0.225] (+0.172..+0.175) | +0.157 [+0.099, +0.222] (+0.154..+0.158) | +0.173 [+0.124, +0.225] (+0.172..+0.175) | -0.017 [-0.056, +0.033] (-0.019..-0.015) | ok |
| camera and radar degraded | smoke_s2 | 0.171 | 0.486 | 0.381 | 0.140 | 0.005 | +0.315 [+0.243, +0.375] (+0.315..+0.318) | +0.210 [+0.146, +0.263] (+0.210..+0.211) | +0.315 [+0.243, +0.383] (+0.315..+0.318) | +0.210 [+0.146, +0.263] (+0.210..+0.211) | +0.105 [+0.023, +0.199] (+0.105..+0.107) | ok |
| camera and radar degraded | smoke_s3 | 0.060 | 0.253 | 0.135 | 0.139 | 0.006 | +0.114 [+0.046, +0.174] (+0.114..+0.123) | +0.074 [+0.036, +0.109] (+0.074..+0.078) | +0.193 [+0.139, +0.247] (+0.193..+0.204) | +0.074 [+0.036, +0.109] (+0.074..+0.078) | +0.118 [+0.056, +0.190] (+0.118..+0.126) | ok |
| camera and radar degraded | smoke_s4 | 0.020 | 0.141 | 0.071 | 0.135 | 0.006 | +0.006 [-0.058, +0.069] (+0.006..+0.018) | +0.051 [+0.024, +0.088] (+0.051..+0.057) | +0.121 [+0.079, +0.167] (+0.121..+0.138) | +0.051 [+0.026, +0.088] (+0.051..+0.057) | +0.070 [+0.030, +0.106] (+0.070..+0.081) | neither |
| camera and radar degraded | mud_s1 | 0.625 | 0.750 | 0.766 | 0.152 | 0.006 | +0.125 [+0.082, +0.175] (+0.125..+0.127) | +0.141 [+0.109, +0.172] (+0.141..+0.142) | +0.125 [+0.082, +0.175] (+0.125..+0.127) | +0.141 [+0.109, +0.172] (+0.141..+0.142) | -0.016 [-0.055, +0.027] (-0.016..-0.014) | ok |
| camera and radar degraded | mud_s2 | 0.450 | 0.466 | 0.616 | 0.056 | 0.005 | +0.016 [-0.047, +0.088] (+0.016..+0.018) | +0.166 [+0.122, +0.207] (+0.160..+0.166) | +0.016 [-0.047, +0.088] (+0.016..+0.018) | +0.166 [+0.122, +0.207] (+0.160..+0.166) | -0.150 [-0.209, -0.077] (-0.150..-0.142) | ok |
| camera and radar degraded | mud_s3 | 0.241 | 0.071 | 0.211 | 0.001 | 0.002 | -0.169 [-0.225, -0.118] (-0.170..-0.165) | -0.030 [-0.064, +0.008] (-0.031..-0.022) | -0.169 [-0.225, -0.118] (-0.170..-0.165) | -0.030 [-0.064, +0.008] (-0.031..-0.022) | -0.140 [-0.195, -0.088] (-0.143..-0.139) | worse |
| camera and radar degraded | mud_s4 * | 0.028 | 0.011 | 0.015 | 0.010 | 0.000 | -0.017 [-0.039, -0.004] (-0.017..-0.015) | -0.013 [-0.026, -0.001] (-0.013..-0.012) | -0.017 [-0.039, -0.004] (-0.017..-0.015) | -0.013 [-0.026, -0.001] (-0.013..-0.012) | -0.004 [-0.025, +0.009] (-0.004..-0.003) | ok |
| one sensor absent | camera_absent | - | 0.011 | 0.000 | 0.151 | 0.006 | -0.140 [-0.190, -0.096] (-0.143..-0.140) | -0.006 [-0.010, -0.004] (-0.006..-0.006) | - | - | +0.011 [+0.007, +0.017] (+0.011..+0.011) | - |
| one sensor absent | radar_absent | 0.721 | 0.347 | 0.561 | - | - | - | - | -0.374 [-0.438, -0.302] (-0.374..-0.362) | -0.160 [-0.218, -0.100] (-0.162..-0.158) | -0.214 [-0.280, -0.152] (-0.214..-0.204) | - |

On the absent rows the max column is against the sensor that is present (camera_absent: the radar-only head on clean; radar_absent: C on clean, in the minus-C column). C on `_rc` rows is C on the full row; the radar-only heads on `_rc` rows are their clean row. `*`: every column below the skill floor.
