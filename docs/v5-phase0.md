# Protocol v5 Phase 0 (Eng): code, caches, GRT-5 acceptance, gate prior, power step

Branch `eng/v5-phase0`. Design: `docs/designs/v5-detection-first.md` (sections 3.1, 3.3, 4.6, 5.1, 10, 12) and `configs/v5_detection.yaml`. Approved by Po-Lin on 2026-11-12: Phase 0, 10.7 GPU-h (ESTIMATE), ledger line `v5`, stop 13. Final folds (edgewood, shadyside.west) were not read; no Tartan / AOP data; `GRT/nrdk` untouched. Track A's `sbev.common.code_hashes()` fingerprint is `c37e0a77cc5f` before and after (pinned by `tests/test_v5.py`).

## What was added (new files only, plus three one-line registrations)

| File | What |
|---|---|
| `configs/degradation_v5.yaml` | full copy of `configs/degradation.yaml` with exactly five keys set to `[0, 0, 0, 0]`: radar rain `cover_two_way_db`, `phase_error_deg`, snow `cover_two_way_db`, `phase_error_deg`, mud `phase_error_deg` (section 5.1). `tests/test_degradation_v5.py` asserts the diff is those five keys and that `augment/radar_degrade.py` reads it only through `IQ1M_DEGRADATION_CONFIG` |
| `sbev/common_v5.py` | v5 column dict `COLUMNS_V5` (not `sbev.common.COLUMNS`), `V5_ROOT` / `sb_root_v5()` (`$IQ1M_DATA/scoreboard_v5`, refuses a v4 or v3 store), `code_hashes_v5()` (v5 files + every unchanged v4 file they depend on, a superset of `code_hashes()`; the planned `model_v5.py` / `released_init_v5.py` hash as `absent` until written), read-only links into `scoreboard_v4/cache` (rebuilt radar rows never linked), `writable()` (refuses a path that resolves into `scoreboard_v4`), cache stamps and `check` |
| `sbev/targets_v5.py` | VoxelNeXt targets (masks, centre Gaussian VRU 0.4 / vehicle 1.2 m, offsets as official Simple-BEV) on the 224 x 384 Cartesian grid; the Phase 0 gap |
| `sbev/det_decode.py` | centre-peak decode (3 x 3 max-pool, plateau = first cell row-major, floor 0.01, top 60), score = centre x mask, class = larger mask, `x = Z`, `y = -X`, the scorer's NMS, det.npz store |
| `sbev/grt5.py` | GRT at 20 Hz (fp32 logit library) and GRT-5 (bilinear inverse polar warp, mean / max of logits, Track A uint8 prob), acceptance test |
| `sbev/gate_v5.py` | v5 validation rows (det-v1 labelled validation shard rows), no-sensor prior on them, the recipe-gate rule, NMS choice on validation, power step |
| `scripts/run_v5_phase0.sh` | Phase 0 driver (links, grt, cfar, ra, check, vxn, grt5); GPU stages booked on `v5`, stop 15 (Po-Lin raised it from 13 on 2026-11-12) |
| `scripts/run_v5_s5.sh` | the CPU stages main moved to server5 on 2026-11-12 (rule 15): CFAR / RA tails that walk the rebuild backwards and stop 3 items before the server3 chain, and the fifth_train combine |
| `sbev/budget.py` | `v5` added to `OWN_LINES` (test updated) |
| `tests/test_v5.py`, `tests/test_degradation_v5.py` | synthetic tests (frame mapping on a synthetic peak, plateau ties, targets round trip, warp identity and motion, gate rule, link plan, stamps) |

## Results

Numbers are copied from the files named; files are under `$IQ1M_DATA/scoreboard_v5` (`data_s4`). Labels are PROVISIONAL (`provisional:ignore`) until det-gt-v1-dev is frozen.

### GPU-h (ledger line `v5`, wall time x 1 GPU, failed stages included): 11.01 booked against the 10.7 ESTIMATE

| Job | Estimate | Booked | Note |
|---|---|---|---|
| GRT maps of the rebuilt rain / snow / mud rows (48 trace-levels, GPUs 0-1) | 2.7 | 3.54 | the host ran at load ~90 during it |
| VoxelNeXt target gap (39 traces, 18,914 rows, GPUs 0-1 only) | 3 | 3.27 | includes two failed starts (`cmu.east` sparse frame; a guard that refused `cmu.west`, fixed) |
| GRT 20 Hz logit library + GRT-5 (fifth_val, fifth_test with 16 weather variants, fifth_train) | 5 | 4.19 | val 0.16, test 1.45, train 2.56, dry run 0.02 |
| Total | 10.7 | 11.01 | stop 15 |

### Caches

| Cache | Size | State |
|---|---|---|
| `cache/radar_bev/{rain,snow,mud}_s1-4` (GRT, rebuilt under degradation_v5) | 134 GB | 48 / 48 |
| `cache/cfar_meta/{rain,snow,mud}_s1-4` (CFAR, 5 sweeps) | 3.3 GB | 48 / 48, done 17:42 on 11/12 (server3 forward items 0-33, server5 backward items 34-47) |
| `cache/ra/{rain,snow,mud}_s1-4` | 3.8 GB | 48 / 48, done 17:43 on 11/12 (server5 and server3) |
| `cache/grt20/{fifth_val,fifth_test,fifth_train}` (fp32 per-frame logits) | 5.5 / 227 / 214 GB | complete |
| `cache/grt5/...` (GRT-5 prob mean / max, nframes, curves) | 45 GB | complete |
| `$IQ1M_DATA/cache/det/voxelnext_v5_gap` | 0.13 GB | 39 / 39 traces, no NMS "Error!", 13 frames too sparse for the top-K decode |

Smoke rows stay linked from v4 (`plan.json`, 36 links).

Cache check (`IQ1M_DATA=data_s4 bash scripts/run_v5_phase0.sh check`, 17:44 on 11/12): PASS, "all 144 rebuilt caches finished and stamped" (GRT, CFAR and RA x 48 trace-levels, each with `rows.npy` and `v5_degradation.json`).

Median CFAR detections per radar frame (`offs.npy`; clean is v4's cache, unchanged in v5):

| Trace | clean | rain s1-s4 | snow s1-s4 | mud s1-s4 |
|---|---|---|---|---|
| outdoor/fifth | 405 | 272 / 199 / 165 / 115 | 379 / 366 / 353 / 336 | 348 / 147 / 5 / 0 |
| outdoor/shadyside.central | 528 | 386 / 306 / 267 / 206 | 505 / 491 / 476 / 456 | 463 / 216 / 19 / 0 |
| bike/ptbreeze.back | 335 | 214 / 161 / 136 / 98 | 298 / 285 / 273 / 259 | 273 / 94 / 2 / 0 |
| bike/ptbreeze.out | 330 | 221 / 164 / 138 / 96 | 304 / 292 / 280 / 265 | 277 / 88 / 2 / 0 |

Counts fall with severity in every condition. mud s3 / s4 leave almost no detections, as in v4 (v4 fifth: mud_s3 5, mud_s4 0): v5 zeroes only mud's phase error, so its two-way cover loss (wet mud) still buries the targets below the CFAR threshold. That is the configured attenuation, not a cache fault. rain_s4 rises from 86 (v4) to 115 on fifth because v5 drops rain's cover loss (section 5.1).

### VoxelNeXt target coverage (`phase0/vxn_gap_after.json`)
Before the gap run: fifth 18,910 / 44,793 rows without targets, central 18,896 / 44,421, ptbreeze 18,907 / 43,215. After: 13 rows per fold (the union is 13 rows on 4 traces), all LiDAR frames too sparse for VoxelNeXt's top-K decode, which get no targets (occupancy loss only) rather than empty ones. GT rows that repeat the previous row's LiDAR scan (same timestamp) take that scan's boxes. Max same-class twin share 0.010 (NMS working).

### GRT-5 acceptance (section 3.3, `phase0/grt5_acceptance.json`): PASS
Explore's radar-only Chamfer for the mean rule on fifth (5 frames at 20 Hz) is 0.508 m; tolerance 0.002 m. Rows match Explore's (val 1,113, test 2,727).

| Rule | val-chosen cd_min | val Chamfer (m) | test Chamfer (m) |
|---|---|---|---|
| GRT-5 mean (v5, bilinear warp) | -4 | 0.573 | **0.509** (+0.0012 vs 0.508) |
| Explore's method on our library (uint8, nearest warp) | -4 | 0.571 | 0.508 (-0.0003) |
| GRT-5 max | -3 | 0.578 | 0.539 |
| current frame only | -4 | 0.552 | 0.517 |

Stored-map check: the current-frame prob of each combined set matches the stored v5 `radar_bev` prob to within one uint8 level (share of differing cells about 5e-6).

### Recipe gate inputs (section 3.1; `phase0/gate_rows.json`, `phase0/gate_prior_provisional.json`)
Validation rows: fifth on ptbreeze.back 316 + central 462 (778); central on ptbreeze.back 316 + fifth 407 (723); ptbreeze on fifth 407 + central 462 (869).

| Fold | prior K (VRU / vehicle) | prior val VRU-near AP | gate bar (prior + 0.05) | counted val VRU near |
|---|---|---|---|---|
| fifth | 80 / 40 | 0.007 | 0.057 | 204 |
| central | 80 / 10 | 0.006 | 0.056 | 223 |
| ptbreeze | 80 / 40 | 0.002 | 0.052 | 37 |

The gate itself needs the Phase 1a validation forwards (C, C+R-GRT, C+R-CFAR on fifth). ptbreeze's validation has only 37 counted near VRU.

### Power step (section 10; `phase0/power_provisional.json`), PROXY: legacy OpenBox-trained heads, det-v1 label rows, clean, VRU [0, 10) m, S0

| Fold | frames | blocks | counted VRU near | h, CAPRA - GRLF (mean of 2 seeds) | h range over all pairs | label |
|---|---|---|---|---|---|---|
| fifth | 2,725 | 219 | 167 | 0.061 | 0.051-0.066 | **underpowered** (h > 0.05) |
| central | 3,080 | 248 | 569 | 0.035 | 0.033-0.040 | |
| ptbreeze | 4,310 | 346 | 688 | 0.033 | 0.027-0.040 | |

The vs-R pairs reproduce det-v1's interim JSON exactly (e.g. raa_rc - r, fifth, seed 0: 0.148 [0.083, 0.202]).
