# v5 robust training: modality dropout and degradation augmentation (pre-registration, frozen 2026-11-19)

**Status: approved and frozen, option C, before any training.** Po-Lin, 2026-11-19, via main, answering "要批准方案 C 的 v5r 预算线（56 GPU-h，硬停 62）吗": "好" and "現在一邊跑" (start now, beside the other work; the 52 GPU-h item is not approved and does not come first). Main merged the draft (PR #86, master `f61cbe9b`). Section 0 is the frozen plan. Where sections 1 to 8 (the draft) differ from it, section 0 wins. **Amendment 1 (section 0a, 2026-11-23, Po-Lin "批准 42")** adds the robust C+R pair `cr_grt_v5r` and `cr_cfar_v5r`, with its own budget line and reading rule. **Amendment 2 (section 0b, 2026-11-23, Po-Lin "Yes, raise the cap")** raises the pair's training memory cap to 45 GB (the measured peak plus a margin) after a guard stop, moves the trainings to GPU 3 and resumes `cr_grt_v5r` from `last.pt`.

## 0. Frozen plan (2026-11-19 ~03:00 CST = 11/18 14:00 EST, before any v5r training)
- **Option C** (section 2): degradation augmentation with held-out conditions, then modality dropout on top.
- **Columns:** C+L (`c_l_v5r`) and C+L+R-GRT, the occupancy map (`cl_r_grt_v5r`). Fold fifth, seed 0. The extended set (C, C+R-tok), L-only and the final folds are out.
- **Training setup.** Unchanged from the clean-trained `c_l` and `cl_r_grt` runs:
  - the same networks, inputs and recipe (`sbev/train_v5.py` through `sbev/train_v5xl.py`);
  - 25,000 steps, final weights;
  - the same released init;
  - the same 1,000,000 frame draws (`default_rng(0)`). Only what each draw reads changes.
- **Seen conditions:** rain S1, rain S2, snow S1 and snow S2. Camera, LiDAR (`u_*`) and radar are degraded together, by the test rows' own simulators. Camera and LiDAR use `configs/degradation.yaml`; radar uses `configs/degradation_v5.yaml`.
- **Assignment.** Every training frame (43,680) gets one seen condition, balanced at exactly 10,920 frames each. The assignment is `default_rng((0, 101))`.
  - This corrects the draft's §4 "75 % of frames": that figure gave the share of draws, not of frames.
- **Mixture.** Per draw, the frame is used clean with p = 0.25 (`default_rng((0, 102))`); otherwise it is used under its assigned condition.
- **Modality dropout.** Per draw, after the mixture: p_md = 0.5 (`default_rng((0, 103))`), dropping one of the column's modalities chosen uniformly (`default_rng((0, 104))`).
  - Dropped camera: `keep_cam = 0`.
  - Dropped LiDAR: the empty map of the full_dropout row.
  - Dropped radar: `keep_rad = 0`.
  - C+L: 50 % both, 25 % LiDAR only, 25 % camera only (UniBEV). C+L+R: 50 % all three, 1/6 each with one modality dropped.
- **Validation** (logged only; it selects nothing) stays clean.
- **Rows for scoring, under option C.** Words for C+L+R_r − C+L_r are given on held-out rows only.

| Class | Rows |
|---|---|
| seen | rain S1, S2; snow S1, S2; full_dropout |
| held out, severity | rain S3, S4; snow S3, S4 |
| held out, near family | smoke S1–S4; sector30, sector60 |
| held out, far family | mud S1–S4 |
| descriptive | the `_rc` rows |
| reference only (rule 1) | clean, night S1–S4 |

  Smoke and the sector rows share a mechanism with seen conditions: the LiDAR weather model for smoke, LiDAR absence for the sectors. They are a weak hold-out (section 2).
- **Scoring:** section 6, unchanged. The rows, the NMS radius chosen on `val_clean`, margin 0.05 (sensitivities 0.025 and 0.10), S0–S3 must agree, the skill guard, the paired 10 s block bootstrap, VRU near and vehicle near.
  - Contrasts 1–3 of section 6. Contrast 4 is out, since the extended set is out.
  - The clean-trained table stays primary. This table is labelled "interim: one fold, one seed, robust-trained (v5r option C)".
- **Budget and stops (ledger line `v5r`; approved 56 GPU-h, hard stop 62).** It covers the build, the smoke test, both trainings and the forwards.
  - Every GPU stage checks the line first.
  - **The second training starts only if** `sbev.v5r_guard` projects the line within 56. It starts after the first training has logged ≥ 300 steps. The projection is booked + both runs' elapsed and remaining time at their measured rates + 1.6 GPU-h of forwards.
  - During training, `sbev.v5r_guard` stops a run below 0.25 steps/s (measured over 2 h of wall time) or when the projection passes 61.3, which is the hard stop minus a forward margin. The line never passes 62.
  - After any stop other than the end, the run is not retried automatically, and main is told.
- **Neighbour safety (it outranks speed and budget).**
  - Training and forwards run on a Blackwell card (GPUs 2–3) only after it has been quiet for 15 min: ≥ 50 GB free and ≤ 10 % utilization in 30 samples. There is no shared compute.
  - Memory bounds: 35 GB for training and 45 GB for forwards. A forward starts only if 25 GB stays free.
  - The neighbour guard stops our process below 15 GB free, or when the tenant grows by more than 10 GB (confirmed on 3 samples).
  - The contention watchdog stops a run on 4 rows under 0.40 steps/s while the card's utilization is ≥ 90 %.
  - The build uses the A6000s (GPUs 0–1) under a 16 GB bound and the same guard. CPU work runs on server5 at nice 19, one thread per process, ≤ 8 processes per job, with raw reads throttled to 25 MB/s per job.
- **Data build** (section 4, as done): rows only, in `$V5_ROOT/v5r/cache`.
  - **The camera check promised in §4 came out "re-extract, but cheaply."** The degradations act on the 640 × 360 pinhole image before the cylinder warp (`camnet.data.CamBevSet`), so the training traces' `camera_frames/cyl` cache cannot be used. Pinhole frames exist only for the 7 held-out traces.
    - The 38 traces' pinhole frames are therefore re-extracted from the raw video. Only the 45,635 frames needed are read, each by seek: the training rows plus the 60 rows the camera degrader samples for its depth scale. The estimated NAS read is about 15 GB (0.33 MB per MJPEG frame), not the draft's 0.5–0.8 TB, which assumed decoding whole videos.
  - **Checked bit for bit** against the existing caches of `outdoor/shadyside.central` before the build:
    - pinhole frames, 30 rows, 0 differing;
    - camera rain S2 frames, the first 12 rows of v4's group, 0 differing;
    - LiDAR `u_rain_s1`, 30 rows, 0 cells differing.
    - The radar check against v5's rebuilt rows is in `docs/experiments.md`.
- **Code** (new files): `sbev/v5r.py`, `sbev/train_v5r.py`, `sbev/forward_v5r.py`, `sbev/v5r_build.py`, `sbev/v5r_guard.py`, `scripts/run_v5r.sh`, `scripts/v5r_memcap/sitecustomize.py`, `scripts/v5r_contrast.py`. One-word edit: `v5r` added to `sbev.budget.OWN_LINES`.
- **§5 totals reconciled (main, 11/19).** By the draft's own rule (training 22.1 each, plus forwards, plus a 0.2 smoke test, plus the build), the high totals are:

| Option | Draft | Corrected | Formula |
|---|---|---|---|
| A pair | 46.4 | **45.9** | 44.2 + 1.5 + 0.2 |
| A + C+R-tok | 71.0 | **70.5** | 66.3 + 3.96 + 0.2 |
| B / C pair | 56.1 | **55.6** | 45.9 + 9.7 |
| B / C extended | 103.8 | **102.6** | 88.4 + 4.27 + 0.2 + 9.7 |

  The draft carried an unlisted 0.5 GPU-h in every high total (1.2 on B / C extended); it could not be traced, so it is removed. Main's figure for B / C extended was 103.1; the formula above gives 102.6. The low totals were right. The approved 56 is above the corrected 55.6.

- **v5 addendum.** Protocol v5's claims D1 to D3, its columns, `configs/v5_detection.yaml` (sha256 `ceca7e99…`) and the clean-trained tables are unchanged. **The clean-trained table stays the primary table.** Everything here is a second, labelled table beside it.
- **Final folds** (edgewood, shadyside.west) are never opened.
- **Not changed by this draft:** code, configs and `GRT/nrdk`. Each code change listed in section 8 is new files, written only after approval.

## 0a. Amendment 1 (2026-11-23 05:20 CST = 11/22 16:20 EST, before any output of these columns): the robust C+R pair

**Status: approved by Po-Lin, 2026-11-23, via main: "批准 42"**, the answer to "批准在 fifth 上跑正式的 robust C+R 对照（GRT 和 CFAR 各一个，约 26 到 42 GPU-h）吗？". Section 0 excluded the C+R columns; this amendment adds two, and changes nothing about `c_l_v5r` and `cl_r_grt_v5r` (their code, hashes, runs and results). Where this section and sections 1 to 8 differ, this section wins for the two C+R columns.

**Why.** The exploratory C+R-GRT finetune (`docs/explore/cr-grt-robust-ft.md`, branch `explore/cr-grt-robust-ft`) recovered rain S3 and S4 AP, but the gain was as large with clean radar: it came from the camera branch, not from the frozen GRT maps. A registered pair, GRT and CFAR trained the same way, separates the two.

### Columns and recipe
| Column | Label | Radar input | Mirrors (clean-trained, fifth s0) |
|---|---|---|---|
| `cr_grt_v5r` | C+R-GRT, robust (v5r option C) | GRT occupancy map, one frame (`prob`, uint8), GRT frozen | `cr_grt` |
| `cr_cfar_v5r` | C+R-CFAR, robust (v5r option C) | CFAR meta, 5 sweeps (`sbev/radar_meta.py`) | `cr_cfar` |

- **Option C as section 0, unchanged in every number.**
  - Each of the 43,680 training frames keeps its section 0 condition: the same `assign` (`default_rng((0, 101))`), so a frame is degraded the same way here as for the C+L columns.
  - Mixture: clean with p 0.25 (`default_rng((0, 102))`), else the assigned seen condition (rain S1, S2, snow S1, S2), **camera and radar degraded together**.
  - Modality dropout: p_md 0.5 (`default_rng((0, 103))`), one of the column's two modalities, uniform (`default_rng((0, 104))`). That gives 50 % both, 25 % camera only (`keep_rad = 0`), 25 % radar only (`keep_cam = 0`). This is UniBEV's two-modality rule as written, with no extension.
  - The same network, released init and recipe as `cr_grt` / `cr_cfar` (`sbev/train_v5.py`): 25,000 steps, final weights, the same 1,000,000 draws (`default_rng(0)`). Validation (logged, selects nothing) stays clean.
- **Inputs of a degraded draw.**
  - Camera: `$V5_ROOT/v5r/cache/frames/<cond>`, built for section 0.
  - GRT: `$V5_ROOT/v5r/cache/radar_bev/<cond>`, built for section 0 under `configs/degradation_v5.yaml` and stamped. No new GRT build.
  - CFAR: **new**, `$V5_ROOT/v5r/cache/cfar_meta/<cond>/<trace>`. Built with `bev/cfar_to_bev.py --meta --sweeps 5 --degrade <cond>` under `configs/degradation_v5.yaml`, the command v5 used for its rebuilt test rows (`scripts/run_v5_phase0.sh cfar`). It covers each assigned row's radar frame and the 4 before it, and each folder is stamped as v5's.
  - **Checked before training.** The builder is rerun on 64 of v5's rebuilt test rows (shadyside.central, rain S1) into a scratch folder, and the detections must equal v5's cache exactly.
  - Clean draws read the clean-trained columns' inputs.
- **Code.**
  - New files: `sbev/v5r_cr.py`, `sbev/train_v5r_cr.py`, `sbev/forward_v5r_cr.py`, `sbev/v5r_cr_build.py`, `sbev/v5r_cr_guard.py`, `scripts/run_v5r_cr.sh`, `scripts/v5r_cr_contrast.py`, `eval/v5r_cr_chart.py`, and their tests.
  - `sbev/v5r.py` and `sbev/train_v5r.py` are imported, never edited, so the C+L columns' hashes do not change.
  - One-word edit: `v5rcr` added to `sbev.budget.OWN_LINES`.
  - Runs: `$V5_ROOT/v5r/runs/<column>_fifth_s0`. Detections: `$V5_ROOT/det/<column>/...`, as the other v5r columns. Nothing existing is overwritten.

### Budget, order and stops (ledger line `v5rcr`: 42 GPU-h, also the hard stop)
- **The two trainings run in turn on one Blackwell card:** `cr_grt_v5r` first (its inputs exist), then `cr_cfar_v5r`.
  - Two trainings at once measured 0.35 to 0.39 steps/s each (the host is the bottleneck). That projects about 41.6 GPU-h, too close to 42.
  - One at a time measured 0.58 to 0.61 steps/s, which projects about 26.
- **Before every GPU stage:** booked + the stage's estimate must stay ≤ 42 (estimates: smoke 0.3, training 15, forwards 0.8 per column). One card per run, so wall hours are GPU-h.
- **Rate check during training (`sbev.v5r_cr_guard`, every 4 min).**
  - **Window.** A process's first window starts at its step 300, which leaves the loader warm-up out (the finetune's amendment 1). A rate is the steps per wall second over a window of 1 h. The first rate exists 1 h after step 300. A resume starts a new process and a new window.
  - **Time of a run not trained yet:** its 25,000 steps at the lowest window rate measured so far in this package, with that time × 1.1. Before any window rate exists, the rate is 0.35 steps/s, the slowest robust rate measured. The smoke test counts 0.15 per column and the forwards 0.8 per column.
  - **Projection** = booked + this stage's elapsed time + its remaining steps at its last window rate + the other column's 25,000 steps if not yet trained + the smoke tests not yet run + the forwards still to run.
  - **The training stop is 41.3** (42 less one forward's margin). The run stops, with last.pt saved, and main is told if:
    - the projection passes 41.3;
    - two consecutive window rates are below 0.25 steps/s;
    - booked + elapsed + the forwards and smoke still to run passes 41.3.
  - **Second training:** it starts only if the projection, with this run finished, is ≤ 41.3.
  - Time lost to a neighbour stop counts only as the elapsed time already booked; nothing is added for it in advance.
- **No automatic retry** after a stop. The one exception is a neighbour-guard stop: the run waits for a quiet card again and resumes from last.pt, up to 3 times, as in Phase 2.
- **Neighbour safety (it outranks budget and schedule).**
  - Blackwell only (GPUs 2 to 3). Before each start, the card must pass 30 samples over 15 min: ≥ 50 GB free, utilization ≤ 10 %, none of our processes, and foreign memory ≤ 4 GB and flat within 256 MiB.
  - Memory caps: 35 GB for training (45 GB since amendment 2, section 0b), 45 GB for forwards. A forward starts only with ≥ 70 GB free.
  - The neighbour guard stops ours below 15 GB free, or when a tenant grows by more than 10 GB (confirmed on 3 samples). The contention watchdog is as in section 0.
  - We never share a card with an active tenant and never touch another tenant's process.
- **CPU:** the CFAR build runs at nice 19, pinned to 8 cores, ≤ 8 GB. Scoring runs at nice 19 with 8 threads.
  - **Where (dated 2026-11-23 05:35 CST / 11/22 16:35 EST, before any output).** It runs on this machine (server3), not on server5.
  - The check above, run on server5 (Xeon E5-2698 v3), gave the same detections on all 320 radar frames: count, x, y, z, Doppler and SNR were equal. But `power_db` differed by one float32 step (1.5e-5 dB) on every frame.
  - Run on server3 (Xeon Gold 5416S, where v5 built its test rows), it equalled v5's cache exactly: 0 of 320 frames differing.
  - So the training inputs are built where the test inputs were, and the check passes as written.

### Reading rule (fixed now, before any output of these columns)
**What every cell uses.**
- Detection AP, VRU near, det-gt-v1-dev labels (`eval/v5_score.py`'s `Fold`, as every v5 table).
- The NMS radius per column, chosen on `val_clean`.
- Paired 10 s block bootstrap, the same resample weights for every series. Scorings S0 to S3.
- v5's cell rule (`eval.v5_score.compare` through `Fold.cell`): margin 0.05, sensitivities 0.025 and 0.10. A statement is made only if S0 to S3 agree.
- **Skill guard**, as v5: the no-sensor prior's VRU near AP on fifth + 0.05. It applies to (a) and to the first statement of (c), where "no skill" replaces the words. The second statement of (c) and (b) carry no guard.
- Vehicle near is reported beside it, with the same rule, as a secondary table.

**Status of every number.** It is one fold and one seed, robust-trained, and **exploratory under v5 section 17.5**. The clean-trained v5 tables stay primary; this is a second table, labelled "interim, exploratory: one fold, one seed, robust-trained (v5r option C, C+R)".

**(a) Primary: `cr_grt_v5r` − `cr_cfar_v5r` on every row.**
- The rows:
  - clean;
  - night S1 to S4;
  - rain, snow, smoke and mud S1 to S4;
  - the 16 `_rc` rows (camera degraded, radar clean);
  - camera_absent and radar_absent.
- Words, as registered in v5:

| Words | Condition |
|---|---|
| **GRT needed** | lower bound ≥ 0.05 |
| **CFAR good enough** | upper bound < 0.05 |
| **unresolved** | neither |
| **no skill** | the skill guard |

- Beside each row, the clean-trained `cr_grt` − `cr_cfar` on the same row and weights.
- The S1 to S4 mean per family (D2's form) is also reported, with the same words. It is not a D2 verdict, which needs three folds.

**(b) Radar cost per column, on rain, snow, smoke and mud S1 to S4.**
- Radar cost = AP(row) − AP(row_rc): the same frames and the same camera degradation, with the radar degraded versus clean.
- Reported for `cr_grt_v5r`, `cr_cfar_v5r`, `cr_grt` and `cr_cfar`, each with its 95 % interval (S0).
- Also reported, with intervals: the change of cost from robust training per radar type (robust − clean-trained), and GRT's cost minus CFAR's within the robust pair.
- These are descriptive, with no words. They say whether a robust gain on a row comes through the radar input, or would appear with clean radar too.

**(c) Each robust column minus its clean-trained column** (`cr_grt_v5r` − `cr_grt`, `cr_cfar_v5r` − `cr_cfar`), on every row of (a), clean and night included.

| Words | Condition |
|---|---|
| **robust training helps** | lower bound ≥ 0.05 |
| **no gain at the margin** | upper bound < 0.05 |
| **unresolved** | neither |

- A second statement on every row, on the same difference (robust − clean-trained), in the form of v5's D3 rows:

| Words | Condition (each under every one of S0 to S3) |
|---|---|
| **robust training costs AP** | upper bound < −0.05 |
| **no loss at the margin** | lower bound ≥ −0.05 |
| **unresolved** | neither |

  The same statement at −0.025 and −0.10 is reported as its sensitivity.

- Why the second statement is there: the exploratory finetune lost 0.080 on night S4. Clean and night are not trained (night radar is clean by construction), so their rows give the cost of robust training.

**(d) Row classes (option C for a camera + radar column).** Every table carries the row's class.

| Class | Rows |
|---|---|
| seen | rain S1, S2; snow S1, S2; camera_absent and radar_absent (modality dropout trains both) |
| **held out, severity** | rain S3, S4; snow S3, S4 |
| **held out, near family (weak)** | smoke S1 to S4. Weak, as in section 0, but here because camera smoke uses the same depth-based Koschmieder veil as camera rain and snow (`augment/camera_physics.py`). Radar smoke is a new loss term |
| **held out, far family** | mud S1 to S4 |
| not trained, reference | clean; night S1 to S4 (camera only degraded) |
| radar clean | each `_rc` row, labelled with its base row's class, e.g. "held out, severity (radar clean)". These rows are **not** counted as held-out rows anywhere below |
| family mean (D2 form) | its own class: "mixed (S1, S2 seen; S3, S4 held out)" for rain and snow; "held out" for smoke and mud |

- The summary and the report read the held-out rows first. A seen row's outcome is labelled seen and is not read as transfer.
- **Held-out families (the unit of the summary).**
  - Rain: S3, S4. Snow: S3, S4. Smoke: S1 to S4. Mud: S1 to S4.
  - A family "reads X" when X holds on both held-out rows for rain and snow, and on at least 3 of 4 rows for smoke and mud. Otherwise it reads "mixed", and the counts are given.

**What can be said, by outcome (held-out families; exploratory).** Every criterion is fixed now.

| Result | Reading |
|---|---|
| (a) a family reads "GRT needed" where the clean-trained `cr_grt` − `cr_cfar` did not (that family's same rows, same rule), **and** on at least one of its rows (b)'s GRT cost minus CFAR cost within the robust pair has a 95 % interval (S0) above 0 | Trained on degraded radar, the dense GRT map carries information that the sparse CFAR input does not, beyond the training conditions |
| (c) "robust training helps" for `cr_grt_v5r` on a family, while (b)'s change of GRT cost (robust − clean-trained) has a 95 % interval (S0) that includes 0 on every row of that family | The robust gain is the camera branch's, as in the finetune. It says nothing about GRT versus CFAR |
| (a) a family reads "CFAR good enough" | Even trained for degraded radar, the frozen GRT map adds nothing over CFAR there |
| (c) "robust training costs AP" on clean or on any night row, for either column | The robust recipe has a cost, and it is reported beside any gain |

**Review.** A fresh-context `egm` implementation-readiness review (2026-11-23 05:55 CST) raised 8 points: the rate definitions, the stop margin, D3's inequality, the skill guard, the aggregation over held-out rows, criteria with numbers, and smoke's weak hold-out. All 8 are applied above, before any output.

**Not covered.** Other folds, seed 1, GRT finetuning, the equal-frame controls (`cr_cfar_1`, `cr_grt_5`), C, C+R-tok, the final folds (edgewood and shadyside.west are never read), and any change to D1 to D3.

## 0b. Amendment 2 (2026-11-23 09:55 CST = 11/22 20:55 EST, before any output of these columns; revised 10:55 CST = 21:55 EST with the measured cap and the card): training memory cap 45 GB, GPU 3

**Status: approved by Po-Lin, 2026-11-23**, answering "Resume cr_grt_v5r from step 2500 with a higher training memory cap?" with "Yes, raise the cap" here, and through main ("批准调高训练显存上限、从第 2500 步续训 robust pair 吗？" → "批准 A"). The scope is option A of the guard-stop report: a cap set from a short peak measurement, at most 80 GB; quiet rule and neighbour guard unchanged; the slow windows archived; the same cap for `cr_cfar_v5r`; the 42 GPU-h hard stop unchanged. Main asked for the cap to be the measured peak plus a small margin, and for GPU 3 (no tenant) over GPU 2 if it passes the quiet rule. It changes no recipe, input, hash or reading rule.

**What happened.** The rate guard stopped `cr_grt_v5r` at 09:11 CST, at step 3000. Its window rates were 0.435 and then 0.272 steps/s, and the projection was 54.8 GPU-h (training stop 41.3). Booked at the stop: 2.41 GPU-h. `last.pt` holds step 2500.

**Cause.**
- Training steps run at full speed: 0.59 to 0.64 steps/s between validations, as the clean-trained `cr_grt` (0.596).
- Each validation pass (every 1,000 steps, 256 frames, logged only, selects nothing) took 1,194 to 1,684 s in every run under the 35 GB training cap: `c_l_v5r`, `cl_r_grt_v5r` and `cr_grt_v5r`, read off the gaps in their logs over the first 8,000 steps. The uncapped clean-trained `cr_grt` lost no time at any validation. Over 25 passes that is about 9 h per run.
- Data loading is not the cause: 32 validation items load in 3.7 s on CPU.
- Diagnostic (0.06 GPU-h on `v5rcr`): a fresh process from `last.pt` under the 35 GB cap, 3 training steps then 4 validation batches. Peak 21.5 GB allocated (22.7 reserved) in training and 29.8 GB (30.1) in validation, at 0.2 s per batch. So a fresh process fits.
- Under the 35 GB cap the running trainer swung between 21 and 34 GB at 0 % utilization during each validation pass (neighbour-guard samples, `nvidia-smi`, CUDA context included): the allocator freeing and retrying at the cap.
- **Measured peak.** Resumed under a 60 GB cap (10:19 to 10:50 CST, GPU 2, steps 2500 to 3500), the trainer held 23.4 GB in training and 30.7 GB (31,486 MiB) after the step-3000 validation pass, which took about 40 s instead of about 20 min. So the slow pass was the cap.

**Changes.**
1. **Training cap 45 GB** for both columns: the measured peak of 30.7 GB plus 14 GB. The margin is larger than "peak + a few GB" on purpose: 35 GB was only about 4 GB above this peak and still made validation slow. A training starts only with the cap + 15 GB free (60 GB).
   - **Card.** GPU 3, which has no tenant (5 MiB used), when it passes the quiet rule; GPU 2 (a 2.9 GB tenant, flat) only if GPU 3 does not (`V5RCR_GPUS="3 2"`). The cap is never raised on a card whose neighbour is active.
   - The 60 GB segment (steps 2500 to 3500, 0.50 GPU-h) was stopped by hand right after its step-3500 checkpoint, to apply the measured cap and the card. The diagnostic took 0.06 GPU-h. Both are booked on `v5rcr`.
   - The forward cap stays 45 GB. The quiet rule, the neighbour guard and the contention watchdog are unchanged.
2. The cap and the card order are environment settings (`V5RCR_TRAIN_MEM_GB`, `V5RCR_GPUS` in `scripts/run_v5r_cr.sh`), outside the weight hashes. The resume from `last.pt` runs the same code, so the weights follow the same recipe.
3. The two window rates measured under the 35 GB cap (0.435 and 0.272) move from `rates.json` to `rates_cap35.json`. They no longer count as the package's lowest rate. Until a new window closes, the fallback stays 0.35 steps/s. Every other guard rule is unchanged, and the booked time stays booked.
4. These resumes are the manual restarts Po-Lin approved; "no automatic retry after a stop" still holds, except for contention stops (item 5).

5. **Contention stops (2026-11-24 00:10 CST = 11/23 11:10 EST).** The contention watchdog stopped `cr_grt_v5r` at 13:10 CST on 11/23, at about step 7650 (`last.pt` at 7500), when the GPU 3 tenant started computing (8.6 GB, up to 100 % utilization) and the GPU 2 tenant grew to 13 GB; booked 4.97 GPU-h. Main ruled that resuming under the same rules is inside Po-Lin's approvals ("批准 42", "批准 A" with "quiet rule and neighbour guard unchanged"), and set a standing rule for the rest of this package: after a contention stop, `scripts/v5r_cr_waiter.sh` reruns the driver, which waits for a Blackwell card that passes the unchanged quiet rule and resumes from `last.pt` with the watchdog and neighbour guard armed; the same holds for `cr_cfar_v5r` and the forwards. A third contention stop on one training is reported to main while the waiter keeps waiting. Any other stop (rate guard, failure) still ends the run. The cap, the guards, the recipe and the 42 GPU-h hard stop are unchanged.

**Expected.** About 0.55 to 0.6 steps/s with validations, so the pair lands near 26 to 30 GPU-h of 42. If validation is still slow under 45 GB, the guard stops as before and main is told.

## 1. Question

The clean-trained table (`docs/results/v5x-clr-fifth-s0.md`, PR #85) answers one question. Take models trained the way Simple-BEV trains: clean frames, every sensor always present. When LiDAR then degrades at test time, does adding radar to camera + LiDAR help?
- **VRU near:** clearly only where LiDAR is gone. Full dropout gives +0.379 and sector60 +0.128.
- **Vehicle near:** C+L+R-GRT (occupancy map) is *below* C+L on 12 of 19 rows; smoke S3 is −0.246.
- **No LiDAR at all:** C+L+R-GRT reaches only 0.496, where C+R-GRT has 0.854 on the same inputs.

That pattern fits an untested reading: a fused model that never saw a missing or degraded sensor in training leans on LiDAR and cannot fall back on the others. The clean-trained table therefore measures two things at once: what radar contributes, and how badly each column was trained for sensor failure.

This experiment asks whether radar still adds to camera + LiDAR once both columns are trained the way robust fusion models are trained:
- with a sensor sometimes missing (modality dropout);
- with degraded inputs (degradation augmentation);
- tested on conditions held out from training, so a gain cannot come only from having seen the test simulator.

It also says how much of the clean-trained margin is a training artefact. Under modality dropout, C+L should fall back to its camera on full dropout. Its AP there should then move from 0.117 toward C's 0.792, and C+L+R − C+L there toward C+R − C: about +0.06 on VRU near today, not +0.379.

## 2. Options

### A. Modality dropout only
- **What changes.** Training frames stay clean. In each draw, with probability p_md = 0.5 one of the column's modalities is removed (input set to its absent value, as the v5 absent rows already do). The removed modality is chosen uniformly among the column's modalities.
  - For C+L this is exactly UniBEV's recipe: 50 % of draws with both, 25 % LiDAR-only, 25 % camera-only.
  - For C+L+R it is UniBEV's rule extended to three modalities (drop one, uniform): 50 % all three, 1/6 each with one removed. This extension is ours: UniBEV has two modalities.
  - Per sample. UniBEV states the rate "on average" per iteration and does not say per sample or per batch. Per sample is our choice.
- **Recipe copied (checked on the web on 2026-11-19, not from memory).**
  - UniBEV, Wang et al., "UniBEV: Multi-modal 3D Object Detection with Uniform BEV Encoders for Robustness against Missing Sensor Modalities", IEEE IV 2024, [arXiv 2309.14516](https://arxiv.org/html/2309.14516v3).
  - Quote: "we drop with a probability p_md the BEV features of one of the modalities"; "the probability for keeping each modality is identical, i.e., pL=pC=0.5"; "on average 50% of iterations are trained with multi-modal inputs, 25% with LiDAR-only inputs, and 25% with camera-only inputs".
  - The config sets `modality_dropout_prob = 0.5` ([repo](https://github.com/tudelft-iv/UniBEV), `unibev_nus_LC_cnw_256_modality_dropout.py`).
  - The README's ablation:
    - summary mAP is best at p_md = 0.5 (52.5; 0.25 gives 50.7, 0 gives 39.9);
    - p_L = 0.5 ties p_L = 0.25 (both 52.5);
    - camera-only falls to 3.0 mAP when camera-only draws are removed (p_L = 1).
- **Other recipes checked.**
  - Modality dropout itself is ModDrop: Neverova, Wolf, Taylor, Nebout, "ModDrop: adaptive multi-modal gesture recognition", IEEE TPAMI 2016, [arXiv 1501.00102](https://arxiv.org/abs/1501.00102). We cite it for the idea.
  - CMT's masked-modal training (Yan et al., ICCV 2023, [arXiv 2301.01283](https://arxiv.org/abs/2301.01283)) does the same for camera + LiDAR and lifts its LiDAR-only and camera-only scores. Its probabilities are not in the paper, README or fusion config (`ModalMask3D`), so we copy UniBEV, whose numbers are published.
- **Where dropout acts.** UniBEV drops BEV features. Simple-BEV's LiDAR and radar inputs are already BEV maps entering one channel stack, and camera absence is the v5 `keep_cam = 0` path, so we drop at the input. This is a small deviation from the copied recipe, stated as one.
- **What it tests.** Whether the clean-trained deficits come from never seeing a missing sensor: the vehicle rows where C+L+R < C+L, and C+L+R's 0.496 with no LiDAR.
- **Weakness.**
  - Removing a whole sensor is not degrading it. Rain, snow, smoke and mud corrupt the inputs rather than delete them, so A may change little on the weather rows.
  - It cannot answer "train with degradation data", which is Po-Lin's question.
  - full_dropout becomes a seen condition (the LiDAR-absent case is trained), so that row no longer tests generalisation.

### B. Degradation augmentation with held-out conditions
- **What changes.**
  - Each training frame keeps its clean inputs and is given one assigned seen condition, drawn once with the run's seed.
  - Each draw uses the clean frame with probability 0.25. Otherwise it uses the assigned condition, with camera, LiDAR (`u_<family>_s<k>`) and radar degraded together, as the claim rows are.
  - The degradations come from the same `configs/degradation.yaml` / `configs/degradation_v5.yaml` code as the test rows.
- **Mix.**
  - We found no published mix ratio for this setting that we could verify. Hahner et al. train on fog-simulated STF scans and test on real fog (ICCV 2021, [paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Hahner_Fog_Simulation_on_Real_LiDAR_Point_Clouds_for_3D_Object_ICCV_2021_paper.pdf)); their mixing ratio was not checked.
  - So the share copies this project's own registered sampler (protocol v3 item 3, `docs/experiments.md`): clean 25 %, the rest split evenly over the seen conditions.
- **Hold-out principle copied.** AugMix (Hendrycks et al., ICLR 2020, [arXiv 1912.02781](https://arxiv.org/abs/1912.02781)) keeps its training augmentations disjoint from the ImageNet-C test corruptions, "so that ImageNet-C corruptions are encountered only at test time". Our config already holds out level 4 from fusion training (`configs/degradation.yaml`, header).
  - Known limit: later work found that augmentations similar to the test corruptions still help. So a held-out family that shares a mechanism with a seen one is a weak hold-out (smoke below).
- **Seen and held out, row by row (claim rows of the clean-trained table).**

| Row | Option B | Why |
|---|---|---|
| rain S1, S2 | **seen** (same simulator, same level) | trained |
| snow S1, S2 | **seen** | trained |
| rain S3, S4; snow S3, S4 | held out, **severity** | same family, unseen levels |
| smoke S1–S4 | held out, **near family** | same LiDAR mechanism as rain / snow (attenuation + clutter returns, `augment/lidar_weather.py`); camera and radar smoke are new |
| mud S1–S4 | held out, **far family** | LiDAR mud is a blocked sector (30 / 60 / 120 / 180°), camera mud is lens coverage, radar mud is a two-way loss: none is trained |
| sector30, sector60 | held out, **far** | occlusion; not trained |
| full_dropout | held out, **far** | LiDAR absent; not trained under B |
| `_rc` rows | descriptive, as now | |
| clean, night S1–S4 | reference only (rule 1) | night is not trained |

- **What it tests.** Whether degraded-data training transfers to unseen severities and families, and whether radar's margin over C+L survives it.
- **Weakness.**
  - Simulated train and simulated test: even held-out rows share our simulators' assumptions (several terms are ASSUMED in `configs/degradation.yaml`).
  - Smoke is only a near hold-out.
  - The clean-only share drops from 100 % to 25 % of draws, which may cost clean AP. The clean rows stay reference only, but the cost is reported.
  - It needs new training inputs (section 4).

### C. A and B together
Each draw is first degraded as in B; then modality dropout as in A is applied on top.
- **Seen and held out:** B's table, except that full_dropout becomes **seen** (LiDAR absent is trained) and sector30 / sector60 become **near** (partial absence is not trained, but whole absence is).
- **What it tests.** One robust recipe, closest to how robust BEV fusion is trained in practice.
- **Weakness.** It cannot separate dropout from augmentation. If attribution is needed later, A alone is the cheap follow-up (section 5).

## 3. Columns

- **Minimum pair: C+L and C+L+R-GRT (occupancy map).** This is the same pair as the clean-trained contrast, with the same network, recipe and inputs, so C+L+R − C+L still changes only the radar input. Both are retrained under the chosen option, which makes the comparison fair: neither column gets a training advantage the other lacks.
- **Extended set: add C and C+R-tok.** This answers "does radar still help once C is trained with degradation": (C+R-tok_r − C_r) beside the clean-trained (C+R-tok − C).
  - C+R-tok is chosen over C+R-GRT for the extended set because it is the stronger C+R column on the degraded rows (`docs/results/v5x-crtok-fifth-s0.md`). The extended pair could use C+R-GRT instead; the cost is the same.
  - **Scope conflict.** CLAUDE.md's non-goals include "no training of single-sensor models on degraded data". Retraining C under B or C would break that non-goal, so the extended set needs Po-Lin to lift it explicitly. Under A, C has one modality and dropout does not apply, so C is not retrained under A.
- **Front end of C+L+R.** It stays the occupancy map (`cl_r_grt`), with no new decision.
  - The §2.3 rule of `docs/designs/v5-extra-lidar.md` was applied once, on the clean-trained columns, and its output (`frontend.json`) is fixed.
  - Re-applying it after robust training would select a front end on the development fold being reported.
  - The token variant (`cl_r_tok`) remains a separate option needing its own approval.

## 4. Data

Counted on 2026-11-19 (CPU reads only) for fold fifth's 38 training and validation traces (43,680 + 1,113 frames, from `cl_r_grt_fifth_s0/run_config.json`):

| Input | Exists for the 38 traces | Missing |
|---|---|---|
| Camera, degraded frames (`$V5_ROOT/cache/frames/<variant>`) | 3 of 38 (shadyside.central, ptbreeze.back / .out: the other dev folds' test traces), all 20 variants | 35 traces, every variant |
| Camera, clean Depth Pro depth (`cache/camera_depth/clean`), needed by camera rain / snow / smoke | 3 of 38 | 35 traces |
| LiDAR `u_<family>_s<k>` | `u_clean` 38; `u_mud_s2`, `u_mud_s3` 38; every other variant 3 | 35 traces for rain / snow S1–S2 |
| Radar GRT maps under `degradation_v5.yaml` (`$V5_ROOT/cache/radar_bev`) | 3 of 38 | 35 traces. The formal-root `mud_s2` / `mud_s3` maps on all 38 predate v5's rebuild, so they are not v5 inputs |

So **A needs no new inputs**; **B and C need the seen conditions built** for 35 traces. With one assigned condition per frame, about 75 % of 43,680 ≈ 32,800 frames need one degraded variant each (about 8,200 per condition).

| Build (B or C) | Rate it is based on | GPU-h | CPU and wall | Disk | NAS reads |
|---|---|---|---|---|---|
| Camera depth (rain / snow need distance) | Depth Pro measured at 43,628 frames in 64 min on 4 A6000s ≈ 4.2 GPU-h (`docs/experiments.md`, C on fifth) | **3.2–8** (high: shared cards, re-reads) | 2–4 h wall on GPUs 0–1 | ≤ 20 (ESTIMATE) | small |
| Camera degraded frames (`augment/camera_physics.py`) | not measured on training traces | 0 | CPU, about 4–10 h wall at 8 threads (ESTIMATE) | about 11 GB (0.33 MB per 240 × 448 frame, measured on the fifth `rain_s2` cache) | **heaviest item**: if the pinhole frames must be re-extracted from the raw video, about 0.5–0.8 TB; if they can be rendered from the 35 traces' existing `camera_frames/cyl` cache, small. To be checked before the build |
| LiDAR `u_rain_s1/s2`, `u_snow_s1/s2` | `u_mud_s2` on `outdoor/baum`: 8,558 frames in about 32 min, one process | 0 | whole traces: 4 × 35 exports ≈ 70 process-h ≈ 17–24 h wall at 4 × 2 threads; rows-only (new code): about a quarter | 14 (rows-only) to 57 GB (whole traces; 0.41 GB per trace and variant, measured) | 110–450 GB of raw LiDAR (3.2 GB per trace) |
| Radar GRT on degraded I/Q | GRT-5 on fold fifth's training traces ≈ 0.06 GPU-h per trace at every row (ledger `v5`); token extraction 2,725 rows in 0.03 GPU-h (ledger `v5x`) | **0.4–1.7** | 1–3 h wall | 1.5–6 GB (39 MB per trace and variant, measured) | 25–100 GB of raw I/Q (26 GB per trace, assigned rows only) |

- **NAS.** The LiDAR and possibly the camera reads are the heavy items. They are throttled the way the 11/18 warm was (50 MB/s), run nice 19 with ≤ 8 threads and ≤ 8 GB, and may run on server5 (CPU work, rule 15).
- **GPU type.** Depth Pro and GRT run on GPUs 0–1 or 2–3 under the neighbour guard. The radar maps use the GPU type of the v5 test-row rebuild, read from its log before the build. The columns train and forward on Blackwell only, as every v5 column.

## 5. Cost

Per run, from the ledger (`data_s4/scoreboard_v4/ledger/v5.jsonl`, `v5x.jsonl`):
- **Training, alone on a quiet card:** C 10.77, C+R-GRT 12.11, C+L 11.39 GPU-h.
- **Training, shared or restarted:** C+R-tok 17.01, C+L+R-GRT 22.07 GPU-h.
- **Forwards at 45 GB:** C 0.31, C+L 0.55, C+L+R-GRT 0.95, C+R-tok 2.46 GPU-h. The 8.61 of the C+L test forward was the 35 GB-bound incident and is not repeated: the cap stays 45 GB for forwards.
- **Low and high.** Low takes each column's alone figure (C+L+R-GRT and C+R-tok at C+R-GRT's 12.11). High takes 22.1 for every training, the C+L+R-GRT figure under sharing and restarts. Each total adds a smoke test of ≤ 0.2.

| Option | Columns | Trainings | GPU-h low | GPU-h high |
|---|---|---|---|---|
| A | C+L, C+L+R-GRT | 2 | **25.2** | **45.9** (draft 46.4) |
| A | + C+R-tok (C not retrained under A) | 3 | 39.8 | 70.5 (draft 71.0) |
| B | C+L, C+L+R-GRT | 2 | **28.8** | **55.6** (draft 56.1) |
| B | + C, C+R-tok (needs the non-goal lifted) | 4 | 54.5 | 102.6 (draft 103.8) |
| C | C+L, C+L+R-GRT | 2 | **28.8** | **55.6** (draft 56.1) |
| C | + C (B only), C+R-tok | 4 | 54.5 | 102.6 (draft 103.8) |

B and C include the data build: 3.6 GPU-h low (depth 3.2, radar 0.4), 9.7 high. Dropout adds no compute, so C costs the same as B.

**What drives the gap.**
1. Sharing a card and restarts: 0.62 steps/s alone (C+L) against about 0.33 shared (C+L+R-GRT's last segment), plus the guard stops of 11/17.
2. Robust training reads more files per draw (the degraded variant). Its step rate is not measured; this is the largest unknown.
3. The Depth Pro rate on shared A6000s.

**Wall time, GPUs 2–3, 35 GB training cap, 45 GB forward cap, neighbour guard.** Start 11/21 09:00 CST (= 11/20 20:00 EST); both columns train in parallel, one per card.
- **Steps:**
  - code, tests and smoke run: 8–12 h, with the B / C data build overlapping;
  - data build: B / C only, ready 12–30 h after the start;
  - training: 11.2 h alone at 0.62 steps/s, up to 33 h shared, which is C+L+R-GRT's measured span;
  - forwards: 1–2 h;
  - score on server5: 6–12 h.

| Option, minimum pair | Earliest finish (CST) | (EST) | If the 52 GPU-h item runs first on GPUs 2–3 |
|---|---|---|---|
| A | 11/22 11:00 to 11/23 20:00 | 11/21 22:00 to 11/23 07:00 | about 1 to 2 days later |
| B or C | 11/22 15:00 to 11/24 14:00 | 11/22 02:00 to 11/24 01:00 | about 1 to 2 days later (the build overlaps the 52 GPU-h item) |

- The extended set adds one more training per card: 11–33 h more wall time.
- Waits for a quiet card under the neighbour guard are not in these numbers and could add days.

## 6. Scoring

- **Rule.** The same as the clean-trained contrast:
  - the same 2,725 test label rows and row names, plus full_dropout and sector30 / sector60;
  - NMS radius chosen on `val_clean`;
  - v5's cell rule at margin 0.05, with its 0.025 and 0.10 sensitivities;
  - S0–S3 must agree;
  - skill guard;
  - paired 10 s block bootstrap;
  - VRU near and vehicle near.
  - The script is new and CPU only on server5; it reuses `scripts/v5x_lidar_contrast.py`'s pieces. Labelled "interim: one fold, one seed".
- **Contrasts.**
  1. **Robust − clean, same column**, per row (C+L_r − C+L, C+L+R-GRT_r − C+L+R-GRT). Words: "robust training helps" (lower bound ≥ 0.05), "no gain at the margin" (upper bound < 0.05), "unresolved", "no skill". Clean rows give the cost of robust training (reference only, rule 1).
  2. **C+L+R-GRT_r − C+L_r**, with the clean-trained words ("radar needed", "C+L good enough", ...). Outcome words only on **held-out** rows; seen rows are reported but carry no words.
  3. **Descriptive:** (C+L+R_r − C+L_r) − (C+L+R − C+L) per row, with its interval. No words.
  4. **Extended set only:** C+R-tok_r − C_r on the camera-degraded and both-degraded rows, beside C+R-tok − C.
- **Outcomes and what each lets Po-Lin say.**

| Result (held-out rows) | What can be said |
|---|---|
| C+L+R_r ≥ C+L_r on vehicle (no CI below 0), and "radar needed" on some held-out LiDAR-failure rows | "Once both are trained for sensor failure, radar adds to camera + LiDAR where LiDAR fails, including conditions not seen in training." Supports claim 2 |
| Gains only on seen rows | "Robust training fits our simulator." No transfer claim |
| Both columns gain about the same, so the margin is unchanged | "Radar's margin is not a training artefact." Neutral |
| full_dropout margin shrinks to about C+R − C (≈ +0.06 VRU) under A or C | Expected (section 1). The clean-trained +0.379 is mostly C+L's missing camera fallback. The paper must say so |
| **C+L+R_r still below C+L_r on vehicle under LiDAR weather** | **Weakens the paper:** adding radar costs vehicle AP when LiDAR degrades, even with a robust recipe. Claim 2 narrows to VRU and LiDAR-absent rows, or is dropped |
| **Extended set: C_r closes the gap to C+R-tok_r on camera-degraded rows** | **Weakens claim 1** ("C+R is best"): radar's value would then hold only against a clean-trained camera |

## 7. Fixed before any run, and not covered

- **Fixed.**
  - Training setup:
    - fold fifth, seed 0 (also the dropout and assignment seed);
    - 25,000 steps, final weights;
    - C+R-GRT's recipe otherwise, with the released camera-only init;
    - inputs as `docs/designs/v5-extra-lidar.md` §2.1;
    - front end `cl_r_grt`.
  - The rules of the chosen option:
    - dropout p_md 0.5, uniform over the column's modalities, per sample;
    - mix 25 % clean / 75 % assigned seen condition;
    - the seen / held-out table of section 2.
  - Stops:
    - `sbev.v5x_guard` with rate floor 0.25 steps/s;
    - neighbour guard: stop below 15 GB free or at a tenant's +10 GB, with 3-sample confirmation; 30 min off a card after a real stop; start only with ≥ 50 GB free; no shared compute;
    - 35 GB training cap, 45 GB forward cap.
  - **A new ledger line `v5r`**, approved and stop amounts set by Po-Lin. The `v5x` line (64.36 of 68) is not used.
  - Scoring rule and words as section 6.
- **Not covered.**
  - Other folds and seed 1.
  - Hahner fog, filtered LiDAR (`f_*`, `g_*`), L-only, R-only.
  - The token front end for C+L+R.
  - Real-world benchmark forwards (an option: about 0.9 GPU-h, as `rwdet`).
  - The v5 claims D1 to D3.
  - Any use in the paper's claims before the result exists.

## 8. Recommendation (Po-Lin decides)

- **Option C (dropout + degradation augmentation), minimum pair: C+L and C+L+R-GRT (occupancy map).**
  - It is what "training with degradation data" means for a fusion model in practice.
  - It costs no more than B.
  - It tests the dropout hypothesis on full_dropout and the degradation question on held-out rows.
  - Attribution (A alone) is a later, cheaper follow-up only if needed.
- **The extended set (C, C+R-tok) waits.** It needs the single-sensor non-goal lifted and about 26–48 GPU-h more. Raise it after this result, not now.
- **Budget line to ask for:** `v5r`, approved **56 GPU-h**, hard stop **62**, CPU and NAS as section 4.
- **Order.**
  1. The 52 GPU-h item (C and C+R-GRT on central and ptbreeze) runs first on GPUs 2–3. It extends the primary table, which matters more for the paper.
  2. In parallel, after approval, Eng writes the code (new files only: a robust trainer wrapping `sbev/train_v5.main`, the assignment, rows-only builders) and runs the CPU / A6000 data build.
  3. v5r then trains on GPUs 2–3.
  - L-only is not trained, as main recommends.
- **Not estimated.**
  - Robust training's step rate (more reads per draw).
  - The camera physics CPU time on 35 traces, and whether pinhole frames must be re-extracted from the raw video (the NAS read is then about 0.5–0.8 TB).
  - The A6000 queue for Depth Pro.
  - Waits for a quiet card.
