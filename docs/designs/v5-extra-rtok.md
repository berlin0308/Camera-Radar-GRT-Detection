# v5 extra 1: C+R-tok, a fusion column on GRT's decoder tokens (pre-registration, 2026-11-15)

Status: **pre-registered before any C+R-tok weight or score exists.**
- Exploratory and descriptive: a v5 addendum with no bar and no outcome word. Protocol v5's claims D1 to D3, its columns, constants and `configs/v5_detection.yaml` (sha256 `ceca7e99…`) are unchanged, and C+R-tok enters none of them.
- Asked by Po-Lin ("我覺得值得試 幫我新增v5 extra 第一個就測這個", via main). Budget 15 GPU-h, hard stop 20, on ledger line `v5x` ("同意 15 GPU-h", via main, 2026-11-15).
- Code: `sbev/model_v5x.py`, `sbev/data_v5x.py`, `sbev/train_v5x.py`, `sbev/forward_v5x.py`, `scripts/run_v5x_tok.sh`, `scripts/v5x_tok_contrast.py`; tests in `tests/test_v5x_tok.py`.
- Final folds (`bike/edgewood.*`, `outdoor/shadyside.west`) are never opened: their token folders exist, and every read goes through `refuse_final`.

## 1. Question

Does the fusion network gain when its radar branch reads GRT's occ2d decoder tokens instead of GRT's 1-channel probability map?
- **Why ask.** The radar-only R-tok head beat R-map on VRU near by about 2.7× on fifth: 0.564 against 0.206 (PR #55, `docs/designs/r-tok.md`). Every v5 fusion column sees only the map.
- **Main's interim raw AP** (fifth, seed 0; `v5_interim_raw_ap_fifth_s0.md`):
  - On clean VRU near, C+R-GRT has 0.854, below C+R-CFAR-1's 0.878.
  - On the vehicle class, every fusion column is at or below C whenever the radar is weather-degraded.

**This is not a test of the occupancy output's null space.** That was R-tok's question, controlled by R-logits. C+R-tok's adapter is a learned linear map, so it can represent the map input too. Its trainable radar parameters (about 0.5 M) are more than C+R-GRT's (none before `bev_compressor`).

## 2. The column

C+R-tok is identical to C+R-GRT in every respect (`sbev/model_v5.py`, `sbev/train_v5.py`) except the radar input and its adapter.
- **Same frame.** It reads the same frame as C+R-GRT: the decoder tokens of the radar row that C+R-GRT's map comes from. Token row r = row r of `radar_bev/clean/<trace>/prob.npy`.
- **Token input.** fp16 tokens [1024, 512] are read for that frame: 64 azimuth × 16 range patches, token index `a * 16 + r` (`docs/designs/r-tok.md` section 3).

### Adapter (`TokToCart`, outside `model.net`)
1. **Normalisation.** LayerNorm over the 512 dimensions of each token, with affine terms.
   - R-tok's first layer is a 1 × 1 conv followed by a batch norm.
   - Here the normalisation comes first and is per token, because the fusion micro-batch is 8 and train and eval must behave alike.
   - R-tok's two position channels are dropped: the polar-to-Cartesian warp in step 3 places each patch.
2. **Linear read-out.** A 1 × 1 conv, 512 → 16 × 4 × 16 = 1,024 channels, then R-tok's depth-to-space (`detect.rtok.depth_to_space`) to a polar map [16, 256, 256].
   - That map has 256 azimuth columns (native × 4 pooled) and 256 native range bins.
   - It is GRT's own read-out (a linear map from each token to its 16 × 16 cells) with 16 features per cell instead of one logit, at R-tok's 4 × 16 sub-patch layout.
   - Default PyTorch init.
3. **Warp.** Bilinear from polar to the Cartesian grid, the same warp as C+R-GRT's `RadarToCart` (`align_corners=True`, zero outside), at the 256-column azimuth spacing.
4. **Entry into Segnet.** The 16 channels enter through Segnet's own metaradar path (`use_metaradar=True`, 16 channels, height bin `META_Y = 4`), the path C+R-CFAR uses with 4 of its 16 channels filled.
   - So `bev_compressor` has C+R-CFAR's shape, and it is re-initialised as in every v5 radar column.
   - C+R-GRT's non-meta path cannot take features: it sums the radar over height and clamps it to [0, 1].
5. **Absent radar.** `keep_rad = 0` (the radar-absent row) zeroes the adapter output, the same rule as every v5 radar column.

### Everything else is C+R-GRT's
- The released camera-only init (`sbev/released_init_v5.py`; the adapter is new and default-initialised).
- The 3-channel segmentation, centre and offset heads, and the loss and its log-variances (`sbev/loss_v5.py`).
- The VoxelNeXt targets.
- The recipe: 25,000 steps, micro-batch 8 × accumulation 5, AdamW 5e-4, OneCycle, clip 5, bf16 autocast, clean frames only (R0), uniform draws and flips from the seed, no speed-up.
- `sbev/train_v5x.py` runs `sbev/train_v5.main` itself, with the column, the model and the dataset swapped in. The recipe is therefore the same code, not a copy.
- Run directory: `$V5_ROOT/v5x/runs/cr_tok_fifth_s0`.

## 3. Inputs (no new extraction for training)

| Rows | Token source |
|---|---|
| fifth fusion training, 43,680 clean frames | 37,413 rows from the T2 cache `grt_tokens/occ2d_small/scale/clean/<trace>/{tokens,rows}.npy` (31 GRT training traces), 6,267 from the full clean caches of `shadyside.central` and `ptbreeze.*` |
| fifth validation, 1,113 frames | full clean caches |
| test, clean, night S1–S4, the 16 `_rc` rows, camera-absent | `grt_tokens/occ2d_small/clean/outdoor/fifth` (radar is clean on these rows) |
| test, rain, snow, mud S1–S4 | `grt_tokens/occ2d_small/v5/<cond>/outdoor/fifth`, from eng-det-protocol's R-tok weather run under `configs/degradation_v5.yaml` (reused, stamped `v5_degradation.json`) |
| test, smoke S1–S4 | **new:** `grt_tokens/occ2d_small/v5x/smoke_s<k>/outdoor/fifth`, `bev/grt_tokens_rows.py` under `configs/degradation_v5.yaml` on the 2,725 test label rows (about 5 GPU-min) |

**Why smoke is extracted.** Smoke radar is not clean. Its path attenuation (5 to 90 dB/km) changes the stored GRT map: on fifth row 1000, smoke S4 differs from clean by up to 204 of 255 levels, and the radar-only heads move on smoke rows. Smoke's terms are the same in v4 and v5, so its v5 maps are links to v4's.

**Checks before training and before the forward (`check_tokens`).**
- **Same frame.** For every trace, one row of each source: `sigmoid(Wt + b)` with GRT's frozen unpatch, rearranged to the 1,024 × 256 grid, must match the stored probability map of that variant to within 3 of 255 levels. This proves the token is the same frame (and the same degradation) as C+R-GRT's map.
- **Rows exist.** Every training, validation and test row exists in its source.
- **Weather stamp.** The weather and smoke folders carry the sha256 of `configs/degradation_v5.yaml`.

## 4. Runs, rows and the report

- **Folds and seeds.** Fold fifth, seed 0 only.
- **GPU.** Training on GPU 2 (Blackwell, the GPU type of every v5 fusion column), refused below 0.55 steps/s after 200 steps. GPU 3 is never used.
- **Forwards.** Detections only (no occupancy logits; no Chamfer is reported) on the fold's 2,725 test label rows, under the same 39 row names as every v5 radar column, plus `val_clean` (the labelled validation rows, for the NMS radius).
  - Rows: clean; night S1–S4; the 16 `_rc` rows; rain, snow, smoke and mud S1–S4; camera-absent and radar-absent.
  - Output files: `det/cr_tok/<row>/<trace>/det.npz`.
- **Scoring.** `scripts/v5x_tok_contrast.py` uses `eval/v5_score.py`'s `Fold`: det-v1 matching, NMS radius per column on its validation rows, paired 10 s block bootstrap (2,000 resamples), scorings S0 to S3, labels `det-gt-v1-dev`.
  - The table has the same layout as the interim table (`docs/results/v5-interim-fifth-s0.md`), for VRU near and for vehicle near.
  - Per row it gives AP of C, C+R-GRT, C+R-tok, C+R-CFAR-1 and C+R-CFAR, then the paired differences with S0 95 % CI and the range of the S0 to S3 points:
    - C+R-tok − C+R-GRT (the comparison this addendum is for);
    - C+R-tok − C+R-CFAR and C+R-tok − C+R-CFAR-1;
    - C+R-tok − C.
  - C+R-CFAR enters only if its fifth seed 0 detections exist when the score runs; otherwise the report says so.
- **Words.** No PASS, KILL, "GRT needed" or "good enough". The report states each difference with its CI, labels it "interim: one fold, one seed, descriptive", and states the skill floor (prior + 0.05).

## 5. Cost (ESTIMATE until measured)

| Step | GPU-h |
|---|---|
| Smoke-row tokens (4 × 2,725 frames at about 37 frames/s) | 0.1 |
| Smoke run of the trainer and the forward (crash test and speed) | ≤ 0.2 |
| Training, 25,000 steps at 0.55 to 0.6 steps/s (C+R-GRT measured 0.58 on a Blackwell) | 11.6 to 12.6 |
| Forwards: 39 shards × 2,725 frames plus validation (C+R-CFAR-1 took 0.57 h for 106,353 frames) | 0.6 |
| **Total** | **about 12.5 to 13.5** (budget 15, stop 20) |

Every GPU step is booked on `v5x`, which is a separate ledger line (`sbev/budget.py` `OWN_LINES`). The driver checks the line against the stop of 20 before each GPU step and stops if the measured rate projects past 20.

## 5a. Measured before training (2026-11-15, recorded before any C+R-tok score)

- **Token check (`bash scripts/run_v5x_tok.sh check`).** 91,118 token reads over 17 radar variants were checked.
  - Every row exists.
  - `sigmoid(Wt + b)` matches the stored GRT map to within 1.02 of 255 levels on 2 rows of every (variant, trace): 38 clean traces, and fifth's rain, snow, mud and smoke S1–S4.
  - The smoke tokens therefore carry the same degradation as the stored smoke maps.
- **Smoke tokens.** 4 × 2,725 rows in 60 to 84 s each on GPU 1.
- **Smoke run (GPU 2).** 3 training steps, then the val (2 × 8 frames) and test (39 shards × 8 frames) forwards. Everything ran.
  - 42.7 M parameters; 6 tensors re-initialised (the three log-variances, `bev_compressor.0.weight`, and the last segmentation conv's weight and bias). These are C+R-CFAR's, with the adapter outside `net`.
  - 99.97 % of the training frames carry VoxelNeXt targets.
  - The run records `nc_derived: true`, plus the v5 weight hashes and the four v5x files.
- **Loader.** 36.5 frames/s with 10 workers on a cold cache (C+R-GRT's map loader: 87.8). The recipe needs about 23 frames/s at 0.58 steps/s.
- **Ledger.** `v5x` at 0.16 GPU-h after the tokens and the smoke run.

## 5b. Order of runs (dated line, 2026-11-15)

- **Phase 1c deferred.** Po-Lin moved C+R-tok ahead of v5 Phase 1c ("可以改先C+R-tok 训练完成嗎？其他的s1 先不用吧", via main): seed 1 of C+R-GRT and C+R-CFAR on fifth is deferred, not cancelled (`docs/designs/v5-detection-first.md` 17.8).
  - D1 on fifth reads NOT DECIDED until seed 1 exists.
  - 17.3 reports its sampling interval without the seed term.
- **Training started.** C+R-tok trains on GPU 2 from 07:33 Taipei on 2026-11-15.
  - GPU 2 shows about 15 GB held by a process outside this container.
  - If the guard stops the run below 0.55 steps/s over 30 min, it restarts on GPU 3 after C+R-CFAR s0 has finished (`V5X_GPUS=3`).
- **Guard stop and resume (dated line, 2026-11-15, main).**
  - **The stop.** At 11:38 Taipei the guard stopped the run at step 8,700: 0.543 steps/s over the last 1,842 s (cumulative 0.598).
  - **The cause.** About 20.7 GB on GPU 2 is held by another tenant's process, invisible from this container. It was about 15 GB at 07:33. It is not a fault of this run.
  - **The resume.** Main chose to resume on GPU 2 rather than wait for GPU 3, which would cost about 5 h against Po-Lin's priority. At 11:57 the run resumed from `last.pt` (step 8,500), on GPU 2, with **the rate guard lowered to 0.45 steps/s for this run only** (`V5X_MIN_RATE=0.45`).
  - **What is unchanged.** The recipe, the weights path and the seed are unchanged. The 200 steps between the checkpoint and the stop are re-run from the checkpoint.
  - **Below 0.45.** The guard stops the run, and main decides; nothing is re-routed automatically.
  - **Effect on extra 2.** C+L, started on GPU 2 at 11:42, was stopped at about step 500 (0.23 GPU-h, booked) and set aside. It restarts from scratch on GPU 3 after C+R-CFAR s0. C+L+R follows C+R-tok on GPU 2.
- **Second guard stop, wait for a free Blackwell (dated line, 2026-11-15, main, options A then 2).**
  - **The stop.** At 15:40 Taipei the 0.45 guard stopped the run at step 15,100: 0.384 steps/s over the last 1,822 s. `last.pt` is at step 15,000. The other tenant on GPU 2 then held about 28.1 GB.
  - **The resume.** Main first chose GPU 3 once C+R-CFAR s0 (Phase 1a) had ended (option A). When Phase 1a ended at 15:57, another tenant took GPU 3 (about 1.4 GB, 98 % utilization). So at 16:03 main switched to an open-ended wait on both Blackwells (option 2): the run resumes on the first of GPUs 2 and 3 to be free (under 2 GB and 0 % for 10 min), from `last.pt` (step 15,000), with the rate guard back at 0.55 steps/s. The 100 steps between the checkpoint and the stop are re-run.
  - **Budget.** Extra 1 is capped at 15 GPU-h; if the projection passes 15, the run stops and main decides; the floor is not lowered. At the move, extra 1 had 7.94 GPU-h booked (the v5x line 8.36), projected about 13.7 at 0.55 steps/s with the forwards.
  - **How the cap is enforced.** The driver's train pre-check adds a fixed 13 GPU-h margin (a whole run), which a resume at 8.36 booked cannot pass under the stop of 20. So the driver runs with `V5X_STOP_H=21.4` for that check only, and a second `sbev.v5x_guard` (rate 0.55, stop 15.42 on the line, i.e. extra 1 at 15) stops the trainer. The forwards run with the stop at 15.42. Chain: `$V5_ROOT/v5x/logs/chain_b.sh` (tmux `v5x_chain`).
  - **Effect on extra 2.** C+L takes the second Blackwell to be free, or the C+R-tok GPU after C+R-tok, whichever comes first (`chain_b_side.sh`, tmux `v5x_side`). C+L+R starts after the C+R-tok score, on whichever GPU frees first. If neither GPU is free by 22:00 Taipei, main is told.
- **Resume on a shared GPU 2 with neighbour guards (dated line, 2026-11-16, Po-Lin via main).**
  - **Why.** No Blackwell was free from 15:57 to 02:43: GPU 2 at about 20–29 GB and 45–91 %, GPU 3 at about 1–14 GB and 97–99 %, all from other tenants. Main told Po-Lin at 22:00.
  - **The approval.** Main asked Po-Lin: "Raise Extra 1 to 17 GPU-h and start C+R-tok on GPU 2 now?" He answered "Yes, run GPU 2" (11/16, about 02:45 Taipei).
  - **First start.** At 02:43 the run started on GPU 2 with the floor at 0.35 steps/s and a cap of 17. At 02:45, before it had trained a step, it was stopped by Eng (2 min booked) so that it could restart with the guards below.
  - **Po-Lin's priority (via main, 11/16).** His words: "我根本不在乎預算什麼的 我只怕不小心中斷別人的 導致被討厭" (he does not care about the budget; he only fears interrupting someone else's job by accident). So the other tenants come first.
  - **The guards (from 02:50).**
    - **Memory.** Our memory is bounded at 35 GB with `torch.cuda.set_per_process_memory_fraction`. It is applied, without editing a hash-pinned file, by a `sitecustomize.py` on `PYTHONPATH` that queues the cap for the first CUDA use (`$V5_ROOT/v5x/logs/memcap/`). The bound covers PyTorch's allocator, not the CUDA context (about 0.5 GB).
    - **Neighbour.** Every 60 s a neighbour guard reads the card. If its free memory drops below 15 GB, or the other tenant's memory (card total minus our processes) has grown by more than 10 GB since our start, it stops our processes only. It then keeps off the card for 30 min. A start needs at least 50 GB free (35 + 15). Their processes are never touched. The trainer saves `last.pt` every 500 steps, so a stop loses at most 500 steps; a save on demand would need a change to the hash-pinned trainer.
    - **Rate.** The floor is **0.35 steps/s for this run only** (`V5X_MIN_RATE=0.35`). The driver's busy check is lifted for C+R-tok only (`V5_BUSY_UTIL=101`).
  - **Budget.** There is no stop on the projection below the hard stop of extra 1 = 20 GPU-h (Po-Lin accepts going past 17); main is told when the projection passes 17. The second guard's stop is 20.42 on the line (extra 1 at 20). At 02:50 extra 1 had 7.96 GPU-h booked. Chain: `$V5_ROOT/v5x/logs/chain_d.sh` (tmux `v5x_chain`), library `chain_d_lib.sh`.
  - **Extra 2.** C+L keeps the open wait for a free Blackwell: GPU 3 now (tmux `v5x_side3`), and GPU 2 once C+R-tok is off it (`v5x_side2`). C+L+R waits for the C+R-tok score. Both run with the same memory bound and neighbour guard, and only on a free card.
  - **Floor 0.25 (11/16, main).** With the tenant the run measured 0.27 steps/s (step 15,500 at 03:24), so the 0.35 floor would have stopped it. Main lowered the floor to **0.25 for this run**, on Po-Lin's stated priority and the clean neighbour numbers: our peak 30.6 GB under the 35 GB bound, the tenant's memory unchanged at 23.9 GB. Eng stopped the trainer at step 15,500 and it resumed from `last.pt` (step 15,500) at 03:29. The memory bound, the neighbour guard and the hard stop of 20 are unchanged. The driver's pre-check stop is now set per start to the line total + 13.05, its fixed whole-run margin; the hard stop is the second guard. Chain: `chain_e.sh`. At 0.27 the projection is about 18.4 GPU-h for extra 1.
  - **Let it finish (11/16, Po-Lin via main).** Main asked "Lift C+R-tok's 0.25 floor and 20 GPU-h stop so it can finish?" and Po-Lin answered "Yes, let it finish". The floor is now **0.10 steps/s** (it catches a hang or a near-stall only) and the hard stop of extra 1 is **24 GPU-h** (line 24.42). The memory bound, the neighbour guard and never touching other processes are unchanged. The running guards could not change their limits, so Eng restarted the run at the step-17,500 checkpoint (05:17); it resumed from `last.pt` (step 17,500) at 05:24 with no steps lost. The per-start driver pre-check (line + 13.05) needed no bump. Chain: `chain_f.sh`.
  - **False neighbour stop (05:17).** When Eng stopped the trainer at that checkpoint, the neighbour guard read our exiting process's 36 GB (no longer listed, not yet released) as the tenant's ("tenant 59.6 GB", from 23.9) and recorded a stop. The tenant stayed at 23.2 GB. The guard now checks only while a process of ours runs and is listed on the card. The 30-min wait was not kept, since the stop came from our own exit.
  - **Peak memory.** 36.3 GB per process in nvidia-smi: the 35 GiB allocator bound plus the CUDA context (about 1 GB). The card's free memory stayed at 37.7 GB or more.
  - **What is unchanged.** The recipe, the weights path and the seed are unchanged. The 100 steps between the checkpoint and the 15:40 stop are re-run.
  - **Real neighbour stop (08:11).** The tenant on GPU 2 grew from 23.2 GB to 33.5 GB (+10.2 GB, past the 10 GB limit) and stayed there after we left. The guard stopped our trainer near step 20,800; it resumed at 08:43 from `last.pt` (step 20,500), 30 min later, with 63.8 GB free.
  - **False neighbour stop (09:12) and the guard fix.** At the step-21,000 validation, nvidia-smi listed our trainer at 11.4 GB against 30.6 GB a minute before, while the card total rose by 3.4 GB. The guard read 22.6 GB of ours as the tenant's ("tenant 56.1 GB"). The tenant was 33.5 GB before and after. The stop came before the step-21,000 save, so the 500 steps since step 20,500 are re-run. The guard now (a) counts our peak when our listing falls more than 2 GB below it, since the caching allocator does not hand memory back, and (b) stops on tenant growth only when it holds on 3 samples about 20 s apart. Free memory under 15 GB still stops us on one sample. The 30-min wait was kept (restart at 09:43). C+L's guard on GPU 3 was replaced by the same fixed guard (`guard_cl_standalone.sh`).
  - **Real neighbour stop (12:27) and the finish.** The GPU 2 tenant grew from 34.2 GB to 45.6 GB and the card's free memory fell to 15.3 GB, under the 15 GB line; the guard stopped our trainer at step 24,100 (last.pt at 24,000). After 30 min off the card it resumed at 12:59 and finished all 25,000 steps at 13:53 (extra 1 at 17.19 GPU-h).
  - **Forwards and the 35 GB bound (11/16).** The first val forward (batch 16) ran out of memory at 13:56 under our own 35 GiB bound (24.85 GiB allocated, 5.86 GiB reserved but unallocated, 5.25 GiB asked; the card still had 20.8 GB free, so no tenant was affected). The forwards were re-run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (an allocator setting; the code, the weights and the outputs are unchanged) and finished at 16:26: val 778 frames, test 106,275 frames (39 rows), extra 1 at 19.63 GPU-h.
  - **detect/rtok.py on master (audited 2026-11-17).** Master's #58 (bc055d2f) changed detect/rtok.py, whose whole-file sha256 the cr_tok and c_l runs recorded (`V5X_FILES`, `V5XL_FILES`), so a forward from master would have refused them. Every top-level statement of the two versions was compared with `ast.dump`: only `cmd_score` (R-tok's own scoring CLI) changed, `score_setup`, `load_head`, `PAIRS` and `score_dets` were added, and nothing was removed; `depth_to_space` and `unpatch`, the only names the v5x code imports from it, the module constants and the imports are identical. The pair (master's hash, the recorded hash) is listed in `sbev/v5x_equiv.py`, and the v5x forwards compare the recorded hashes up to that pair only. `tests/test_v5x_equiv.py` repeats the AST comparison from git history and dry-runs the forward check of both trained runs. A resume from master would still refuse, which does not matter for these finished runs.

## 6. Not decided here

- Other folds and seed 1.
- R-tok-style radar-only heads on fusion rows.
- Unfreezing GRT.
- Token-level weather augmentation.
- Any use of C+R-tok in Table 5 or in the paper's claims.
