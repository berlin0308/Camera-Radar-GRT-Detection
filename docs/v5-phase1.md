# Protocol v5 Phase 1 code (Eng, 2026-11-13): network, init, loss, loader, trainer, forwards, driver

Branch `eng/v5-phase1-code` from master 002989b. Design: `docs/designs/v5-detection-first.md` sections 3.1, 3.3, 5.2, 12; constants: `configs/v5_detection.yaml` (sha256 `ceca7e99...`, unchanged; the trainer refuses any other). Po-Lin approved Phases 1a-1c (about 102.5 GPU-h) on 2026-11-13 via main. **No Phase 1 run has started.** The runs wait for (a) the det-v1 freeze and (b) main's check of this PR; main then writes `$V5_ROOT/phase1_go`, without which the driver refuses to start. Speed-ups are all off (no `sbev.fast_lift`, no `torch.compile`, no DDP; Po-Lin). Track A's `code_hashes()` fingerprint is still `c37e0a77cc5f`; no hashed file changed.

## Files (all new, except two registrations)

| File | What |
|---|---|
| `sbev/model_v5.py` | `SimpleBEVDet(SimpleBEVOcc)`: the official segmentation head's last conv widened to 3 channels (occupancy, VRU, vehicle). The forward is Track A's line for line and returns `occ` [B, 638, 256] (channel 0 resampled to the polar FOV exactly as Track A), `seg` [B, 3, 224, 384], `centre` [B, 1, 224, 384] (official head, sigmoid) and `offset` [B, 2, 224, 384] (cells, not decoded). Adds the new learned `mask_weight` |
| `sbev/released_init_v5.py` | the same release and sha256 as Track A; the re-initialised set is `bev_compressor`, the widened last segmentation conv, and the three loss log-variances (see Decisions taken). The centre and offset heads, the rest of the segmentation head, the decoder and the encoder load |
| `sbev/loss_v5.py` | occupancy = Track A's `official_ce`, imported unchanged; masks = BCE pos_weight 2.13 with `mask_weight`; centre = the official balanced MSE; offset = the official masked L1 on the footprint union. Object terms only on samples whose frame a VoxelNeXt run covered |
| `sbev/data_v5.py` | `SourcesV5` = Track A's `Sources` reading `$V5_ROOT` (rebuilt rain / snow / mud radar rows, links for the rest; V4_ROOT is never set), the GRT-5 input (`prob_mean` of `sbev/grt5.py`), VoxelNeXt targets (`sbev/targets_v5.py`), and the radar-clean row specs `<family>_s<k>_rc` |
| `sbev/train_v5.py` | Track A's recipe with its constants imported from `sbev/train.py`: clean frames, uniform draws, AdamW / OneCycle, clip 5, 8 x 5, 25,000 steps, bf16, seeded flips. Logs every term and every log-variance. Records the v5 code hashes, the config sha256, the target coverage and `speedups: all false`. Resumes from last.pt. `--smoke` = 3 steps |
| `sbev/forward_v5.py` | occupancy logits in the scoreboard layout on the v5 store, plus pre-NMS `det.npz` (`sbev/det_decode.py`). Val: occupancy on every clean validation frame (cd_min); detections on det-v1's labelled validation rows (`sbev.gate_v5.forward_rows`). Test: the 21 rows; radar columns also get the two failure rows and the 16 radar-clean rows |
| `scripts/run_v5_phase1.sh` | `phase 1a|1b|1c <gpu>` / `column ...`: train, val forward, test forward per column, in the design's order (1a C, C+R-GRT, C+R-CFAR; 1b C+R-GRT-5, C+R-CFAR-1; 1c seed 1 of C+R-GRT, C+R-CFAR). Booked on the `v5` line; stops before the line passes 124 GPU-h (Phase 0's 11.01 + 102.5 + 10 %). Refuses a GPU that is not a Blackwell (rule 15: one GPU type, as Track A) and starts only with `$V5_ROOT/phase1_go` |
| `sbev/common_v5.py` | the new files (and `sbev/forward.py`, whose quantiser the forward reuses) join `code_hashes_v5()`; no planned file is left |
| `tests/test_v5_phase1.py`, `tests/test_driver_failures.py` | see Verification |

## Decisions taken in the code (for main to check)

1. **Log-variances start at 0.** The config says `log_variance_init: 0` ("all log-variances start at 0"), so the init re-initialises ce_weight, center_weight and offset_weight to Segnet's constructor value 0 and does not take the release's values (ce -0.689, centre -4.281, offset 1.091). Track A took the release's ce_weight, so v5's occupancy term starts with a different weight than Track A's. To follow Track A instead, drop `LOG_VARIANCES` from `reinit_prefixes`; it is one line, and must be decided before the first run.
2. **The mask term's form is ASSUMED:** 10 x BCE / exp(mask_weight) + 0.5 mask_weight. This copies the official segmentation term, because the official recipe has only one segmentation BCE and the design adds a second.
3. **Micro-batches with no covered frame** leave out the object terms and their log-variance terms; otherwise 0.5 w with no data term pulls w down. After the Phase 0 gap run, 13 training rows have no targets (coverage 1.000 at 3 decimals), so this almost never happens.
4. **Seed in the detection layout:** seed 0 writes `det/<column>/<row>/<trace>/det.npz` exactly as the config's `store_layout` says; seed 1 writes under `det/<column>_s1/`.
5. **Which code a trained run is pinned to:** the run records every v5 hash, but its resume and its forwards compare only `weight_hashes_v5()`: `code_hashes_v5()` without the forward, decode, scoring and gate files and the registry (`NOT_WEIGHT_FILES`). The planned scorer additions to `sbev/gate_v5.py`, or a decode fix, therefore never strand a trained run. Forward shards record the full v5 fingerprint.
6. **Smoke runs** go to `$V5_ROOT/smoke_runs` unless `--run-root` is given, and a `trained.ok` of the other kind is refused, so a smoke can never make a formal run skip.
7. **GPU type:** the driver refuses the A6000s, so every v5 column trains and forwards on the Blackwells (GPUs 2-3), the type Track A used. The design's unit cost (13 GPU-h per column-fold) is for GPU 3.

- **Heads on A6000, Po-Lin 2026-11-13:** the section 7 radar-only heads (`run_v5_phase1.sh heads`, see `docs/heads-a3.md`) run on the A6000s, while every fusion column keeps the Blackwell-only check.

## Verification

- `tests/test_v5_phase1.py` (10 tests, 3 need a GPU and ran on GPU 1):
  - The loss terms equal the official functions (`balanced_mse_loss` exec'd from the vendored `train_nuscenes.py`, `utils.basic.reduce_masked_mean`).
  - Frames without targets contribute occupancy only, and one covered sample's object terms equal that sample alone.
  - Row specs, test rows (21 for C, 39 for radar columns) and the detection paths.
  - The config sha256 and the GRT-5-on-fifth-only guard; no speed-up appears in the v5 code.
  - Every Phase 1 file is in `code_hashes_v5()`, Track A's fingerprint is unchanged, and no Track A file imports v5 code.
  - **The occupancy output of `SimpleBEVDet` is bitwise equal to Track A's `SimpleBEVOcc` with the same weights.**
  - The output shapes and centre range, the init's re-initialised set, and a training-mode backward reaching every new head.
- `tests/test_driver_failures.py`: the generic failure / done-line checks, plus three new ones: no go file runs nothing, an A6000 is refused, and the phase order and seeds are right.
- Full suite: see the PR.
- **Smoke step** (A6000 GPU 0, scratch `V5_ROOT` whose `cache` links to the real v5 cache, so nothing was written to the formal store):
  - C+R-GRT-5 trained 3 steps in 120 s; C+R-CFAR trained 3 steps in 122 s.
  - Every training frame has VoxelNeXt targets: 43,680 frames, coverage 1.000.
  - All loss terms are finite and fall over the 3 steps.
  - GRT-5 val and test forwards with `--limit 4` took 145 s: 42 logit shards and 41 det files, including the radar-clean rows. A det file holds 60 detections per frame from the untrained model (the top-K cap), all inside the grid.
  - After the review fixes, C+R-GRT trained 3 steps into `smoke_runs` and its val forward passed the weight-hash check (175 s).
  - Booked 0.26 GPU-h on `v5` in all, covering the smokes and the GPU unit tests (the line is now 11.27).

## Not in this PR

- The radar-only heads of section 7 (R-GRT, R-CFAR-5 / -1 / occupancy-only, R-GRT-5 mean / max, R-RA; about 10 GPU-h of Phase 1a). Amendment A's head code is not on master; it needs its own small PR.
- The v5 scorer additions of section 4.6 (D1-D3 rules, guards, GT-source split, nuScenes-style AP, label and config hash check) and the recipe-gate reading of the forwards (`sbev/gate_v5.py` has the rule and the prior; it does not read `det.npz` yet). Both are CPU work, and needed before any v5 AP.
- C+R-RA (Phase 2 option) works in the code (kind `ra`) but is not in any Phase 1 list.
