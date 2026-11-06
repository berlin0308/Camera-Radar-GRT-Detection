# Baselines on the corrected split: design

Status: Eng lane, package `eng/baselines-clean-split`, Po-Lin's decision of 2026-11-05. Budget for this package only: 100 GPU-hours, 300 GB of new disk. Nothing here changes a claim, and the claim gate stays `PROPOSED: not adopted` (as written; adopted at `cd_min` (Po-Lin, 2026-11-07; gate logic unchanged)). Names: `raa_*` is CAPRA, `ralf` is GRLF. Reviewed by fresh-context `egm-design`, `egm-codebase-details` and `egm-implementation-readiness` before any new score; "Review" at the end says what changed.

## Question

What does a fair comparison look like when every method and baseline is trained and scored the same way on the development folds, with no final-trace frame in any run? The goal is the table, whichever way it comes out. A second question comes with it: how much did the final-trace frames in the old runs matter?

## Protocol revision

**Protocol v3.1 (clean split).** The cause of the revision is one thing: a development-fold run must not train, validate or pick a threshold on a frame of `outdoor/shadyside.west`, `bike/edgewood.back` or `bike/edgewood.out`. Item 1 already said this; the code did not do it. The enumerated consequences and additions, item by item, go into `docs/experiments.md` before any score:

| v3 item | Change |
|---|---|
| 1 | Enforced. Found after v3 results had been seen |
| 3 | The fold's frames lose the final traces: 39–45 % of rain, snow and smoke frames. Sampler and mix unchanged, so frames repeat more |
| 6 | "The same 1,500" becomes all remaining validation frames: 1,113 / 1,057 / 874. C+L has no R1 (below). An unanchored head's R1 may use a wider grid (below) |
| 7 | Seed 0 first; seed 1 only as budget allows |
| Rows, every GT row | Every 4th GT row on test, for all methods, to fit the disk budget. A subset of the old store's rows |
| 11 | Not run: no Table 5 head here |
| Added | Operating points F-max (already in the scoreboard) and `cd_min` (new, below). Methods in "Methods" |

Old results stay where they are, unchanged, and are disclosed as trained with final-trace frames.

## Paths by which a final trace reaches a development run

Found by reading every `fold_items`, `locations`, `HELD`, `TRAIN` use and every hard-coded trace name; row lists and metadata only.

| Path | Used by | Reached final traces? | Decision |
|---|---|---|---|
| `fusion/token_adapter_scale.fold_items` | RAA, RALF, T2, T2+L, `detect/head_v3`, `eval/t2_threshold_diag` | yes: 4,177 train frames, 745 validation frames before the cut to 1,500 | filter |
| `fusion/train.py`, `fusion/pick_threshold.py`, `fusion/pick_mask.py`, `eval/radar_threshold.py`, `eval/resid_threshold_check.py`, `fusion/evidential.py` `train_traces` | every `fusion/train.py` run: `pp_b1_mix`, `pp_b2_raf_v2`, `avail_unet`, sweep; their thresholds and masks | yes, with a time split on them | filter: `dev_train_traces` |
| `fusion/token_adapter.py` `TRAIN`, `fusion/token_adapter_lidar.py` `TRAIN`, `eval/availability.py` `TRAIN`, `eval/selector.py` `ALL7` | pilots and old statistics | yes | filter the list |
| **Warm start of RAA (R+C+L)**: `fusion/raa_protocol.py:323` reads `DATA/results/fusion/raa_rc_*/adapter.pt` | RAA (R+C+L) | **yes, through weights**: the old parent trained on final frames, and no frame guard can see this | `--run-root` is required, the parent is resolved under it, a missing parent raises, the parent's sha256 goes in `run_config.json`, tested |
| **Weights and thresholds read back**: `scoreboard/forward.py:66,254`, `defs.run_dir` | scoreboard logits, R1 | yes, if left pointing at `results/fusion` | under profile v31, `runs/` only; every shard's `meta.json` holds the weights' path and sha256, and `v31_check` fails on any path outside `runs/` |
| `cache/t2_scale/assign/<trace>.npz` | `fold_items`, `token_adapter_lidar.items_of`, `defs.assign_rows`, `detect/openbox_pilot.py --rows-from-assign` | a final trace has its own file. Files are left as they are; readers skip them | none to the files. `frame_table` reads the final traces' row lists for the before / after count, row lists only |
| `scoreboard.defs.assign_rows` | fixed maps, scoreboard validation | no, already filtered | shares the guard |
| `detect/head_v3.py` `NEVER`; `detect/bev_box_head.py` | Table 5 heads; a west pilot, void and disclosed | no; not run here | shares the guard through `TraceCache`, not retrained |
| **`prob ≥ 3/255`, in code as R1's target**; `radar_tau` 3.5/255 in GRLF, 0.0137 in RAF (both `k ≥ 4` of 255) | R, R1, GRLF, RAF | chosen on 10/02 by `eval/radar_threshold.py` (0.01 on all three folds) with final traces in the validation frames | recheck below |
| **Recipe and hyperparameter selection.** L2u passed on a pilot trained on `HELD` minus fifth (`docs/experiments.md` 10/16); g1r descends from `avail_resid_g`, developed on `fusion/train.py` runs and development-fold test rows | CAPRA (R+C+L), GRLF | yes, indirectly | **not fixable here, disclosed in every table's caption.** The recipes stay, as the brief says. CAPRA and GRLF were iterated against these folds and the ports largely were not, so development exposure is unequal |
| `configs/calibration/camera_lidar.yaml` | `bev/camera_to_bev.py` (zero-shot C), `detect/camera_labels.py` | self-calibrated on 81 frames of the three handheld test traces, including `shadyside.west` | no effect here: `tc_*` comes from `camnet`, which uses no extrinsics. Finding, not changed |
| `augment/filter_check.py` | LiDAR filter behind `f_*`, `g_*` | `edgewood.back` among its traces | no effect here: `u_*` has no filter. Finding, not changed |
| `eval/lidar_clutter_cues.py` `--calib-trace` | a report of 10/15 | `shadyside.west` | report only; does not reach a run. Finding |
| `eval/availability.py` constants (`B10`, `TAU_*`) | `physics*` inputs only | some from such frames | not used by any method here |
| `bev/cfar_to_bev.py`, `bev/lidar_observability.py` | new data paths in this package | would, given the name | `refuse_final` on `--traces` / `--trace` |
| `scripts/sweep_jobs.py`, `avail_jobs.py`, `t2_scale_summary.py`, `run_t2_scale.sh`, `run_lidar_u.sh`, `make_subset_root.py`, `eval/figures.py` | generators, exporters and old figures, not rerun | not a development training or selection | allowlist with a reason in the test |

**Guard.** `fusion/dev_split.py` holds `FINAL_TRACES` (no torch import), `refuse_final(traces)` and `dev_train_traces(locations, fold)`. `TraceCache`, `Src`, `bev.grt_tokens_rows.rows_loader`, `cfar_to_bev` and `lidar_observability` refuse a final trace unless `IQ1M_FINAL_RUN=1` is set, which nothing in this package sets. A later final-fold run has to opt in on purpose. `fold_items`' default-deny does not read `np.load` paths directly elsewhere: `g1_protocol.py:240` and `raa_protocol.py:162` read `radar_bev` for the traces of their validation list, which the guard has already filtered.

**Test.** `tests/test_dev_split.py`:
- `fold_items` per fold has no final trace, opening a final trace's `assign` file raises during the call, and counts equal the published 43,680 / 1,113, 43,364 / 1,057, 42,341 / 874 (so a shared bug with `assign_rows` is not missed); its frames equal `assign_rows`;
- the guarded readers raise, and a final fold raises;
- a source scan: a file that names a final trace or walks `locations` by hand is routed through `dev_split` or on an allowlist with a reason, per file; `HELD` consumers included;
- `raa_protocol`'s parent resolves under `--run-root`, and a missing parent raises;
- `run_v31.sh` unsets `IQ1M_FINAL_RUN`, and no driver sets it.

These real-data tests must not skip in this package's verification.

## The inherited radar threshold

`prob ≥ 3/255` is a fixed constant in the code behind protocol v3 item 6 and in the scoreboard, but it was picked with final frames in the pool. The same `pick` recipe (same grid, the 8 variants of the stored `chosen_over`, up to 1,000 frames, `folds_s4` stride) was rerun on the corrected frames, development traces only, from R's cached validation maps (`scripts/v31_radar_recheck.py`):

| Fold | Frames | Mean Chamfer over the 8 variants at prob > 0.05 / 0.03 / 0.02 / 0.01 (m) | Argmin |
|---|---:|---|---|
| fifth | 1,000 | 1.161 / 1.106 / 1.078 / 1.028 | 0.01 |
| shadyside.central | 1,000 | 1.420 / 1.366 / 1.326 / 1.250 | 0.01 |
| ptbreeze | 874 | 0.917 / 0.888 / 0.864 / 0.828 | 0.01 |

**What this shows: the removed frames did not move the pick; it does not show 0.01 is an optimum.** 0.01 is the lowest value on the grid, as on 10/02, so a curve that keeps falling returns it, and the recheck could hardly have failed. As a validation-only sensitivity the recheck is repeated with 2/255 and 1/255 added; numbers in `reports/radar_threshold_recheck.json`, reported, and not used to choose anything. The constant stays, since changing it is a rule change for Po-Lin. I wrote this rule with only fifth's line read, so give it no decision weight.

## Frames, before and after

From the `assign` row lists.

| Fold | train before | train after | rain, snow, smoke before | after | val before | after |
|---|---:|---:|---:|---:|---:|---:|
| fifth | 47,857 | 43,680 | 4,851 | 2,948 | 1,858 | 1,113 |
| shadyside.central | 47,541 | 43,364 | 4,634 | 2,731 | 1,802 | 1,057 |
| ptbreeze | 46,518 | 42,341 | 4,250 | 2,347 | 1,619 | 874 |

**How sampling changes.** Rain, snow and smoke exist only on held-out traces, so the cut takes 39–45 % of them. `scenario_sampler` keeps the scenario mix, so draws per scenario do not change, and each remaining frame is drawn more often. `reports/frames.json` and the report's frame table give the exact frames and draws per frame, per fold and scenario. Steps, batch size and mix are unchanged.

**On fold ptbreeze, weather training is now all handheld.** With edgewood gone, every rain, snow and smoke frame comes from `outdoor/fifth` and `shadyside.central`, and every validation frame is handheld too. So old − new on ptbreeze mixes "fewer frames" with "bike platform lost from weather". The same fold's thresholds come from another platform.

**R1's frames.** v3's `val[perm(rng 0)][:1500]` now returns every remaining frame, in that order. GRLF-type early stopping reads the first 1,000 of it (874 on ptbreeze).

## Validation shares traces with training

Measured on the row lists: **49.5 % / 49.3 % / 48.5 % of sampler mass** (fifth, central, ptbreeze) falls on traces that also supply validation frames. This is the known issue `explore-det-semantics` reported for `detect/head_v3.py`, and the number matches for the same reason: it comes from the sampler, so it applies to every item-3 method, heads included. Rows are disjoint (first 85 % train, last 15 % val, 10 s gap) and a test checks that. It follows from items 1 and 3 as written. Consequence, reported and not changed: early stopping, R1 and F-max all use same-trace tails that a model trained next to, and untrained floors have no such exposure, so the bias can differ by column. The report gives its size: a report-only **selection gap** per column, fold and seed, the test metric at the chosen threshold against the best grid threshold on test frames. It selects nothing. A chosen threshold at a grid edge is flagged.

## Store, names, provenance

Everything new sits under `$IQ1M_DATA/scoreboard_v31` (`SCOREBOARD_ROOT`): `runs/`, `logits/`, `records/`, `curves/`, `cache/`, `reports/`, `manifest/`, `ledger/`, `logs/`, `repro/`. `SCOREBOARD_PROFILE=v31` (`defs.PROFILE`) selects `runs/`, columns and budgets. The old store and `results/` are only read. Literal examples: `runs/raa_rcl_central_s0/adapter.pt`, `runs/ralf_central_s0/best.pt`, `runs/cl_ptbreeze_s1/`. Under v31 a process refuses a `ROOT` equal to the old store.

Method names repeat in both stores, so a read has to show which: `load.records` takes `root=`, and `v31_report` passes it explicitly for each read.

**Provenance.** Each run writes `run_config.json` atomically: protocol tag `v3.1`, commit, traces used, sha256 of its train and validation row lists, recipe sha256, parent weights path and sha256, and whether it is final-free. Each v31 logit shard's `meta.json` holds `weights_path` and `weights_sha256`. `scoreboard/v31_check.py` refuses a record that does not trace to such a run.

## Methods

Every method at protocol v3's rows (31) and modes.

| # | Method | Column | Code | Trained | Modes | Thresholds |
|---|---|---|---|---|---|---|
| 1 | Fixed map, R (GRT), C, L | as the store | old store, read | no | own | as the store; L reference (rule 1). R also at F-max (old store) and `cd_min` |
| 2 | R (CFAR) | `rcfar` | `bev/cfar_to_bev.py` + `--degrade` | no | own | none: binary, library defaults |
| 3 | Floor, mean / max | `floor_mean`, `floor_max` | `scoreboard/v31.py`, CPU | no | CR, CLR | R1, F-max, `cd_min` |
| 4 | CAPRA (R+C), (R+C+L) | `raa_rc`, `raa_rcl` | `fusion/raa_protocol.py` | yes | CR, R; CLR, CR, R | R1, F-max, `cd_min` |
| 5 | GRLF (R+C), (R+C+L) | `ralf` | `fusion/g1_protocol.py` | yes | CLR, CR, R | R1, F-max, `cd_min` |
| 6 | C+L, no radar | `cl` | `g1_protocol`, `v31_cl.yaml` | yes | CL | F-max, `cd_min`; no R1 |
| 7 | Our port of entropy-steered fusion (Seeing Through Fog style) | `entropy` | `g1_protocol`, `v31_entropy.yaml` | yes | CLR, CR, R | R1, F-max, `cd_min` |
| 8 | Our port of reliability supervision (RAF style) | `raf` | `g1_protocol`, `v31_raf.yaml` | yes | CLR, CR, R | same |
| 9 | U-Net fusion | `unet` | `g1_protocol`, `v31_unet.yaml` | yes | CLR, CR, R | same |
| 10 | Seed 1 of 4–9 | | | if budget remains: CAPRA and GRLF first (it is what the old-vs-new read needs), then others | | |

A seed-1 column counts only as a whole method on all 3 folds. Headlines stay seed 0 for every method until seed 1 is complete for all of them. A method that must be cut is cut as a whole column and stated.

**Seed 1, as run (amended 2026-11-06, after seed 0's scores, driven by measured disk).** Seed 0 left 49 GB under the 285 GB stop. Measured test logits per seed at every 4th GT row: CAPRA and GRLF, all modes, 92 GB; C+L, entropy, RAF and U-Net 124 GB. So seed 1 runs CAPRA and GRLF, every mode, row and fold, on every 16th GT row (`plan.json` `seed_stride: {"1": 16}`, about 23 GB), and cuts the others whole (`reports/cuts.json`). A seed with its own stride is not a thinner column in the sense of the stop rules: its rows, modes and folds are complete, and its frames are a fixed subset of seed 0's chosen before any seed-1 score. It is read only as s1 − s0 on its own frames (`seed_gap.json`) and in old against new; headlines stay seed 0. `scoreboard.forward` refuses a call whose seeds have different strides. The change touches `scoreboard/forward.py`, so the gates are rerun under new roots (`V31_GATE_TAG`), and `plan.json` is rewritten only if they pass; the first run's gate reports are kept under `reports/gates_2026-11-05/`.

**Disk raised to 400 GB (Po-Lin, 2026-11-06, after the paragraph above).** GRLF seed 1 stopped at the 285 GB stop on its central forward. With 400 GB approved (stop 385), seed 1 of C+L, entropy, RAF and U-Net is restored at the same every 16th GT row (about 31 GB, about 7 GPU-h), so every method in rows 4-9 has seed 1 on one stride; `reports/cuts.json` is empty again, the cut list is kept as `reports/cuts_2026-11-06_disk300.json`. The budget numbers move from `scoreboard/store.py` to `scoreboard/budget.py`, outside `CODE_FILES` (a budget decides when a run stops, never a model or a logit), and since `store.py` changed the gates are rerun once more under `V31_GATE_TAG=c`.

### Operating points

**R1** stays, as protocol v3 item 6. It is not a neutral comparison across heads: GRLF's logit 0 is built around GRT's threshold, and CAPRA's output is a correction of GRT's tokens, so "match radar's cell count with camera and LiDAR absent" keeps them on GRT's scale in every mode; for an unanchored U-Net, entropy or RAF head the R-mode logit scale has no fixed relation to the CLR scale; and R's own threshold came from a Chamfer pick. So R1 favours anchored heads by construction. Every R1 table says so.

**F-max**, as the scoreboard: one threshold on grid −8…+3 (step 0.5), highest mean F@0.5 on `val_assigned`, per (method, mode, fold, seed), fixed across rows.

**`cd_min`, new, written before any v3.1 score:** the same rule with the lowest mean Chamfer. It mirrors `fixed_cd`, and it needs no GPU: the validation curves already hold Chamfer. It exists for every thresholded column, GRT and floors included.

**Reading the three, stated now.** Nothing is promoted to "the" column: the report gives them side by side. For like-for-like across heads, Chamfer at `cd_min` and F at F-max are the fairer columns. Skill baselines: `SS_CD` against `fixed_cd`, `SS_F` against `fixed_f`, at any operating point. In an R1 table the C+L cell is blank.

### R (CFAR)

`bev/cfar_to_bev.py` gets `--degrade <variant>` and `--every N`. With `--degrade`, each frame's I/Q goes through `RadarDegradation` as in `bev.radar_degraded.DegradedSpectrum`: same complex64, the frame's timestamp, and the range resolution as float32 (as `roverd` gives GRT) for the degrader only; `to_bev` keeps the double. The workers get the option too (their argv is built by hand at `cfar_to_bev.py:147`). `clean` means no degrader. The detector is unchanged: `xwr` `CFARCASO()` defaults, no tuning, `az_sign = -1`. `--out` is required with either option and refuses anything under `$IQ1M_DATA/cache`; a finished `ts.npy` is skipped.

17 radar variants × 4 traces, every 4th GT row. Rows map to variants through `SCEN[row]["radar"]`. Output: `cache/rcfar/<variant>/<trace>/{occ,ts}.npy`, records `records/test/<fold>/rcfar__<variant>__<trace>.npz`.

**Checks.** `clean` on `outdoor/fifth` must equal the existing `data_s4/cache/radar_bev/cfar` on those rows, bit for bit. A degraded variant must differ from clean (otherwise the option did not reach the workers). A test compares the degraded I/Q with `DegradedSpectrum`'s on the same input. Rule 5: capstone code, not copied to the CP repo.

### Floor

No training. C and L have no probability maps (`camera_bev/tc_*` holds `occ` only), so the score is the mean or max of `p_R` (`radar_bev/<v>/<trace>/prob.npy`, uint8 / 255) and binary `C`, `L`, over the sensors present **per azimuth column**, which is how `_one_input` and `mix_azimuth` work: `valid` false, `full_dropout`, or a LiDAR frame with no returns (`.any()` on the whole grid) counts as absent; in a sector mix the column takes the mix variant's map and presence. Scores go through `logit` and `defs.quantise` into logit shards under `s0` (floors have no seed), so curves, records and operating points use the same code.

**R1:** camera and LiDAR absent, the score is `p_R`, so the count matches GRT's exactly at `prob ≥ 3/255`, which is threshold −4.5 (level 55): `logit > −4.5` selects exactly `k/255 ≥ 3/255`, `k/510 ≥ 6/510`, `k/765 ≥ 9/765`; tested. At R1, mean CR is C ∪ {`p_R` ≥ 6/255}, mean CLR is C ∪ L ∪ {`p_R` ≥ 9/255}, max is C ∪ L ∪ {`p_R` ≥ 3/255}. At other thresholds the mean is not just a radar threshold: a C-only cell has logit 0 (CR) or −0.69 (CLR), so it drops out at higher thresholds and the floor becomes a vote. A test with radar alone must equal R's `prob ≥ 3` map per frame.

### Trained heads

One CLI each, no fallback paths:

```bash
python fusion/raa_protocol.py --kind rc|rcl --fold F --seed S --run-root $R/runs --train-only      # adapter.pt, threshold.json, run_config.json
python fusion/g1_protocol.py --fold F --seed S --stage fit --name ralf_central_s0 --run-root $R/runs --recipe configs/fusion/g1r_v1.yaml --workers 16
```

`--run-root` is required in both, so a call without it stops (the old drivers `run_raa_v3.sh`, `run_g1r_v1.sh` then stop loudly; they are finished chains). `--train-only` / `--stage fit`: train, anchor, write, stop; **no Table 5 head and no `score` pass**. `--recipe` rebinds `g1_protocol`'s `CFG` and `INPUTS` once, before anything reads them. `--workers N` (1 or more): the loader only; each sample's randomness is `(seed, j)` with `shuffle=False`, so batches do not depend on N, and the training gate below tests that. N = 16 keeps two chains at half the cores. Whether the loader is the bottleneck is measured in the first run, not assumed; the 12,000-step g1r runs logged 1.04 it/s at 12 workers.

Small code changes the recipes need: `FrameMemory` handles inputs with no aux files (`base`) and `spec["radar"] is None`; `drop_channels` learns the entropy layout (today dropping LiDAR zeroes channel 8 and dropping camera leaves it); `.pt` and `threshold.json` are written atomically. Done markers: `threshold.json` (`trained.ok` for `cl`). A crash during training restarts that run from the beginning, its time charged.

**Unanchored heads and R1.** `anchor` asserts when the count falls on the grid's edge. For `unet`, `entropy`, `raf`, on that assertion the grid widens to `np.arange(-9.5, 6.01, 0.5)`. If it is still at the edge, or the matched count is off the target by more than ±50 %, then `threshold.json` holds `{"chosen": null, "reason": ...}`: R1 "not available", and its other operating points stand. Readers handle `null`. The report gives each run's count ratio at R1. Written before any such model exists; ±50 % is my choice, for Po-Lin to change.

### What differs from the old baseline runs and from the papers

| Run | Protocol v3.1 requires | Kept |
|---|---|---|
| `pp_b1_mix` → `entropy` | frames and sampler of item 3 instead of `folds_s4` held traces with a random scenario; LiDAR `u_*` instead of `g_*`; R1 instead of `thresholds.json`; run's seed; 31 rows | model, `inputs: entropy`, steps, lr, weight decay, patience, modality dropout |
| `pp_b2_raf_v2` → `raf` | same | model, `inputs: base`, the class defaults `alpha`, `rel_weight`, `radar_tau`, others as above |
| `avail_unet_v1` → `unet` | same; LiDAR `u_*` instead of `f_*` | model, `inputs: availability`, others as above |
| all three | **Early stopping:** old = mean over every scenario on the validation frames (`fusion/train.py:216`); new = each frame's own scenario (`g1_protocol.py:193`), as GRLF. **Sector mix:** old = any training scenario, LiDAR and camera (`dataset.py:372`); new = restricted on GRT traces, camera only where cached (`g1_protocol.py:140`), as GRLF | `mix_p`, sector width |

Tests compare `v31_*.yaml` with the source recipe key by key, with rows, LiDAR prefix, `predict_drops` and `train.seed` exempt, and compare built models' parameter counts and RAF's class defaults. **Training differences that remain, in the caption of every table:** CAPRA (R+C) gets 320,000 draws and CAPRA (R+C+L) 128,000 more from a warm start; GRLF-type heads at most 192,000; CAPRA uses its final weights and the others a validation-selected `best.pt`.

**Against the papers. These are our ports, named so in every table, and we do not claim they reproduce the papers' numbers.** No author code or weights are used, so no licence question arises for this package; RAF's public code was not read into this repo.

- **Seeing Through Fog.** Paper: multi-scale feature exchange inside a detector, on image, gated-camera, LiDAR and radar features, trained on clean data, tested on unseen weather. Ours: entropy steering at the input and each encoder level of one U-Net over BEV output maps, entropy of GRT's output map as the radar's, and the S2–S3 mix for training (`pp_b1_mix`, as asked; `pp_b1_clean` is the clean-only variant, not run here). **The reference is not a clean one:** `EntropyFusion.ref` is a running average (momentum 0.01) over every training frame with non-zero entropy, and 75 % of draws are degraded. Under the new sampler that reference moves, so each run's frozen `ref` goes in the report. Occupancy, not detection.
- **RAF.** Paper (`docs/b2-raf-note.md`): per-pixel reliability on camera image features, voxel-pixel similarity, K-Radar sequence labels, no sensor dropout, frozen LiDAR–radar backbone. Ours: per-cell reliability on the camera's BEV output, pseudo labels from agreement with GRT radar or LiDAR, sensor dropout, one U-Net, no similarity projectors.

**Tensions flagged.** No method adds cross-attention. Entropy steering is measurement entropy and RAF's map is a learned per-cell reliability; a reader could call either a form of "uncertainty modelling", a non-goal. The brief asks for them as baselines, and `docs/paper-goal.md` names them; I run them as such and flag it for Po-Lin. CAPRA's existing self-attention block is unchanged.

### C+L, no radar

Recipe: `avail_unet`'s U-Net, `inputs: availability`, `spec["radar"] = None` everywhere (`g1_protocol.spec_of` honours `no_radar: true`, including `ValSet`), so radar is never read; a test proves it by opening no radar file. Why this head: the brief offers GRLF or U-Net; GRLF's residual head without radar falls back to a learned constant, which is a different model from the one named; and the non-residual gated head is not one of the two named. Dropout C 0.3, L 0.5, sector mix unchanged. If both are dropped on a draw, one is put back at random, the analogue of the recipe's "never remove every sensor" (which put radar back). No anchor.

**Threshold: F-max and `cd_min` on `val_assigned`, no R1.** R1 means "with camera and LiDAR absent, match radar's cell count". This model has no radar input, and with camera and LiDAR absent it has no input, so R1 is undefined; borrowing radar's count for a camera-only mode would tie it to a sensor it does not have. Both rules need no anchor sensor and exist for every other method, so the comparison has like-for-like columns.

**Read it against `unet` CLR**, the like-for-like radar-value pair (same head, with and without radar); the report has that pair with paired CIs. C+L vs CAPRA or GRLF mixes sensor and head. Rule 1: `reference_only` is extended to mode `CL`; claims only on rows with degraded LiDAR.

Code: `defs.MODE_DROP["CL"] = ("radar",)`; `input_key` omits `r-` when radar is dropped, so it dedupes across radar variants; old keys do not change.

### LiDAR entropy for `entropy`

`entropy` needs `entropy.npy` for `u_*`; only `g_*` has it, on held-out traces. `bev/lidar_observability.py --entropy` gets `--entropy-out <root>` (nothing is added to the formal caches) and `--rows <npy>`, and it refuses unless `--no-filter --min-range 0.6` match the cache's `meta.json` (`filter: null`, `min_range_m: 0.6`).

- **Rows, per trace.** Development traces: all 16 weather variants + clean (`rain, snow, smoke, mud` × 1–4), on their assigned and validation rows plus every 4th GT row. GRT traces: `clean`, `mud:2`, `mud:3` on assigned rows, the ones the sector mix can pick. `scoreboard.v31 entropy_rows` writes the row lists.
- **Files.** `cache/lidar_entropy/u_<v>/<trace>/{entropy.npy, done.npy}`: full length `[N, 256]` uint8, and a bool per row. `done.npy` is written last, after the whole list. A rerun skips a finished pair, unless the row list grew, which raises.
- **Reader.** `IQ1M_ENTROPY_OVERLAY=<root>` makes `TraceCache._aux_arrays` return, for LiDAR `entropy` only, the overlay file wrapped so that **any read of a row not in `done` raises**. `FrameMemory`'s bulk copy and `aux` both go through it; both are tested. So a missing row cannot read as "absent". Camera entropy stays in `tc_*`.
- **Hahner.** `u_hsmoke_*` entropy (rule 11, CC BY-NC) runs last, on test rows. If CPU time is short, `hsmoke` rows in CLR for `entropy` are "not available", in `reports/cuts.json` with that reason. Tier statistics then show `-` (below).

Measured rate on `g_*`: 38 row-variants per second at 8 jobs. About 340,000 row-variants: 1.5–2.5 h of CPU, no GPU.

## Scoring

Same definitions as the store (`sb1`). Under profile v31:

- **Logits:** `scoreboard/forward.py`, parameterised, not copied: `--stage raa|head --method M --split val|test --fold F`, seeds from `SCOREBOARD_SEEDS`. Weights from `runs/`. Modes by the methods table. GRLF gate maps off (`last_w4` exists only on the gated head). GRT shards never written. Test: every 4th GT row, `plan.json`'s stride. Validation: all frames, views `assigned` and `clean`.
- **Curves, records:** `scoreboard/offline.py`'s tasks, called by `scoreboard/v31.py`. Curves on validation, every 8th GT row on test. Not run: swap, attribution, fine curves, gates, sheets; not asked for here.
- **Operating points:** `scoreboard.v31 opoints` writes `opoints.json`. It refuses to run if a validation shard expected for a column is missing; on rerun, a value already written must not change, or it raises; a hash line goes in `reports/opoints_history.jsonl`. Test records and test curves are made only after that: the `records` stage needs the column in `opoints.json`.
- **Skill and gate:** `scoreboard.gate.skill_arrays` and `state`, with `fixed_cd`, `fixed_f` from the old store, whose maps already exclude final traces and are carried over unchanged. `PROPOSED: not adopted` as written; adopted at `cd_min` (Po-Lin, 2026-11-07; gate logic unchanged).
- **CI:** paired block bootstrap, 10 s blocks, 2,000 resamples, as item 7.

## Gates before any new score

Only a pass writes `plan.json`, and `plan.json` holds the sha256 of each file that decides logits (`fusion/*.py`, `scoreboard/{forward,defs,store,metrics}.py`, `bev/grt_tokens_rows.py`, `bev/radar_degraded.py`, `augment/radar_degrade.py`). Training and forward stages refuse if any file differs from it, so a run does not mix code. A legitimate fix means rerunning the gates.

1. **Forward gate, v3 path.** Old weights through the parameterised code under profile v3, root `$R/repro`, seeds 0 and 1, all 3 folds, every 80th GT row, test and validation: the old store's whole pilot scope. Against `data_s4/scoreboard/pilot/`: `rows`, `ts` identical; levels byte-identical is expected, since the same batch gives the same bf16 output (`docs/scoreboard-data.md`). Bar: `|Δlevel| > 1` on under 1e-4 of cells. Secondary: shard mean Chamfer within 0.01 m, F@0.5 within 0.01. The comparator refuses an old-store root, and a unit test shows it fails on a one-row shift and on another run's levels. Cost about 0.4 GPU-h (old pilot 0.37).
2. **Forward gate, v31 path.** Old weights through profile v31 (`$R/repro31/runs` of symlinks), every 80th GT row, fold fifth, seed 0. `raa_rcl` CR and R on every row against stored `results/chamfer/raa_rcl_*`, frame by frame (bar as the pilot's). Ports: old `pp_b1_mix`, `pp_b2_raf_v2`, `avail_unet_v1` weights, CR and R only (their LiDAR variant differs), row `clean`, at their `thresholds.json`, against stored `fusion_<run>_clean_{CR,R}`, within 0.01 m.
3. **Training gate.** New code and code at `706f852` each run the same 100 steps of g1r on the same explicit development-only frame list, seed 0: logged losses must agree (GPU nondeterminism aside, relative difference ≤ 1e-3). Batches at workers 2 and 16 byte-identical. `drop_channels` equals `build_input(drop)` for all three input layouts at random rows.
4. **Smoke.** Every method, 200 steps, 64 frames, through its real commands, under a throwaway root. No score is read.

The floor's radar-only map must equal R's (test). CFAR's checks are above.

## Report

`scoreboard/v31_report.py`, CPU, under `reports/`; headline tables copied to `docs/baselines-clean-split-results.md` only after `v31_check` passes. Every column is scored on every 4th GT row of the same frames. "Ablation" tables cover every method with modes, CAPRA first.

- **Long table** `long.csv`: per method, mode, row, fold, seed, operating point: Chamfer mean with CI, median, IQR, `d_gt`, `d_pred`, F@0.5 with CI, P, R, `on_empty`, cells, `SS_CD`, `SS_F` with CIs, gate state, Δ against R at the same operating point with CI, flags `reference_only`, `nc_derived`, `port`, threshold.
- **ECDF:** `ecdf_<fold>.npz`, Chamfer ECDF at 0…12 m in 0.05 m steps, per cell; a figure per fold.
- **Frame table**, per fold and scenario, before and after, draws per frame, sampler mass.
- **Headline:** methods × tiers of protocol v3, row mean and worst row, at each operating point; `-` if any row of the tier is missing, because a missing row would remove a possible worst row. L and C+L+R reference cells marked.
- **Ablation:** CAPRA `raa_rc` CR vs R, `raa_rcl` CLR vs CR and vs R; the same for every method with modes.
- **C+L vs `unet` CLR**, paired, at F-max and `cd_min`, rows with degraded LiDAR.
- **Selection gap**, thresholds, count ratios, grid-edge flags, frozen `ref` of `entropy`.

**Old vs new, CAPRA and GRLF.** New sN against old sN on the same frames. Old values: old store `records` at `r1` where they exist (same code path), stored `metrics.npz` for `raa_rcl` CR on non-clean rows and `raa_rcl` R, labelled. If a run's R1 moved, the new map is also scored at the old threshold (`r1old`), so a threshold step is not read as a data effect.

- **The read:** per method, mode, fold and tier family, signed mean Δ. With two new seeds, the mean of 2 new − 2 old against the largest within-group gap.
- **Per row**, as the brief asks: Δ with CI, marked if `|Δ| >` the old seed gap and the CI excludes 0. **A mark is not a finding.** If the three runs are exchangeable, `|new − old s0| > |old s0 − old s1|` holds about half the time, and the CI resamples frames, not runs, so it barely filters. The report prints the marked fraction next to that null rate. With one new seed, the second question gets a descriptive answer only.

## Boundaries

No read of `edgewood` or `shadyside.west` beyond row lists and metadata. No Hahner rows in training or selection: `val_assigned` has none, and `hsmoke_*` stays test-only and flagged `nc_derived`. No Tartan\*/AOP. No GRT or camnet training. `GRT/nrdk` and the pinned Chamfer untouched. No new degradation rows. Table 5 heads not retrained. `third_party/LiDAR_fog_sim` only through `augment/lidar_fog_hahner.py`, lazily imported as today.

After each CPU or GPU stage, `scoreboard.v31 outside_check` looks for new files under `data_s4/results` and `data_s4/cache`: it fails on a path this package could write, and logs others (other lanes share `data_s4`).

## Stage graph

Two GPU chains, one CPU chain at a time, started by me in this order; no driver waits on another. Rule 9: detached tmux, logs in `$R/logs/`, every stage resumable from its done file.

| # | Stage | Chain, session | Needs | Done file | On failure |
|---|---|---|---|---|---|
| 0 | Protocol text, tests, design committed | | | commit | |
| 1 | Frames, radar recheck | `prep`, `v31p` | 0 | `reports/frames.json` | stop |
| 2 | Gates 1–3, then `plan.json` | `prep`, `v31p` | 1 | `plan.json` | stop; no score |
| 3 | Smoke | `smoke`, `v31s` | 2 | log line | stop |
| 4 | CFAR, then records | `rcfar`, `v31r` | 2 | `cache/rcfar/*/ts.npy` | stop this chain |
| 5 | Floors, validation then test | `floors`, `v31f` | 2 | shards | stop this chain |
| 6 | **Measured run:** CAPRA (R+C), fifth, seed 0; projection in `STATUS.md` | `raa`, `v31a` | 3 | `runs/raa_rc_fifth_s0/threshold.json` | stop |
| 7 | CAPRA, seed 0, then logits | `raa 0`, `v31a` | 6 | shards | stop |
| 8 | GRLF, seed 0, then logits | `head ralf 0`, `v31b` | 3 | shards | stop |
| 9 | Curves val, opoints, records, curves test, report, `v31_check --core` | `offline`, `v31c` | 4, 5, 7, 8 | `reports/v31_report.md` | stop |
| 10 | **Core report to main.** PR is opened at the end | | 9 | | |
| 11 | LiDAR entropy | `entropy_cache`, `v31e` | 2 | `done.npy` | stop this chain |
| 12 | `cl`, `entropy`, `raf`, `unet`, seed 0, by priority, two at a time | `head M 0`, `v31a`, `v31b` | 8; `entropy` needs 11 | shards | stop; next method starts by hand |
| 13 | Seed 1: CAPRA, GRLF, then others | `raa 1`, `head M 1` | 12, if projection fits | shards | |
| 14 | Offline again, full `v31_check`, docs, tests, `/code-review`, PR | `offline` | 12 or 13 | | |

**GPU numbering.** `CUDA_DEVICE_ORDER` was unset, and `CUDA_VISIBLE_DEVICES=0` ran on nvidia-smi GPU 2 or 3, since the mixed A6000 / RTX PRO 6000 box lists the faster GPUs first in CUDA (checked 11/05). `scripts/gpu_pick.sh` now exports `CUDA_DEVICE_ORDER=PCI_BUS_ID` for every driver that sources it. Only the placement changes, not any result. Relaunch after a pod restart: the same command; every stage skips what is done. Waits: a stage waits for a quiet GPU (under 6 GiB and under 5 % utilisation, twice 30 s apart: GPU 0 has held a quiet 5.6 GiB process for days) and for cgroup anonymous memory under 30 GiB, logging each poll, with no time limit: the brief says wait rather than disturb. If a tenant arrives mid-stage, the stage continues. Starts are staggered under a lock for up to 10 min, because `FrameMemory` allocates over minutes. Transient failure: a stage whose log shows `CUDA out of memory` retries up to twice; any other failure stops the chain with rule 13's exit.

`v31_check` builds the expected set (method × mode × row × fold × seed × trace, minus `reports/cuts.json`), and checks frame counts, weights provenance, record threshold against `opoints.json`, floor sanity, and no final-trace path in any manifest line. A `--core` run covers rows 1–5.

## Cost and how it stops

Rates: 74 min per 20,000 CAPRA steps (Explore), 1.04 it/s for g1r (log), old forward 11.14 GPU-h for 2 seeds at every 2nd row. Stage 6 measures, and `reports/projection.json` plus `STATUS.md` then hold the estimate.

| Stage | One seed, GPU-h | Basis |
|---|---|---|
| CAPRA training, 3 folds | 5.5 | 3 × (1.25 + 0.6) |
| GRLF training, 3 folds | 5–10 | 12,000 steps at 1–2 it/s |
| CAPRA + GRLF logits, every 4th row | 3–4 | half of the old rate, plus new modes |
| Rows 6–9: 4 heads × 3 folds, training | 19–38 | as GRLF |
| Rows 6–9: logits | 4–6 | as GRLF, less per mode |
| Gates, smoke | 1–2 | |
| **Seed 0, all rows** | **38–66** | |
| Seed 1: CAPRA, GRLF | 13–19 | |
| Seed 1: others | 23–44 | as far as it fits |

Disk, GB: old store's test logits about 270 for 2 seeds at every 2nd row. Every 4th row, one seed: CAPRA + GRLF with new modes ≈ 80; each of rows 7–9 ≈ 26; C+L ≈ 10; floors ≈ 10; CFAR ≈ 6; validation logits and records ≈ 15. **Seed 0 ≈ 200.** Seed 1 ≈ 150 more at the same rows, so it does not all fit: seed 1 CAPRA and GRLF ≈ 70 fit, others only if the measured sizes allow.

**Stop rules, one place.** Budgets come from the profile: `store` stops at 95 GPU-h or 285 GB under v31.
- Every GPU step is charged by the driver as wall time × 1 GPU, including failed ones; forward's inner ledger is off under v31, so nothing counts twice.
- A GPU stage starts only if ledger + 7 GPU-h ≤ 95 (two chains, each up to 3.5 h in flight) and disk ≤ 285 GB.
- After stage 6 and after each method, `v31.py projection` writes what the rest would cost. If rows 1–5 project above the budget, write `STOPPED.md`, exit non-zero, no done line, and ask Po-Lin.
- Before a method of rows 6–10: if it does not fit, I record it in `reports/cuts.json`, cutting from the bottom, and go on. A cut column is whole, not thinner. Offline and the report still run after a budget stop.
- Over the budget needs Po-Lin. No Rule 7 ask for anything inside it (the brief's budget).

## What could mislead

- One seed for a first read; a fold's seed noise is the old s0 − s1, until a new seed 1 exists.
- R1 favours anchored heads (above), and it is on a 0.5 grid: one step moved the count about 27 % on `raa_rc_fifth_s0`, other heads' counts are in the report. Two runs can land on neighbouring values for no real reason.
- F-max tunes for F, `cd_min` for Chamfer; each is read on what it tunes.
- A mean floor at higher thresholds is a vote; a max floor's threshold moves only radar.
- Fewer weather frames means more repetition; rain, snow and smoke differences mix that with seed noise, and on ptbreeze with losing the bike platform from weather.
- Validation tails share traces with about half the training mass; recipes were chosen on contaminated data and on these folds; exposure differs by method (Paths table).
- Draws and weight selection differ across methods (caption).
- bf16 rounding depends on batch composition (`docs/scoreboard-data.md`); old and new records of the same weights are close, not equal, if batches differ.
- Every 4th row is a thinner sample than the old every 2nd; the same 10 s blocks remain.

## Review

Three fresh-context agents, none given my conclusions. **Adopted:** warm-start and weight-provenance paths; `cd_min`; R1 stated as favouring anchored heads and C+L blank at R1; every 4th row for all methods with whole-column cuts; enumerated deviations; recipe-selection disclosure; early-stopping and sector-mix rows; corrected entropy-reference wording; forward, port and training gates with code hashes; `v31_check`; opoints immutability; driver-charged ledger and profile budgets; atomic writes; stage graph; column presence for floors; CFAR worker forwarding and `--out` safety; entropy reader and `done` check; selection gap; C+L vs `unet` pair; ablation for all methods; recheck wording and sensitivity.

**Not adopted, and why:** per-cell marks stay because the brief asks for them, with the null rate beside them. Distinct column names in the new store: `root=` and `v31_check`'s provenance do that job with less churn. Seed 1 of CAPRA and GRLF is not moved ahead of rows 6–9, because the brief's priority order puts it last; it is first inside row 10. A waiter timeout is unnecessary because no driver waits on another. A hard chain-count lock: I start the chains, and memory and idle-GPU waits protect tenants. An invariance test on absent-sensor files is replaced by the `drop_channels` equality test.
