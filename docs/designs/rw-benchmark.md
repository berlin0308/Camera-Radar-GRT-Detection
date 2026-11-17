# Real-world detection benchmark v1: pre-registration

Status: **pre-registered 2026-11-17, before any head output was matched to the real-world labels.** The commit that adds this file comes before the first forward of these rows. The scorer refuses to run if this file's sha256 differs from the hash it records (`realworld/rw_bench.py`, `PREREG_SHA256`).

**Why.** Po-Lin asked on 11/17, via main: "real world capture可以benchmark了嗎" ("can the real-world captures be benchmarked yet?"), and earlier said batch B is "當demo 素材 也要標注來評估" ("demo material, and labelled for evaluation"). `docs/designs/realworld-det-labels.md` §8 item 6 requires a pre-registration before any head output on the captures is matched to its labels.

**What it is.** A descriptive table per batch of the v5 detectors on Po-Lin's red-rover captures. It has no bar, no outcome word, and it is not part of any v5 decision (D1–D3).

**Rule for choices.** Every choice not stated here is copied from det-v1 (`configs/det_protocol.yaml`, `docs/designs/detection-protocol.md`) or v5 (`configs/v5_detection.yaml`, `eval/v5_score.py`). Nothing new is tuned.

## 1. Labels and rows

| set | path (under `data_s4`) | frozen | rows |
|---|---|---|---|
| batch A | `realworld_v4/labels/det_gt/det-gt-rw-A-v1/` (`boxes.json` sha256 `4341b77b…45fb1d`) | 11/16 | 1,219 (day 563, dusk 124, night 532) |
| batch B | `realworld_B/labels/det_gt/det-gt-rw-B-v1/` (`boxes.json` sha256 `233fb158…812211`) | 11/17 | 353 (night) |

- **Rows** are each set's `rows.json`.
- **Verification.** A set is used only if every output hash in its MANIFEST verifies and `configs/det_protocol.yaml` has the sha256 its MANIFEST records. These manifests store `config_sha256` as a per-file map, so `detect/gt_build.verify` is not used as is; the same checks are made per file.
- **Truth:** `detect/gt_build.truth_from_records` (det-v1 §2.3, dedup, Amendment 5 as frozen).
  - Scoring **S0** for every table.
  - S1–S3 are reported for the headline contrast only, as v5 reports its cells.
- **Condition** of a row: the capture's condition (batch A card §1): 10/29 day, 11/03 dusk, 11/05 night, 11/15 night.

## 2. Models

Fold `fifth`, seed 0, existing checkpoints only. No retraining, no re-thresholding, no fine-tuning.

| column | v5 name | input | run |
|---|---|---|---|
| `c` | C | camera | `scoreboard_v5/runs/c_fifth_s0` |
| `cr_tok` | **C+R-tok** (GRT occ2d decoder tokens, 1 frame); main's brief calls it C+R-GRT | camera + GRT tokens | `scoreboard_v5/v5x/runs/cr_tok_fifth_s0` |
| `cr_cfar_1` | C+R-CFAR-1 (1 sweep) | camera + CFAR meta, 1 sweep | `scoreboard_v5/runs/cr_cfar_1_fifth_s0` |
| `cr_grt` | C+R-GRT (occupancy map, 1 frame) | camera + GRT occ2d probability | `scoreboard_v5/runs/cr_grt_fifth_s0` |
| `cr_cfar` | C+R-CFAR (5 sweeps) | camera + CFAR meta, 5 sweeps | `scoreboard_v5/runs/cr_cfar_fifth_s0` |

- `cr_grt` and `cr_cfar` are included because their inputs cost almost nothing extra: batch A's GRT maps and 5-sweep CFAR meta exist, and batch B's are cheap.
- **Weight-code guard.**
  - v5 columns: the run's `run_config.json` `code` must equal `sbev.common_v5.weight_hashes_v5()`, as `sbev/forward_v5.py`.
  - `cr_tok`: `sbev.v5x_equiv.check_weight_code(..., weight_hashes_v5x(), "v5x")`, as `sbev/forward_v5x.py`.
  - The weights' sha256 is recorded.
- **Forward.** The same code as `sbev.forward_v5.run_pass`: `RowSetV5` / `RowSetV5x` with targets off, batch 16, bf16 autocast, then `sbev.det_decode.decode_batch` (pre-NMS centre peaks).
  - The only difference: 2 loader workers instead of 10, because GPU 3's trainer is I/O-sensitive. Loader workers do not change the numbers.
  - Detections are written with `sbev.det_decode.save_det` to a benchmark store (`data_s4/realworld_bench`, `det/<column>/rw_clean/<trace>/det.npz`), never to `scoreboard_v4` or `scoreboard_v5`.
- **GPU type.** Forwards (and the GRT maps and tokens) run on GPU 2, an RTX PRO 6000 Blackwell: the same GPU type as v5's formal forwards. Never GPU 3 (the C+L+R trainer) and never server5.

## 3. Inputs (the formal code paths)

| input | batch A (`data_s4/realworld_v4`) | batch B (`data_s4/realworld_B`) |
|---|---|---|
| camera cylinder images | `scoreboard_v4/cache/frames/clean` (`realworld/v4_prepare.py frames`, `sbev.frames_v4.write_group`) | the same function on B's label rows |
| CFAR meta (5 sweeps; C+R-CFAR-1 reads 1 of them) | `scoreboard_v4/cache/cfar_meta/clean` (`bev/cfar_to_bev.py --meta --sweeps 5 --az-sign -1`, KISS-ICP pose) | the same command; the pose is B's KISS-ICP pose (`data/results/realworld/pose`), linked as `_radar/pose.npz` |
| GRT occ2d probability | `cache/radar_bev/clean` (`bev/grt_to_bev.py`) | the same command |
| GRT occ2d decoder tokens | `bev/grt_tokens_rows.py --variant clean` on the label rows | the same |

The benchmark store links (read-only) to each root's frames and CFAR meta. The tokens are written under each root's `cache/grt_tokens/occ2d_small/scale/clean`, the layout `sbev.data_v5x.TokStore` reads.

## 4. Scoring (det-v1 / v5, unchanged)

- **Region and buckets.** Region: azimuth −55.9 … 56.3°, range < 22.37 m. Buckets by GT centre range: near [0, 10), far [10, 22.37), all.
- **Matching:** det-v1 §4.1. VRU centre radius 1.0 m; vehicle footprint 2.5 m; long-vehicle group region; ignore capacity 1. An ignore region absorbs matching detections and is not counted.
- **AP:** 101-point AP per group and bucket (`eval.det_rescore.series_of`, `eval/det_score.py`).
- **NMS:** each column's radius chosen on fifth validation by `sbev.gate_v5.choose_nms` over `nms_radius_grid_m`, recomputed and recorded. The demo's read of the same choice was VRU 1.0 m and vehicle 2.0 m for all five columns.
- **Blocks:** 10 s blocks per trace from its first LiDAR time (`eval.det_rescore.frame_blocks`'s rule), pooled across a set's traces.
- **Bootstrap:** `eval.det_score.boot_weights`, 2,000 resamples, the configured seed. The same weights are used for every series of a table, so differences are paired. Intervals are 95 % percentile intervals (`det_score`'s CI).

**Tables (descriptive), one per row set.** Row sets:

| row set | frames |
|---|---|
| A day | 563 |
| A dusk | 124 |
| A night | 532 |
| A all | 1,219 |
| B night | 353 |
| **A night + B (pooled, descriptive only)** | 885 |

The pooled set's blocks are the union of both sets' blocks; whether to pool is not decided, so all three night rows are reported.

For each row set, the table gives per column the AP of VRU and vehicle in near, far and all, with each AP's 95 % interval.

**Headline contrast:** paired AP(C+R-tok) − AP(C), VRU near, S0, with its 95 % interval, for every row set.
- Also under S1–S3, as sensitivity.
- The same paired difference for C+R-CFAR-1, C+R-GRT and C+R-CFAR against C, as secondary rows.
- No margin, no outcome word, no claim.

**Counts reported with every row set:** frames, blocks, counted VRU near / far, counted vehicles near / far, ignore regions.

**Not computed** (would be new knobs): recall at a threshold, a no-sensor prior on these rows, any re-chosen NMS or threshold on the captures.

## 5. Known limits (stated with every table)

1. **Dedup removes real neighbours.** In the frame audits, 5 of batch A's 10 misses and both of batch B's pedestrian misses are a second person or car that det-v1's dedup dropped. A correct detection there has no GT box and counts as a false positive. This lowers precision for models that separate close objects.
2. **GT recall is below 1** (frame audits, report-only):
   - batch A: pedestrian 0.90 [0.77, 0.96], vehicle 0.74 [0.54, 0.87] (night 0.94 / 0.80);
   - batch B: pedestrian 0.78 [0.45, 0.94], vehicle 0.69 [0.50, 0.83].
   - A detection of a missed object counts as a false positive.
3. **Radar azimuth offset on the 10/29 captures.** The radar sits about 3.5° off in azimuth relative to I/Q-1M (`docs/realworld-v4-checks.md` §3). It is not corrected (the `yawfix` variant is v4's sensitivity, not used here). This affects all batch A day rows of the radar columns.
4. **`radar/valid` does not flag zero-filled radar frames** in batch B (33 of 8,906 frames have a lost packet; batch B curation card). Those frames are not removed.
5. **Tilt.** Batch B was kept to a pitch of −10°, batch A to −5°, against I/Q-1M's handheld −2° … +5°. Inputs are as captured.
6. **One fold, one seed:** fifth seed 0 checkpoints, trained on I/Q-1M only. The captures are out of domain: a different place, rig handling and LiDAR height, and for batch B a session, route and night conditions none of the models saw.
7. **Small sets.** The batch A card's power estimate gives a C+R − C half-width of about 0.04–0.09 overall and 0.07–0.15 at night. The batch B card gives 0.12–0.17. A difference inside those is not resolved, and this benchmark does not try to resolve it.

## 6. Outputs

- `docs/results/rw-benchmark-v1.md` and `rw-benchmark-v1.json` (every number, plus the label-set, weight, prereg and code hashes).
- `docs/results/rw-benchmark-v1-rows.json`: the table rows in a flat form for Design to chart.
- GPU time (GRT maps, tokens, forwards) is booked on ledger line `rwdet`. It already holds batch A's 0.395 GPU-h, so this benchmark's stop is 0.395 + 1.0 = 1.395 GPU-h on that line (main's budget: 1.0 GPU-h).
