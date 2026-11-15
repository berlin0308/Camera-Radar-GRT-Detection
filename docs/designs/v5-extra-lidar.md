# v5 extra 2: C+L and C+L+R on fifth (pre-registration, 2026-11-15)

Status: **pre-registered before any C+L or C+L+R weight or score exists.**
- **v5 addendum.** The protocol v5 claims D1 to D3, its columns and `configs/v5_detection.yaml` (sha256 `ceca7e99…`) are unchanged.
- **Approval.**
  - Po-Lin agreed to plan it ("好啊 我不急著跑seed 1 估算一下時間") and approved it ("同意, eval寄做完直接幫我排S5計算 我先批准 不要卡著你", via main).
  - 27 GPU-h, hard stop 33, on ledger line `v5x`. The line's combined approval is now 15 + 27 = 42; its combined stop is 53.
- **Code.** `sbev/model_v5xl.py`, `sbev/data_v5xl.py`, `sbev/train_v5xl.py`, `sbev/forward_v5xl.py`, `scripts/run_v5x_lidar.sh`, `scripts/v5x_frontend.py`, `scripts/v5x_lidar_contrast.py`; tests in `tests/test_v5xl.py`.
  - Only new files. The C+R-tok files (`docs/designs/v5-extra-rtok.md`, extra 1) are hash-pinned while C+R-tok trains, and are imported, not edited.
- **Final folds** are never opened.

## 1. Question and the LiDAR oracle rule

How much does radar add to camera plus LiDAR, and where? Primary quantity: **AP(C+L+R) − AP(C+L)**, VRU near and vehicle near, per row, on fold fifth, seed 0.
- **Rule 1 (CLAUDE.md).** The GT is clean single-frame LiDAR, so on clean and night rows (where the LiDAR is clean) any L column is near-oracle: **reference only**, never a claim.
- **Claim rows** are the rows where the LiDAR is degraded:
  - rain, snow, smoke and mud S1–S4 (the full rows: camera, LiDAR and radar degraded);
  - `full_dropout` (no LiDAR returns; camera and radar clean);
  - `sector30` and `sector60` (LiDAR sector occlusion; camera and radar clean).
- The 16 radar-clean variants (`<family>_s<k>_rc`: camera and LiDAR degraded, radar clean) are descriptive.
- **Words.** v5's cell rule (`eval/v5_score.compare`, margin 0.05, its sensitivities, S0–S3 must agree, skill guard) with no new bar, worded for this pair:
  - lower bound ≥ 0.05: "radar needed";
  - upper bound < 0.05: "C+L good enough";
  - otherwise "unresolved"; "no skill" under the guard.
  - These are descriptive outcome words on one fold and one seed, not a registered claim.

## 2. The columns

Both columns are C+R-GRT's network and recipe, with a LiDAR input. They share one input path, so C+L+R − C+L changes only the radar input.

### 2.1 LiDAR input
- **Source.** The unfiltered `u_*` maps that every L column has used since protocol v3: `cache/lidar_bev/u_<variant>/<trace>/occ.npy`, packed polar [1024, 256].
  - Returns within 0.6 m are removed; the band is −0.3 to 0.6 m about the sensor.
  - Row = the radar cache row: the same frame as the radar input.
- **Into the network.** C+R-GRT's bilinear polar → Cartesian warp, then channel 15 of Segnet's 16-channel metaradar path, in the height bins the band covers (2, 3 and 4 of 8; y = −z).
- **Rows.**

| Rows | LiDAR |
|---|---|
| clean, night S1–S4, camera-absent, radar-absent | `u_clean` |
| `<family>_s<k>` and `<family>_s<k>_rc` | `u_<family>_s<k>` (built under `configs/degradation.yaml`; v5 changed only the radar terms, and its config states that camera and LiDAR read the v4 values) |
| `full_dropout` | an empty map |
| `sector30`, `sector60` | `u_clean` with `augment.lidar_corrupt.sector_mask(radar ts, 30 / 60°)` emptied. This mask reproduces the `sector30` / `sector60` caches exactly (checked on fifth rows 100, 3000 and 7000: every lost column is inside the mask), but keeps the `u_*` preprocessing |

### 2.2 Columns
- **C+L (`c_l`).** Camera plus LiDAR; radar channels empty.
- **C+L+R (`cl_r_grt` or `cl_r_tok`).** The same, plus the radar:
  - GRT: C+R-GRT's probability map, warped the same way, in channel 0 at C+R-GRT's height bin (`META_Y`).
  - Tokens: C+R-tok's adapter (`sbev.model_v5x.TokToCart`) with 15 output channels, in channels 0–14 at `META_Y`.
  - `keep_rad = 0` zeroes the radar channels only.
- **Recipe.** C+R-GRT's: 25,000 steps, micro-batch 8 × 5, AdamW 5e-4, OneCycle, clip 5, bf16, clean frames only (camera clean, `u_clean`, radar clean), no modality dropout (Track A's recipe has none), no speed-up.
  - `sbev/train_v5xl.py` runs `sbev/train_v5.main` with the column, model and dataset swapped in, as for C+R-tok.
  - Released camera-only init; `bev_compressor` re-initialised (C+R-CFAR's shape).
- **GPU.** Blackwell only (rule 15, the type of every v5 column), never the A6000s.

### 2.3 Radar front end of C+L+R (rule fixed before either result is seen)
Po-Lin, via main: "我會覺得直接用decoder token欸", "C+R-tok 若比較好預設就用tok吧".
- **Tokens (`cl_r_tok`)** if C+R-tok's clean VRU near S0 AP on fifth seed 0 is above C+R-GRT's (0.854) at the point estimate, at the moment C+L+R is due to start.
- **GRT (`cl_r_grt`)** otherwise.
- **If C+R-tok has no scored clean detections then, the default is tokens** (Po-Lin's lean).
- `scripts/v5x_frontend.py` applies the rule at launch (`run_v5x_lidar.sh clr`). It writes the branch taken, both APs and the time to `$V5_ROOT/v5x/results/frontend.json`. The report states that the choice was made on the same development fold that it then reports.

## 3. Inputs exist
- `u_clean` covers all 38 training and validation traces of fold fifth (43,680 + 1,113 frames), with the radar caches' row count on every trace.
- On fifth, `u_<family>_s<k>` exists for all 16 weather rows, as do `full_dropout`, `sector30` and `sector60` (10,907 rows each).
- C+L+R-tok reads the same tokens as C+R-tok, already checked (extra 1, section 5a).

## 4. Runs, rows and the report
- **Folds, seeds, GPUs.** Fold fifth, seed 0.
  - C+L on GPU 3 as soon as C+R-CFAR s0's forward is done.
  - C+L+R on GPU 2 right after C+R-tok's forwards.
- **Forwards.** Detections only, on the 2,725 test label rows, under the 39 v5 row names plus `full_dropout`, `sector30` and `sector60`, plus `val_clean` for the NMS radius.
  - C+L does not read the radar, so a row and its `_rc` variant share a pass: 25 passes for C+L, 42 for C+L+R.
- **Score.** `scripts/v5x_lidar_contrast.py`, on server5 CPUs (nice 19, ≤ 8 threads, ≤ 8 GB; `docs/second-workspace.md`).
  - Per row and class: AP of C+L, C+L+R, and C, C+R-GRT, C+R-tok where they exist (on `full_dropout` and the sector rows these read their clean row, whose inputs those rows do not change).
  - Then AP(C+L+R) − AP(C+L) with its S0 95 % CI, the range of the S0–S3 points, and the words above.
  - Labelled "interim: one fold, one seed".
- **Option, not run.** A C+L+R variant on the other front end (both `cl_r_grt` and `cl_r_tok`), about 13 GPU-h more; it needs its own approval.

## 5. Cost (ESTIMATE until measured)

| Step | GPU-h |
|---|---|
| Smoke runs (3 kinds × 3 steps plus forwards with `--limit 8`; a crash test, on an idle GPU) | ≤ 0.2 |
| C+L training, 25,000 steps at 0.55 to 0.6 steps/s (the LiDAR adds one warp and one packed read) | 11.6 to 12.6 |
| C+L forwards, 25 passes × 2,725 frames plus validation | 0.4 |
| C+L+R training | 11.6 to 12.6 |
| C+L+R forwards, 42 passes × 2,725 | 0.7 |
| **Total** | **about 24.5 to 26.5** (budget 27, stop 33) |

The guard (`sbev.v5x_guard`) stops a training run below 0.55 steps/s over 10 min of wall time, or when the `v5x` line's booked GPU-h plus the run's projection passes 53.
- The projection does not include another job running at the same time on the line: C+R-tok until about 20:00 Taipei on 11/15.
- At this registration the line's booked total plus every planned run is about 0.2 + 13 + 25.5 ≈ 39, inside 42.

## 6. Not decided here
- Other folds and seed 1.
- Modality dropout.
- Filtered LiDAR (`f_*`, `g_*`).
- Hahner LiDAR fog.
- C+L+R with both front ends (option, section 4).
- Any use in the paper's claims.
