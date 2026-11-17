# Real-world detection benchmark v1 (descriptive)

This benchmark runs the v5 detectors on Po-Lin's red-rover captures, scored against the frozen real-world label sets `det-gt-rw-A-v1` (batch A) and `det-gt-rw-B-v1` (batch B, 11/15 night).

**How it was set up.**
- Pre-registered in `docs/designs/rw-benchmark.md`, committed in `c6fda772` before any head output was matched to these labels. The scorer checks the file's sha256 (`cf26759a…`).
- **Descriptive only:** no bar, no outcome word, not part of v5's D1–D3.
- **Models:** fold fifth, seed 0 checkpoints trained on I/Q-1M only. No retraining and no re-thresholding.
- **Scoring:** S0, det-v1 matching, 101-point AP. Intervals are 95 % paired 10 s block-bootstrap intervals with 2,000 resamples, each label set's blocks pooled (159 blocks in all).
- **NMS** as chosen on fifth validation: 1.0 m for VRU and 2.0 m for vehicles, for all five columns.
- **Raw numbers:** `rw-benchmark-v1.json`. Chartable rows: `rw-benchmark-v1-rows.json`. Code: `realworld/rw_bench.py`.

**Models.**

| column | input |
|---|---|
| C | camera only |
| C+R-tok | camera + GRT occ2d decoder tokens (main's brief calls it C+R-GRT) |
| C+R-CFAR-1 | camera + 1 CFAR sweep |
| C+R-GRT | camera + the GRT occupancy map |
| C+R-CFAR | camera + 5 CFAR sweeps |

**Reference, I/Q-1M fifth, clean, VRU near, S0:** C 0.792, C+R-GRT 0.854, C+R-tok 0.850 (`docs/results/v5x-crtok-fifth-s0.md`).

## 1. Rows

| row set | frames | 10 s blocks | VRU near | VRU far | vehicle near | vehicle far | ignore regions |
|---|---|---|---|---|---|---|---|
| A day | 563 | 64 | 345 | 251 | 460 | 228 | 235 |
| A dusk | 124 | 13 | 57 | 70 | 0 | 0 | 30 |
| A night | 532 | 48 | 179 | 108 | 143 | 47 | 88 |
| A all | 1,219 | 125 | 581 | 429 | 603 | 275 | 353 |
| B night | 353 | 34 | 75 | 40 | 146 | 61 | 36 |
| A night + B, pooled (descriptive; pooling not decided) | 885 | 82 | 254 | 148 | 289 | 108 | 124 |

## 2. Headline: paired AP(C+R-tok) − AP(C), VRU near

| row set | S0 | S1 | S2 | S3 |
|---|---|---|---|---|
| A day | +0.20 [+0.13, +0.27] | +0.19 [+0.13, +0.25] | +0.20 [+0.14, +0.28] | +0.20 [+0.13, +0.27] |
| A dusk | +0.25 [+0.09, +0.41] | +0.25 [+0.08, +0.40] | +0.25 [+0.09, +0.41] | +0.25 [+0.09, +0.41] |
| A night | +0.47 [+0.34, +0.59] | +0.46 [+0.33, +0.56] | +0.47 [+0.34, +0.59] | +0.47 [+0.34, +0.59] |
| A all | +0.28 [+0.22, +0.35] | +0.27 [+0.21, +0.34] | +0.29 [+0.22, +0.36] | +0.28 [+0.22, +0.35] |
| B night | +0.37 [+0.21, +0.54] | +0.37 [+0.21, +0.53] | +0.38 [+0.21, +0.54] | +0.37 [+0.21, +0.54] |
| A night + B, pooled | +0.46 [+0.35, +0.55] | +0.45 [+0.34, +0.53] | +0.46 [+0.35, +0.55] | +0.46 [+0.35, +0.55] |

**Every fusion column against C, VRU near, S0:**

| row set | C+R-tok − C | C+R-CFAR-1 − C | C+R-GRT − C | C+R-CFAR − C |
|---|---|---|---|---|
| A day | +0.20 [+0.13, +0.27] | +0.16 [+0.06, +0.25] | +0.25 [+0.17, +0.33] | +0.19 [+0.10, +0.27] |
| A dusk | +0.25 [+0.09, +0.41] | +0.15 [+0.07, +0.27] | +0.18 [+0.08, +0.28] | +0.26 [+0.12, +0.38] |
| A night | +0.47 [+0.34, +0.59] | +0.25 [+0.13, +0.35] | +0.22 [+0.06, +0.35] | +0.26 [+0.14, +0.35] |
| A all | +0.28 [+0.22, +0.35] | +0.18 [+0.12, +0.25] | +0.25 [+0.19, +0.31] | +0.21 [+0.16, +0.28] |
| B night | +0.37 [+0.21, +0.54] | +0.09 [−0.03, +0.21] | +0.21 [+0.09, +0.36] | +0.18 [+0.04, +0.36] |
| A night + B, pooled | +0.46 [+0.35, +0.55] | +0.17 [+0.07, +0.27] | +0.23 [+0.11, +0.33] | +0.25 [+0.15, +0.33] |

## 3. AP per class and range (S0, 95 % interval)

### VRU (pedestrian) near, < 10 m

| row set | C | C+R-tok | C+R-CFAR-1 | C+R-GRT | C+R-CFAR |
|---|---|---|---|---|---|
| A day | 0.59 [0.47, 0.68] | 0.79 [0.69, 0.86] | 0.75 [0.61, 0.84] | 0.84 [0.75, 0.89] | 0.77 [0.67, 0.84] |
| A dusk | 0.49 [0.24, 0.84] | 0.74 [0.55, 0.97] | 0.65 [0.42, 0.96] | 0.67 [0.47, 0.94] | 0.76 [0.58, 0.97] |
| A night | 0.17 [0.08, 0.28] | 0.65 [0.51, 0.75] | 0.43 [0.25, 0.54] | 0.39 [0.25, 0.52] | 0.43 [0.24, 0.56] |
| A all | 0.45 [0.35, 0.55] | 0.74 [0.66, 0.80] | 0.64 [0.52, 0.73] | 0.71 [0.60, 0.79] | 0.67 [0.57, 0.74] |
| B night | 0.04 [0.01, 0.17] | 0.41 [0.27, 0.61] | 0.14 [0.07, 0.27] | 0.25 [0.10, 0.47] | 0.23 [0.10, 0.42] |
| A night + B, pooled | 0.11 [0.04, 0.20] | 0.57 [0.45, 0.67] | 0.28 [0.16, 0.41] | 0.34 [0.22, 0.45] | 0.36 [0.22, 0.48] |

### VRU far, 10–22.4 m

| row set | C | C+R-tok | C+R-CFAR-1 | C+R-GRT | C+R-CFAR |
|---|---|---|---|---|---|
| A day | 0.08 [0.05, 0.14] | 0.39 [0.28, 0.49] | 0.25 [0.16, 0.35] | 0.31 [0.22, 0.39] | 0.25 [0.15, 0.35] |
| A dusk | 0.06 [0.00, 0.14] | 0.42 [0.15, 0.64] | 0.25 [0.08, 0.44] | 0.43 [0.16, 0.71] | 0.22 [0.10, 0.45] |
| A night | 0.01 [0.00, 0.02] | 0.12 [0.06, 0.23] | 0.04 [0.01, 0.07] | 0.18 [0.08, 0.30] | 0.04 [0.01, 0.08] |
| A all | 0.05 [0.04, 0.09] | 0.32 [0.24, 0.40] | 0.19 [0.12, 0.26] | 0.28 [0.21, 0.35] | 0.19 [0.12, 0.27] |
| B night | 0.03 [0.00, 0.11] | 0.18 [0.01, 0.38] | 0.01 [0.00, 0.03] | 0.05 [0.01, 0.15] | 0.01 [0.00, 0.02] |
| A night + B, pooled | 0.01 [0.00, 0.04] | 0.13 [0.06, 0.23] | 0.02 [0.01, 0.05] | 0.14 [0.07, 0.23] | 0.02 [0.01, 0.05] |

### Vehicle near, < 10 m

Dusk has no vehicles, so its AP is undefined.

| row set | C | C+R-tok | C+R-CFAR-1 | C+R-GRT | C+R-CFAR |
|---|---|---|---|---|---|
| A day | 0.89 [0.83, 0.92] | 0.88 [0.82, 0.93] | 0.89 [0.85, 0.93] | 0.86 [0.79, 0.90] | 0.89 [0.83, 0.93] |
| A dusk | n/a | n/a | n/a | n/a | n/a |
| A night | 0.16 [0.06, 0.25] | 0.38 [0.22, 0.52] | 0.30 [0.18, 0.40] | 0.36 [0.20, 0.47] | 0.27 [0.16, 0.35] |
| A all | 0.71 [0.60, 0.79] | 0.76 [0.67, 0.83] | 0.75 [0.66, 0.82] | 0.73 [0.64, 0.80] | 0.74 [0.64, 0.82] |
| B night | 0.19 [0.11, 0.29] | 0.35 [0.29, 0.43] | 0.27 [0.18, 0.35] | 0.30 [0.21, 0.38] | 0.12 [0.06, 0.19] |
| A night + B, pooled | 0.18 [0.11, 0.24] | 0.37 [0.29, 0.45] | 0.28 [0.21, 0.35] | 0.32 [0.24, 0.40] | 0.19 [0.12, 0.26] |

### Vehicle far, 10–22.4 m

| row set | C | C+R-tok | C+R-CFAR-1 | C+R-GRT | C+R-CFAR |
|---|---|---|---|---|---|
| A day | 0.39 [0.27, 0.51] | 0.52 [0.41, 0.62] | 0.45 [0.32, 0.54] | 0.48 [0.37, 0.58] | 0.41 [0.32, 0.51] |
| A dusk | n/a | n/a | n/a | n/a | n/a |
| A night | 0.15 [0.06, 0.27] | 0.11 [0.02, 0.24] | 0.12 [0.04, 0.24] | 0.08 [0.03, 0.18] | 0.10 [0.03, 0.20] |
| A all | 0.35 [0.24, 0.46] | 0.45 [0.34, 0.55] | 0.39 [0.28, 0.49] | 0.41 [0.31, 0.51] | 0.36 [0.27, 0.46] |
| B night | 0.09 [0.00, 0.18] | 0.13 [0.04, 0.22] | 0.11 [0.01, 0.21] | 0.07 [0.01, 0.19] | 0.13 [0.01, 0.24] |
| A night + B, pooled | 0.11 [0.05, 0.18] | 0.12 [0.05, 0.19] | 0.12 [0.05, 0.18] | 0.07 [0.03, 0.13] | 0.12 [0.05, 0.19] |

The "all" bucket (0–22.4 m) for both classes is in the json.

## 4. What the table shows (descriptive)

**Camera alone degrades on the real captures, worst at night.**
- C's VRU near AP falls from 0.79 on I/Q-1M fifth to 0.59 on batch A by day, 0.17 at batch A night and 0.04 at batch B night.
- Batch B is darker; the median camera luma is 10–38 (batch B curation card).

**Every C+R column is above C on VRU near in every row set.**
- The intervals of the differences exclude 0 everywhere except C+R-CFAR-1 on batch B (+0.09 [−0.03, +0.21]).
- The differences are much larger than on fifth (+0.06 there), and largest at night: C+R-tok +0.47 on batch A night and +0.37 on batch B.

**C+R-tok has the highest VRU near AP at night in both batches.** At batch A night, its lead over the other fusion columns has overlapping intervals (0.65 [0.51, 0.75] against 0.43 [0.24, 0.56] for C+R-CFAR). By day, C+R-GRT reads highest (0.84) and C+R-tok reads 0.79.

**Vehicles.**
- By day, all five columns read 0.86–0.89 near; radar adds nothing visible there.
- At night C drops to 0.16–0.19, and the C+R columns read 0.12–0.38.
- C+R-CFAR on batch B (0.12) is below C. Why was not examined; its 5 sweeps use KISS-ICP poses on short, pitched clips.

**Far range.** Every column is low. The radar columns hold up better than C for VRU by day.

None of these are claims: one fold, one seed, out-of-domain checkpoints, and label sets with known limits (§5).

## 5. Known limits (as pre-registered)

1. **Dedup removes real neighbours.** A correct detection of a second person or car next to a kept one has no GT box and scores as a false positive. In the frame audits this caused 5 of batch A's 10 misses and both of batch B's pedestrian misses.
2. **GT recall below 1** (frame audits, report-only). A detection of a missed object scores as a false positive.
   - Batch A: pedestrian 0.90 [0.77, 0.96], vehicle 0.74 [0.54, 0.87] (night 0.94 / 0.80).
   - Batch B: pedestrian 0.78 [0.45, 0.94], vehicle 0.69 [0.50, 0.83].
   - The camera (brightened at night) is also a labelling source: OpenBox and every human or Claude view use it. Objects the camera cannot see are more likely to be missing from the GT, so if anything the labels favour C, not the radar columns.
3. **Radar azimuth offset on 10/29.** The radar sits about 3.5° off in azimuth against I/Q-1M on the three day captures (`docs/realworld-v4-checks.md` §3). It is not corrected, so every radar column's batch A day row carries it.
4. **`radar/valid` does not flag zero-filled frames.** On batch B, 33 of 8,906 radar frames have a lost packet; they are kept.
5. **Tilt.** Pitch limits: batch B −10° … +8°, batch A −5° … +8°, I/Q-1M about −2° … +5°.
6. **One fold, one seed.** fifth seed 0 checkpoints are out of domain on these captures: a different place, rig handling and LiDAR height (batch B median 1.43 m), and a session, route and night conditions they never saw.
7. **Small sets.**
   - Dusk has 13 blocks and no vehicles.
   - Batch B is one session on one evening.
   - The pooled row mixes two label sets, two routes and two tilt limits; whether to pool is not decided.

## 6. Provenance and cost

- **Label sets:** both verified against their manifests.
  - `det-gt-rw-A-v1`: `boxes.json` sha256 `4341b77b…`, MANIFEST `f48c228b…`.
  - `det-gt-rw-B-v1`: `boxes.json` `233fb158…`, MANIFEST `49d20e1d…`.
- **Weights:** the sha256 of each `final.pt` is in the json's `forward_log`. Weight-code guards: `weight_hashes_v5` for C, C+R-GRT, C+R-CFAR and C+R-CFAR-1; `v5x_equiv.check_weight_code` for C+R-tok.
- **GPU:** all on GPU 2 (RTX PRO 6000 Blackwell). Neighbour guard (`realworld/rw_bench_gpu.sh`), 45 GB cap per process, 2 loader workers. GPU 3 was never used.
  - Ledger `rwdet`: 0.90 GPU-h for this benchmark. Batch B GRT maps 97 s; tokens A 92 s and B 59 s; forwards 1,477 s (A) and 1,522 s (B), mostly loader-bound at 2 workers.
- **Inputs:**
  - Batch A: the v4 capture caches (camera cylinder images, 5-sweep CFAR meta, GRT maps), plus new GRT decoder tokens on the label rows.
  - Batch B: all of these built with the same functions (`realworld/rw_bench.py prep`, `grt`, `tokens`).
- **CPU:** server5, nice 19.
- **API:** USD 0.
