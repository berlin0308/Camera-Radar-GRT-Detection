# Batch B curation card (11/15 night clips)

Real capture batch B consists of 18 clips recorded on 11/15 between 18:57 and 19:29. The sender cut them from 5 source traces; the index is `data/iq1m/realworld_incoming/2026-11-15_clipsA/clips.csv`. Each clip went through `realworld/curate.py` unchanged, as batch `B` in `configs/realworld_curate.yaml`.

**Use (Po-Lin, 11/17 via main): demo material, and labelled for evaluation** ("當demo 素材 也要標注來評估"). It is labelled with batch A's pipeline and frozen as `det-gt-rw-B-v1` (`docs/designs/realworld-det-labels.md` §11; card `docs/results/det-gt-rw-B-v1-card.md`). Nothing trains on it, and it is in no v5 table; how it enters a results table is decided later.

**Final curation (11/17, re-curated; this is what the labels use).**
- **Pitch limit for batch B only: −10° to +8°.** Po-Lin answered "可以" to relaxing the tilt limit (`tilt_by_batch: B` in `configs/realworld_curate.yaml`; `curate.batch_cfg`). Batch A still reads v4's −5° to +8°.
- **Indoor:** all 18 clips are outdoor, confirmed by Po-Lin ("batch B都是戶外").
- **Dark-window evidence as batch A:** VoxelNeXt on every test row of batch B (`realworld/rw_protocol.py vxn`, GPU 1, no NMS "Error!"), passed to `curate.py --vxn`.
- **Batch A unchanged:** its 20 per-capture files keep their sha256, and its 381 rows in the 433-row `realworld_curated/index.csv` are byte-identical (checked after every pass). `det-gt-rw-A-v1` is not touched.

| | windows | minutes | 10 s blocks |
|---|---|---|---|
| recorded (radar time) | 52 | 7.42 | |
| kept | 42 | 6.69 | 44 |
| kept, not static (labelled) | 32 | 5.03 | 33 |

Dropped: short (clip tail < 5 s) 7, tilted 3 (18:57 window 3 at −11.3°; 19:18, where a person stands close and the rig points down, −14.7° and −26.1°). Static kept windows (not labelled, as in batch A): 10, of which 6 are the 19:11 stationary clip. Label rows: **353** in 15 clips (19:11, 19:13 and 19:18 have none).

Per clip, final curation. Minutes are kept / kept-not-static; persons / vehicles are the keep rule's evidence (camera, or VoxelNeXt in dark windows), summed over kept windows.

| clip | source, offset | windows | kept | static | dropped | pitch ° | minutes | label rows | persons / vehicles |
|---|---|---|---|---|---|---|---|---|---|
| 18:57 | 18:56 30–62 s | 4 | 3 | 0 | 1 tilted | −11.3 to −5.9 | 0.50 / 0.50 | 37 | 2 / 3 |
| 18:58 | 18:56 94–114 s | 2 | 2 | 0 | – | −6.3 to −5.8 | 0.33 / 0.33 | 23 | 2 / 3 |
| 19:01 | 18:56 262–292 s | 3 | 3 | 0 | – | −5.8 to −2.4 | 0.50 / 0.50 | 35 | 5 / 4 |
| 19:02 | 18:56 318–330 s | 2 | 1 | 0 | 1 short | −3.9 | 0.17 / 0.17 | 12 | 8 / 1 |
| 19:04 | 18:56 438–448 s | 1 | 1 | 0 | – | −7.9 | 0.17 / 0.17 | 10 | 4 / 2 |
| 19:05 | 18:56 502–528 s | 3 | 3 | 0 | – | −7.2 to −6.4 | 0.43 / 0.43 | 30 | 10 / 6 |
| 19:07 | 19:06 46–60 s | 2 | 1 | 0 | 1 short | −5.8 to −4.0 | 0.17 / 0.17 | 12 | 3 / 3 |
| 19:08 | 19:06 142–158 s | 2 | 2 | 0 | – | −9.3 to −9.2 | 0.27 / 0.27 | 18 | 2 / 2 |
| 19:10 | 19:06 248–262 s | 2 | 1 | 0 | 1 short | −3.8 to −3.6 | 0.17 / 0.17 | 12 | 3 / 5 |
| 19:11 | 19:11 0–66 s | 7 | 6 | 6 | 1 short | −6.8 | 1.00 / 0.00 | 0 | 11 / 5 |
| 19:13 | 19:13 0–24 s | 3 | 2 | 2 | 1 short | −1.5 to −0.5 | 0.33 / 0.00 | 0 | 2 / 7 |
| 19:14 | 19:13 62–78 s | 2 | 2 | 1 | – | −5.2 to −3.1 | 0.27 / 0.10 | 6 | 2 / 4 |
| 19:18 | 19:13 284–304 s | 2 | 0 | 0 | 2 tilted | −26.1 to −14.7 | 0.00 / 0.00 | 0 | 0 / 0 |
| 19:19 | 19:13 348–358 s | 1 | 1 | 0 | – | −3.7 | 0.17 / 0.17 | 10 | 2 / 2 |
| 19:21 | 19:20 4–16 s | 2 | 1 | 0 | 1 short | −5.3 to −5.1 | 0.17 / 0.17 | 12 | 2 / 3 |
| 19:25 | 19:20 256–300 s | 5 | 4 | 0 | 1 short | −8.2 to −4.7 | 0.67 / 0.67 | 49 | 4 / 5 |
| 19:26 | 19:20 350–416 s | 7 | 7 | 1 | – | −8.5 to −2.8 | 1.10 / 0.93 | 67 | 8 / 9 |
| 19:28 | 19:20 438–456 s | 2 | 2 | 0 | – | −5.5 to −3.2 | 0.30 / 0.30 | 20 | 1 / 3 |

**Against the night targets** (batch A card §4): 33 labelled blocks of ≥ 70; recording ~7.4 of ~45 min, so about 38 more minutes held level are still needed; second night session and second route met; the day route still not covered. Label counts against ≥ 250 near VRU and ≥ 200 vehicles: see the `det-gt-rw-B-v1` card.

**What a −10° limit means for these labels.** The LiDAR GT's fixed z band shifts about 1 m at 10 m range for a −6° pitch, so occupancy scored on these windows would not match I/Q-1M's band; that is a scoring question for later. The box labels are unaffected in kind: OpenBox's ground model is local (1 m × 5° cells) and VoxelNeXt's z shift uses each clip's own ground height.

Sensor faults per clip are in the section of that name below; they do not depend on the curation.

---

## First pass (11/17, v4's envelope; superseded by the final curation above)

Batch A's outputs did not change. Its 20 per-capture files (`keep.csv`, `keep.json`, `detections.json`, `keep_drop.jpg`) have the same sha256 before and after. Its 381 rows in the rebuilt `realworld_curated/index.csv` are identical; the index now has 433 rows.

## How it ran

- **Machine.** server5, CPU only, nice 19, ≤ 8 threads. GPU time and API cost were both 0 in this first pass.
- **Poses.** `realworld/kiss_pose.py` computed KISS-ICP poses into `data/results/realworld/pose/<clip>/`, which feed the `static` flag. `curate.py` now also looks in that folder for batches after A.
- **Night evidence: camera only.** Batch A's night captures also counted VoxelNeXt boxes as evidence in dark windows. Batch B has no VoxelNeXt cache, because that needs a GPU (rule 14, budget 0).
- **Indoor check (Po-Lin confirmed it on 11/17).** I looked at one gamma-lifted frame per window (`data/results/realworld/batchB/rwB_sheet_*.jpg`). All 18 clips are outdoor throughout, so each is entered as `[]` under `indoor_windows`.
- **Logs:** `data/results/realworld/batchB/run{1,2}.log`.

## Result: tilt removes most of batch B

| | windows | minutes |
|---|---|---|
| recorded (radar time) | 52 | 7.42 |
| kept | 12 | 1.95 |
| kept, not static | 9 | 1.43 |

Sizes, using radar timestamps: 8,906 radar frames and 4,409 LiDAR scans. That is 7.42 min, not 7.6: the 9,126 in the hand-off is the clips' `dur_s` × 20 Hz.

**Why windows were dropped:**

| reason | windows |
|---|---|
| tilted | 36 |
| short (clip tail < 5 s) | 3 |
| empty | 1 |

**What is tilted.**
- The rig was held pitched down. Median window pitch is −5.8°, and the 5–95 % range is −10.4° to −2.0°.
- v4's envelope is [−5°, +8°]. It was set from I/Q-1M's own handheld pitch (−2.0° to +5.0° on fifth and shadyside.central), widened by 3°, because the GT is a fixed z band in the LiDAR frame and every model was trained on I/Q-1M's attitudes (`configs/realworld_v4.yaml`).
- Roll is within bounds everywhere (−3.5° to +4.4°).
- The 19:11 Chase-intersection clip (64 s, stationary) sits at −6.8° throughout, so all 7 of its windows drop.
- 19:18 is −15° to −26°: a person is close in front of the rig, and the rig is pointed down at them.

**Per clip.** Columns: s = seconds; win = windows; static = static windows among the kept ones. Pitch is the range of window-mean pitch. Persons / vehicles are camera-detector counts summed over kept windows (max per window).

| clip | source, offset | s | win | kept | static | dropped | pitch ° | persons / vehicles |
|---|---|---|---|---|---|---|---|---|
| 18:57 | 18:56 30–62 s | 32 | 4 | 0 | 0 | 4 tilted | −11.3 to −5.9 | 0 / 0 |
| 18:58 | 18:56 94–114 s | 20 | 2 | 0 | 0 | 2 tilted | −6.3 to −5.8 | 0 / 0 |
| 19:01 | 18:56 262–292 s | 30 | 3 | 2 | 0 | 1 tilted | −5.8 to −2.4 | 2 / 2 |
| 19:02 | 18:56 318–330 s | 12 | 2 | 1 | 0 | 1 short | −3.9 | 8 / 1 |
| 19:04 | 18:56 438–448 s | 10 | 1 | 0 | 0 | 1 tilted | −7.9 | 0 / 0 |
| 19:05 | 18:56 502–528 s | 26 | 3 | 0 | 0 | 3 tilted | −7.2 to −6.4 | 0 / 0 |
| 19:07 | 19:06 46–60 s | 14 | 2 | 1 | 0 | 1 tilted | −5.8 to −4.0 | 3 / 3 |
| 19:08 | 19:06 142–158 s | 16 | 2 | 0 | 0 | 2 tilted | −9.3 to −9.2 | 0 / 0 |
| 19:10 | 19:06 248–262 s | 14 | 2 | 1 | 0 | 1 short | −3.8 to −3.6 | 2 / 5 |
| 19:11 | 19:11 0–66 s | 64 | 7 | 0 | 0 | 7 tilted | −6.8 | 0 / 0 |
| 19:13 | 19:13 0–24 s | 22 | 3 | 2 | 2 | 1 short | −1.5 to −0.5 | 0 / 6 |
| 19:14 | 19:13 62–78 s | 16 | 2 | 1 | 1 | 1 tilted | −5.2 to −3.1 | 0 / 2 |
| 19:18 | 19:13 284–304 s | 20 | 2 | 0 | 0 | 2 tilted | −26.1 to −14.7 | 0 / 0 |
| 19:19 | 19:13 348–358 s | 10 | 1 | 1 | 0 | – | −3.7 | 1 / 2 |
| 19:21 | 19:20 4–16 s | 12 | 2 | 0 | 0 | 2 tilted | −5.3 to −5.1 | 0 / 0 |
| 19:25 | 19:20 256–300 s | 44 | 5 | 1 | 0 | 4 tilted | −8.2 to −4.7 | 0 / 1 |
| 19:26 | 19:20 350–416 s | 66 | 7 | 2 | 0 | 5 tilted | −8.5 to −2.8 | 0 / 2 |
| 19:28 | 19:20 438–456 s | 18 | 2 | 0 | 0 | 1 empty, 1 tilted | −5.5 to −3.2 | 0 / 0 |

Every window is night: the sun was 22–28° below the horizon.

## Against the batch A card's night targets

Batch A's card (`det-gt-rw-A-v1-card.md` §4) set these targets for batch B at night:
- at least 70 labelled blocks;
- at least 250 near VRU and at least 200 vehicles;
- at least 2 routes, including the day route;
- at least 2 sessions;
- about 45 min recorded.

**Comparison.** The kept non-static windows are the ones that would be labelled. The first column applies the rule as it stands. The second only shows what a wider pitch envelope would keep; it is not applied.

| | as curated (pitch ≥ −5°) | if pitch ≥ −10° (not applied) | target | gap (as curated) |
|---|---|---|---|---|
| recorded min | 7.4 | 7.4 | ~45 | ~38 min |
| windows (min) | 9 (1.4) | 27 (4.1) | | |
| 10 s blocks | 10 | 29 | ≥ 70 | 60 |
| label frames (every 4th scan) | ~210 | ~607 | | |
| camera persons / vehicles | 16 / 16 | 28 / 42 | | |
| near VRU, estimated | ~70 | ~125 | ≥ 250 | ~180 |
| vehicles, estimated | ~65 | ~170 | ≥ 200 | ~135 |
| sessions | 1 (a second night session) | | ≥ 2 | met, with batch A's 11/05 |
| routes | 1 new route | | ≥ 2, including the day route | 2nd route met; the day route is not covered |

**How the label estimates were made (rough).** Batch A's night capture has 179 labelled near VRU against 40 camera person counts, about 4.5×. It has 190 labelled vehicles against 46 camera vehicle counts, about 4.1×. The estimates apply these ratios to B's camera counts. They are no substitute for labels.

**Route.** The clips are a commercial street (shops, restaurants, a Chase bank corner) and multi-lane arterial roads. That route is in neither batch A's night captures (campus streets) nor its day captures (campus walkways and the parking lot). No GPS was recorded, so the place comes from the camera frames.

**Weather.** The hand-off calls these night-rain clips, but no rain is visible in the 54 frames I looked at: roads and sidewalks look dry, and there are no drops on the lens. So batch B adds a second night session and a second route, not a weather condition.

## Sensor faults per clip

Computed by `realworld/sensor_faults.py`, which reads the raw clips only. Output: `data/results/realworld/faults/<clip>.json` and `faults_batchB.csv`.

**What the columns count:**
- **Radar zero-filled:** frames with at least one run of ≥ 728 zero samples (one lost UDP packet).
- **LiDAR / camera / IMU missing:** frames implied by timestamp steps longer than 1.5 × the nominal period.
- **Luma:** the central-crop mean of 1 frame per second, as median (min).
- **Sharpness:** variance of the Laplacian, as median (min); low means blur.

| clip | radar zero-filled | LiDAR missing (max step) | camera missing | IMU missing | luma | sharpness |
|---|---|---|---|---|---|---|
| 18:57 | 3 / 640 (0.5 %) | 3, 0.9 % (0.30 s) | 0 | 3 | 11 (7) | 7.4 (1.5) |
| 18:58 | 3 / 400 (0.8 %) | 1, 0.5 % (0.20 s) | 0 | 3 | 14 (12) | 8.2 (6.6) |
| 19:01 | 5 / 600 (0.8 %) | 3, 1.0 % (0.30 s) | 0 | 2 | 21 (11) | 10.3 (4.4) |
| 19:02 | 1 / 240 (0.4 %) | 0 | 1 | 3 | 38 (28) | 13.6 (11.1) |
| 19:04 | 0 / 200 | 0 | 0 | 1 | 28 (23) | 19.1 (10.9) |
| 19:05 | 1 / 520 (0.2 %) | 3, 1.1 % (0.30 s) | 2 | 3 | 12 (8) | 4.8 (2.2) |
| 19:07 | 1 / 280 (0.4 %) | 5, 3.6 % (0.30 s) | 0 | 0 | 27 (22) | 11.7 (8.9) |
| 19:08 | 0 / 320 | 0 | 0 | 1 | 26 (24) | 13.0 (10.6) |
| 19:10 | 2 / 280 (0.7 %) | **11, 7.9 % (0.40 s)** | 0 | 1 | 28 (21) | 12.5 (9.9) |
| 19:11 | 2 / 1,272 (0.2 %) | 0 | 0 | 7 | 31 (26) | 26.5 (19.5) |
| 19:13 | 3 / 434 (0.7 %) | 0 | 0 | 2 | 24 (17) | 10.6 (5.8) |
| 19:14 | 1 / 320 (0.3 %) | 0 | 1 | 1 | 13 (10) | 6.5 (3.5) |
| 19:18 | 5 / 400 (1.2 %) | 2, 1.0 % (0.20 s) | 0 | 2 | 27 (15) | 12.6 (3.5) |
| 19:19 | 0 / 200 | 0 | 0 | 2 | 36 (27) | 13.4 (11.9) |
| 19:21 | 1 / 240 (0.4 %) | 0 | 0 | 2 | 11 (9) | 5.6 (3.8) |
| 19:25 | 2 / 880 (0.2 %) | 8, 1.8 % (0.30 s) | 0 | 2 | 11 (8) | 4.8 (1.7) |
| 19:26 | 2 / 1,320 (0.2 %) | 10, 1.5 % (0.30 s) | 0 | 6 | 14 (9) | 6.7 (2.2) |
| 19:28 | 1 / 360 (0.3 %) | **12, 6.7 % (0.30 s)** | 0 | 2 | 14 (12) | 5.8 (4.3) |
| **all** | 33 / 8,906 (0.37 %) | 58 / 4,467 (1.3 %) | 4 | 43 | | |

**Radar.**
- No frame is entirely zero, and no radar frame is missing from the timestamps.
- `radar/valid` is true for every frame in every clip, including the 33 zero-filled ones. In batch A's full traces, `valid` does mark some frames (1 to 8 per capture), so the clipping step may have reset it. Any code that trusts `valid` will treat B's zero-filled frames as complete. This needs the sender's or Po-Lin's check.

**LiDAR.** Clips 19:10 (7.9 %) and 19:28 (6.7 %) are the worst. A missing scan is 0.1 to 0.3 s. Every window passed the sync check: at most 11.5 % of radar frames had no LiDAR or camera frame within 50 ms, against a 25 % limit.

**Camera.**
- The video is very dark, as it was at night in batch A: median luma 10–38 here, against 15 on 11/05.
- Clipping is negligible: fewer than 0.01 % of pixels are ≥ 250, even with headlights in frame.
- The darkest clips are also the blurriest (sharpness median below 7): 19:05, 19:14, 19:21, 19:25, 19:26 and 19:28. In those, moving cars smear at night exposure, as the sender's note on 19:26 says.
- Every sampled frame decoded.

## Decisions (all taken on 11/17 by Po-Lin via main)

1. **Pitch envelope for batch B: widened to −10° ("可以").**
   - As curated, batch B adds 10 blocks of night data, so it barely moves the night targets.
   - Widening to −10° for B would keep 29 blocks. It is a rule change, though: the envelope protects the fixed z band of the GT and the models' training attitudes. A −6° pitch drops the band by about 1 m at 10 m range.
   - Options: keep the rule; widen it for B with the reason recorded; or re-record holding the rig level. The third is the only one that keeps batch B comparable to batch A.
2. **Indoor ranges: `[]` confirmed ("batch B都是戶外").**
3. **`radar/valid`.** Still open: whether the clipping reset it (no effect on the labels, which sit on the LiDAR frame).

**Recording time.** Night still needs about 38 more minutes recorded, held level, on at least one route that batch A's day captures used.
