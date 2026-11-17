# Real-world 3D detection labels for the red-rover captures (real capture batch A, `det-gt-rw-A-v1`): design

Status: **approved 2026-11-15; amended the same day to one human rater (Po-Lin labels the non-high items plus an audit; §9 amendment). Approved by Po-Lin, via main: "approve / 這個叫做real capture batch A好了 / 我今天有錄batch B 傳完再叫你整理 / 現在處理A"); D1–D9 as recommended (§9). Step 1 (this PR) spent nothing; step 2 builds batch A's label set.** Eng lane, branch `eng/realworld-labels`. Asked by Po-Lin: "our real-world captures — how should we organize them? Labels could go to Yihao early." Goal: turn the five captures into a labelled real-world detection test set (VRU and vehicle boxes in det-v1 format), with Yihao's batches ready to send. Counts below come from caches that already exist (`realworld/det_labels_census.py`; outputs `docs/results/realworld-det-labels-census.json` and `docs/results/realworld-det-labels-vxn-recall.json`). Every estimate is marked ESTIMATE or ASSUMED.

**Update 2026-11-15 (Po-Lin via main):** "但很多沒用吧？因為沒有人或車 你先幫我確認哪些要留？整理在一個要的地方 我之後還有有多的capture". Many windows have no person or vehicle, so §1a adds a keep / drop pass per 10 s window, one curated folder for the kept data (`data/iq1m/realworld_curated/`), and a script, `realworld/curate.py`, that Po-Lin runs on every later capture. Label rows and estimates (§2, §7) are now computed on kept windows only. Census of the kept rows: `docs/results/realworld-det-labels-keep.json`.

## 0. Summary

| Question | Proposal | § |
|---|---|---|
| Keep / drop | Per 10 s window: **KEEP** = outdoor, level (v4 tilt limits), synced, and at least one person or vehicle within 25 m (CPU camera detector ranged by LiDAR; at night VoxelNeXt counts too). **63.0 min → 22.1 min kept** (132 of 381 windows). Curated in `data/iq1m/realworld_curated/`; raw data untouched | 1a |
| Which frames | The test rows (every 4th GT row at stride 4, 0.8 s apart) in **KEEP windows where the rig is moving** (not static): **1,271 rows** (day 619, dusk 123, night 529). Kept static windows (another 372 rows) are flagged and not labelled by default (D8) | 1a, 2 |
| Conditions | Day: three 10/29 captures. Dusk: 11/03 (twilight, descriptive only). Night: 11/05 (real low light). No real weather segment | 3 |
| Candidates | det-v1's two sources: **OpenBox** (Grounding DINO + SAM2 lifted onto LiDAR), ported to the capture camera layout, plus **VoxelNeXt-only** boxes (already cached on every row). VoxelNeXt alone would miss 16 % of confirmed near pedestrians and 44 % of far ones on the dev folds | 4.1 |
| Labelling | det-v1's frozen prompt, views, parser and routing, on the Batches API. Night and dusk views are brightness-lifted for display | 4 |
| Yihao | **Recommended: he rates every item** (about 2,900, about 7 pages of 450), not only the near-VRU bucket. Pages need no Claude answer, so they can go out about one day after approval | 6 |
| Gold gate | 10 gold per page, at least 9 correct (det-v1 uses 5 of 5, which voided 3 of his last 5 pages) | 6 |
| Cost (ESTIMATE) | About 0.4 GPU-h (OpenBox, GPUs 0–1), about USD 10 Claude (cap 25), Yihao about 1.6 h, Po-Lin about 1 h, CPU about 2 h | 7 |
| Batches | The five captures here are **real capture batch A** (`batches:` in `configs/realworld_curate.yaml`, a `batch` column in every `keep.csv` and `index.csv`). Batch B (recorded 11/15) is appended through `curate.py` and gets its own label set; batch A is never edited | 1a, 4.6 |
| Label set | `det-gt-rw-A-v1` under batch A's data root (`data_s4/realworld_v4/labels/det_gt/`), with its own manifest and its own config `configs/det_protocol_rw.yaml`. Hash-pinned det-v1 / v5 files are not edited | 4.6 |

## 1. The captures (per-capture manifest)

All five come from the I/Q-1M rig (same Ouster serial, I/Q-1M radar config) on the CMU campus (`docs/realworld-v4-checks.md` §1–2). Windows are 10 s of radar time. **Primary** = not indoor, not tilted (window-mean IMU pitch outside -5 … 8° or roll outside -6.9 … 6.8°), not static (median KISS-ICP speed < 0.2 m/s), as frozen for v4. Test rows: every 4th GT row (1.25 Hz). VoxelNeXt boxes: the det-qual cache `voxelnext_rw_detqual` (every primary test row, GPU 1, no "Error!"), filtered by det-v1's candidate rule: `configs/det_protocol.yaml` thresholds, the 1 ms frame rule, the region (±56°, < 22.37 m) and class-blind NMS per group. These are raw detector boxes, not labels.

| capture (local) | condition, sun elevation | length | windows: all / indoor / tilted / static / **primary** | test rows: all / outdoor / **primary** (with LiDAR frame) | LiDAR height (primary) | grey level (primary) | VoxelNeXt VRU 0–10 / 10–22.4 m | VoxelNeXt vehicles 0–10 / 10–22.4 m | primary windows with a box |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| 2026-10-29 15:49:40 | day, +23.6 … +20.8° | 1,232 s | 124 / 23 / 39 / 40 / **38** | 1,537 / 1,250 / **475** (468) | 1.21 m | 117 | 107 / 106 | 329 / 222 | 36 |
| 2026-10-29 16:12:38 | day, +20.4 … +19.0° | 593 s | 60 / 0 / 34 / 15 / **19** | 739 / 739 / **227** (225) | 1.23 m | 84 | 297 / 169 | 2 / 11 | 18 |
| 2026-10-29 16:27:55 | day, +18.1 … +17.5° | 256 s | 26 / 0 / 18 / 4 / **7** | 318 / 318 / **88** (88) | 1.37 m | 66 | 45 / 50 | 0 / 0 | 7 |
| 2026-11-03 17:11:37 | dusk, -0.4 … -1.6° | 407 s | 41 / 21 / 13 / 0 / **12** | 507 / 249 / **149** (148) | 1.29 m | 63 | 52 / 70 | 0 / 0 | 11 |
| 2026-11-05 19:11:08 | night, -23.0 … -27.1° | 1,292 s | 130 / 38 / 62 / 18 / **47** | 1,613 / 1,150 / **588** (585) | 1.05 m | 15 | 190 / 139 | 48 / 38 | 41 |
| **total** | | 3,780 s | 381 / 82 / 166 / 77 / **123** | 4,714 / 3,706 / **1,527 (1,514)** | | | **691 / 534** | **379 / 271** | 113 |

Windows can carry several labels, so the excluded counts overlap. I/Q-1M reference: LiDAR height 1.00 m on the handheld training traces and 1.09 m on the dev test traces; grey level of fifth's clean test images 99.

Reading:
- **Vehicles come almost all from one capture.** 15-49-40 (a parking lot) holds 551 of the 650 VoxelNeXt vehicle boxes, and the night capture 86. Day vehicle AP is effectively one scene, and dusk has no vehicles at all.
- **VRUs are spread out.** 16-12-38 is dense (466 boxes on 227 rows: people around the rig and at a crossing). The night capture has 329 boxes on 585 rows, in 41 of its 47 primary windows.
- Per-window counts are in the census JSON (`vxn_per_primary_window`). The busiest windows hold 47–56 boxes.

## 1a. Keep / drop per window, and the curated set (Po-Lin, 2026-11-15)

**Rule** (`configs/realworld_curate.yaml`; `realworld/curate.py`). Each 10 s window is **KEPT** when it is all of the following:
- **outdoor:** not in the capture's indoor ranges (the visual audit Po-Lin confirmed for v4);
- **level:** window-mean IMU pitch in -5 … 8° and roll in -6.9 … 6.8° (v4's limits);
- **synced:** at most 25 % of its radar frames lack a LiDAR or camera frame within 50 ms;
- **long enough:** at least 5 s of radar time;
- **not empty:** at least one person or vehicle within 25 m inside the FOV.

Otherwise it is **DROPPED**, with the first failing reason (`indoor`, `tilted`, `sync`, `short`, `empty`).

The object evidence for "not empty":
- A CPU COCO detector (torchvision Faster R-CNN MobileNet-v3, score ≥ 0.6, classes person / car / bus / truck) runs on 3 camera frames per window. Dark frames are gamma-lifted first.
- Each 2D box is ranged with the LiDAR points of the nearest scan that project into the box's core, using the I/Q-1M calibration.
- In windows darker than grey level 40 (night), VoxelNeXt boxes of the det-qual cache also count, because the camera misses people there.
- No Claude call is made.

`static` (rig set down; KISS-ICP pose speed < 0.2 m/s) is recorded as a flag and does not drop a window. CPU only: about 10 min for all five captures.

| capture | condition | minutes total → kept | windows kept / all | dropped: indoor / tilted / sync / short / empty | kept windows that are static | persons / vehicles (sum over kept windows of the per-window max) |
|---|---|---|---|---|---:|---|
| 2026-10-29 15:49:40 | day | 20.5 → **8.2** | 49 / 124 | 23 / 39 / 0 / 1 / 12 | 21 | 53 / 305 |
| 2026-10-29 16:12:38 | day | 9.9 → **3.8** | 23 / 60 | 0 / 34 / 0 / 1 / 2 | 7 | 84 / 16 |
| 2026-10-29 16:27:55 | day | 4.3 → **1.2** | 7 / 26 | 0 / 18 / 0 / 0 / 1 | 1 | 25 / 2 |
| 2026-11-03 17:11:37 | dusk | 6.8 → **1.7** | 10 / 41 | 21 / 8 / 0 / 0 / 2 | 0 | 17 / 1 |
| 2026-11-05 19:11:08 | night | 21.5 → **7.2** | 43 / 130 | 38 / 45 / 0 / 0 / 4 | 0 | 80 / 55 |
| **total** | | **63.0 → 22.1** | **132 / 381** | 82 / 144 / 0 / 2 / 21 | 29 | 259 / 379 |

Reading:
- **Tilt is the main loss, not emptiness.** Only 21 windows are dropped as empty. 144 are dropped for tilt, and 109 of those contain a person or vehicle.
  - Widening the tilt limits by 3° would bring back 54 of them (36 on 15-49-40, which sits just outside the roll limit); by 6°, 73.
  - The models were trained on I/Q-1M's attitudes, and the GT band is fixed in the LiDAR frame, which is why v4 set the limits. Widening them is decision D7.
- **No window fails sync.** The worst is the dusk capture's 4.4 % LiDAR loss, spread thinly.
- **At night, 7 kept windows rest on VoxelNeXt alone** (the camera detector found nothing ranged). In the day, 6 windows dropped as empty have ≥ 2 VoxelNeXt VRU boxes: 15-49-40 windows 28, 29, 115 and 120, 16-12-38 window 9, 16-27-55 window 17. They are likely hedges or poles; see the sheets.
- Person / vehicle numbers sum each kept window's maximum over its 3 frames. They show where objects are, not how many labels there will be (§7).

**Contact sheets for eyeballing** (one tile per window, the middle frame, green = KEEP, red = DROP with its reason; thick boxes = ranged detections; `p` / `v` = counts):
- `data/iq1m/realworld_curated/2026-10-29.15-49-40/keep_drop.jpg` (day: indoor start, parking lot)
- `data/iq1m/realworld_curated/2026-11-05.19-11-08/keep_drop.jpg` (night)
- `data/iq1m/realworld_curated/2026-10-29.16-27-55/keep_drop.jpg` (day, held tilted)

**Curated set: one place, no copies, nothing deleted.** Per capture, `data/iq1m/realworld_curated/<capture>/` holds:
- `keep.csv`: capture, window, t0, t1 (unix s), n_person, n_vehicle, condition, keep, reason, plus static, camera and VoxelNeXt counts, luma, pitch, roll and unsynced share;
- `keep.json`: the same, plus a summary. Code reads it through `realworld.curate.kept_windows(capture)` and `keep_mask(capture, ts)`;
- `detections.json`: camera boxes, reused on a rerun;
- `keep_drop.jpg`;
- relative symlinks `camera`, `lidar`, `radar`, `imu`, `config.yaml` to the raw capture, so the folder reads as a trace.

`data/iq1m/realworld_curated/index.csv` is all captures' rows together, rebuilt on every run. The raw captures in `data/iq1m/realworld/` stay read-only.

**A new capture** (repeatable):
1. Copy the capture to `data/iq1m/realworld/<capture>`.
2. Run:
   ```
   envs/grt/bin/python realworld/curate.py data/iq1m/realworld/<capture>
   ```
   Every window is marked `indoor_unreviewed` (never kept) until step 3 is done.
3. Look at `keep_drop.jpg` and add the capture's indoor window ranges to `configs/realworld_curate.yaml` `indoor_windows` (`[]` if outdoor throughout).
4. Run step 2 again. Detections are reused, so the rerun takes seconds.

A window Po-Lin wants flipped after looking at a sheet goes into `overrides:` in the same yaml (`<capture>: {<window>: {keep: true|false, why: ...}}`). The row then shows `reason` = `override: <why>`, and the automatic reason stays in `auto_reason`.

Optional inputs: `--pose` (a KISS-ICP `pose.npz` from `realworld/kiss_pose.py`, about 1 min of CPU per minute of capture; without it `static` is `unknown`) and `--vxn` (a VoxelNeXt `det.npz`, GPU 0 or 1, about 1 min; without it the night evidence is camera-only). **Batches.** Every capture belongs to one real capture batch (`batches:` in the yaml; `curate.py` refuses a capture without one). Batch A = these five captures. A later batch (B, recorded 11/15) is curated the same way, is added to the same `index.csv` with its own `batch` value, and gets its own data root (`data_s4/realworld_<batch>`) and label set (`det-gt-rw-<batch>-v1`). An earlier batch's label set is never edited (det-v1 §3.8). Code reads a batch through `realworld.curate.captures_of(batch)`.

## 2. Frame sampling

- **Label rows = the test rows in KEEP windows that are not static, with a LiDAR scan within 1 ms, minus the 5 night scans too sparse for VoxelNeXt (2081–2113): 1,271 rows** (day 619, dusk 123, night 529; `realworld-det-labels-keep.json`).
  - These are v4's primary rows minus the 20 windows found empty, so VoxelNeXt already covers every one of them and costs no GPU. On those rows: 1,167 VRU and 650 vehicle boxes, against 1,225 and 650 on all primary rows. Dropping the empty windows removes 238 rows and only 58 boxes.
  - The spacing (0.8 s) equals det-v1's label rows. The 10 s block bootstrap has 50 day, 10 dusk and 43 night blocks.
- **Kept static windows** (29 windows, 372 rows, almost all day: the rig set down in the parking lot or on the plaza) are in the curated set but not in the default label rows (D8). They repeat one scene for minutes: 15-49-40's 21 static windows would add about 560 boxes (extrapolated from its moving windows' rate), mostly the same parked cars. VoxelNeXt never ran on them (about 1 GPU-min). v4 excluded them as well.
- **Not proposed: denser rows** (every 2nd GT row, 2.5 Hz). That doubles every cost for little extra information under a 10 s block bootstrap, and consecutive rows show the same people.
- **Not proposed: tilted windows** (D7). Tilt breaks the ground model, VoxelNeXt's z shift and every model's input distribution. They can be added later as an appended row set with the same frozen pipeline, as det-v1 did for its validation rows.

## 3. What each capture can stand for

| capture | stands for | caveats |
|---|---|---|
| 10/29 ×3 | **day** (sun +17.5 … +23.6°) | The radar sits about 3.5° off in azimuth relative to I/Q-1M on these three (`docs/realworld-v4-checks.md` §3). This does not affect labels, which live in the LiDAR frame; it matters for scoring, and v4's `yawfix` sensitivity carries over. 16-27-55 is held high (LiDAR 1.37 m) |
| 11/03 | **dusk** (civil twilight) | 12 primary windows and no vehicles: means and CIs only, no contrast (as v4). LiDAR frame loss 4.4 %, the worst of the five |
| 11/05 | **night**: the only real degraded condition (camera at about 0.15 of day brightness, lit by street lamps in places) | A different route from the day captures, so night vs day mixes scene and light (as v4). The camera is also the labelling source, so night GT may be less complete (§5, §8) |
| none | real rain, snow, fog, mud, dropout | No real weather or occlusion segment exists in the captures. Real-world detection can only test day vs night |

## 4. How the det-v1 pipeline applies

The frozen det-v1 pipeline (`docs/designs/detection-protocol.md` and its Amendments 1–5) runs unchanged where it can. Each departure is listed in §5.

### 4.1 Candidates (det-v1 §3.1)

1. **OpenBox teacher, ported.** `detect/openbox_pilot.py run` is unchanged: public Grounding DINO base and SAM2 hiera-large, the same prompt and thresholds, the same visible-surface keep and `boxes_of`. Its staging input is new: a capture stager writes the same `cache/det3d/openbox_pilot_in/<trace>/<row>.npz|.jpg` layout from the capture's raw `camera/ts` and `camera/video.avi` (I/Q-1M's stager reads `_camera` and `SegLabels`, which a capture does not have). The segment labels are needed only for the frame index, not for the masks.
2. **VoxelNeXt-only candidates.** From `voxelnext_rw_detqual`, with det-v1's NMS and "no OpenBox match under §4.1" rule.
3. **Why OpenBox is needed** (`realworld-det-labels-vxn-recall.json`, det-gt-v1-dev). VoxelNeXt matches only part of the final det-v1 objects that OpenBox found: **near pedestrians 1,744 of 2,078 (0.84), far pedestrians 638 of 1,142 (0.56), near vehicles 0.72, far vehicles 0.50.** A VoxelNeXt-only set would therefore miss about one near person in six and nearly half the far ones, and it would score a radar head's correct detection of such a person as a false positive.
4. Not a source, as in det-v1: a Claude full-frame scan.

### 4.2 Claude pre-pass (det-v1 §3.2, Amendment 2)

- Batches API, model `claude-opus-5-5`, 10 items per request, the frozen prompt files (`prompt_openbox.txt`, `prompt_voxelnext.txt`) and the parser `gt_claude.parse_text`.
- Three views per item (close-up, context, 10 × 10 m BEV), rendered from the staged frame with `detect/gt_views.py`'s drawing functions, which are imported and not changed.
- The key is read from `~/.config/anthropic/api_key` and never printed.

### 4.3 Second rater and gold gate (Amendment 1, Amendment 4)

Covered in §6.

### 4.4 Routing (det-v1 §3.3, Amendment 1)

| item | Yihao = Claude | Yihao ≠ Claude, or either says `unclear` |
|---|---|---|
| primary bucket (VRU < 10 m, not in a vehicle, `e` ≥ 0.5 m) | accepted | **Po-Lin's queue** (as det-v1) |
| every other item (**new**: Yihao rates it too) | accepted | det-v1 routing: Claude `high` accepted, else unresolved |

An item on a voided page falls back to det-v1 routing. The cap of 800 and the seeded draw stay.

### 4.5 Po-Lin's queue and audits (det-v1 §3.4, §3.6)

- **Pilot check, before routing is frozen (as A2).** 40 items, labelled blind by Po-Lin: 20 day or dusk and 20 night, stratified by source and range band. Two jobs:
  - It measures Claude on real-world and night views. If Claude's night `high` answers hold 2 or more errors, night items outside the queue are accepted only when Yihao agrees.
  - Its clear labels become real-world gold items.
- **Queue:** the primary-bucket disagreements, on the existing private review page.
- **Box audit:** 3 strata × 30 (accepted VRU day and dusk, accepted VRU night, accepted vehicles), at most 1 error in 30 as det-v1.
- **Frame audit:** 30 frames (15 day and dusk, 15 night). GT recall is reported **per condition**: the night number is what limits a night claim (§8).

### 4.6 Merge, Amendment 5 and freeze

- `gt_second` merge, then the long-box fix of Amendment 5, unchanged.
- Freeze as `det-gt-rw-A-v1` under batch A's data root `data_s4/realworld_v4/labels/det_gt/` (the v4 capture root, which already holds batch A's GT and VoxelNeXt caches). The manifest records every input hash, the stager commit, the brightness rule and the routing extension.
- Constants go in a **new** `configs/det_protocol_rw.yaml`. It holds only the real-world overrides; everything else is read from det-v1's config. Reason: `configs/det_protocol.yaml` is hash-pinned by v5 (`tests/test_v5.py`) and by det-gt-v1-dev's manifest.
- The capture traces never mix with dev label sets. The real-world code reads no I/Q-1M trace except through the det-v1 gold pool, which is images Po-Lin labelled on the claude-label-check set (fifth, central, ptbreeze), never edgewood or shadyside.west.

## 5. What breaks on real-world data, and how it is handled

| issue | evidence | handling |
|---|---|---|
| **Camera layout** | Captures have raw `camera/{ts,video.avi}` (1920 × 1080 mjpg, 30 Hz). The I/Q-1M code reads `_camera` and `SegLabels` | New stager, nearest camera frame to the row's LiDAR timestamp (radar→camera median 9 ms, p95 ≤ 17 ms; v4 checks). Rows whose camera frame is > 50 ms away are dropped and counted |
| **Calibration** | I/Q-1M camera–LiDAR extrinsics hold on the captures: yaw to about 1°, pitch visually (v4 checks §3). CP calibration differs by 1.22° / 0.14 m | Use `configs/calibration/camera_lidar.yaml` and the official intrinsics, as det-v1 and v4. No refit. Projection errors show as box offsets in the close-up, which the labeller sees |
| **Tilt** | 166 of 381 windows are tilted | Excluded (primary windows only). Inside primary windows, OpenBox's `above_ground` uses a local ground per 1 m × 5° cell, so the remaining few-degree pitch is absorbed |
| **LiDAR height / z band** | 1.05–1.37 m against 1.09 m on the dev traces. VoxelNeXt's z shift already uses each capture's height (det-qual `meta.json`) | The extent rule and the occluded threshold are ground-relative, so labels do not change. The BEV view's fixed band (-0.3 … 0.6 m in the LiDAR frame) is shifted per capture by (h − 1.09 m), so labellers see the same slice above ground as on I/Q-1M (display only). The occupancy GT band is a scoring question, not a labelling one |
| **Sync / LiDAR loss** | 1.5–4.4 % of LiDAR frames lost. A GT row's radar frame can be up to 0.25 s from its LiDAR frame (1.8–4.4 % of rows > 50 ms) | Labels sit on the LiDAR frame, so they are unaffected. All rows are labelled; whether rows with a radar–LiDAR gap > 50 ms are scored is left to the scoring pre-registration (recommended: drop them, about 3 %) |
| **Night camera** | Grey level 15 (day 66–117). OpenBox, Claude and Yihao all read the camera | Night and dusk images are brightness-lifted for **display and for OpenBox's input**: one gamma per capture, set before any label from the median central-crop grey level (target ≈ 90, the day level), recorded in the manifest. Raw pixels are never shown to a model under test. The pilot check measures Claude on these views, and the night frame audit measures what is still missed |
| **Sparse frames** | 5 night LiDAR frames had too few voxels for VoxelNeXt | Dropped from the label rows (§2; listed in the manifest) |
| **Bystanders** | The captures show people on campus | Images go to the Anthropic API and to private Artifact pages shared with Yihao, as det-v1 did with I/Q-1M. **Po-Lin to confirm this is fine for his own recordings** (D5) |

## 6. Yihao's batches

- **Scope (D1).**
  - **Recommended: every item** (about 2,900, ESTIMATE). Night is where Claude is least often `high`, and the real-world set is small enough that coverage matters. It also gives a κ for the whole set.
  - **Alternative: det-v1's primary bucket only** (about 700 items, ESTIMATE).
  - Items are shuffled across captures and sources under opaque ids, as det-v1.
- **Pages.** The det-v1 second-rater page (`detect/gt_second_page.html`), unchanged: the three views, the box note, the seven labels, confidence and the rider flag, blind to Claude, the source and the bucket. 450 items per page, private Artifact with ArtifactData readback as batches 1–6, tested as `test-eng` and the test rows deleted.
- **Gold (D2).**
  - Recommended: **10 gold items per page, pass at ≥ 9 correct** (0.9 ≥ det-v1's 0.85 bar). det-v1's 5-of-5 rule voided three of his five later pages (b3, b5, b6: 4/5, 4/5, 3/5, mostly `unclear` where Po-Lin gave a label), and with 5 items one slip voids a page.
  - Sources: the unused det-v1 gold pool (92 clear claude-label-check items, 35 already used) for page 1, so it can go out before Po-Lin's pilot. Then real-world gold from the pilot check (§4.5), which adds night items.
  - Seven pages need 70 gold items: 57 left in the pool plus about 30 from the pilot.
- **Convention note.** Before the first page, Outreach drafts a short note from the det-v1 gold misses:
  - an occupant seen through a car window is `in_vehicle`;
  - a person cut off at the image edge is still `pedestrian`;
  - `unclear` is only for "cannot tell", not "hard";
  - night views are brightened.

  Po-Lin sends everything himself.
- **When.** Pages need only renders and gold, not Claude's answers, so they can be built in parallel with the Batches job, about one working day after approval (§8). Yihao's motion audit is due about 11/18; Po-Lin decides whether the real-world pages go with it or after it.

## 7. Estimates (ESTIMATES unless measured)

| item | estimate | basis |
|---|---|---|
| **Items** | **about 2,900** (range 1,800–3,050) on the 1,281 label rows | Measured: VoxelNeXt 1,167 VRU and 650 vehicle boxes on these rows. det-v1's ratio of items to VoxelNeXt boxes is 1.62 (VRU) and 1.79 (vehicle) (measured, dev folds) → about 3,050 if OpenBox yields as on I/Q-1M. Night OpenBox yield ASSUMED half of that (dark camera) → about 2,900. Floor: VoxelNeXt only, 1,817. In-vehicle teacher VRU boxes are not sent (det-v1). With the static windows (D8): about 4,200 |
| primary bucket | about 700 | det-v1 share 0.39 of VRU items (2,644 / 6,749, measured) |
| **Yihao** | **all items: about 1.6 h** (7 pages); primary only: about 0.5 h (2 pages); with static windows about 2.2 h (10 pages) | 1.5 s/item (his det-v1 rate) for day items and ASSUMED 3 s for about 550 night items, plus gold and reading the note |
| **Claude API** | **about USD 10** (with static windows about 15); cap USD 25 | det-v1 realised USD 0.0325 per 10-item Batches call (USD 22.76 / 701) → 290 calls about USD 9.5, plus about 10 % for re-asks and the 40 pilot items. Remaining credit on the key not checked |
| **GPU** | **about 0.4 GPU-h** (with static windows 0.53); book 1.0 | OpenBox only, measured 1.15 s/frame on fifth (10,907 frames, 12,528 s) → 1,271 rows about 0.41 h, on GPU 0 or 1 (A6000; central and west ran on GPUs 3 and 0 at 1.08–1.10 s/frame). VoxelNeXt: 0, already cached (static windows: about 1 GPU-min more, the only OpenPCDet run, on GPU 0 or 1). Booked on a new ledger line `rwdet` with a 1 GPU-h stop, because the `realworld` line (0.71 of 2) is reserved for v5's real-world forwards (v5 §9) |
| **Po-Lin** | **about 1 h** (plus a look at the three contact sheets, about 5 min) | pilot 40 items about 5 min; queue about 125–210 items (det-v1 queue share 0.18 of the primary bucket, ASSUMED up to 0.3 at night) about 20–25 min at his 7.3 s/item; box audit 90 items about 11 min; frame audit 30 frames about 15 min |
| CPU | about 2 h, nice 19, ≤ 8 threads (the keep / drop pass itself took about 10 min) | staging 1,281 rows, candidates, about 9,000 renders, merge. May run on server5 (rule 15) |
| downloads | about 0.9 GB | `IDEA-Research/grounding-dino-base` from Hugging Face: it is not in the current HF cache, lost with the old home directory. SAM2 and OpenBox checkpoints are on the NAS |

## 8. Order (step 2, after approval)

0. **Done in this PR:** the keep / drop pass and the curated set (§1a). The label rows are read from `keep.json`, not recomputed.
1. **Code** on this branch, new files only, with tests:
   - `realworld/det_stage.py`: stager with the brightness rule;
   - `realworld/det_candidates.py`: imports `detect/gt_candidates.py`'s pure helpers (`group_nms`, `matches_openbox`, `extent`, `rows_of_frames`);
   - `realworld/det_views.py`: reuses `gt_views`' drawing on staged frames;
   - `configs/det_protocol_rw.yaml`.

   No det-v1 or v5 file is edited. The PR goes in before any label exists.
2. **CPU and GPU:** staging → OpenBox on GPU 0 or 1 (tmux, log, ledger `rwdet`) → candidates → items and renders.
3. **In parallel:**
   - Yihao page 1 (det-v1 gold), tested as `test-eng` with the test rows deleted;
   - the Claude Batches job;
   - Po-Lin's 40-item pilot page.
4. Pages 2–7 with real-world gold, once the pilot is labelled.
5. Merge → Po-Lin's queue → audits → freeze `det-gt-rw-A-v1`.
6. **Scoring is not part of this design.** It needs its own pre-registration (v5 §9), written before any head output on the captures is matched against these labels.

### 8a. Implementation record (step 2, 2026-11-15, before any label exists)

Code, all new files (no det-v1, v5 or v4 file edited):
- `configs/det_protocol_rw.yaml`: batch A's constants. The approved D1–D8 values are checked by `tests/test_realworld_det.py`.
- `realworld/det_stage.py`:
  - `rows`: the label rows, with one display gamma per capture;
  - `stage`: openbox_pilot's staging layout from the capture camera, plus the ground-relative BEV points;
  - `openbox`: `detect/openbox_pilot.py run`, unchanged, on a compute-8.6 GPU, booked on ledger line `rwdet` with a 1 GPU-h stop.
- `realworld/det_candidates.py`: det-v1 §3.1 with `gt_candidates`' own helpers; only the loaders differ.
- `realworld/det_views.py`:
  - `items` = `gt_views items`, unchanged;
  - `render` uses gt_views' drawing on the staged frame and the ground-relative BEV band.
- `realworld/det_claude.py`: `gt_claude` and `gt_claude_api`, unchanged, with this batch's USD 25 cap.
- `realworld/det_second.py` and `realworld/det_second_page.html`:
  - Yihao's pages: det-v1's second-rater page, plus a rater name and database rows `<rater>__<id>` in the collection `rw_box_labels`; download / copy stays as the fallback;
  - the gold draw: page 1 from det-v1's unused pool (57 left after det-v1's 35); later pages from Po-Lin's clear pilot labels first;
  - the stratified 40-item pilot on det-v1's blind review page (`gt_review_page.shard_page`).

Choices made while implementing:
- **Label rows: 1,281**, not 1,271. A row also needs its LiDAR scan to be in the det-qual VoxelNeXt cache, so every row has both candidate sources; all 1,281 have it. The census's 1,271 used a frame-to-row mapping that drops a row when two rows share a scan.
- **Display gamma.** Only the night capture is lifted: median grey level 15.4, gamma 0.371. The dusk capture's kept windows read 71 and are not lifted.

## 9. Decisions for Po-Lin

**All approved as recommended on 2026-11-15** (Po-Lin: "approve", via main). D5: bystander images may go to the API and to Yihao's private pages. D6 includes the about 0.9 GB Grounding DINO download; GPU 0 or 1 only, never 2–3. D9: no flips for now.

| # | decision | recommendation |
|---|---|---|
| D1 | Yihao's scope: every item (about 1.6 h) or det-v1's primary bucket only (about 0.5 h) | **every item** (§6) |
| D2 | Gold gate: 10 gold, ≥ 9 correct per page, or det-v1's 5 of 5 | **10 / ≥ 9** |
| D3 | Port OpenBox (about 0.4 GPU-h, GPUs 0–1) or go VoxelNeXt-only (0 GPU-h, misses about 16 % near and 44 % far people) | **port OpenBox** |
| D4 | Brightness-lift night and dusk views and OpenBox input (display only, one gamma per capture, fixed before labels) | **yes** |
| D5 | Bystander images to the Anthropic API and to private pages for Yihao | your call; det-v1 did the same with I/Q-1M |
| D6 | Budget: USD 25 API cap, 1 GPU-h on a new `rwdet` ledger line, about 1 h of your time | approve as stated |
| D7 | Tilt limits for KEEP: v4's (pitch -5 … 8°, roll -6.9 … 6.8°), or widened by 3° (+54 windows, +9 min, mostly 15-49-40) | **v4's**; the widened windows can be an appended row set later |
| D8 | Label the 29 kept static windows (+372 rows, about +1,300 items, mostly the same parked cars) | **no**; they stay in the curated set, flagged |
| D9 | The keep list itself: look at the three contact sheets (§1a) and say which windows to flip | your eyes; a flip goes into `configs/realworld_curate.yaml` as an override with a reason |

### Amendment 2026-11-15: one human rater, "Only unsure + audit" (before any of Po-Lin's labels is read)

Po-Lin, via main: "算了，我直接标好了，不用给yihao", then "Only unsure + audit". Batch A goes to no outside rater; he labels it himself. This replaces D1 and D2 (§6): there is no second rater and no gold gate, because his labels are the reference, as in det-v1's queue and audits. Yihao page 1 stays unshared and idle. Constants: `configs/det_protocol_rw.yaml` `owner_review: {scope: nonhigh, blind: true}` and `audit`. Code: `realworld/det_build.py`.

- **Routing.**
  - Claude `high` is accepted.
  - Every non-high item goes to Po-Lin, and his label is final. A label he gives to any item, `high` ones included, replaces Claude's.
  - In-vehicle teacher VRU boxes stay geometry (det-v1 §2.3).
  - An item still without his label at freeze is unresolved (det-v1 §2.3). `freeze` refuses that unless told to accept it, and records the count.
- **Pilot first** (det-v1 A2 rule, the 40 items of §4.5 on the pilot page, which still reveals Claude's answer after he saves). If Claude's night `high` answers among them hold 2 or more errors, every night `high` item goes to him on an extra page.
- **Box audit.** 3 strata × 30 accepted `high` items (by Claude's label and the capture's condition), one per 10 s block, mixed blind into his pages:
  - VRU day/dusk: 30 of 495;
  - VRU night: 30 of 88;
  - vehicles: 30 of 704.

  An error is a change of det-v1 §2.3 state between Claude's label and his (as det-v1's A5). If a stratum has more than 1 error in 30, that stratum's `high` items go to him on an extra page. The 76 `high` answers that are neither pedestrian nor vehicle are accepted without an audit stratum: depiction 32, other 22, unclear 22. They become removals or ignore regions, as in det-v1.
- **Frame audit.** 30 label rows, 15 day/dusk and 15 night, one per 10 s block. Drawn now (`owner/plan.json`) and labelled after his pages, on the final GT. Night GT recall is reported on its own.
- **His pages.** The 1,490 non-high items (the 25 non-high pilot items excluded) plus the 90 audit items, shuffled together: **4 pages of 395**. Blind: no Claude answer, no source, no audit mark. Rows are `polin__<id>` in `rw_owner_labels`; the rater name is preset.
- **Freeze** as `det-gt-rw-A-v1`, with det-v1 §2.3 states and the Amendment 5 long-box fix. The manifest records `rater: owner only`, the pilot and audit results, any failed strata, and a hash of every exported row.
- **His time.** 40 + 1,580 = 1,620 items, about 3.3 h at 7.3 s/item, plus the frame audit (about 15 min). If the pilot fails at night, add about 190 items (about 25 min).

**Pilot result (11/15, `det_build.py status` on the `labels` export of 11:36 Taipei, after Po-Lin's correction).**
- 40 items: 38 labelled and 2 skipped.
  - `5c450b`: day, Claude `high` vehicle. Claude's label stands.
  - `28e5e2`: day, Claude `medium` other. Unresolved, as a skipped det-v1 queue item.
- Agreement with Claude: 36 of 38 (day/dusk 17 of 18, night 19 of 20).
- Claude's `high` answers: right 7 of 7 in day/dusk and 7 of 7 at night. **Night `high` errors: 0**, so the A2 rule keeps the night `high` items accepted and the scope stays at the 4 pages of 395.
- The two disagreements are both Claude `low` answers:
  - `977444`, day: Po-Lin unclear, Claude pedestrian;
  - `49aedd`, night: Po-Lin other, Claude unclear.
- **Correction:** `ab88d1` (day, a painted statue figure) was first labelled pedestrian, against Claude's `medium` depiction. Po-Lin, shown the disagreement by main: "这我记错了，你是对的". The row now reads depiction, with `corrected_from: pedestrian` and a note (version 2). Before the correction: 35 of 38 agree. The A2 result does not change either way: the item is not a night `high` one.
- Code change made with this result: a skip on the pilot page is a decision, not a missing label. A skipped item counts as done for the pilot; it is unresolved unless Claude's `high` stands.

**Page 1 read (11/15 11:50 Taipei; `rw_owner_labels` export of page 1, 395 of 395 labelled; matches the JSON Po-Lin pasted, 395 answers).**
- Time: 25.8 min, 3.9 s/item.
- His labels: pedestrian 237, vehicle 73, other 33, unclear 32, depiction 20; rider 7.
- Non-high items (378): same label as Claude 279 (day/dusk 175 of 236, night 104 of 142).
  - Claude `medium`: 226 of 269 agree. Claude `low`: 53 of 109.
- Audit items on page 1 (17):
  - VRU night 0 errors in 3; vehicles 0 in 7.
  - **VRU day/dusk 1 error in 7**: `903831`, Claude `high` "a child in a red shirt", Po-Lin depiction. It is a figure of the CMU walking-figures sculpture on the lawn (10/29 16:12, window 50). The stratum fails at a second error.

**Amendment 2026-11-15: a sculpture check page (Po-Lin: "加页，我来看", after the page-1 read).** This goes beyond the registered audit, which is unchanged and still decides its strata on the random draw alone.
- **The risk.** Claude's `high` pedestrian answers on the sculpture lawn are accepted without his check, and some describe the sculpture's figures (for example "a man in a yellow shirt holding a child's hand").
- **Rule, fixed before the page was built** (`det_build.py extra --rule sculpture`):
  - every (capture, window) where Claude itself answered `depiction` with a statue, sculpture or figure reason at least 3 times;
  - in those windows, every Claude `high` pedestrian item not yet on a page of his.

  Windows 50–53 of 10/29 16:12; **36 items**, page 5. Window 23 has 2 such depictions and is not included.
- His labels there override Claude, as on any page. The items stay out of the audit statistics.

**Sculpture page result (page 5, 36 of 36 labelled).**
- Po-Lin labelled 22 pedestrians and **14 depictions**. All 36 were Claude `high` pedestrian, so Claude was wrong on 14 of 36 (0.39) on the sculpture lawn. Most were the yellow-shirt and teal-shirt figures.
- **Where else the sculpture appears.** Claude's statue / sculpture / figure depictions occur only in 10/29 16:12, windows 23 and 50–53. Windows 50–53 are now fully reviewed.
  - In window 23 the sculpture is in the background. Of its 16 unseen Claude-high pedestrians, 15 are described as people on the paths or stairs. One, `ba91ea` ("a person in a yellow top standing on the grass near the base of the pole"), is likely the yellow figure. Po-Lin: "开一页给我". It is page 6 (`det_build.py extra --rule manual-sculpture-w23`): https://claude.ai/artifact/B5xcK9bDqntv9m9dVcE3W7.
  - A world-frame check (KISS-ICP pose, box centres within 1.5 m of the statue sites) was tried and dropped. At 10–20 m the pose error puts real path pedestrians on the statue sites; the 6 such boxes Po-Lin had labelled pedestrian were checked by eye and are real people.

**Pages 2 and 3 read; the day/dusk VRU audit stratum fails (11/15).**
- Page 2: 395 of 395 in 17.6 min. Non-high agreement 273 of 378. Audit 0 errors in 17.
- Page 3: 395 of 395 in 14.9 min. Non-high agreement 277 of 371. Audit 1 error in 24: `aafe50`, Claude `high` "a person in a teal shirt standing on the grass", Po-Lin depiction. It is again a figure of the walking-figures sculpture; it was an audit item, so the sculpture page did not include it.
- Stratum `high_vru_day_dusk` now has **2 errors in 18 labelled**. The registered bar is at most 1 in 30, so the stratum fails whatever its 12 unlabelled items say. `det_build` now fails a stratum as soon as its errors pass the bar (it had waited for the stratum to be complete).
- Both errors come from the sculpture, a cause the sculpture page has since removed from the accepted items. The registered rule is applied as written anyway: deciding after the fact that errors from a known cause do not count would be a rule chosen after the result.
- **Page 7** (`det_build.py extra --rule failed-strata`): every Claude-high day/dusk pedestrian not yet on a page, **428 items**. https://claude.ai/artifact/V7x9u99ZcdVC3Byu29kBon
- Other strata so far: VRU night 0 errors in 18; vehicles 0 in 22.

**Amendment 2026-11-15: the sculpture windows leave the label set** (Po-Lin: "可以把雕塑的都帮我删掉吗？", then, of the options shown, "整段窗口移出标注集").
- Windows 23 and 50–53 of 10/29 16:12 are dropped from the curated set. They are `overrides` in `configs/realworld_curate.yaml` with reason "sculpture"; `keep.csv` and `index.csv` are regenerated.
- 229 items and 62 of 1,281 label rows go. `det_build` routes their items `dropped`, and `freeze` leaves them out of `boxes.json` and writes the kept rows (`rows.json`).
- **The audit result is kept.** Audit statistics use every audit item of the registered draw, including the 3 in dropped windows (`903831`, `aafe50`, `5df630`). So `high_vru_day_dusk` still fails (2 errors in 18), and page 7 stays. Dropping the windows that held the errors does not undo a failure that was already read.
- Pages 4 and 7 had no labels yet (both collections read empty) and were rebuilt at the same URLs without their dropped non-audit items (`det_build.py prune`):
  - page 4: 395 → 359;
  - page 7: 428 → 413.
- Labels already given on pages 1–3, 5 and 6 to dropped items are kept in the exports, but do not enter the label set.

**Page 4 read; the box audit is complete (11/16; `rw_owner_labels` export of page 4, 359 of 359 labelled; matches the export Po-Lin gave main, 359 answered).**
- Time: 12.0 min, 2.0 s/item.
- His labels: pedestrian 248, vehicle 74, other 18, unclear 15, depiction 4; rider 4 (`72a67c`, `72d39e`, `cf49a7`, `eedf55`).
- Non-high items (327): same label as Claude 257 (day/dusk 176 of 216, night 81 of 111).
  - Claude `medium`: 197 of 227 agree. Claude `low`: 60 of 100.
  - Most disagreements are Claude `unclear` or `other` where he named the object: unclear → pedestrian 28, other → pedestrian 13, unclear → vehicle 10.
- The 4 depictions are not on the sculpture lawn: `421557` and `05062b` (11/05 19:11, night), `b0b055` (10/29 15:49), `b3aa46` (10/29 16:12, in a kept window: prune left no dropped non-audit item on page 4). Claude had other `medium` (`421557`, `b3aa46`), unclear `low` and pedestrian `low`; none was a Claude `high`.
- Audit items on page 4 (32): 0 errors (VRU day/dusk 0 in 12, VRU night 0 in 12, vehicles 0 in 8).
- **Box audit, all 90 labelled:**
  - `high_vru_day_dusk`: 2 errors in 30, **fails** (both are the sculpture: `903831`, `aafe50`). Its accepted items go to Po-Lin on page 7.
  - `high_vru_night`: 0 errors in 30, passes.
  - `high_vehicle`: 0 errors in 30, passes.
- Routes now: owner 1,476, accepted 774, dropped 229, pending 413 (all on page 7), skipped 1 (a pilot skip). No item is on no page.

**Page 7 read (11/16; `rw_owner_labels` export of page 7, 413 of 413 labelled; same id set as the plan's page 7; matches the export Po-Lin gave main, 413 answered).**
- Page 7 holds every accepted Claude-`high` day/dusk pedestrian the failed `high_vru_day_dusk` stratum sends to him. The sculpture windows had been dropped before page 7 was rebuilt and labelled (page 7: 428 → 413), so the cause of both audit errors was no longer in the items he saw.
- His labels: pedestrian 413 (all); rider 2 (`3932c5`, `ef5e5a`). His confidence: high 408, medium 4 (`601063`, `e00c62`, `d13776`, `a34633`), low 1 (`efec96`). Claude had answered pedestrian `high` on all 413, so all 413 agree.
- Timing, as recorded: first answer 22:10:44Z, last 22:15:37Z, 292 s for 413 items: 0.71 s per item (median gap between answers 0.54 s, 90th percentile 0.84 s, longest 12.2 s). Pages 1–4 took 2.0–3.9 s per item.
- Routes now: owner 1,889, accepted 774, dropped 229, skipped 1 (a pilot skip), and 19 geometry records (OpenBox VRU boxes in a vehicle, never items). Nothing is pending.

**After the pages: frame draw, Amendment 5 and the frame audit page (11/16, main: "continue with the plan: the long-box fix and the 30-frame GT audit page").**
- **Frame draw repaired before anyone saw a frame.** 3 of the 15 day/dusk frames of the registered draw lie in the dropped sculpture windows (10/29 16:12 rows 2528, 2632, 2692). `det_build.py frames` replaces them by continuing the registered draw: the same pool (`rows.json`), seed and seeded order, one row per 10 s block, with a dropped row passed over without using its block. The 12 kept frames stay; added: 10/29 15:49 row 2892, 10/29 16:12 row 276, 10/29 16:27 row 816. The original draw and the change are kept in `owner/plan.json` (`frames_redrawn`). Night frames: unchanged.
- **Amendment 5, unchanged thresholds** (`det_build.py longbox`, `detect/gt_longbox.decide`; `configs/det_protocol.yaml` `long_vru_fix`): 49 long OpenBox VRU boxes in the label set (5 more are in dropped windows). Refit 21, ignore regions 28 (far side not clearly denser 23, no clear gap 4, refit still 2.4 m long 1). Of the 49, 36 are counted pedestrians under the final labels (17 refit, 19 ignore). → `work/long_vru_fix.json`.
- **Frame audit page** (`det_build.py frame-page`; det-v1's `detect/gt_frame_audit.py` views and page; final labels and Amendment 5 applied as freeze applies them): 30 frames, 37 pedestrian boxes, 17 vehicle boxes and 10 ignore regions in the scored region. Night frames use the same gamma-lifted camera as his pages; the BEV draws the staged 0.8–1.7 m band (`bev_view` gained an optional point background for this; det-v1's call is unchanged). https://claude.ai/artifact/TWcmPj6t6e6Pgk6hpcmADe, collection `frames`. Probe row written, read back and deleted.
- **Scoring and freeze.** `det_build.py frame-score` reports GT recall = boxed / (boxed + missed) per class, per condition and overall, with Wilson intervals, and with ignore regions counted as covered. det-v1 registered **no bar** for the frame audit (§3.6.2: a disclosed limit); this design (§4.5) adds none, so the result is reported, not passed or failed. `freeze` now refuses to run until the frame audit is scored on the same final boxes (labels and long-box plan hashed by the page), and writes its result into the manifest.
- **Fixed before any freeze:** `freeze` looked up every working record's route by item id; the 19 in-vehicle OpenBox VRU boxes have no item id, so it would have stopped with a KeyError. Records without an id now route `geometry` (or `dropped` in a dropped window), as det-v1 §2.3.

**Frame audit result (11/16; Po-Lin answered all 30 frames, export `work/human/frame_export_2026-11-16/frames`; `det_build.py frame-score` → `owner/frame_result.json`).**
- **Report-only.** No bar was set before he answered, so the frame audit is a disclosed limit, as in det-v1 §3.6.2. It does not pass or fail.
- He marked 10 missed objects (4 people, 6 vehicles) in 7 frames, with no notes. GT recall = boxed / (boxed + missed), Wilson 95 %:

| | pedestrian | vehicle |
|---|---|---|
| day/dusk (15 frames) | 22 / 25 = 0.88 [0.70, 0.96] | 13 / 18 = 0.72 [0.49, 0.88] |
| night (15 frames) | 15 / 16 = 0.94 [0.72, 0.99] | 4 / 5 = 0.80 [0.38, 0.96] |
| all (30 frames) | 37 / 41 = 0.90 [0.77, 0.96] | 17 / 23 = 0.74 [0.54, 0.87] |

  Counting ignore regions as covered: pedestrian 0.92 overall, vehicle unchanged. For comparison, det-gt-v1-dev had pedestrian 0.83 and vehicle 0.96.
- **Every frame with a miss:**

| frame | missed | candidates there | dedup removed |
|---|---|---|---|
| 10/29 15:49 row 2892 | 1 vehicle | 1 vehicle box | 0 |
| 10/29 15:49 row 3188 | 2 vehicles | 2 vehicle boxes | 0 |
| 10/29 15:49 row 5416 | 2 vehicles | 4 vehicle boxes | 0 |
| 10/29 16:12 row 312 | 1 pedestrian | 5 pedestrian boxes | **1** pedestrian (0.5 m from the kept one) |
| 10/29 16:12 row 1004 | 2 pedestrians | 7 pedestrian boxes | **2** pedestrians (two people standing together at about 7 m) |
| 11/05 19:11 row 1148 | 1 vehicle | 2 vehicle boxes | **1** vehicle (the second parked car, behind the boxed one) |
| 11/05 19:11 row 2196 | 1 pedestrian | 6 pedestrian boxes, 1 VoxelNeXt unclear | **1** pedestrian |

- **The pattern, two kinds of miss:**
  1. **Dedup removes a distinct neighbour: 5 of the 10 misses.** In each of the 4 frames where det-v1's dedup removed a counted box, the number removed equals the number he marked missed. The removed boxes are a second person beside another person, or a second parked car behind another.
     - Dedup (`detect/gt_build.dedup`, det-v1 §3.1) drops a counted box when its centre is within the match radius of a kept box of the same class: 1.0 m for VRU, 2.5 m for vehicles.
     - Over the whole label set, dedup removes 135 of 1,145 counted VRU boxes in the region (median centre distance to the kept box 0.5 m) and 118 of 996 vehicle boxes (median 1.9 m). Some of these are true duplicates (two boxes on one object). The audit shows that some are distinct objects, and these 30 frames cannot tell how many.
  2. **Parked cars with no candidate: the other 5 misses.** All are in the 10/29 15:49 parking lot (batch A's only day vehicle scene): cars in a parked row, partly hidden by neighbours, which neither OpenBox nor VoxelNeXt boxed.
- **Not frozen.** Main's instruction for this step: if the misses show something systematic, do not freeze; Po-Lin decides. Kind 1 is a rule of the frozen det-v1 pipeline (det-gt-v1-dev uses the same dedup), so changing it is his call. Kind 2 is a recall limit of the sources (det-v1 §3.5).

**Frozen: `det-gt-rw-A-v1` (11/16; Po-Lin: "Freeze and disclose", answering how batch A should handle the dedup misses).** det-v1's dedup is unchanged.
- Path: `data_s4/realworld_v4/labels/det_gt/det-gt-rw-A-v1/`, frozen from master `5cf35f82`. Output hashes in the manifest verify.
  - `boxes.json`: sha256 `4341b77bb377aa2b4c344c2e823812fd8085b76431cfceb31a2df4ab9745fb1d`
  - `MANIFEST.json`: sha256 `f48c228b42a6137abf30bbff55affe010078e95dc216bdf6e36673728a422481`
  - `rows.json`: sha256 `233260ebd0463f7d2b94f883db0e7c98cd50089a6c431caed33604afd708faa7`
- Records: 2,683 (routing: owner 1,889, accepted 774, geometry 19, unresolved 1, a pilot skip). 229 items in the dropped sculpture windows are left out.
- Label rows: 1,219 (the 1,281 drawn minus the 62 in dropped windows); day/dusk 687, night 532. 328 rows have no box (labelled empty).
- Truth under S0, after §2.3, dedup and Amendment 5 (49 long boxes: 21 refit, 28 ignore):
  - counted pedestrian 1,010 (day/dusk 723, night 287);
  - counted vehicle 878 (day/dusk 688, night 190);
  - VRU ignore regions 345 (occluded 259, long box 44, unclear 23, in vehicle 19); vehicle ignore regions 8 (unclear).
- The manifest records the pilot result, the box audit (`high_vru_day_dusk` failed, 2 errors in 30, so its items went to Po-Lin on page 7), the frame audit, the dropped items, the curate config hash and the hash of every exported row.
- **Dataset card:** `docs/results/det-gt-rw-A-v1-card.md`. It holds per-capture and per-condition counts, figures, and the evaluation-power estimate with batch B targets.

## 10. Not verified, and risks

- **Dedup removes real neighbours (disclosed at the freeze, Po-Lin "Freeze and disclose").**
  - The rule: det-v1's dedup (`detect/gt_build.dedup`, §3.1) drops a counted box whose centre lies within the match radius (1.0 m VRU, 2.5 m vehicle) of a kept box of the same class. It is the same rule as in `det-gt-v1-dev`.
  - In the frame audit it caused 5 of the 10 misses: a second person beside another, or a second parked car behind another.
  - Over the label set it removes 135 of 1,145 counted VRU boxes and 118 of 996 counted vehicle boxes in the region. Some are true duplicates; the audit cannot say how many are distinct objects.
  - Consequence: a correct detection of a removed neighbour has no GT box. It scores as a false positive, unless an ignore region happens to cover it. This hurts methods that separate close objects.
- **Source recall for parked cars in a row.** The other 5 frame-audit misses are parked cars in a row in the 10/29 15:49 lot, batch A's only day vehicle scene. Neither OpenBox nor VoxelNeXt boxed them, so they are missing from the GT, and a detection of one scores as a false positive.
- **Frame-audit GT recall** (report-only, no bar; 30 frames; boxed / (boxed + missed), Wilson 95 %):
  - pedestrian 0.90 [0.77, 0.96] (day/dusk 0.88 [0.70, 0.96], night 0.94 [0.72, 0.99]);
  - vehicle 0.74 [0.54, 0.87] (day/dusk 0.72 [0.49, 0.88], night 0.80 [0.38, 0.96]).
  - With 15 frames per condition the intervals are wide. The night vehicle number rests on 5 objects.

- **OpenBox's night yield is unknown** (ASSUMED half). If it is far lower, night GT leans on VoxelNeXt (0.84 near-pedestrian recall on the dev folds), and night GT recall is lower than day.
  - Why it matters: a person the camera cannot see but radar does then counts as a radar false positive. That biases a night comparison against radar.
  - Handling: the night frame audit measures it, and the scoring pre-registration must state how it is used.
- Claude's accuracy on brightened night views is unmeasured until the pilot check.
- The item, queue and time figures extrapolate det-v1 rates to a different scene mix (campus, more people near the rig).
- Yihao's 1.5 s/item comes from det-v1. Night items may be slower.
- The remaining Anthropic credit was not checked.
- Day vehicles are one parking-lot scene, and dusk has none.
- `grounding-dino-base` must be re-downloaded (about 0.9 GB). The download has not been tried.
- **The keep / drop evidence is a COCO detector on 3 frames per window.** A window whose people appear only between those frames, or only beyond the camera detector's reach at night, is dropped as `empty`. 21 windows were dropped that way. The sheets show each one, and 6 of them have VoxelNeXt boxes (§1a).
- Ranging uses the I/Q-1M camera–LiDAR calibration, as all real-world work here does. A person at the image edge with no LiDAR points in the box core is not counted.

## 11. Batch B (11/15 night clips): same pipeline, its own label set

Po-Lin, 2026-11-17 via main: relax the tilt limit to −10° for batch B ("可以"); all 18 clips are outdoor ("batch B都是戶外"); batch B is "當demo 素材 也要標注來評估" (demo material, and labelled for evaluation). No training on it and no v5 table yet. Curation: `docs/results/batch-B-curation.md`.

**What is the same as batch A.** Every det-v1 rule and every step of §4 and the owner-review amendment: VoxelNeXt + OpenBox candidates (det-v1 §3.1), Claude's Batches pre-pass with the frozen prompts, routing (Claude `high` accepted, every non-high item to Po-Lin, his label final), det-v1 A2's night `high` rule, the box audit (30 per stratum, at most 1 error), the frame audit, Amendment 5, dedup, freeze. Code: the same `realworld/det_*.py`, unchanged in behaviour for batch A.

**How a batch is selected.** `realworld/rw_protocol.py`: every `det_*` module reads `configs/det_protocol_rw.yaml` (batch A, frozen) unless `RW_PROTOCOL=configs/det_protocol_rw_B.yaml`; each command refuses an `IQ1M_DATA` that is not the batch's own root (`data_s4/realworld_B`). `rw_protocol.py prepare` builds that root with batch A's functions (`v4_prepare.make_root`, `export_lidar_bev`, `write_rows`) and runs VoxelNeXt on every test row (GPU 0–1, any "Error!" fails, ledger `rwdet_B`).

**What differs, and why** (`configs/det_protocol_rw_B.yaml`; Po-Lin "同意，照做", 11/17 via main):
- (a) **Pilot on his page, blind.** 20 night items (the pilot's draw rule, its own seed) go on his owner page with the other items instead of a separate pilot page first; the A2 rule (2 or more errors among Claude's night `high` answers → every night `high` item to him) is read from his page's labels. One round fewer.
- (b) **Audit strata:** VRU night 30 and vehicles 30 (batch B has no day/dusk).
- (c) **Frame audit:** 30 night frames, one per 10 s block where the pool allows (batch A: 15 + 15).
- Claude API cap USD 10 (estimate before the run USD 4.5); new seeds; caches `voxelnext_rw_B`, `openbox_rw_B`.
- A capture with no label row (all its kept windows static) is left out of `rows.json`.

**Run record (11/17).**
- Label rows 353 in 15 clips (32 kept non-static windows, 33 blocks); one display gamma per clip (all night, 0.32–0.53).
- GPU 0.60 GPU-h on GPU 1 (ledger `rwdet_B`, stop 1.0): VoxelNeXt on 516 test rows, OpenBox on the 353 label rows (most of the time is model loading per clip).
- Candidates: 485 items (OpenBox VRU 200, vehicle 193; VoxelNeXt-only VRU 64, vehicle 28), all rendered.
- Claude pass: 50 requests, estimate USD 1.75, **spent USD 1.56** (488k input, 58k output tokens); 485 answers, none missing. Confidence: high 198, medium 194, low 93.
- Plan (`det_build.py plan`, `owner/plan.json`): **one page of 353 items** = 273 non-high + 60 audit (VRU night 30 of 65 Claude-high pedestrians, vehicles 30 of 102 Claude-high vehicles; one per 10 s block where the pool allows) + 20 pilot items (5 per source × range band; Claude high 6, medium 8, low 6). Frame audit: 30 night label rows drawn now, labelled after the page.
- His page: https://claude.ai/artifact/G1xPmceuM1DWB7xixKAyTp (`Batch B Box Labels, Page 1 of 1`, blind, rows `polin__<id>` in `rw_owner_labels`). Probe row written, read back and deleted.

**His page read (11/17; `rw_owner_labels` export `work/human/owner_export_2026-11-17/page1`, 353 of 353 labelled; matches the JSON Po-Lin pasted, 353 answered).**
- Time: first answer 01:17:12Z, last 01:29:38Z, 12.4 min, 2.1 s per item.
- His labels: vehicle 146, pedestrian 143, other 37, unclear 14, depiction 11, reflection 2; rider 2 (`84a957`, `3f827d`).
- **Pilot (A2): 0 errors** among Claude's 6 night `high` answers (state change, det-v1 §2.3), so the night `high` items stay accepted. Label agreement on the 20 pilot items: 13. The one `high` disagreement, `b322e1` (Claude unclear, Po-Lin pedestrian), is no state change: e = 0.21 m, so both labels make it an ignore region.
- **Box audit: both strata pass.** VRU night 0 errors in 30, vehicles 0 in 30; all 60 labels agree with Claude.
- Non-high items (273): same label as Claude 188 (medium 152 of 186, low 36 of 87). Most disagreements are Claude `unclear` where he named the object: unclear → vehicle 31, unclear → pedestrian 15, unclear → other 10.
- Routes: owner 353, accepted 132 (Claude `high`, not on his page). Nothing pending, no extra page.
- **Amendment 5** (`longbox`): 5 long OpenBox VRU boxes; refit 2, ignore 3 (far side not clearly denser 2, refit still 2.1 m long 1). Of the 5, 3 are counted pedestrians.
- **Frame audit page** (`frame-page`): 30 night frames, 7 pedestrian boxes, 18 vehicle boxes and 3 ignore regions in the scored region. https://claude.ai/artifact/LtrTRoD9gNgPt1StCPkCrB, collection `frames`; probe row written and deleted.

**Frame audit result (11/17; Po-Lin answered all 30 night frames, export `work/human/frame_export_2026-11-17/frames`; `frame-score` → `owner/frame_result.json`).** Report-only (det-v1 §3.6.2), as for batch A.
- GT recall: pedestrian 7 / 9 = 0.78 [0.45, 0.94]; vehicle 18 / 26 = 0.69 [0.50, 0.83] (ignore regions as covered: 0.82, 0.70).
- The same two kinds of miss as batch A: both pedestrian misses are det-v1's dedup removing a second person 0.6–0.8 m away (19:05 rows 68 and 104); 7 of the 8 vehicle misses are cars no source boxed; 1 is in a frame whose `unclear` vehicle is an ignore region (19:04 row 24).

**Frozen: `det-gt-rw-B-v1` (11/17)**, as the brief from main asked ("ending in a frozen det-gt-rw-B-v1"), with det-v1's dedup unchanged and the frame audit disclosed, as Po-Lin decided for batch A ("Freeze and disclose").
- Path: `data_s4/realworld_B/labels/det_gt/det-gt-rw-B-v1/`, from branch commit `843f25ca`; the manifest records `configs/det_protocol_rw_B.yaml`.
  - `boxes.json`: sha256 `233fb158c8309af5ac9fadf8c9f9052b35659b459aa68f9731af93b1ce812211`
  - `MANIFEST.json`: sha256 `49d20e1dfb37b095a7a30d2624276f35d61adf663b784151635d39d76eb05618`
  - `rows.json`: sha256 `2d928159d0029c4cc097e1cbf3aac7989593845f86a0f648aa7e9b37eb79c9b6`
- Records: owner 353, accepted 132, geometry 3. Label rows 353 (161 empty).
- Truth under S0: counted pedestrian 115 (75 near), counted vehicle 207; ignore regions VRU 34, vehicle 2.
- **Dataset card:** `docs/results/det-gt-rw-B-v1-card.md`.
