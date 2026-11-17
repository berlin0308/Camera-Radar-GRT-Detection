# Dataset card: det-gt-rw-B-v1 (real capture batch B, 11/15 night clips)

A 3D detection test set (pedestrian and vehicle boxes in BEV) on 15 of Po-Lin's 18 red-rover night clips of 11/15. It is for **evaluation and demo only, not training** (Po-Lin 11/17: "當demo 素材 也要標注來評估"). It is in no v5 table; how it enters a results table is decided later.

Every number here is computed from the frozen set:
- `data_s4/realworld_B/labels/det_gt/det-gt-rw-B-v1/`, frozen from branch commit `843f25ca`:
  - `boxes.json` sha256 `233fb158…812211`;
  - `MANIFEST.json` sha256 `49d20e1d…eb05618`;
  - `rows.json` sha256 `2d928159…2c9b6`.
- The curated window index (`data/iq1m/realworld_curated/index.csv`, batch B rows).

Truths follow `detect/gt_build.truth_from_records` under scoring S0, after det-v1 §2.3, dedup and Amendment 5. The scored region is ±56° in azimuth and < 22.37 m in range.
- Script: `realworld/dataset_card.py` with `RW_PROTOCOL=configs/det_protocol_rw_B.yaml` (`stats`, `figures`, `power`).
- Raw numbers: `det-gt-rw-B-v1-card.json` and `det-gt-rw-B-v1-power.json`.
- How the labels were made: `docs/designs/realworld-det-labels.md` §11.
- Curation and sensor faults: `docs/results/batch-B-curation.md`.

## 1. How it was made

The pipeline and rules are batch A's (det-v1 + owner review), run on batch B's own data root:
- **Candidates:** VoxelNeXt and OpenBox;
- **Claude pre-pass:** frozen prompts;
- **Routing:** Claude `high` is accepted; every other item goes to Po-Lin, and his label is final;
- **Checks:** the A2 night pilot, the box audit and the frame audit;
- **Fixes:** Amendment 5 and det-v1's dedup, unchanged.

Batch B departs from batch A in three ways (Po-Lin, "同意，照做", 11/17):
- The pilot was 20 items placed blind on his page.
- The audit strata are VRU night and vehicles.
- The frame audit used 30 night frames.

| step | result |
|---|---|
| curation | pitch −10° … +8° for batch B only (Po-Lin "可以"); 52 windows → 42 kept → 32 labelled (not static) |
| label rows | 353 in 15 clips (19:11, 19:13 and 19:18 have none: static or tilted) |
| GPU | 0.60 GPU-h on GPU 1 (A6000), ledger `rwdet_B`; VoxelNeXt with no NMS "Error!" |
| candidates | 485 items: OpenBox VRU 200, vehicle 193; VoxelNeXt-only VRU 64, vehicle 28; plus 3 OpenBox VRU boxes in a vehicle (geometry) |
| Claude pass | 50 Batches requests, **USD 1.56** (cap 10); confidence high 198, medium 194, low 93 |
| Po-Lin's page | 353 of 353 in 12.4 min (2.1 s per item): 273 non-high + 60 audit + 20 pilot |
| pilot (A2) | 0 errors among Claude's 6 night `high` answers → night `high` stays accepted |
| box audit | VRU night 0 errors in 30, vehicles 0 in 30: both pass |
| routing at freeze | owner 353, accepted 132, geometry 3; nothing unresolved |
| Amendment 5 | 5 long OpenBox VRU boxes: refit 2, ignore 3 |

## 2. Captures and totals

All clips are night (sun 22–28° below the horizon), handheld, with the same rig as batch A. Places come from the sender's clip notes and the frames; no GPS was recorded. Columns are as in batch A's card.

| clip | place | windows (recorded / kept / labelled) | frames | blocks | pedestrian | < 10 m | vehicle | ignore (VRU / vehicle) | riders | empty frames |
|---|---|---|---|---|---|---|---|---|---|---|
| 18:57 | arterial road and intersection | 4 / 3 / 3 | 37 | 3 | 0 | 0 | 17 | 0 / 0 | 0 | 22 |
| 18:58 | street with traffic lights | 2 / 2 / 2 | 23 | 2 | 0 | 0 | 6 | 1 / 0 | 0 | 16 |
| 19:01 | sidewalk to the shopping street | 3 / 3 / 3 | 35 | 3 | 14 | 7 | 19 | 6 / 0 | 0 | 10 |
| 19:02 | shopping street, crosswalk | 2 / 1 / 1 | 12 | 1 | 12 | 6 | 5 | 2 / 0 | 0 | 3 |
| 19:04 | shopping street sidewalk | 1 / 1 / 1 | 10 | 1 | 20 | 17 | 11 | 0 / 1 | 0 | 0 |
| 19:05 | side street with restaurants | 3 / 3 / 3 | 30 | 3 | 41 | 25 | 43 | 19 / 1 | 0 | 1 |
| 19:07 | shopping street sidewalk | 2 / 1 / 1 | 12 | 1 | 8 | 6 | 11 | 3 / 0 | 0 | 0 |
| 19:08 | cross street | 2 / 2 / 2 | 18 | 2 | 0 | 0 | 15 | 1 / 0 | 0 | 5 |
| 19:10 | bank corner, crosswalk | 2 / 1 / 1 | 12 | 1 | 4 | 2 | 8 | 1 / 0 | 0 | 2 |
| 19:14 | street with moving cars | 2 / 2 / 1 | 6 | 2 | 0 | 0 | 4 | 0 / 0 | 0 | 3 |
| 19:19 | commercial street sidewalk | 1 / 1 / 1 | 10 | 1 | 7 | 5 | 4 | 0 / 0 | 0 | 3 |
| 19:21 | commercial street sidewalk | 2 / 1 / 1 | 12 | 1 | 7 | 7 | 25 | 1 / 0 | 4 | 0 |
| 19:25 | 4-lane arterial | 5 / 4 / 4 | 49 | 4 | 0 | 0 | 11 | 0 / 0 | 0 | 38 |
| 19:26 | signalized arterial intersection | 7 / 7 / 6 | 67 | 7 | 2 | 0 | 26 | 0 / 0 | 0 | 40 |
| 19:28 | arterial | 2 / 2 / 2 | 20 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 18 |
| **all (night)** | | 40 / 34 / 32 | **353** | **34** | **115** | **75** | **207** | 34 / 2 | 4 | 161 |

- The window columns count only the 15 clips with label rows (6.5 of the 7.4 recorded minutes). Kept 5.8 min, labelled 32 windows (about 5.0 min).
- 34 blocks is `eval/det_rescore.frame_blocks` on the label rows (10 s from each trace's first LiDAR time). The curation card's 33 counts blocks over kept windows.
- **Empty frames:** 161 of 353 (0.46) have no box and no ignore region, mostly on the arterials (19:25, 19:26, 19:28, 18:57). Every detection in one is a false positive.
- **Riders:** all 4 are in 19:21. Two come from Po-Lin's page (`84a957`, `3f827d`) and two from Claude's flags on accepted items (`85d0df`, `bf66e2`: two boxes 0.2 m apart in row 8, very likely one rider; the rider count tallies records, so it counts twice, while dedup keeps one counted box).
- **Ranges:** median counted-box range is 8.3 m for pedestrians and 7.2 m for vehicles. 75 of 115 pedestrians and 146 of 207 vehicles are near (< 10 m).
- **Boxes per frame:** mean 0.91.

## 3. Figures

**(a) Range of the counted boxes.**

![range](assets/det-gt-rw-B-v1/range_hist.png)

**(b) Boxes per frame.** 161 frames have no counted box.

![per frame](assets/det-gt-rw-B-v1/boxes_per_frame.png)

**(c) Class by condition** (night only).

![class x condition](assets/det-gt-rw-B-v1/class_by_condition.png)

**(d) Moving vs static per class: not made**, as for batch A. The labels record no per-object motion state.

**(e) Example frame** (11/15 19:04, row 12): the frame with the most counted boxes among frames holding both classes. Camera brightened as on the label page. Box colours: yellow = counted pedestrian, blue = counted vehicle, magenta = ignore region, green = scored region.

![night](assets/det-gt-rw-B-v1/example_night.png)

## 4. Label quality

**Box audit:** 0 errors in 30 for VRU night and 0 in 30 for vehicles; all 60 labels agree with Claude.
- On his 273 non-high items he gave the same label as Claude on 188: medium 152 of 186, low 36 of 87.
- Most disagreements are Claude `unclear` where he named the object: vehicle 31, pedestrian 15, other 10.

**Frame audit (GT completeness).** He answered all 30 night frames. It is report-only: det-v1 §3.6.2 set no bar, as for batch A. GT recall = boxed / (boxed + missed), Wilson 95 %:

| | pedestrian | vehicle |
|---|---|---|
| batch B, 30 night frames | 7 / 9 = **0.78** [0.45, 0.94] | 18 / 26 = **0.69** [0.50, 0.83] |
| counting ignore regions as covered | 0.82 | 0.70 |
| batch A, night (15 frames) | 0.94 [0.72, 0.99] | 0.80 [0.38, 0.96] |
| batch A, all (30 frames) | 0.90 [0.77, 0.96] | 0.74 [0.54, 0.87] |

The 10 misses fall into the same two kinds as batch A's:
1. **Dedup removes a distinct neighbour: both pedestrian misses.**
   - In 19:05 rows 104 and 68, two people stand 0.8 m and 0.6 m apart. Po-Lin labelled both pedestrian, and det-v1's dedup (1.0 m VRU radius) kept one.
   - This is the rule disclosed with batch A, unchanged.
2. **Vehicles with no candidate: 7 or 8 of the 8 vehicle misses.**
   - In 7 frames neither OpenBox nor VoxelNeXt boxed the missed car (19:19 row 36, 19:26 rows 48 and 80, 18:58 row 36 with 2 missed, 19:01 row 24, 19:08 row 0).
   - In 19:04 row 24 he marked 1 missed vehicle in a frame where an `unclear` vehicle box is an ignore region. Whether he meant that car or another one cannot be told.
   - At night OpenBox reads a dark (gamma-lifted) camera; why VoxelNeXt also missed these cars was not examined. A detection of a missed car scores as a false positive.

With 30 frames, 9 pedestrians and 26 vehicles, the intervals are wide.

## 5. What the set can support

**Method.** As in batch A's card §4:
- **Variance proxy:** fifth (det-gt-v1-dev, seed 0, clean, near VRU, S0).
- **Draw:** 20 random subsets of k blocks with 400 resamples each; the median 95 % half-width is reported.
- **Two bounds:**
  - block-matched (conservative): k = 34 blocks drawn from fifth, about 23 near VRU;
  - count-matched (optimistic): fifth's full-fold half-width × √(184 / 75).
- **Rerun noise:** this run's full-fold half-widths differ from batch A's run by bootstrap noise, e.g. 0.075 against 0.066 for the paired difference.

**95 % half-width, near VRU:**

| | blocks | near VRU | AP (C), block / count | recall (C), block / count | AP difference C+R − C, block / count |
|---|---|---|---|---|---|
| batch B (night) | 34 | 75 | 0.26 / 0.13 | 0.20 / 0.11 | 0.17 / 0.12 |
| fifth (reference) | 219 | 184 | 0.082 | 0.071 | 0.075 |
| batch A night + B night, if pooled (count-matched only) | 82 | 254 | – / 0.070 | – / 0.060 | – / 0.063 |

- R-GRT's own AP: count-matched half-width 0.17.
- **Batch B alone** supports night means with wide intervals, no contrast. A C+R − C difference of +0.06 is far inside its 0.12–0.17 half-width.
- **Pooled with batch A's night (if decided later)**, the night count reaches about 254 near VRU and an optimistic half-width of about 0.06. That is the scale of fifth's +0.062 [−0.008, +0.136] and still not enough to resolve it.
  - Pooling would mix two label sets made with the same pipeline but different routes, sessions and tilt limits.
  - Whether to pool is not decided here.
- **Vehicles:** 207 counted, from about 9 street scenes (arterials, cross streets, shopping streets). This is more varied than batch A's single parking lot, but it is one session.
- **Demo:** the clips show moving traffic, crosswalks and pedestrians close to the rig at night. The empty-arterial frames suit false-positive examples.

## 6. Limits (disclosed at the freeze)

- **Tilt.** The pitch limit is −10° for batch B, against −5° for batch A and I/Q-1M's handheld range of −2° to +5°. The box labels sit in the LiDAR frame:
  - OpenBox's ground model is local;
  - VoxelNeXt's z shift uses each clip's own ground height (0.97–1.58 m, median 1.43 m; batch A 1.05–1.37 m).
  - The occupancy GT's fixed z band does not match I/Q-1M's on these windows. That matters for occupancy scoring, not for these boxes.
- **Dedup removes real neighbours** (both pedestrian misses). It is the same rule as batch A and det-gt-v1-dev.
- **Night source recall for cars** (7 or 8 of 8 vehicle misses). Vehicle GT recall is 0.69 on the frame audit.
- **One session, one evening** (11/15, 18:57–19:29), and one route that differs from batch A's day and night routes. The sender pre-cut the clips, so the set is biased toward busy moments.
- **No weather.** The clips were described as night-rain, but no rain is visible.
- **`radar/valid` marks none of the 33 zero-filled radar frames** (curation card). This does not affect the labels, but it matters to anything that reads radar.
- **Config history.** The curate config's batch B entries and `tilt_by_batch` were added after batch A's freeze, so batch A's manifest records the older `configs/realworld_curate.yaml` hash. Batch A's kept set and index rows are byte-identical (checked after every batch B pass).
