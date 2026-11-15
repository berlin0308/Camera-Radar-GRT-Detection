# Dataset card: det-gt-rw-A-v1 (real capture batch A)

A 3D detection test set (pedestrian and vehicle boxes in BEV) on Po-Lin's red-rover captures. It is meant for **evaluation only, not training**.

Every number here is computed from the frozen set:
- `data_s4/realworld_v4/labels/det_gt/det-gt-rw-A-v1/` (`boxes.json` sha256 `4341b77b…45fb1d`, frozen from master `5cf35f82`);
- the curated window index (`data/iq1m/realworld_curated/index.csv`).

Truths follow `detect/gt_build.truth_from_records` under scoring S0, after det-v1 §2.3, dedup and Amendment 5. The scored region is ±56° in azimuth and < 22.37 m in range. Script: `realworld/dataset_card.py` (`stats`, `figures`, `power`); raw numbers are in `det-gt-rw-A-v1-card.json` and `det-gt-rw-A-v1-power.json`. How the labels were made: `docs/designs/realworld-det-labels.md`.

## 1. Captures

All five captures use the same rig: the I/Q-1M radar configuration and the same Ouster LiDAR, handheld, on the CMU campus. Times are local start times.

| capture | condition | place | recorded min | kept min | kept 10 s windows | label windows | frames | 10 s blocks | pedestrian | of which < 10 m | vehicle | ignore regions | riders |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10/29 15:49 | day | parking lot, after an indoor start | 20.7 | 8.2 | 49 | 28 | 349 | 41 | 165 | 88 | 663 | 56 | 5 |
| 10/29 16:12 | day | campus walkways and plaza (sculpture-lawn windows dropped) | 10.0 | 3.0 | 18 | 11 | 138 | 15 | 349 | 205 | 25 | 106 | 2 |
| 10/29 16:27 | day | campus walkways (rig held high, LiDAR 1.37 m) | 4.3 | 1.2 | 7 | 6 | 76 | 8 | 82 | 52 | 0 | 73 | 0 |
| 11/03 17:11 | dusk | campus walkways and building entrances | 6.8 | 1.7 | 10 | 10 | 124 | 13 | 127 | 57 | 0 | 30 | 0 |
| 11/05 19:11 | night | campus streets and sidewalks (a route not used by day) | 21.7 | 7.2 | 43 | 43 | 532 | 48 | 287 | 179 | 190 | 88 | 18 |

**What the columns mean:**
- **Kept** windows passed curation (`realworld/curate.py`: not indoor, not tilted, synced, with objects, and not overridden).
- **Label windows** are the kept windows that hold label rows. Static windows (the rig set down) are kept but not labelled, and so are the 5 sculpture windows dropped on 11/15.
- **Frames** are label rows: every 4th LiDAR scan (1.25 Hz), with a scan within 1 ms.
- **Blocks** are the 10 s bootstrap blocks of the scoring protocol (§4.8). They are cut from each trace's first LiDAR time, so one curated window can span two blocks.
- **Pedestrian / vehicle** count the counted boxes. Ignore regions are VRU unless noted; 15:49 has 7 vehicle ignore regions and 16:27 has 1.
- **Riders** are pedestrian boxes flagged as a rider (a cyclist or scooter rider) by the label that decided the box: Po-Lin's on his items, Claude's on accepted ones.
- **Places** are from the captures' frames and `docs/realworld-v4-checks.md`; no GPS was recorded.

## 2. Totals

| | captures | recorded min | kept min | label windows | frames | blocks | empty frames | pedestrian | < 10 m | vehicle | VRU ignore | vehicle ignore | riders |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| day | 3 | 35.0 | 12.4 | 45 | 563 | 64 | 60 | 596 | 345 | 688 | 227 | 8 | 7 |
| dusk | 1 | 6.8 | 1.7 | 10 | 124 | 13 | 36 | 127 | 57 | 0 | 30 | 0 | 0 |
| night | 1 | 21.7 | 7.2 | 43 | 532 | 48 | 232 | 287 | 179 | 190 | 88 | 0 | 18 |
| **all** | 5 | 63.5 | 21.3 | 98 | **1,219** | **125** | 328 | **1,010** | **581** | **878** | 345 | 8 | 25 |

- **Empty frames** have no box and no ignore region. They are labelled empty, and every detection in one is a false positive.
- **VRU ignore regions** come from: occluded 259, long box (Amendment 5) 44, unclear 23, in a vehicle 19. The 8 vehicle ignore regions are all unclear.
- **Label quality** (details in the design doc):
  - Box audit: the day/dusk VRU stratum failed with 2 errors in 30, both on the walking-figures sculpture. All of that stratum's accepted items then went to Po-Lin. Night VRU and vehicles had 0 errors in 30.
  - Frame audit, GT recall: pedestrian 0.90 [0.77, 0.96], vehicle 0.74 [0.54, 0.87].

## 3. Figures

**(a) Range of the counted boxes.** All boxes lie inside the scored region by construction. 581 of the 1,010 pedestrians are near (< 10 m), and so are 603 of the 878 vehicles.

![range](assets/det-gt-rw-A-v1/range_hist.png)

**(b) Boxes per frame.** The mean is 2.3 by day, 1.0 at dusk and 0.9 at night. 252 night frames have no counted box.

![per frame](assets/det-gt-rw-A-v1/boxes_per_frame.png)

**(c) Class by condition.** Dusk has no vehicles.

![class x condition](assets/det-gt-rw-A-v1/class_by_condition.png)

**(d) Moving vs static per class: not made.** The labels record no per-object motion state. The curated index records only whether the rig was static, and static windows are not labelled.

**(e) One example frame per condition.** Each panel shows the camera on the left (night and dusk brightened as on the label pages) and the BEV on the right (LiDAR points 0.8–1.7 m above ground). Box colours: yellow = counted pedestrian, blue = counted vehicle, magenta = ignore region, green = scored region. The frame shown is the one with the most counted boxes, preferring frames that hold both classes (`examples.json`).

| day (10/29 15:49 row 5352) | dusk (11/03 17:11 row 308) | night (11/05 19:11 row 2200) |
|---|---|---|
| ![day](assets/det-gt-rw-A-v1/example_day.png) | ![dusk](assets/det-gt-rw-A-v1/example_dusk.png) | ![night](assets/det-gt-rw-A-v1/example_night.png) |

## 4. Sufficiency for evaluation

**Method.** The question is how wide a 95 % paired 10 s block-bootstrap interval would be on this set.
- **Proxy for variance:** the fifth fold of det-gt-v1-dev: seed 0, clean row, near VRU, S0. It has 219 blocks, 2,725 frames and 184 near VRU.
- **Measures:**
  - AP of camera C (0.792), C+R-GRT (0.854) and R-GRT (0.201);
  - near-VRU recall at the 0.1 FP-per-frame threshold, set on fifth's test series;
  - the paired difference C+R-GRT − C.
- **Draw:** 20 random subsets of k blocks for each k, with 400 resamples each. The median half-width is reported.
- **Two bounds:**
  - **Block-matched (conservative):** k = batch A's block count, drawn from fifth. Fifth has only 0.84 near VRU per block, against batch A's 4.6 (day 5.4, dusk 4.4, night 3.7). A block-matched draw therefore holds far fewer near pedestrians than batch A does.
  - **Count-matched (optimistic):** fifth's full-fold half-width scaled by √(184 / n_near). This treats boxes as independent. Batch A's boxes cluster more within blocks, so the true value lies between the two bounds.

**95 % half-width, near VRU:**

| | blocks | near VRU | AP (C), block / count | recall (C), block / count | AP difference C+R − C, block / count |
|---|---|---|---|---|---|
| day | 64 | 345 | 0.14 / 0.054 | 0.12 / 0.048 | 0.12 / 0.048 |
| dusk | 13 | 57 | n/a / 0.13 | n/a / 0.12 | n/a / 0.12 |
| night | 48 | 179 | 0.16 / 0.075 | 0.12 / 0.067 | 0.15 / 0.067 |
| all | 125 | 581 | 0.10 / 0.042 | 0.09 / 0.037 | 0.087 / 0.037 |
| fifth (reference) | 219 | 184 | 0.074 | 0.066 | 0.066 |

- Dusk, block-matched: 13 fifth blocks hold about 8 near VRU, so the bootstrap is degenerate and not reported.
- R-GRT's own AP is noisier: count-matched half-width 0.061 overall, 0.11 at night.
- Scale for comparison: on fifth, C+R-GRT − C = +0.062 [−0.008, +0.136] (`docs/results/v5-interim-fifth-s0.md`).

**What the set can support:**
- **Overall claims (all 125 blocks):** a C+R − C difference of about +0.06 is resolved only under the optimistic bound (half-width 0.037). Under the conservative bound (0.087) it is not. A difference of 0.10 or more is resolved under both.
- **Per condition:** day and night are each about as precise as fifth or less precise (0.05–0.16). A +0.06 difference within one condition is not resolved under either bound. Dusk (13 blocks, 57 near VRU) supports means with wide intervals only, no contrast (as v4 decided).
- **Day vs night:** this compares scene and light together. The night route was not used by day (§3 of the design), so a day − night difference is not an effect of light alone.
- **Vehicles:** 663 of the 688 day vehicles (0.96) come from one parking lot (15:49). The 190 night vehicles come from one street route, and dusk has none. Vehicle AP is effectively one scene per condition. Its interval was not estimated here, because the proxy is near VRU.
- **Scene diversity:**
  - **Sessions:** 3, one per condition. Day is one afternoon, 15:49–16:31 (three captures within 42 minutes).
  - **Places:** about 4 kinds: a parking lot; campus walkways and plaza (two day captures); campus walkways at dusk; campus streets at night. Places were not checked against GPS.
  - Each condition is therefore one session, and a condition-level number can be one session's number.
- **Known GT limits** (design §10): dedup removes real neighbours (5 of 10 frame-audit misses); parked cars in a row in the 15:49 lot have no source box; frame-audit recall is pedestrian 0.90 and vehicle 0.74.
- **Not covered:** weather (rain, snow, fog), mud or radome contamination, LiDAR dropout. The only real degradation is night.

**What batch B should add.** Targets come from the near-VRU proxy. A count-matched half-width of 0.05 on the paired difference needs about 320 near VRU per condition; 0.05 on AP needs about 400.

| condition | now: blocks / near VRU / vehicles | add in batch B | why |
|---|---|---|---|
| dusk | 13 / 57 / 0 | ≥ 80 labelled blocks, ≥ 350 near VRU, ≥ 150 vehicles, ≥ 2 sessions | reach a condition-level contrast; dusk has no vehicles |
| night | 48 / 179 / 190 | ≥ 70 labelled blocks, ≥ 250 near VRU, ≥ 200 vehicles, on ≥ 2 routes, including the day route | 400+ near VRU; separate light from scene |
| day | 64 / 345 / 688 | ≥ 20 blocks, ≥ 60 near VRU, ≥ 200 vehicles outside the 15:49 lot (streets, moving traffic), ≥ 1 more session | vehicles from more than one scene |
| all | 125 / 581 / 878 | ≥ 2 sessions per condition; record the place of each capture | condition numbers that are not one session's numbers |

- Blocks are sized from batch A's near VRU per block (dusk 4.4, night 3.7, day 5.4).
- **Recording time.** Batch A recorded 63.5 min and kept 21.3 (34 %). It labelled 98 windows, 16.3 min, or 26 % of what it recorded. At that yield, 80 dusk blocks (about 13 min labelled) need about 50 min recorded, and 70 night blocks need about 45 min.
- These are evaluation targets only. Nothing here trains on batch A or B.
