# Detection evaluation protocol for Table 5 (det-v1): design

Status: **approved 2026-11-06 (Po-Lin; decision record in §8). Phase A is being implemented on this branch.** Eng lane, branch `eng/detection-protocol`, written 2026-11-06, revised the same day after three fresh-context reviews (§10). Counting scripts and a 40-item Claude pilot ran on CPU on development traces only. Their files are under `data_s4/explore/det-protocol/` and change no formal result. Names: CAPRA = `raa_*`, GRLF = `ralf_*`; R, C, L = single sensors. Rows are rows of the stride-4 data root (`data_s4`, 5 Hz).

## 0. Summary

| Question | Proposal | § |
|---|---|---|
| Classes scored | **VRU** (pedestrians, riders, cyclists with their bike) and **vehicle** (car, van, truck, bus). No static-obstacle class | 2 |
| Ignore (neither right nor wrong) | people inside vehicles; pedestrians with under 0.5 m of visible LiDAR extent ("occluded", reported separately); `unclear` and unreviewed teacher boxes; a band at the region edge. Each ignore region absorbs **at most one** detection | 2.3, 4.1 |
| Not objects (a detection there is a false positive) | depictions, reflections, other structure | 2.3 |
| Ground truth | OpenBox teacher boxes plus VoxelNeXt (LiDAR-only) boxes the teacher lacks; Claude labels every box blind; `high` accepted; Po-Lin reviews the uncertain **VRU boxes within 10 m** (about 540); other uncertain teacher boxes become ignore regions, other uncertain candidates are dropped | 3 |
| Label quality | Po-Lin's blind audits: 180 accepted boxes in 6 strata (label precision) and 60 frames (GT completeness), before any method is scored | 3.6 |
| Independence | Occupancy models never train on detection labels. **Amendment 3 (11/07):** the shared box head trains on the frozen det-v1 labels of the other development locations, never on the scored trace (was: VoxelNeXt boxes; the B2 coupling check moved the CAPRA − R gap by about 0.05) | 3.7, 8 |
| Matching | VRU: centre ≤ 1.0 m. Vehicle: detection centre within **2.5 m of the GT footprint**, replacing today's 2 m centre rule, which the pilot shows scores a whole-car detection as a miss plus a false positive | 4.1 |
| Metrics | **AP per class in 0–10 m** (primary), then 10–22.4 m; ΔAP to R; recall at 0.1 false positives per frame at a validation-chosen threshold; occluded-VRU and in-sector recall; AP of a no-sensor prior and skill | 4.2–4.6 |
| Statistics | Paired 10 s block bootstrap per fold and seed; a claim needs every development fold and must hold under three pre-registered sensitivity scorings | 4.8 |
| Frames | Every 4th row of the four development test traces (10,143 frames): the rows where Protocol v3.1 stored logits of every method for all 31 scenarios, and a superset of every fold's validation rows | 5 |
| Final folds | Not labelled, scored or opened until the final tables; then labelled once by the frozen pipeline | 5.3 |
| Plan | **Phase A** (CPU, before 11/20): label set, audits, interim Table 5 from stored heads. **Phase B** (GPU, go / no-go by 11/23): coupling check, then independent heads | 7 |
| Plan change | **Yes**: the non-goal "no hand-labelled 3D box dataset" and Protocol v3 item 11 | 8 |
| Budget | About 1,800 Claude calls (≈ $70 on the Batches API, ≈ $145 standard); Po-Lin ≈ 2 h; Phase A ≈ 0.4 GPU-h; Phase B ≈ 5 GPU-h for the check, ≈ 45 GPU-h for all heads | 7.4 |

## 1. Evidence

### 1.1 What the sensors and the teacher can resolve

- **Radar.** AWR1843, 2 TX × 4 RX: 8 virtual azimuth channels, about 14° native angular resolution at boresight (about 2.5 m cross-range at 10 m, 5 m at 20 m); range resolution 8.7 cm. GRT's finer output grid is learned, not measured. A person's shape (0.5 m) is not resolved beyond a few metres. Separating a pedestrian from a cyclist, or a car from a van, needs the camera.
- **Camera.** Fisheye 1920 × 1080. It separates classes and depictions but cannot range.
- **BEV GT band.** Clean LiDAR 0.8–1.7 m above ground, which cuts a car to one beam (9/29). On the four development test traces (`tracks_band.json`), **24 % of pedestrian boxes with under 0.5 m of visible extent do not overlap the band at all, and 46 % overlap it by under 0.2 m**. For boxes 1 m or taller the figures are 2.4 % and 4.6 %.
- **Teacher boxes are visible-surface boxes.** The median vehicle box is 1.66 × 0.49 m (40,742 boxes), and 76 % are under 2 m long. A surface box's centre can lie half a car length from the car's centre. Box `h` is visible LiDAR extent with a 0.2 m floor (`detect/openbox_pilot.py`), not object height. OpenBox lifts only points inside ±56° and 22.4 m, so it has no boxes outside the region.

### 1.2 What the development folds contain

OpenBox teacher, ±56°, < 22.37 m, every teacher row (`teacher_counts.json`):

| trace (fold) | rows | 10 s blocks | VRU boxes (0–10 / 10–22.4 m) | vehicle boxes (0–10 / 10–22.4 m) | VRU per row |
|---|---|---|---|---|---|
| outdoor/fifth (fifth) | 10,907 | 219 | 2,785 (1,352 / 1,433) | 4,210 (2,423 / 1,787) | 0.26 |
| outdoor/shadyside.central (central) | 12,394 | 248 | 9,196 (5,258 / 3,938) | 19,569 (15,597 / 3,972) | 0.74 |
| bike/ptbreeze.back (ptbreeze) | 8,423 | 169 | 3,365 (2,124 / 1,241) | 9,395 (7,080 / 2,315) | 0.40 |
| bike/ptbreeze.out (ptbreeze) | 8,843 | 177 | 4,574 (3,288 / 1,286) | 7,568 (5,089 / 2,479) | 0.52 |
| **development test, total** | **40,567** | **813** | **19,920 (12,022 / 7,898)** | **40,742 (30,189 / 10,553)** | |
| GRT's 35 training traces (head training only) | 37,413 | | 14,297 | 31,955 | |

Pedestrian boxes by visible extent: under 0.5 m 4,121 (21 %), 0.5–1 m 7,142, 1 m and taller 8,657. Centre inside a vehicle box: 746 (3.7 %).

Other classes. The open-vocabulary census (10/16; 220 rows of fifth; Grounding DINO with a 20-word prompt) found car 450, person 41, pole 16, traffic cone 12 (all at one construction site), bus 10, barrier 4, hydrant 4, truck 3, sign 2, bicycle 1 and scooter 1. Motorcycle, stroller, dog, bollard, construction vehicle and trailer: 0. The OpenBox teacher merges bicycles and motorcycles into its pedestrian label, so it gives no cyclist count. In the pilot below, 2 of the 6 real people were riders or people with a bike.

### 1.3 How good each labeller is (Explore `claude-label-check`, 98 contested boxes, Po-Lin as reference)

- Claude Opus: accuracy 0.86 [0.77, 0.91], κ 0.77. OpenBox: 0.71, κ 0.39.
- Claude never called one of Po-Lin's non-people a person: 34 of 34. 12 of those were easy vehicle controls, and Po-Lin's 6 `unclear` items are excluded (Claude called 2 of them pedestrian). Claude's misses were on boxes under 0.5 m (5 of 12 correct) and on people in or at vehicles (8 of 12; 3 called `vehicle`).
- **Confidence separates right from wrong.** `high` was right 60 of 60 times, `medium` 20 of 26, `low` 4 of 12, and every error was `medium` or `low`. `high` answers per stratum (computed from that branch's `claude.json` and `key.json`): controls 23/24, `short_05_1` 10/11, `suspect_planar` 6/15, `in_vehicle` 6/12, `short_lt05` 1/12.
- **Scope of that evidence.** Every pedestrian item was within 10 m, and every vehicle was a VoxelNeXt-confirmed control within 15 m, using the label check's prompt. Nothing measured `high` on far boxes, on ordinary vehicles, or on detector boxes drawn the pilot's way. Po-Lin saw Claude's answer after each of his own labels, and his agreement went from 40/49 in the first half to 44/49 in the second, so he may have been anchored. The audits in §3.6 are what extend the evidence to the population.
- OpenBox called every one of 22 non-vehicle non-people (posters, occupants, structure, unclear) a pedestrian.

### 1.4 Does the teacher miss objects? (pilot, 2026-11-06, 4 Claude calls)

The label check only looked at boxes OpenBox made. Here the candidates are VoxelNeXt boxes (LiDAR only, `configs/det_teacher.yaml` thresholds) with no OpenBox box of the same class within today's radius (VRU 1 m, vehicle 2 m centre). They come from 18,229 development rows: every row of fifth, plus the rows VoxelNeXt already ran on for central and ptbreeze.

Counts in `miss_counts_v2.json`. A detector frame counts only if it lies within 1 ms of a row. Fifth's VoxelNeXt ran on every LiDAR frame (21,604 frames for 10,907 rows), so a first count without that rule double-counted fifth. That first count is kept as `miss_counts.json`.

| | VoxelNeXt-only, 2 m centre rule | VoxelNeXt-only, det-v1 footprint rule (§4.1) | OpenBox boxes on the same rows |
|---|---|---|---|
| VRU 0–10 m | 850 | 850 | 4,018 |
| VRU 10–22.4 m | 2,561 | 2,561 | 3,087 |
| vehicle 0–10 m | 1,872 | 453 | 9,321 |
| vehicle 10–22.4 m | 2,132 | 1,091 | 3,939 |

**Sample.** 10 candidates per (class, range band), one per 10 s block, at most 3 per trace, seed 7. The sample was drawn before the 1 ms fix, so some of its 12 fifth items may come from a LiDAR frame 0.1 s off the row. Each was rendered with the label check's three views (close-up, context, BEV) and labelled blind by 4 fresh Opus agents with the label check's prompt, one sentence changed: the box is a full-size detector box placed on the ground. The raw replies are in `claude_raw/`, parsed in `pilot_claude.json`. **No human has checked these 40 labels.**

| stratum | real object of that class | of which `high` | Claude's other answers |
|---|---|---|---|
| VRU 0–10 m | 4 / 10 | 4 | other 5 (hedge, handrails, mailbox, pay station, shop rack), unclear 1 |
| VRU 10–22.4 m | 2 / 10 | 1 | unclear 5, vehicle 2 (box on a car front or wheel), other 1 |
| vehicle 0–10 m | 9 / 10 | 8 | pedestrian 1 (a cyclist) |
| vehicle 10–22.4 m | 8 / 10 | 7 | other 1 (hedge), unclear 1 |

**Reading.**

1. **Most "missed" vehicles are a matching artefact.** 15 of the 17 real vehicles have an OpenBox vehicle 2.0–3.2 m from the VoxelNeXt centre. In 9 of them the OpenBox centre lies inside the VoxelNeXt box: it is the same car, which OpenBox boxed at its visible surface and VoxelNeXt as the whole car. The distance from the VoxelNeXt centre to the OpenBox footprint is 0.9–2.9 m, median about 1.6 m. Only 2 of 20 look like real misses. Under the footprint rule, vehicle candidates fall from 4,004 to 1,544 (table above). The same artefact weakens the 10/16 reading that OpenBox finds 1.8× the vehicles VoxelNeXt keeps.
2. **The teacher misses people, mostly in groups.** The 4 near people each stand 1.0–3.1 m from an OpenBox box in frames with 5–9 boxes, so each is another person in the same group. Extrapolated with Wilson intervals (4/10 = [0.17, 0.69], 2/10 = [0.06, 0.51]), that is about 340 [140, 590] missed near VRU against 4,018 boxed (≈ 8 %), and about 510 [150, 1,310] far VRU (≈ 17 %). These counts include only misses that VoxelNeXt sees.
3. **VoxelNeXt's own far pedestrians are poor** (2 real out of 10). Its boxes are candidates for audit, never truth.

## 2. Classes

### 2.1 Scored: VRU and vehicle

- **What the sponsor needs.** Oshkosh's consumers are the planner and the surround-view display (10/26), and the question is "is a person or a vehicle here?". Safety regulations and NCAP protocols treat vulnerable road users and vehicles separately. I/Q-1M has nothing else at a countable rate: cones are 12 boxes at one site in 220 rows.
- **One VRU class.** A 14° radar cannot separate a pedestrian from a cyclist (a cyclist is a 1.8 × 0.6 m blob). The teacher already merges them, and cyclists are rare. During labelling a `rider` flag is recorded so that their share can be reported as a count. It is not scored.
- **One vehicle class.** GT vehicle boxes are visible surfaces with unreliable extent, so size cannot be scored. Motorcycles count as VRU: Euro NCAP treats powered two-wheelers as vulnerable, and none were seen.
- **Not scored: static obstacles** (cones, barriers, bollards, hydrants). They are near-absent (§1.2), and the occupancy tables cover them as structure.
- **Not scored: box size and yaw.** Teacher sizes are visible extent (§1.1), so scoring them would score the teacher. Table 5 scores **where** objects of each class are, a BEV localisation metric. The table caption says so.

### 2.2 Label set

The label check's seven labels stay unchanged, because their error rates were measured against Po-Lin with exactly this set: `pedestrian` (riders count), `vehicle`, `depiction`, `in_vehicle`, `reflection`, `other` and `unclear`. Each comes with Claude's confidence and a one-line reason. One field is added outside the label: a yes/no `rider` flag for `pedestrian` answers, used only for the count in §2.1. The prompt is frozen with the label set (§3.8). It has two variants of one sentence: the label check's "box height is the visible LiDAR extent" for OpenBox boxes, and the pilot's "full-size detector box placed on the ground" for VoxelNeXt boxes.

### 2.3 Final state of each box

Visible extent `e` is computed **the same way for every source**: the z range of clean LiDAR points that lie 0.25 m or more above the local ground inside the box footprint, with a 0.2 m floor (OpenBox's own rule, `openbox_pilot.boxes_of`). OpenBox's stored `h` is not used for this, and neither is VoxelNeXt's predicted height. "In a vehicle" means the box centre lies inside the footprint of an OpenBox vehicle box on the same row.

| case | VRU class | vehicle class | why |
|---|---|---|---|
| teacher VRU box, in a vehicle | **ignore** (no Claude call) | — | For the planner a person inside a car is part of the vehicle, and no BEV sensor here can separate occupant from car. Po-Lin split this group 6 pedestrian / 4 occupant. Claude was weakest here, so geometry sets the state |
| final `pedestrian`, `e` ≥ 0.5 m | **counted** | — | |
| final `pedestrian`, `e` < 0.5 m | **ignore ("occluded")**; reported as occluded-VRU recall (§4.5) | — | Mostly outside the 0.8–1.7 m band that every method is trained on (§1.1) |
| final `vehicle` | — | **counted**; if `max(l, w)` ≥ 6.0 m, a group region (§4.1) | 722 of 40,742 boxes are 6 m or longer: buses, and rows of parked cars merged into one box (10/21 frame check) |
| final `in_vehicle` | **ignore** | nothing added | as the first row |
| final `depiction`, `reflection`, `other` | removed: a detection there is a **false positive** | removed | No person or vehicle is there, so the truth is not ambiguous, and a phantom object costs the planner. Radar and LiDAR see a wall or a pole, so a fused method can in principle get it right |
| teacher box, final `unclear` or unresolved | **ignore**, in the class OpenBox gave it | **ignore**, same rule | The camera found something there; the truth is unknown |
| VoxelNeXt candidate, final `unclear` or unresolved | **nothing** (background) | **nothing** | VoxelNeXt also trains the heads (§3.7). If its unconfirmed boxes were ignore regions, a head that copies it would get its false positives forgiven. Sensitivity scoring S3 (§4.8) treats them as ignore instead |

A final label that changes the class (an OpenBox "pedestrian" that Claude calls `vehicle`) moves the box to that class. "Unresolved" means not `high` and not reviewed by Po-Lin (§3.3).

## 3. GT generation

### 3.1 Candidate boxes

1. **OpenBox teacher boxes** (Grounding DINO + SAM2 lifted onto clean LiDAR), as today: `cache/det/openbox_{fifth,central,ptbreeze_back,ptbreeze_out}`, with the class filter of `detect/head_v3.teacher`.
2. **VoxelNeXt-only candidates.** VoxelNeXt boxes in the `vru` group (pedestrian ≥ 0.4, bicycle ≥ 0.5) or the `vehicle` group (car, truck ≥ 0.5), mapped to a row only if within 1 ms of it (the `head_v3.teacher` rule; every other detector frame is dropped). First they get class-blind NMS within each group at the group radius, keeping the higher score. A candidate survives if no OpenBox box of the same group matches it under §4.1: for VRU, no OpenBox centre within 1.0 m; for vehicles, its centre is ≥ 2.5 m from every OpenBox footprint and no OpenBox centre lies inside its footprint. Expected on the label frames: about 1,900 VRU and 860 vehicle candidates (pilot rates, §1.4).
3. **Not a source: a Claude full-frame scan** ("which people have no box?"). Claude would have to place objects in BEV from a fisheye image, and nothing has measured how well it does that. Po-Lin's frame audit (§3.6) measures the misses that remain.

Geometry stays with the source: OpenBox surface boxes, VoxelNeXt whole-object boxes with z placed on the ground. Footprint matching accepts both. Nobody draws or edits a box. **Deduplication after labelling:** two counted boxes of one class that match each other under §4.1 are merged, keeping the OpenBox box (or, between two candidates, the higher score). This also catches a class change that leaves two boxes on one object.

### 3.2 What Claude sees

For each box Claude gets the label check's three views: close-up and context crops of the raw fisheye frame with the 3D box drawn, and a 10 × 10 m BEV of the clean GT band. They are rendered by the label check's code, ported (§7.1). Claude never sees the source, OpenBox's class or score, which method found the box, or any other item's answer. Items are shuffled across traces and sources, 10 per call, under opaque IDs. Teacher VRU boxes inside a vehicle are not sent (§2.3).

### 3.3 Routing

| Claude's answer | VRU box within 10 m (teacher or candidate) | every other box |
|---|---|---|
| `high` | accepted | accepted |
| `medium` / `low` | **Po-Lin's queue** | unresolved (§2.3) |
| missing or malformed (no parseable JSON line for the ID, or a label outside the set) | asked once more in a new call; if still missing, treated as `low` | same |

Why this routing:

- All 60 `high` answers were right, and every error was `medium` or `low` (§1.3).
- Po-Lin's limited time goes to the primary bucket (VRU, 0–10 m), where most errors would move the headline.
- Elsewhere an uncertain teacher box becomes an ignore region, and an uncertain candidate is dropped. Both are cheap and conservative, and their counts are reported.
- Occluded pedestrians (`e` < 0.5 m) are labelled but never queued, since they are ignored in AP. The audit stratum in §3.6 decides whether their recall can carry a claim.

### 3.4 Po-Lin's queue

- **Size.** Estimate: about 2,330 near teacher VRU boxes that are neither occluded nor in a vehicle, times 10–15 % not `high`, gives about 300. Add about 470 near VRU candidates times about 50 %, about 240. **Total about 540 items, about 66 min** at his measured pace of 7.3 s per item (98 labels in 12 min). He works on the label check's private Artifact page, blind by default: Claude's answer appears only after he submits. Sittings are at most 200 items.
- **Overflow.** If the real queue exceeds 800 items (step A4 shows this), a seeded random draw of 800 is reviewed, and the rest become unresolved (§2.3), with the number reported.
- **Coverage flag.** Per class and bucket, the share of boxes that ended up as ignore regions because of `unclear` or unresolved answers is reported. **A bucket with more than 25 % flagged as low coverage in every table it appears in.**

### 3.5 Teacher misses

Source 2 (§3.1) handles them. A candidate whose final label is a real person or vehicle becomes a GT box. A candidate labelled `depiction`, `reflection` or `other` adds nothing. An `unclear` or unresolved candidate also adds nothing, under the rule in §2.3. Misses that neither OpenBox nor VoxelNeXt sees stay misses of the GT, and the frame audit (§3.6) estimates how many there are.

### 3.6 Label quality, measured by Po-Lin

All checks are blind to Claude's answer, the source and the routing. They are drawn with seeds fixed in `configs/det_protocol.yaml`.

0. **Pilot check, before routing is frozen (step A2).** Po-Lin labels the pilot's 40 VoxelNeXt candidates on the same page, about 5 min. This measures Claude on the candidate population and the changed prompt sentence. If Claude's `high` answers there contain 2 or more errors, candidates are routed like near VRU (every non-`high` and every `high` candidate to the queue) and the change is recorded.
1. **Box audit, label precision (step A5).** 180 items in 6 strata of 30, one item per 10 s block:
   - accepted OpenBox VRU, 0–10 m;
   - accepted OpenBox VRU, 10–22.4 m;
   - accepted OpenBox vehicles;
   - accepted VoxelNeXt-added boxes;
   - **accepted removals** (`high` `depiction`, `reflection` or `other`);
   - accepted occluded pedestrians.

   Reported: the share of items whose final state Po-Lin agrees with, per stratum, with Wilson 95 % intervals. **Bar: at most 1 error in 30** (Wilson lower bound 0.83; 0 errors gives 0.89). If a stratum fails, that stratum's `high` answers become unresolved, except near VRU, which goes to the queue. A fresh draw of 30 is then audited, once. If that also fails, the stratum stays unresolved and this is reported. A failed occluded stratum makes occluded-VRU recall descriptive only (§4.5).
2. **Frame audit, GT completeness (step A5).** 60 label frames, stratified by trace, one per block. Po-Lin sees the fisheye frame and the BEV with all final GT boxes and ignore regions drawn, and marks each person or vehicle in the scored region that has no box or region. Reported: missed objects per frame and **GT recall** = boxed / (boxed + missed), per class, with Wilson intervals. There is no bar; it is a disclosed limit. A missing GT object does **not** cost every method the same: it costs each method in proportion to how often it detects such objects. Every GT path passes through the camera, so objects seen by radar or LiDAR but not confirmed by the camera are the likely gap. So, once methods are scored, each audited missed object records which methods detected it, and each method's share of false positives on those objects is reported.

Po-Lin's time: 5 + 22 + 30 min, plus the queue (≈ 66 min), ≈ 2 h in all.

### 3.7 Independence from the methods under test

> **Amendment 3 (2026-11-07, §8) replaces the training target below:** heads train on the frozen det-v1 labels of the other development locations. The text of this section is kept as written.

**Rule: no method under test is trained on OpenBox or Claude output.** Selection (score threshold, NMS radius, the training-free student's settings) uses the audited GT on the fold's validation rows. Those rows come from other locations, which is standard. Training against the GT is not allowed.

- **Why.** In detection-semantics Stage 2, fine-tuning camnet against the camera teacher raised teacher AP while the person share of what it added fell to 0.56. With frozen features, the OpenBox-trained arms' gains were 91–98 % real people. So the evidence shows coupling when the network can fit the teacher's camera cues, not for every OpenBox-trained head. The rule is stated as a protocol property: the brief requires that no method under test use Claude or OpenBox outputs, and it cannot be audited away cheaply. Section 7's coupling check measures how much it matters before all heads are retrained.
- **Training target: VoxelNeXt boxes** on clean LiDAR (`configs/det_teacher.yaml` groups `vru` = pedestrian + bicycle, `vehicle` = car + truck; whole-object boxes), on **GRT's 35 training traces only**, drawn uniformly. That choice also removes a second leak. Protocol v3's `scenario_sampler` drew 49.5 % of head training from the three held-out traces, which are the selection traces (detection-semantics, measured).
- **What still couples GT and methods.**
  - (a) VoxelNeXt is both the training target and a GT source. Its unconfirmed boxes are therefore background, not ignore (§2.3), and scoring S3 shows what happens if they were ignore.
  - (b) Claude and Grounding DINO read the same image, so camera-invisible objects are under-represented. The frame audit measures this per method (§3.6). The GT always comes from the clean frame, including on night rows.
- **The VoxelNeXt run is checked first.** The detection-semantics VoxelNeXt run printed "Error!" 42,556 times from OpenPCDet's NMS op, and the cause was never traced. Step A1 traces it before any VoxelNeXt box is used.
- **Legacy heads** (Protocol v3 item 11, OpenBox-trained) are re-scored on det-v1 as the interim Table 5 (Phase A). They are labelled "OpenBox-trained, not independent".

### 3.8 Versioning

- A label set lives in `data_s4/labels/det_gt/<version>/`, not under `results/` or `cache/`. It holds one record per candidate:
  - trace, row, source and source index;
  - geometry and `e`;
  - Claude's label, confidence, reason and rider flag;
  - Po-Lin's label;
  - the final state and the rule that set it.

  Alongside: `prompt.txt` and a manifest written by `scoreboard`'s manifest and verify code (`scoreboard.load.manifest`, `verify`; `docs/scoreboard-data.md`), with the sha256 of every input (teacher and VoxelNeXt `det.npz`, render-code commit, prompt, model id `claude-opus-5-5`, effort, dates, seeds, queue and audit results).
- Versions are never edited. `det-gt-v1-dev` covers the development folds. Any change produces `v2`, with a changelog line saying why and whether scores had been seen.
- Every Table 5 number records the label-set version and manifest hash. The scorer refuses a label set that does not verify.
- The final folds get `det-gt-v1-final` (§5.3).

## 4. Metric

### 4.1 Matching, exactly

**Centre distance, not IoU.** IoU on these boxes would measure the teacher. A 0.5 × 0.5 m pedestrian box offset by 0.5 m has IoU near 0 (the self-calibration error alone is about 0.35 m at 20 m), and vehicle boxes are surfaces. Radar error grows across the beam with range. nuScenes uses centre matching for the same reason.

- **Region.** Azimuth strictly inside (−55.9°, 56.3°) (`configs/fov.yaml`) and range `r` < `RMAX` = 22.37 m (`eval/figures.py`). A GT box counts only if its centre is inside the region.
- **Edge band.** A detection whose centre lies outside the region, or inside it but within its class radius of the boundary, and that matches no GT box, is neither right nor wrong. Detections farther outside are dropped before matching. Reason: the teacher has no boxes outside the region (§1.1), while heads decode the full ±90° grid.
- **Distances.**
  - VRU: Euclidean distance between centres.
  - Vehicle: point-to-rectangle distance from the detection centre to the GT footprint (0 inside).
  - A pair matches if the distance is strictly below the radius.
- **Radii.**
  - **VRU 1.0 m.** A person is under 1 m wide, and the 11/04 check found recall barely changes between 0.5 m and 3 m (fifth R pedestrian 0.12 → 0.14). Sensitivity: 2.0 m.
  - **Vehicle 2.5 m to the footprint.** That is about half a car length (4.5–4.9 m), the largest distance from a car's centre to its visible surface. The pilot measured 0.9–2.9 m between a whole-car centre and the same car's surface box (§1.4). Sensitivity: 1.5 m, applied to candidate generation as well (§3.1).
- **Order.** Detections are sorted by score, ties broken as in `detect.bev_box_head.score` (score, then x, then y, descending). Each detection, in turn:
  1. takes the unused counted GT box of its class with the smallest distance (ties by centre distance) → true positive;
  2. else, if it is within the radius of a counted box already taken → false positive (a duplicate);
  3. else, if it is within an ignore region of its class that still has capacity → absorbed: neither right nor wrong, and the region's capacity drops by 1;
  4. else → false positive.
- **Capacity.** An ignore region absorbs **one** detection. A group region (vehicle with `max(l, w)` ≥ 6.0 m) is counted like a box for its first match, then absorbs up to `ceil(max(l, w) / 4.5) − 1` more detections. Ignore regions are a disc of the class radius around a VRU box, and the footprint plus 2.5 m around a vehicle box. Capped absorption means a method cannot hide extra peaks near crowds or parked rows. The detection-semantics argument for unlimited absorption ("a paired comparison shares it") held only because its arms read one map, and det-v1 compares different maps. Absorbed detections are reported per method.
- A detection of the wrong class is a false positive of its own class and leaves the GT box missed.
- **NMS and threshold selection** run under the same matcher.

### 4.2 AP, the ranking metric

**101-point interpolated AP per class**, as today (`bev_box_head.score`). AP is preferred to recall at a fixed precision for two reasons:

- AP needs no operating point. The scoreboard showed that the operating point alone can flip rankings (11/04).
- Precision depends on how many objects a trace has: VRU per row is 0.26 on fifth and 0.74 on central (§1.2). "Recall at precision 0.8" therefore means different things on different folds, and for today's weak methods (precision 0.06–0.3) it is often undefined.

### 4.3 Recall at 0.1 false positives per frame, the safety number

A planner experiences false alarms per unit of time, not precision. The score threshold is chosen per class, per bucket and per method on the fold's validation label rows (all of them, empty ones included). It is the lowest score `t` among the distinct post-NMS validation scores at which validation false positives per frame are ≤ 0.1, with absorbed detections not counted as false positives. If 0.1 is never reached, the result is "n/a". At that `t`, test recall is reported together with the test FP rate per frame. **If the test FP rate falls outside [0.05, 0.2], the number is marked "not transferable"**: fifth's validation rows come from denser traces. Occluded-VRU and in-sector recall use the same `t`. This is not a ranking metric.

**NMS radius**, from the grid {peak only, 0.5, 1.0 m} for VRU and {peak only, 1.0, 2.0 m} for vehicles, is chosen per class on validation by AP. That replaces recall × precision. On these heads a 1.0 m VRU NMS caps AP near 0.74 by merging adjacent people (detection-semantics), which is exactly where the teacher's misses are.

### 4.4 Buckets

Buckets are by GT centre range, half-open: **[0, 10) m (primary)**, [10, 22.37) m, and all. A GT box outside a bucket is ignored in that bucket. A detection counts as a false positive in a bucket only if its centre is in that bucket, so a detection matched across a bucket edge is neither right nor wrong (the detection-semantics rule).

Expected counts on the label frames (§5), before audit: VRU [0, 10) 3,030 boxes, of which about 2,330 are neither occluded nor in a vehicle; vehicle [0, 10) 7,606. Fifth is the thinnest fold, with about 280 near VRU. Its intervals will be about ±0.06 AP: the detection-semantics noise table gave that half-width for one AP at 327 boxes.

### 4.5 Visibility, occlusion and the blocked sector

- An object the clean LiDAR does not see never enters the GT: OpenBox needs 8 (VRU) or 25 (vehicle) points, and VoxelNeXt fires on LiDAR.
- **Occluded-VRU recall** (final `pedestrian`, `e` < 0.5 m) is a Table 5 column for VRU [0, 10): recall at the §4.3 threshold, with the same paired bootstrap and claim rule as AP. It is pre-registered as the test of "radar finds people whom the LiDAR band does not", and it bears a claim only if the occluded audit stratum passes (§3.6).
- **Sector rows** (`lsector_*`): recall of GT boxes whose centre lies inside the blocked sector, which is the Oshkosh question. The sector's per-frame azimuth comes from `augment/lidar_corrupt.sector_mask(timestamp, width_deg)` (the centre is seeded by the 10 s segment of the timestamp), with the row's LiDAR timestamp and the row's width, as the LiDAR export applies it.
- The GT is the clean world on every row. A pedestrian in smoke is still there.

### 4.6 Baselines and skill (as the occupancy scoreboard)

- **Prior detector (no sensor).**
  - It works on the head's 256 × 256 polar grid (`bev_box_head.cell_xy`).
  - Per class, it counts training-target box centres (VoxelNeXt, §3.7) per cell over the fold's training rows (the 35 GRT traces' assigned train rows).
  - Every frame it outputs the top K cells, with NMS at the class radius, scored by the count.
  - K ∈ {5, 10, 20, 40, 80} is chosen by [0, 10) AP on validation.
  - The output is identical on every frame and every row.
- **Skill:** SS_AP = (AP − AP_prior) / (1 − AP_prior), computed only when AP_prior < 0.95, with the CI from the same bootstrap and the ratio recomputed per resample. This mirrors the scoreboard's `fixed` map and `SS_F` (`docs/scoreboard-data.md`). Detection's prior is expected to be near 0, unlike occupancy's, and that is a finding worth one row.
- **R** (GRT radar, its own head) is the anchor. Every method's ΔAP to R is reported with its CI.
- **Swap control** (validity). A method's boxes are scored against the GT of the nearest label row on the same trace whose ego position is ≥ 22.4 m away (`_lidar/pose.npz`); if poses are missing, the row ≥ 30 s later. Swap AP should be near the prior's. If a method's swap AP is close to its real AP, it is not using the frame.

### 4.7 Conditions and severity

The GT is the same on every row, because all degradations are simulated on the same frames, so every row is a paired comparison. **Reported rows:** Protocol v3 item 11's eight (clean, night S3, smoke S3, mud S3, rain S3, LiDAR sector S3, Hahner smoke S3, LiDAR dropout), in Protocol v3's tiers. Rule 1 holds: L and C+L+R heads are reference only on clean and night rows. Hahner rows carry rule 11's header. Severity rows S1–S4 are available on CPU from the stored logits but are **not scheduled**.

**Degraded rows and head brittleness.** Heads train on clean maps, and the 11/04 audit found two heads reading the same map with vehicle recall 0.01–0.12 versus 0.37–0.61. det-v1 runs a **pair check** per row: the GRLF (R+C) and GRLF (R+C+L) heads read the same map when LiDAR is absent, so their AP on that map is compared. **A degraded row supports a claim only if their AP differs by at most 0.10 (absolute) on it, per class and fold.** Otherwise the row is shown and marked "readout artefact". A ratio is not used because it is unstable near 0. The fix, training heads on the fusion models' S2–S3 mix, is decision D7.

### 4.8 Statistics

- **Paired block bootstrap.** Block = floor((lidar_ts − first ts of the trace) / 10 s). ptbreeze's two traces are pooled as one block set. 2,000 seeded multinomial resamples, 95 % percentile intervals. AP is recomputed from resampled frames, with weights applied to both the detections and the GT count. All series in a comparison use the same weights (Protocol v3 item 7).
- **Per fold and per seed**, never pooled across folds. The seed is the base model's seed where v3.1 has both: CAPRA (R+C) and CAPRA (R+C+L) on fifth. Elsewhere v3.1 has seed 0 only, and the second seed is a head seed on seed-0 maps, labelled as such. Seeds are shown as mean ± range, because the bootstrap does not see training variance (11/04: ptbreeze seed CIs did not overlap).
- **Claim rule.** "A detects more VRU in [0, 10) than B on row X" needs the CI to exclude 0 on every development fold and every available seed, under each of these scorings:
  - **S0**, primary;
  - **S1**, occluded pedestrians counted instead of ignored;
  - **S2**, depictions, reflections and other boxes as ignore instead of background;
  - **S3**, `unclear` or unresolved candidates as ignore regions.

  Claims that hold only under S0 are reported as "depends on GT rules".
- **Power.** Before det-v1 is frozen, the smallest resolvable ΔAP per fold is estimated from the legacy heads' stored boxes (step A6) and written next to the pre-registration. "Unresolved" is never read as "no difference".
- **Ranking question.** Protocol v3 item 11 asked whether detection ranks methods differently from Chamfer. It is asked again on det-v1, with the same rule, for [0, 10) VRU and vehicle AP.

## 5. Frames and folds

### 5.1 Label rows

Label rows are **the `rows.npy` of the clean test logit shards of Protocol v3.1** (`data_s4/scoreboard_v31/logits/test/<fold>/s0/.../rows.npy`): every 4th row (0, 4, 8, …), 0.8 s apart. That gives fifth 2,727, central 3,099, ptbreeze back 2,106 and out 2,211, a total of 10,143 rows in 813 blocks. Teacher boxes on them: VRU 5,067, vehicle 10,243 (`sub4_counts.json`, which took every 4th teacher row; step A3 asserts that the two lists are equal per trace).

Why these rows:

- **v3.1 stored test logits on them** for every method at seed 0 (plus CAPRA seed 1 on fifth), on all 31 scenarios. Checked on fifth and central. CAPRA, GRLF, the ports and the U-Net can be scored with no new map, from models that never saw a final-fold frame. R's maps come from `cache/radar_bev/<variant>/` (no `grt` shard in the v3.1 store), and C and L from their caches.
- **The validation shards** (`val_clean`, `val_assigned`: e.g. 332 rows of ptbreeze.out for fold fifth, 7516, 7520, …) use the same 4-row grid on the same traces. So every fold's validation rows are label rows, and selection has GT. Step A3 asserts this.
- Every 8th row would halve the labelling but leave fifth with about 140 near VRU, too few for a per-fold interval. Every row would quadruple it for frames 0.2 s apart.

### 5.2 Folds

Protocol v3.1: development folds fifth, central, ptbreeze. The training traces of each fold are GRT's 35 (§3.7). Every det-v1 entry point that opens a trace (candidates, rendering, labelling, scoring, head training) calls one final-fold guard: `fusion.dev_split.refuse_final` once `eng/baselines-clean-split` is merged, until then `scoreboard.defs.dev_only` (step A0).

### 5.3 Final folds

`outdoor/shadyside.west`, `bike/edgewood.back` and `bike/edgewood.out` are **not labelled, scored or opened** until the final tables. This design did not open them. A 10/17 OpenBox cache `cache/det/openbox_west` exists and was not read.

At the final stage, after det-v1 and the methods are frozen:

1. VoxelNeXt runs on their label rows.
2. The frozen pipeline labels them once, with the same prompt, routing, queue rule (near VRU), overflow cap and seeds.
3. Po-Lin reviews the queue and repeats both audits on fresh draws. The page works remotely, so he can do this from Taiwan.
4. `det-gt-v1-final` is frozen.
5. Only then are methods scored, once.

If a final audit stratum fails, it follows §3.6's rule (one fresh draw, then unresolved), and the table says so. Final labels never change a rule.

## 6. What changes

### 6.1 Existing Table 5 numbers

- Protocol v3 item 11's numbers (OpenBox-trained heads scored against raw OpenBox with the 2 m vehicle centre rule) become **legacy**. They stay in `docs/experiments.md` for reading only.
- **Step A0**, as soon as approved and with no labels needed: re-score the stored heads against the *existing* teacher with footprint matching. This shows how much the centre rule cost each method.
- **Interim Table 5 (Phase A):** the stored boxes (`results/det3d/head_*/raw`, test rows only) re-scored on `det-gt-v1-dev`, labelled "OpenBox-trained, not independent". It reports AP, ΔAP to R and occluded and in-sector recall at each head's stored threshold. Recall at 0.1 FP per frame needs validation boxes, which the legacy heads did not store, so it waits for Phase B.
- **The training-free student** is re-selected on validation against det-v1 and re-scored (CPU).
- **Formal Table 5 (Phase B):** heads retrained on the VoxelNeXt target, scored on det-v1.

### 6.2 Detection-semantics pilot (Explore, finished 11/05)

- It stays exploratory. Its arms trained on OpenBox, so none can enter Table 5 without retraining.
- Re-scoring its stored boxes on det-v1, to check whether Stage 1's gain (+0.27 AP from FPN features) survives a GT the camera teacher did not set, is a follow-up for that lane, not part of this package.
- Its H-T rules are replaced. `short` becomes the uniform-extent "occluded" ignore rule (§2.3); its dropped `in_vehicle` rule comes back as a geometric ignore, because Claude cannot settle occupants.
- Its Stage 2 finding is part of the argument in §3.7.

### 6.3 CVPR evaluation-first plan (Research, 11/06)

- Detection stays in that plan's appendix. det-v1 gives it a GT with a measured label quality, and a metric framed the same way as C1: a no-sensor baseline with skill, one validation-chosen operating rule, tiers, and per-location reporting.
- P7's three-state GT (multi-frame LiDAR, free / unknown) is compatible. If it is built, an object whose centre falls in an unknown cell can replace the visible-extent rule as the occlusion test. Nothing here assumes it.
- Phase A takes about 2 h of Po-Lin and no GPU, so it does not compete with the 11/20 real-radome capture.

## 7. Implementation plan (after approval)

### 7.1 Files

| file | does | notes |
|---|---|---|
| `configs/det_protocol.yaml` | every constant in this doc: radii, region, buckets, capacities, routing, overflow cap, FP rate, audit strata and seeds, sensitivity scorings | the pre-registration |
| `detect/gt_candidates.py` | label rows from the v3.1 `rows.npy`; OpenBox boxes; VoxelNeXt within 1 ms, NMS, footprint filter; `e` from clean LiDAR points | final-fold guard |
| `detect/gt_views.py` | the three views | port of `claude_label_sample.box_polylines`, `window`, `crop_view`, `bev_view` and `hand_items.rectangle` (`explore/claude-label-check`); VoxelNeXt boxes on the ground |
| `detect/gt_claude.py` | batching, calls, parsing, one re-ask | Batches API or Claude Code agents (D4) |
| `detect/gt_review_page.{py,html}` | queue, pilot check and audits | port of `claude_label_page` |
| `detect/gt_build.py` | final states (§2.3), deduplication, label set and manifest | refuses an existing version |
| `eval/det_score.py` | the matcher of §4.1 (new code: footprint distance, capacities and edge band differ from `det_semantics_score.py`), AP, recall at FP per frame, buckets, sensitivity scorings, swap, prior, bootstrap | reads v3.1 logits through `scoreboard.load` |
| `detect/head_v3.py` | `--target vxn --train-traces grt`; input map: v3.1 logit → dequantise → sigmoid → `scoreboard.defs.to_full` (0 outside the region) → max-pool ×4 → uint8, the same transform at training and scoring; base models `scoreboard_v31/runs/<method>_<fold>_s<seed>/` | CAPRA heads through `fusion/raa_protocol.py` or new `raa_*` choices here |
| `docs/experiments.md` | pre-registration before any det-v1 label; results after | |

### 7.2 Tests (stdlib unittest)

- Footprint distance (inside, edges, rotated) and the strict `<`.
- With region, buckets, capacities and ignore all off, centre radii {1.0, 2.0} and truth = `head_v3.teacher`, `det_score` equals `bev_box_head.score` to 1e-6 on stored boxes.
- Matcher cases, one each:
  - duplicate on a used box;
  - absorption up to capacity, then a false positive;
  - a group region's extra matches;
  - the edge band inside and outside;
  - a detection beyond the band;
  - bucket edges;
  - wrong class.
- Final states: one case per row of §2.3, plus class change and deduplication.
- VoxelNeXt frame-to-row mapping: a frame 0.1 s off is dropped.
- Threshold selection at 0.1 FP per frame on synthetic data, including "n/a" and "not transferable".
- The prior is deterministic; the swap rule (pose, then the 30 s fallback).
- Bootstrap: identical weights across series; a constant shift gives zero width.
- The final-fold guard at every entry point; the manifest check; refusal to overwrite a version.
- Driver failure tests for new `run_*.sh` (rule 13).

### 7.3 Order

**Phase A, CPU, target before 11/20**

- **A0.** Port or merge the dependencies (`dev_split`, `det_semantics_score`, `claude_label_sample`, `hand_items`); `configs/det_protocol.yaml`; `eval/det_score.py` and tests; the pre-registration in `docs/experiments.md`. Then re-score the legacy heads against the existing teacher with footprint matching.
- **A1.** Trace the VoxelNeXt "Error!". Run VoxelNeXt on label rows not yet covered: central and ptbreeze rows outside `xval`, at most 7,400, ≈ 0.35 GPU-h.
- **A2.** Candidates and renders. Po-Lin's 40-item pilot check (§3.6 item 0). Freeze the routing.
- **A3.** Assert the label rows equal the v3.1 `rows.npy` and cover the validation shards.
- **A4.** Claude labels. Po-Lin's queue.
- **A5.** Box and frame audits. Freeze `det-gt-v1-dev`.
- **A6.** Interim Table 5 from legacy heads, the student, the prior and the swap control; the power estimate.

**Phase B, GPU, go / no-go by Po-Lin by 11/23 (rule 7)**

- **B1.** VoxelNeXt on the head-training rows of the 35 GRT traces (37,413 rows, ≈ 1.7 GPU-h).
- **B2.** Coupling check: R and CAPRA (R+C), fold fifth, seed 0, on the VoxelNeXt target, scored next to their legacy heads (≈ 3 GPU-h). If ΔAP to R and the ranking agree within CI, Po-Lin may accept the legacy heads with disclosure (D2).
- **B3.** If retraining goes ahead: the five methods × 3 folds at seed 0 (15 heads ≈ 20 GPU-h), then second seeds (15 ≈ 20 GPU-h), then L and C bounds at seed 0 (6 ≈ 8 GPU-h). Scoring reads the stored v3.1 logits (CPU, ≈ 1 GPU-h for R maps).

**Final folds:** with the final tables (§5.3).

### 7.4 Budget (GPU figures ASSUMED from earlier measured rates)

| | CPU | GPU-h | Claude calls | Po-Lin |
|---|---|---|---|---|
| A: candidates, renders, scoring | ≈ 8 h | ≈ 0.4 (VoxelNeXt at 21.8k rows / GPU-h) | **≈ 1,800** (≈ 17,900 items: 15,310 teacher boxes minus ≈ 190 in vehicles, plus ≈ 2,760 candidates) | **≈ 2 h** |
| B1–B2 | | ≈ 5 | | |
| B3, all heads | | ≈ 48 (≈ 20 for seed 0 of the five methods) | | |
| Final folds, later | | ≈ 1 plus scoring | ≈ 1,000–2,000 | ≈ 1.5 h |

**Claude cost.** One call is ≈ 9.5k input tokens (10 items × 3 images, ≈ 875 tokens each, plus the prompt) and ≈ 2k output tokens at low effort. On `claude-opus-5-5` at $4 / $20 per million that is ≈ $0.08 per call: **≈ $145 for the development folds, ≈ $70 on the Message Batches API** (50 % off). Through Claude Code agents, as in the pilot, one call took ≈ 90k tokens, because every image read is a turn: ≈ 160M tokens in all. That needs no API key but is slower and uses Po-Lin's plan. Long jobs run detached in tmux with logs (rule 9).

## 8. Decisions for Po-Lin

- **D1. Plan change (needed).** The non-goal "No hand-labelled 3D box dataset" is crossed in substance: nobody draws boxes, but every box gets a Claude label and about 540 get Po-Lin's. Proposed wording: "No hand-drawn 3D boxes. Table 5's GT is teacher and LiDAR-detector boxes whose labels are audited by Claude, with Po-Lin reviewing uncertain near VRU (protocol det-v1); label quality is measured and reported." This also amends Protocol v3 item 11 (training target and frames, matching, metrics, NMS selection) and reverses the 10/16 "take OpenBox as correct".
- **D2. Independent heads.** After B2:
  - (a) retrain all heads on VoxelNeXt, ≈ 48 GPU-h (meets the brief's rule);
  - (b) seed 0 only, ≈ 20 GPU-h;
  - (c) keep the legacy heads with disclosure, if B2 shows no change.

  Recommended: decide after B2, default (b).
- **D3. Queue.** Near VRU only, with an overflow cap of 800 (recommended), or a different scope.
- **D4. How Claude is called.** The Batches API with a key (≈ $70) or Claude Code agents (no key, ≈ 160M tokens of the plan).
- **D5. Vehicle matching.** 2.5 m to the footprint (recommended).
- **D6. Ignore vs false positive.** Occluded pedestrians ignored and reported separately; depictions, reflections and other structure counted as false positives (recommended). The alternatives run anyway as S1 and S2.
- **D7. Degraded rows.**
  - (a) Claims only on rows passing the pair check (recommended, 0 GPU-h).
  - (b) Train heads on the fusion models' S2–S3 mix, so degraded rows mean something. For the R head that is a single-sensor model trained on degraded data, which touches that non-goal.

### Decision record

2026-11-06. Po-Lin approved the design and D1–D7 as recommended ("都照建議 go"), relayed by main. Budget approved: Phase A (CPU, ≈ 0.4 GPU-h, ≈ 1,800 Claude labels) and B2 (≈ 5 GPU-h). Anything beyond that, including any D2 retraining, needs Po-Lin again.

| decision | chosen |
|---|---|
| D1 | Plan change accepted with the wording above: `docs/plan.md` (non-goal, changelog 2026-11-06) and an amendment under Protocol v3 item 11 in `docs/experiments.md`. Notion is synced by main |
| D2 | Run B2 first, then return to Po-Lin with the numbers; default (b). **Replaced 11/07 by Amendment 3** |
| D3 | Queue near VRU only; overflow cap 800 |
| D4 | Claude Code agents, no API key, about 10 boxes per agent; agent-call count reported as the work goes |
| D5 | Vehicles match within 2.5 m of the footprint |
| D6 | Occluded pedestrians ignored and reported separately; depictions, reflections and structure are false positives; S1 and S2 run as sensitivity scorings |
| D7 | (a): claims only on rows that pass the pair check |

Flow: Phase A on `eng/detection-protocol`; PR #10 stays the PR and is marked ready when Phase A is done. Step A2 and the queue stop for Po-Lin's labels on a page built like the label check's. The final folds stay untouched.

### Amendment 1: second rater for the primary bucket (2026-11-06, before the queue is frozen)

Po-Lin, in the Outreach session, relayed by main: "好 C, 幫我產生一個html給他標？有辦法讓他存下某種json回來給我嗎 他不用access 所有資料". It applies to the primary bucket only: VRU, range < 10 m, not in a vehicle, `e` ≥ 0.5 m (2,659 items: 2,299 OpenBox, 360 VoxelNeXt).

- Yihao, Po-Lin's teammate, labels every primary-bucket item blind on a static page. He sees the three views, the box note and the seven labels, plus confidence and the rider flag. He never sees Claude's answer, the source or the bucket. The box note differs by source (visible-height box vs full-size box), so it reveals the source indirectly; it was kept because it describes what is drawn.
- **Routing for these items:**
  - Same label as Claude: accepted, whatever Claude's confidence.
  - Different labels, or either answers `unclear`: Po-Lin's queue.
  - The cap of 800 and the seeded draw still apply.
- **Gold gate.**
  - Batch 1 carries 10 gold items from the claude-label-check set, scored against Po-Lin's labels. Fewer than 9 of 10 correct stops the second rater: the original routing applies and none of his labels are used.
  - Every later batch carries 5 more gold items; accuracy below 0.85 voids that batch, and its items fall back to the original routing. With 5 items this means 5 of 5.
  - Gold items are mixed in unmarked, under opaque ids.
- **Saving.** Answers save in the browser. A download (or copy) of `yihao_batch<k>.json` is the record he sends Po-Lin. He needs no repository, server or data access.
- **Audits.** The A5 audits stay Po-Lin's. A second-rater audit page for κ comes later and is not part of this amendment.
- **Also fixed with this amendment:** `route()` had queued occluded near VRU (`e` < 0.5 m). §3.3 says they are never queued, and now they are not.

Constants: `configs/det_protocol.yaml` `second_rater`. Code: `detect/gt_second.py`, `detect/gt_second_page.html`.

### Amendment 2: the remaining Claude labels through the Message Batches API (2026-11-06)

Po-Lin, relayed by main: "可以啊", in reply to "改用 Batches API：大約 $70，不吃你的訂閱額度，但需要 API key", then "誒它有送$200 額度 這都直接用這個". This changes D4.

- **Why.** The subscription's 5-hour usage limit reached 91 % with 1,066 of 1,767 batches labelled through Claude Code agents. Agent labelling stopped there.
- **Request.** The remaining batches go through `POST /v1/messages/batches`:
  - same model `claude-opus-5-5`, same 10 items per request, same images (inline base64, byte for byte);
  - the same prompt text, except that the sentence telling the agent to read the files with the Read tool becomes "the images of every item follow below, each after its file name";
  - the same parser (`gt_claude.parse_text`). Each answer records `via` = `agent` or `batch_api`.
- **Consistency check first.** 50 items the agents already labelled are labelled again through the API, stratified by source and bucket. If the labels agree below about 0.9, or confidence shifts a lot, the switch stops and is reported.
- **Key and cost.** The key is read from `~/.config/anthropic/api_key` and is never printed, logged or committed. Cost cap: USD 200, the account's credit. The estimate from the check is reported before the full submit, and the actual cost when done.

Code: `detect/gt_claude_api.py`.

### Implementation record (Phase A, 2026-11-06)

Changes to this design made while implementing, each before any det-v1 label or score existed:

- **VoxelNeXt cache.** The Explore cache for central and ptbreeze (`explore/detection-semantics/cache/det/voxelnext`) is not used. Its NMS failed on every call ("Error!"), and 51 % of its boxes have a same-class twin within 0.3 m, against 0 of 778 in a clean rerun. The cause: GPUs 2 and 3 are RTX PRO 6000 Blackwell (compute 12.0), and OpenPCDet's CUDA ops are built for sm_86 (the A6000s, GPUs 0 and 1). VoxelNeXt runs again on the label rows of central and ptbreeze (`run_lidar_detector.py --rows-every 4`, cache `voxelnext_detv1`). The driver `scripts/run_det_v1_vxn.sh` uses only compute-8.6 GPUs and fails on any "Error!". `gt_candidates` also refuses a cache whose twin share exceeds 2 %. Fifth's formal cache (`voxelnext_nusc_full`) is clean (twin share 0.000 on the label rows).
- **Visible extent `e`.** A uniform rule (padded footprint, full z range) correlated only 0.22 with OpenBox's own mask extent, and for short boxes it added walls and trees (e − h at the 90th percentile: +2.2 m). OpenBox boxes keep `e = h` (the z range of the instance's mask points, which also defined the label check's short strata). VoxelNeXt candidates, which have no mask, use the 5th–95th percentile z range of the above-ground points inside the unpadded footprint and at most 2.2 m above the ground. The two sources still differ in method; the difference is stated rather than hidden.
- **Label rows** = the v3.1 rows that also have an OpenBox teacher frame within 1 ms. Fifth drops 2 of 2,727.
- **Prompt.** The label check's prompt, plus one sentence and one JSON field for the `rider` flag (§2.1). OpenBox and VoxelNeXt items go in separate batches, so each batch carries one box sentence.
- **Claude calls (D4).** Labelling agents are launched by coordinator agents, about 30 batches each. Each labelling agent receives exactly its batch prompt; the coordinator writes the reply verbatim to `work/claude/raw/` and returns one line, so the replies stay out of the main session. Agent-call counts are reported per coordinator.
- **Manifest.** The label set has its own manifest (`MANIFEST.json`, sha256 of inputs and outputs, config hash) with a `verify()`, in the scoreboard's line format. `scoreboard.store` writes only under the scoreboard root.
- **Validation rows (correction to §5.1).** The v3.1 validation shards are not on the label-row grid. Only ptbreeze.out's fall on it; central's and ptbreeze.back's start at an offset, so none of them is labelled, and fold ptbreeze has no labelled validation shard row at all. §5.1's statement that every fold's validation rows are label rows is wrong; it was checked on ptbreeze.out only. Phase A selection (the prior's K) uses the label rows inside each trace's validation window instead (the same last 15 %, every 4th row; 868–1,103 frames per fold), with those windows excluded from the prior's counts. Phase B's threshold and NMS selection reads the fold models' outputs on the shard rows, so those rows need labels first: 1,190 rows (central 465, ptbreeze.back 316, fifth 409), about 1,800 items, about USD 6 on the Batches API.
- **A0 result.** `data_s4/results/det_v1/a0_legacy_footprint.{md,json}`. The legacy rule reproduces every stored AP exactly. With det-v1 matching, vehicle AP rises for every head, by different amounts: fifth R 0.443 → 0.606 (all ranges), C 0.349 → 0.560, CAPRA (R+C) 0.433 → 0.588.

### Decisions after the provisional Table 5 (2026-11-06)

Po-Lin, relayed by main: "Yes, both", in answer to "Go with (a) yes, and keep (b) as ignore regions?".

- **(a) The validation shard rows are labelled.** §5.1 was corrected: the v3.1 validation shards are not on the label grid, and only ptbreeze.out's were labelled. The 1,190 shard rows (central 465, ptbreeze.back 316, fifth 409) get the same pipeline: candidates, three views, Claude through the Batches API (same model, prompt and parser, `via: batch_api`). They are an appended label-row set, `val`: existing item ids and batches are unchanged. Estimate about USD 6. Development folds only.
- **(b) The 2,168 uncertain near OpenBox vehicles stay ignore regions** (§2.3), and vehicle AP in [0, 10) m carries the low-coverage flag. A later option, not scheduled: a blind audit of about 100 of them by Yihao or Po-Lin, to measure what these boxes are.

### Amendment 3: heads train on the frozen det-v1 labels, by location (2026-11-07, before the label set is frozen)

Po-Lin, directly in this session, after the B2 result: "我可以不要評分GT? 我就拿我的最後由 Claude（以及 Yihao、你）標過的結果 來做GT, 當作我們已經標過了 最後再等標好了再訓練head不就好了", then "Write Amendment 3". It replaces §3.7's training target and D2, and it is written before `det-gt-v1-dev` is frozen and before any head is trained on det-v1 labels.

- **Why.** B2 showed that the training target alone moves every head's AP by 0.06–0.13 and the CAPRA − R gap by about 0.05 in each class (`results/det_v1/b2/b2_report.md`). Much of that is a mismatch between two box conventions: heads trained on one detector's boxes and scored against labels built from another's. Training and scoring on the same audited labels removes the mismatch. It is the ordinary supervised setup: one labelled dataset, split by location, with the scored location never seen in training.
- **New rule (replaces §3.7's first rule).** The occupancy models under test are never trained on detection labels. The detection head, the same read-out for every method, trains on the frozen det-v1 labels of the other development locations and never on any label of the scored trace. OpenBox boxes, VoxelNeXt boxes and Claude answers that did not reach a final state are never training targets.
- **Training rows (fold F).** The label rows of the two development locations other than F, minus each trace's validation window (the last 15 %, between the first and last v3.1 validation shard row of that trace) and minus a 10 s gap before it (13 label rows at 0.8 s). Before the gap: fold fifth 6,287 rows (central 2,620, ptbreeze back 1,789, out 1,878); fold central 5,984; fold ptbreeze 4,937. The gap removes about 13 rows per trace. Drawn uniformly. The final folds' heads train on the three development locations' training rows together (≈ 8,600 rows).
- **Selection rows (fold F).** The fold's v3.1 validation shard rows, all labelled under decision (a): fifth 1,113, central 1,057, ptbreeze 874. Selection chooses the NMS radius by validation AP and the score threshold at 0.1 false positives per frame (item 11.5 as amended 11/06). Nothing else is chosen on them.
- **Targets.** From the final state of each box (§2.3):
  - Counted VRU and vehicles are positives, with the box geometry of their source (OpenBox or VoxelNeXt).
  - Ignore regions (people in vehicles, occluded pedestrians, `unclear` and unresolved teacher boxes, the edge band) are masked out of the heatmap loss inside their footprint and carry no regression target.
  - Depictions, reflections, other structure and dropped candidates are background, as in scoring.
- **Recipe.** Unchanged from item 11: `detect/bev_box_head.py` architecture, 8,000 steps, batch 32, AdamW 1e-3, the same loss, bf16, seed = run seed, input = the method's clean probability map pooled ×4 over azimuth. Training-row maps are the fold model's outputs on those rows. Those traces are in the fold model's own training set, so the maps are in-sample, as they were for the legacy and B2 heads. Selection-row maps are the model's validation outputs.
- **What still couples GT and methods.**
  - (a) Claude and Grounding DINO read the camera image, so camera-invisible objects are under-represented in training as in scoring. A camera method's head can learn that bias. Only the head trains, on frozen maps, which is the setting where the detection-semantics pilot found 91–98 % of the added detections were real people (§3.7). The frame audit measures misses per method (§3.6).
  - (b) VoxelNeXt is no longer a training target. Its unconfirmed candidates stay background (§2.3), and scoring S3 still reports them as ignore.
- **Cross-check (0 GPU-h).** The two B2 heads (VoxelNeXt-trained R and CAPRA (R+C), fold fifth, seed 0) are scored on the frozen set next to the label-trained heads. If CAPRA − R changes sign between them, the table says so.
- **Head-capacity check (proposed, ≈ 1.3 GPU-h).** R and CAPRA (R+C), fold fifth, seed 0, with a head of twice the trunk width, same recipe. If CAPRA − R keeps its sign and stays within its interval, the ranking does not depend on head size. The head is not tuned; this is the only variant.
- **Order.** Yihao's batches merged → Po-Lin's queue → audits A5 → `det-gt-v1-dev` frozen → heads trained → scored once on the frozen set. No head trains on an unfrozen label set.
- **Budget (ASSUMED from B2: 0.63–0.65 GPU-h per head, map computation included).** Seed 0, 7 methods × 3 folds: ≈ 14 GPU-h. Seed 1: ≈ 14 GPU-h more. Capacity check ≈ 1.3. Not approved yet (rule 7): the GPU work needs Po-Lin's OK.
- **D2** is replaced: neither the legacy heads nor VoxelNeXt-trained heads are the formal Table 5 heads. The legacy heads stay the provisional table's heads, labelled "OpenBox-trained, not independent"; the B2 heads are the cross-check.

Constants: `configs/det_protocol.yaml` `head_training`.

### Amendment 4: batch 1's gold gate failed; Po-Lin keeps the second rater (2026-11-07, before the queue is frozen)

Po-Lin, in the det-v1 session: "他現在知道了 還是用。他正在標batch 2-6", after seeing the four missed gold items.

- **What happened.** Yihao's batch 1 (450 answered, `yihao_batch1.json`) scored 6 of 10 on the gold items; Amendment 1 needs 9. Under Amendment 1 that voids all six batches and his labels go unused.
- **The four misses** (Po-Lin's label → Yihao's): two in-vehicle occupants seen through the car window (`in_vehicle` → `unclear`; he had not read a box inside a window as the occupant), one person in a dark bus shelter and one person cut off at the image's left edge (`pedestrian` → `other`; both hard frames). None is a random label.
- **New rule.** Batch 1's gate result stays recorded (`first_gate_passed: false`, `waived: true` in `merge_report.json`), but it no longer voids the batches (`second_rater.gold_first_waived`). Yihao was told the in-vehicle convention before batches 2–6. Each later batch keeps its own gate (5 gold, 5 of 5 correct, else that batch alone falls back to the original routing). Routing is unchanged: same label as Claude → accepted; different, or either `unclear` → Po-Lin's queue.
- **Why this is low risk.** His mistakes can only change an item's route when they coincide with Claude's answer. An `unclear` or a disagreement goes to the queue; the in-vehicle misses cost queue size, not accepted labels.
- **Reported with the results.** Batch 1's agreement with Claude and kappa are reported on their own next to batches 2–6, so a batch-1 problem would show. The A5 audits and the κ audit page stay as planned.

Constants: `configs/det_protocol.yaml` `second_rater.gold_first_waived`. Code: `detect/gt_second.py::gate`.

### Amendment 5: long pedestrian boxes from the camera teacher are refitted or ignored (2026-11-14, before the label set is frozen)

Po-Lin, relayed by main: "Refit, else ignore". He saw the long boxes while labelling the queue ("box too long", 15 notes). This amendment is fixed before `det-gt-v1-dev` is frozen and before any detector, head or method is scored or trained on det-v1 labels. It changes box geometry only; no label changes.

- **The fault.** For each SAM mask, `detect/openbox_pilot.py` keeps the masked LiDAR points with range ≤ p10 + 1 m. Only the far side of that window is bounded, so a few stray near points inside the mask stretch `minAreaRect` along the camera ray to the person. The strays come from the mask edge, the fisheye edge, or camera–LiDAR timing on the bike. On the queue, 64 of the 66 boxes longer than 2 m lie within 15° of the ray, against 49 % of the shorter boxes. Their points form two range clusters with an empty gap between them: median gap 2.7 m, over 2 m in 70 % of boxes. Such a box's centre lies about l/2 in front of the person, so a centre-matched detection of that person scores as a false positive plus a miss.
- **Scope.** OpenBox VRU boxes with l > 2 m: 173 of 5,565. VoxelNeXt boxes and vehicles are untouched.
- **Rule** (thresholds in `configs/det_protocol.yaml` `long_vru_fix`, fixed here). The masks are not stored, so the staged LiDAR points inside the box stand in for the kept masked points. Sort these points by range and split them at the largest gap.
  - **Refit** when all of the following hold:
    - the gap is at least 1.0 m;
    - the far side is clearly denser, meaning it has at least 2× the near side's points;
    - the far side has at least 8 points.

    The box becomes the `minAreaRect` of the far points, using `openbox_pilot.boxes_of`'s geometry and z rule; its score is kept. If the refitted box is still longer than 2.0 m, it is ignored instead.
  - **Ignore** in every other case. A box whose final label is `pedestrian` becomes two VRU ignore regions, each with capacity 1, at the centroids of the near and the far cluster, because which side holds the person is not clear. A final label of removal or `unclear` keeps its §2.3 state.
- **Counts** (`work/long_vru_fix.json`). The plan covers all 173 long boxes: 91 refit, 82 ignore. Among the 91 that are counted pedestrian GT in the scoring region, 48 are refitted and 43 become ignore regions. The ignore cases split into far side not clearly denser (61) and no gap of 1 m (21). The median refitted length is 0.5 m, and the centre moves outward by a median of 1.4 m.
- **The A5 box audit.** None of the 180 audit items is a long box, so the audit score does not change. The audit judges labels, not geometry. The frame audit is drawn with the fix applied.
- **Enforced.** `gt_build.py freeze` refuses to run without `--long-vru-fix`, and refuses a plan made under other thresholds. The manifest records the rule and the counts. The original geometry is kept in each record's `long_fix.orig`.

Code: `detect/gt_longbox.py` (`decide`, `apply`) and `detect/gt_build.py::state` (the long-box ignore regions). Tests: `tests/test_gt_longbox.py`.

## 9. Not verified

- The pilot's 40 labels are Claude only; step A2 checks them. Each stratum has 10 items (Wilson intervals about ±0.3), and some of the 12 fifth items may come from a LiDAR frame 0.1 s off the row.
- The queue size (§3.4) extrapolates contested-sample confidence rates to the population. The real share of `high` answers is known only after A4.
- Vehicle labels have been checked by a human only on 12 easy controls. The box audit's vehicle stratum is the first real check.
- The cause of VoxelNeXt's "Error!" messages (A1).
- Track counts (`tracks_band.json`: about 6,900 objects on the label frames) come from a crude link without ego motion. Labelling per track could halve the Claude calls but would add identity-switch errors, so this design labels per box.
- Head GPU-h (1.3 per head) is Protocol v3's measured rate. v3.1 maps and the VoxelNeXt target may change it. B2 measured 0.63–0.65 per head; Amendment 3's budget uses that.
- Amendment 3's heads see 4,900–6,300 training rows from two locations, against 18,714 rows from 35 traces in B2. Whether the fixed 8,000-step recipe overfits on that is not checked; training and validation loss are logged per head.
- `_lidar/pose.npz` exists on all four development traces; its frame and units are not yet checked for the swap rule.
- Whether an Anthropic API key is available (D4). Prices are the 2026-10 price table.

## 10. Review record

Three fresh-context reviews of the first draft (2026-11-06), with only the doc, the repo and the evidence files as context.

- **`egm-zoom-out`** (simplicity and scope): complete.
- **`egm-design`** (soundness): its first pass had no git tool and could not read the Explore branches' files. Main asked for the re-run. The files were saved as plain files (`claude-label-check.md`, its `analysis.md`, `detection-semantics.md`, `det_semantics_score.py`) and the same reviewer checked them in a second pass. **Complete after the second pass.** It confirmed §1.3's numbers except the per-stratum `high` counts, which those files do not contain; this session computed them from that branch's `claude.json` and `key.json`.
- **`egm-implementation-readiness`**: complete. It read the ported code from the sibling worktrees, not the branch tips, and did not decode `rows.npy`, which this session checked.

**Applied**

| finding | change |
|---|---|
| ZO1: no schedule tied to 11/20 / 12/7 | Phase A (CPU, before 11/20) and Phase B (GPU, go / no-go 11/23), §7.3 |
| ZO2, D-a2: the head-retrain case was overstated | §3.7 states what Stage 2 shows; B2 coupling check before retraining; D2 options |
| ZO3: forced review spends the queue on boxes that end up ignored | in-vehicle VRU ignored by geometry with no call; occluded labelled but never queued |
| ZO4: the queue frame was misleading | the queue is near VRU only; uncertain teacher boxes elsewhere → ignore, uncertain candidates → dropped |
| ZO5: too many metrics | S1–S4 rows not scheduled; κ pass dropped; the detection-semantics re-score is a follow-up |
| ZO6: final-fold labelling timing | same pipeline, remote review page, §5.3 |
| ZO7: footprint matching is separable | step A0 re-scores against the existing teacher |
| ZO8: reuse versioning code | `scoreboard.load.manifest` / `verify`, §3.8 |
| D1: VoxelNeXt is target and GT source; unclear candidates forgave its false positives | unclear / unresolved candidates are background; S3 sensitivity; §3.7 corrected |
| D2, D-b3: unlimited absorption can be gamed | capacity 1 per region (group regions more), NMS under the same matcher, absorbed counts reported |
| D3, D-a1: `high` evidence is on a different population; Wilson bar misstated | §1.3 scope paragraph; pilot check by Po-Lin; 6-stratum audit including removals, VoxelNeXt-added, far VRU, occluded; bar restated as ≤ 1 error in 30 |
| D4, IR4: occlusion depended on the source | `e` computed from LiDAR points for every source |
| D5: ignoring occluded removes radar's case | occluded-VRU recall is a Table 5 column with CI and claim rule, gated by its audit stratum |
| D6: missing GT does not cost methods equally | §3.6 corrected; per-method false positives on audited missed objects |
| D7: statistics miss label uncertainty; power unknown | sensitivity scorings S0–S3 in the claim rule; power estimate in A6 |
| D8: degraded rows measure head brittleness | absolute pair check gates claims; D7 decision on training heads on degraded maps |
| D9: independence wording; FP-rate transfer | "trained", not "selected"; "not transferable" outside [0.05, 0.2] |
| D10: 2.5 m rests on unchecked pairs | 1.5 m sensitivity through candidate generation; vehicle and VoxelNeXt-added audit strata |
| D11: swap at a stationary ego | ego displacement ≥ 22.4 m from poses, 30 s fallback |
| D12, IR9: frame-spacing and GPU-total errors | 0.8 s / 0.2 s; one budget table |
| D-b5: out-of-region boxes don't exist; heads decode ±90° | edge band and drop rule, §4.1 |
| D-b6: half of head training came from selection traces | heads train on GRT's 35 traces only |
| D-b7: VoxelNeXt "Error!" untraced | step A1 |
| D-b8: NMS 1 m caps VRU AP | NMS selected by AP; grid kept |
| IR1: what the retrained heads read | v3.1 base models and the exact map transform, §7.1 |
| IR2: seeds unavailable | seed definition and claim rule, §4.8 |
| IR3: VoxelNeXt frames snapped to rows without tolerance | 1 ms rule; fifth recounted (`miss_counts_v2.json`); pilot limit stated |
| IR5: duplicate GT boxes; bicycle class | cross-class NMS before labelling, deduplication after, bicycle included in `vru` |
| IR6: inexact rules | §4.1 "exactly": strict `<`, region bounds, half-open buckets, tie-break, duplicate rule, group-region rule, ignore class |
| IR7: FP-per-frame selection underspecified | §4.3 algorithm |
| IR8: prior detector underspecified | grid, NMS, K grid, rows, guard, §4.6 |
| IR10: bootstrap and test gaps | block definition, weights, added tests, §4.8 and §7.2 |
| IR11: routing definitions | "in a vehicle", malformed, overflow and audit-failure rules |
| IR12: cross-branch dependencies | step A0, one final-fold guard |
| IR13: VoxelNeXt rate; legacy has no val boxes; sector source | 21.8k rows / GPU-h; legacy line without recall at FP; `sector_mask` |

**Not applied, or changed**

- **ZO2's "make keeping the legacy heads the default".** The brief's independence rule is kept as the protocol rule. The coupling check (B2) decides whether retraining is worth it, and D2 leaves that choice to Po-Lin.
- **ZO5's "drop the prior detector and SS_AP".** The brief asks for a no-sensor baseline and a skill score, and the prior is cheap. It is kept, with the note that it is expected near 0.
- **ZO5's "drop occluded-VRU recall".** The design review argued the opposite (D5): it is where radar should help. It is kept and gated by its audit stratum.
- **ZO6's "no review queue on the final folds".** Dropping it would make the final GT differ from the development GT. The queue is kept, and the remote page removes the timing problem.
- **D8 option A (train heads on degraded maps).** Not made the default because it touches a non-goal for the R head. It is decision D7.
