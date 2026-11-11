# Protocol v5: detection first (DRAFT pre-registration, for Po-Lin's review)

Status: **DRAFT. Not adopted.** Research lane, branch `docs/v5-detection-first`, written 2026-11-11 at Po-Lin's "開始起草" (via main); revised the same day after two fresh-context reviews (section 16) and main's motion-labelling add-on; revised again on 2026-11-12 for Po-Lin's rain-model ruling and the radar-clean variants (sections 5.1 to 5.3, 16). Docs only: no code, no GPU, no score, no AP computed. Nothing here changes a rule, a result or the plan until Po-Lin approves and main merges. The constants live in `configs/v5_detection.yaml`; its sha256 is recorded in `docs/experiments.md` **at adoption**, not now. Final folds (`bike/edgewood`, `outdoor/shadyside.west`) are not opened by anything here. `[source]` = read from a cited source; `[own]` = our computation; `ASSUMED` = our choice, no source. Every GPU, cost and hour figure is an ESTIMATE until stated otherwise.

## 0. Summary

| Question | Proposal | § |
|---|---|---|
| Why | Po-Lin's view: the goal is 3D detection, and Chamfer rewards copying the LiDAR point pattern, which is unfair to radar. v4 Track A (Chamfer) stays as reported (KILL on C1 and C2). v5 asks the next question with an object metric | 2 |
| Primary metric | **AP, VRU and vehicle, class x distance, on the frozen det-v1 labels with det-v1 matching** (centre / footprint). Primary cell: **VRU, near [0, 10) m, clean** | 4 |
| Primary comparison | **C+R-GRT against C+R-CFAR in the same Simple-BEV network, with its own object heads trained end to end.** Amendment A's radar-only heads (P1) stay as the radar-only setting | 3 |
| Head-independent measure | In-box map response beside AP (the GRT-at-VRU check found the head is the bottleneck at 2 to 10 m) | 4.4 |
| Second axis | Moving / stopped / unknown from teacher tracks (Amendment A), plus a Claude-assisted, Yihao-audited pass on the unknown boxes (6.1); never radar Doppler | 6 |
| Auxiliary | Occupancy Chamfer and F@0.5 from the same networks; no bar | 4.5 |
| New column | **C+R-GRT-5** (five ego-compensated GRT frames) so the sweep asymmetry runs both ways; a D1 KILL cannot stand if an equal-frame control overturns it | 3.3, 4.3 |
| Training regime | Clean-only primary; a degraded-mix variant registered for later | 8 |
| Rain radar model | **Sourced terms only** (Po-Lin 11/12): path attenuation and backscatter clutter kept; the radome film and the uneven-film phase error removed. Decided after Track A showed GRT losing in rain; the with-film v4 rows stay as the record | 5.1 |
| Radar-clean variants | Each weather family also with the radar input clean (camera and LiDAR degraded as now): a registered **descriptive** table, no new bar | 5.2 |
| Cost | Phase 1 (fifth, before 11/23) about **111 GPU-h** all in (109 before the 11/12 changes); core three-fold fusion training 117; through Phase 2 with every control about 265 | 12 |

Decisions for Po-Lin: section 14 (15 items).

## 1. State of knowledge when this was written

**Seen** (numbers copied from the cited file):

| Item | What it holds | Where |
|---|---|---|
| Track A, 3 dev folds | C1 clean C+R-GRT minus C+R-CFAR: -0.001 / +0.004 / -0.095 m (fifth / central / ptbreeze); mCE 0.872 / 1.010 / 0.904; C2 12 / 13 / 9 of 21 rows. All KILL. MetaBEV: C2 5 / 3 / 6 of 21, clean +0.115 / +0.105 / +0.241 m against C+R-CFAR, but fixes absent sensors (fifth radar-absent 3.139 to 0.700 m) | `docs/v4-trackA-results.md` |
| Paired GRT minus CFAR CIs | 62 of 69 fold cells exclude 0; F@0.5 agrees with Chamfer in 54 of 69, disagrees in 0 | same; `docs/experiments.md` F@0.5 entry |
| CFAR 1-sweep control, fifth, seed 0 | Clean: CFAR-5 0.418, GRT 0.418, CFAR-1 0.469 m. CFAR-1 minus CFAR-5 +0.050 [+0.032, +0.073]; CFAR-1 minus GRT +0.051 [+0.023, +0.075]. mCE CFAR-1 1.047. GRT beats CFAR-1 in every condition except rain (-0.095) and mud (-0.374). Sweeps explain 0.44 [0.28, 0.71] of CFAR's rain edge, none of mud | `docs/v4-amend-cfar1-control.md` (branch `eng/v4-amend`, a318eca) |
| Multi-frame GRT, radar only, fifth, Chamfer | 5 frames at 20 Hz (the same 0.2 s as CFAR), mean rule -0.006 [-0.024, +0.017] m against one frame; max rule +0.025 [+0.013, +0.040]. Best clean: 3 frames, mean, -0.018 [-0.033, +0.002]. Pedestrian-frame penalty +0.020 (1 frame) to +0.043 m (5 frames): mover smear | Notion "Explore: multi-frame GRT"; code in `migrations/explore-grt-multiframe-2026-11-10.bundle` |
| Explore A | Per-frame oracle 0.871 vs best fixed 1.176 m (part luck: clean tie still -21 %); selector recovers 49 % (LOFO) but is a condition detector (within-row AUC at chance) and sends nearly all real-world frames to GRT | `docs/results/explore-classical-learned-A.md` (branch `explore/classical-learned`) |
| Real-world night | Reproduces: camera degradation +1.26 [+0.96, +1.61] m; night C+R-GRT minus C+R-CFAR -0.58 [-0.70, -0.46]. Caveats: day CFAR beats GRT by 0.20 m; at night C+R-GRT is 0.13 m worse than R-GRT alone; CFAR follows the failing camera (phi 0.59 vs 0.18) | `docs/v4-realworld-results.md` |
| GRT map at VRUs | At 3 to 10 m the map is not empty (in-box max median 0.73 captures, 0.70 fifth; 10 to 14 times background); the legacy R head puts a VRU box on 28 of 83 map>=0.5 VRUs at 2 to 5 m and 33 of 95 at 5 to 10 m. Beyond 10 m the map is empty (median 0.02 to 0.11). **The head is the bottleneck at 2 to 10 m; GRT is the limit beyond 10 m** | `docs/results/v4-realworld-grt-vru.md` |
| Real-world det-qual | 59 teacher VRU boxes against 5 head VRU boxes on 30 frames | `docs/figures/v4-realworld/det-qual/README.md` |
| B2 coupling check (provisional det-v1 labels), fifth, seed 0, AP [0, 10) m, clean, VRU / vehicle | R: legacy (OpenBox-trained) 0.416 / 0.846, new (VoxelNeXt-trained) 0.521 / 0.765. CAPRA (R+C): legacy 0.549 / 0.804, new 0.608 / 0.671. New minus legacy: R VRU +0.105 [+0.05, +0.15], R vehicle -0.081, CAPRA VRU +0.059, CAPRA vehicle -0.134. CAPRA minus R, VRU: +0.133 legacy, +0.087 new; vehicle -0.042 / -0.094. The training target moves the between-system gap by 0.046 (VRU) and 0.052 (vehicle) | `data_s4/results/det_v1/b2/b2_report.md` |
| Provisional Table 5 (pre-review) | 42 stored OpenBox-trained heads, clean, VRU AP [0, 10) m: R 0.34 to 0.42, C 0.08 to 0.30, CAPRA 0.36 to 0.56; vehicle AP 0.79 to 0.96 on those heads (0.67 to 0.77 on the B2 VoxelNeXt-trained heads: it depends on the target). D7 pair check fails on every fold, seed and class | `docs/experiments.md` det-v1 entry |
| In-sample check | Fusion training + validation frames: 44,793 on 38 traces (fifth; 43,680 training + 1,113 validation). The 18,714 head-training rows lie inside them (VoxelNeXt rows 18,528). Heads on fusion maps would be in-sample | `data_s4/results/v4_amend/in_sample_overlap.json` |
| Motion labels, counts only, no AP | Near boxes (fifth / central / ptbreeze): VRU moving 142 / 426 / 381, stopped 61 / 228 / 198, unknown 119 / 647 / 562, **unknown share 0.370 / 0.497 / 0.493**; vehicle unknown 315 / 1,295 / 1,143, share 0.491 / 0.329 / 0.361. VoxelNeXt-source share of VRU near 0.13 / 0.21 / 0.13 | `data_s4/results/v4_amend/motion_labels/report.json` |
| Latency (A6000, batch 1) | C 30.4, C+R-GRT 30.6, C+R-CFAR 29.8 ms; GRT occ2d 14.9 ms; CFAR-CASO 653 ms and RA FFT 262 ms on one CPU core | PR #22 |

**Not seen:**
- Any detection AP of C+R-GRT against C+R-CFAR **inside fusion**, with any head. Every GRT-versus-CFAR statement above is Chamfer or F@0.5.
- Any Simple-BEV object-head output; any R-CFAR box head; any GRT-5 map in fusion; any C+R-RA score (the RA runs finish about 11/11 to 11/12).
- Any per-stratum AP, any AP of a final-fold model, any AP on a real capture, any Claude motion answer.
- Whether det-v1's audits pass at the freeze (about 11/14 to 11/15): labels are provisional until then.

## 2. What changes, what does not, and what detection can and cannot say

- **Unchanged.** Protocol v4, Amendment A and their KILL verdicts stay as reported. v5 is a new protocol beside them and edits no v4 file.
- **What Chamfer rewards.** It scores every cell of the LiDAR's point pattern, object or not, so a map that copies the pattern wins. AP scores only labelled objects, with a position and a score for each, so it can be fairer to a sparse sensor. It is not automatically neutral:
  - **The labels are LiDAR-bounded.** Geometry comes from LiDAR (OpenBox, VoxelNeXt), the labels from Claude with Po-Lin's audits (det-v1 section 3). An object the LiDAR band does not see never enters the ground truth (det-v1 section 4.5). v5 cannot say "radar sees what LiDAR cannot"; it says how well each radar representation finds what the LiDAR labels.
  - **The training target is also a GT source.** The networks train on VoxelNeXt boxes (det-v1 section 3.7), and VoxelNeXt boxes are part of the GT. B2 measured this coupling for frozen-map heads (it moved a between-system gap by 0.05 AP); **for end-to-end networks it is unmeasured**, so D1 carries a companion split by GT source (section 4.3).
  - **BEV centres only.** Detections are (class, x, y, score); no size, yaw or height AP, as in det-v1. The paper must read "BEV detection of VRU and vehicle centres".
  - **Counts are small.** Near VRU counted boxes (provisional): fifth 167, central 569, ptbreeze 688. Single-AP intervals are about +-0.13 on fifth and +-0.07 on the others (Amendment A section 4). Section 10 states what that does to each bar before any score.
- **Gate.** v5 is adopted only with `det-gt-v1-dev` frozen and its audits passed (box audit at most 1 error in 30 per stratum, det-v1 section 3.6). If Po-Lin starts earlier, every output is labelled provisional, and **the outcome recomputed at the freeze supersedes** the provisional one; the scorer records the label-set version and manifest hash with every number and refuses a label set that does not verify (det-v1 section 3.8).

## 3. Systems

### 3.1 Network, heads and training (end to end)

One network per column and fold: Simple-BEV `Segnet` (vendored `be46f0e`, MIT) with the Track A recipe (`docs/designs/simple-bev-baseline.md`, Protocol v4: nuScenes camera encoder, 0.1 m grid 384 x 224, 8 height bins, 480 x 896 images, AdamW 5e-4, OneCycle, 25,000 steps, batch 8 x 5, bf16, seed 0). **The vendored tree is not edited; the official head architectures are used with the last convolution of the segmentation head widened, in new files.**

**New files and the interface** (Eng; new code lives only under `sbev/`, `eval/` and `detect/`, never `fusion/`, whose glob is in `scoreboard/store.CODE_FILES`):
- `sbev/model_v5.py`: subclass of `SimpleBEVOcc` that replaces `net.decoder.segmentation_head[-1]` by a 3-channel conv (occupancy, VRU mask, vehicle mask) after construction and returns all heads. Output contract (Cartesian, X right, Z forward, 0.1 m cells): segmentation logits `[B, 3, 224, 384]`, centre `[B, 1, 224, 384]` (sigmoid, official), offset `[B, 2, 224, 384]` (cells, official). The occupancy channel is resampled to the polar FOV grid and supervised exactly as Track A.
- `sbev/released_init_v5.py`: Track A's loader, with the re-initialised set extended by the new final segmentation conv; the centre and offset heads load from the nuScenes camera-only checkpoint (decoder tensors where shapes match, as Track A).
- `sbev/targets_v5.py`, `sbev/det_decode.py`, a v5 column dict (not `sbev.common.COLUMNS`, which `report.py` and `train.py` iterate), a v5 `code_hashes_v5()` that includes the new files and every unchanged v4 file they depend on, and a v5 store.

**Targets** (VoxelNeXt boxes of the training frames, thresholds and class groups of `configs/det_protocol.yaml` `candidates`, boxes inside the Cartesian grid):
- Masks: rasterised rotated l x w x yaw footprints per class at 0.1 m.
- Centre: Gaussian at each box centre, sigma per class VRU 0.4 m, vehicle 1.2 m (ASSUMED; Simple-BEV and FIERY use 3 cells, 1.5 m at 0.5 m), maximum where objects overlap.
- Offset: the vector (cells) from each cell of a footprint to its box centre, supervised on the union of the two masks. The offset head is trained, as official, **and not decoded**.
- Frames with no VoxelNeXt run contribute only the occupancy loss (no object loss); frames where it ran and found nothing have empty targets. The frame definition is: training = the clean-split training frames (fifth 43,680), validation = its 1,113 frames; VoxelNeXt boxes (B1) cover about 18,500 of the 44,793 together today, so the gap runs on GPUs 0 and 1 (rule 14) at about 21.8k rows per GPU-h (det-v1 section 7.4): at most about 3 GPU-h for all folds. Output: `cache/det/voxelnext_detv1` layout, a new run name; Eng prints the per-fold gap on CPU first.
- Loss: occupancy BCE with Track A's `ce_weight`; one new learned weight for the two mask BCEs (Simple-BEV's BCE, pos_weight 2.13); the official `center_weight` and `offset_weight`; all log-variances start at 0 and are logged per column. Differences in the learned weights between GRT and CFAR are a **named confound**.

**Decoding and hand-off to the scorer.**
- Peaks of the centre map: 3 x 3 max-pool equality (0.3 m on this grid; ties on a plateau take the first cell row-major), floor 0.01, top 60 per frame (the legacy `decode` constants); score = centre value times the class mask probability at the peak; class = the larger mask. Det-v1's NMS radii (VRU 0, 0.5, 1.0 m; vehicle 0, 1.0, 2.0 m) are kept in metres and chosen on validation by AP.
- **Frame and format.** `eval/det_score.py` takes `(group, score, x, y)` with x forward and y left in the LiDAR frame (`az = -atan2(y, x)`). The network grid is X right, Z forward, so x = Z of the peak cell centre (+0.5 cell) and y = -X. A unit test checks the mapping on a synthetic peak. Detections are written per (column, row, trace) in the `det.npz` layout of the legacy heads under the v5 store.
- **Validation rows.** Threshold, NMS radius and the prior's K are chosen on det-v1's labelled validation shard rows of the fold (fifth 407, central 462, ptbreeze.back 316), not on all 1,113 clean validation frames; Eng writes the subsetting (`sbev/forward.py --split val` otherwise runs every frame). The operating threshold for the 0.1 false-positive recall comes from the same rows (det-v1 section 4.3). `cd_min` for the occupancy channel needs `sbev.score curves/opoints` on the v5 store.

**Recipe gate and repairs (fixed now).** Official defaults for every number above except the two sigmas. After C, C+R-GRT and C+R-CFAR have trained on fifth and their validation forwards exist, the gate reads their validation VRU-near AP: **each must be at least the no-sensor prior's AP plus 0.05**. If not, **one repair round** is allowed, chosen from this list only and applied to every column: (a) mask pos_weight x 2 or x 4, (b) centre sigma x 0.5 or x 1.5, (c) 40,000 steps. A repair re-runs the columns: up to 39 GPU-h, **not in the request**; it needs Po-Lin's OK. C, C+R-GRT and C+R-CFAR launch back to back (a repair then wastes at most the runs already started). The gate also reads a **"radar not used"** outcome: if neither fusion column beats C by 0.05 on validation VRU-near AP, D1 reads NOT DECIDED ("radar not used by the network") and nothing is repaired silently.

**Boundaries.** No hashed Track A file is ever edited (not only before the amend runs end: `sbev/forward.py` and `train.py` refuse a run whose recorded hashes differ, so a later amend forward on a v4 checkpoint would fail). A separate `V5_ROOT` (never `V4_ROOT`, never set globally: the v4 tmux sessions inherit shell variables) holds `scoreboard_v5` with read-only links to `scoreboard_v4/cache/{frames,radar_bev,cfar_meta,ra}`; its `plan.json` records the v5 hashes. Runs use the nuScenes-initialised encoder: `nc_derived`, not for the Oshkosh deliverable (rule 11 by analogy).

**Why end to end, said carefully.** A head trained on the fusion maps of the fusion model's own training frames reads sharper maps than at test time (the overlap is 100 %). An in-network head removes the separate head-training set, but not the ordinary train-fit gap of a 25,000-step network; that gap is the same in every column.

### 3.2 Radar-only setting (Amendment A, P1, unchanged)

R-GRT box head on the frozen GRT pre-threshold map and R-CFAR box head on 5 ego-compensated sweeps with occupancy, power and Doppler channels (Amendment A section 2); heads follow det-v1 Amendment 3; seed 0. v5 adds radar-only heads (section 7). These carry the asymmetry controls on **all three folds**.

### 3.3 Columns, GRT-5, the control rule and every asymmetry

| Column | Radar input | Frames | Role |
|---|---|---|---|
| C | none | n/a | camera-only reference, recipe gate |
| C+R-CFAR | CFAR points, 4 meta channels (valid, power, Doppler, lag) | 5 sweeps, 0.2 s | v4 column; primary pair |
| C+R-GRT | GRT occ2d probability, 1 channel | 1 frame | v4 column; primary pair |
| C+R-CFAR-1 | as C+R-CFAR | 1 sweep | equal-frame control |
| **C+R-GRT-5** (new) | GRT, 5 frames combined as below | 5 frames at 20 Hz, 0.2 s | equal-frame control the other way |
| C+R-RA | range-azimuth FFT magnitude, no CFAR, no learning | 1 frame | density versus learning (Amendment A); fifth first, once Eng's frozen RA spec is final |

**GRT-5, fixed now** (5 frames are chosen for an equal 0.2 s span with CFAR, not for performance: Explore's best clean setting was 3 frames, and its 5-frame clean CI includes 0).
- GRT unchanged, one frame per forward, **on raw fp32 logits** at the 20 Hz stream (frames r, r-1, ..., r-4). Frame r-k is warped into frame r by **inverse sampling on the polar grid**: each cell of the current 1024 x 256 grid is mapped to the previous frame with the relative planar pose (`Pose(pose.npz, radar ts)`, reference index `searchsorted(radar ts, row ts)` as `MetaSource`) and the previous logit map is sampled bilinearly. Samples outside the FOV or range, and frames without a valid pose, are **invalid and excluded**; the mean is over the valid frames of each cell (divisor = their count). If the reference frame has no valid pose the cell uses the current frame only.
- Combination: **mean of logits, then sigmoid, then uint8 `floor(p x 255)`** (Track A's `prob` convention), one channel through `RadarToCart` and `/255`: the architecture is identical to C+R-GRT. The `max` rule helped rain only and hurt clean (+0.025 m), so it is a radar-only sensitivity head.
- **Acceptance test before use:** Eng ports the warp and combination from Explore (bundle, branch `explore/grt-multiframe`, commit 3938cf1) and reproduces Explore's radar-only Chamfer for the mean rule on fifth (5 frames at 20 Hz: 0.508 m) within 0.002 m.
- Expectation from Explore (not a bar): at most 0.02 m clean radar-only gain and more mover smear (+0.043 vs +0.020 m on pedestrian frames), so GRT-5 may lose on moving VRUs.

**The control rule (fixed now; replaces a trigger that depended on a CI on fifth).** C+R-GRT-5 and C+R-CFAR-1 run on **every fold on which the D1 outcome (C+R-GRT vs C+R-CFAR, 5 sweeps vs 1 frame) is not "GRT needed"**, and always on fifth (the pilot). Where GRT is already needed, the asymmetry (which works against GRT) cannot explain the result and the controls are skipped. How the controls enter the verdict: section 4.3.

**Asymmetries, all stated.**
1. Frames: CFAR 5, GRT 1 (works against GRT in D1); the controls above.
2. Channels: CFAR has power and Doppler, GRT one probability. Doppler is attributed only on radar-only heads (CFAR occupancy-only); a fusion column without meta (C+R-CFAR-0) is a Phase 3 option.
3. GRT is learned on I/Q-1M's 35 traces and never saw the dev folds; CFAR has no learning.
4. The same nuScenes-initialised camera encoder in every column.
5. Targets: VoxelNeXt for training; VoxelNeXt, OpenBox and Claude/audit for GT (section 2).
6. One seed per cell, except fifth's two D1 columns (section 10).
7. Weather is simulated; rain is the sourced-terms-only model of 5.1 (milder than v3.2: it understates a real severe rain if the film term were real, and it was chosen after Track A); snow keeps v3.2's ASSUMED cover and phase terms unless Decision 14 says otherwise; mud S4 is extrapolated; night radar is clean by construction, so night differences come from how the network uses the radar when the camera fails (Amendment A section 7).

## 4. Metrics

### 4.1 AP and matching (det-v1, unchanged)
101-point AP per class; VRU centre distance < 1.0 m, vehicle < 2.5 m to the footprint; ignore regions with capacity 1; region and edge band; near [0, 10) and far [10, 22.37) m by GT centre (det-v1 sections 4.1 to 4.4); scorings S0 to S3. **Sensitivity, no claim:** a nuScenes-style AP, the mean over centre-distance thresholds {0.5, 1, 2, 4} m (footprint distance for vehicles) with precision and recall below 0.1 clipped (Caesar et al., CVPR 2020).

### 4.2 Cells and the outcome rule
Cells are the Amendment A tables: A (class x distance, clean), B (VRU near x motion, clean), C (class x condition, S1 to S4 pooled), plus the descriptive grid. For a cell on a fold, delta = AP(GRT column) minus AP(CFAR column), 95 % paired 10 s block-bootstrap CI (2,000 resamples, same weights for both series). **Margin 0.05 AP (ASSUMED)**: the size by which the head's training target moved the CAPRA-minus-R gap in B2 (0.046 VRU, 0.052 vehicle, on provisional labels, frozen-map heads), so smaller differences are inside the target's own uncertainty; sensitivities 0.025 and 0.10. Outcomes, stated only if they hold under S0 to S3: **GRT needed** (lower bound >= 0.05), **good enough** (upper bound < 0.05), **unresolved**. "The CI includes 0" is never "equal". The same 0.05 is the tolerance in D3 and the skill guard.

**Skill guard (ASSUMED).** A cell reads "no skill" when the better column's AP is below the no-sensor prior's AP plus 0.05 (det-v1 section 4.6); "good enough" is not stated there.

### 4.3 Pre-registered claims and bars

All claims: VRU near, three dev folds, scorings S0 to S3, seed 0 unless stated, the outcome words of section 4.2. **Anything else is NOT DECIDED, worded "not resolved on the development folds"** (not "no advantage": an unresolved result is not a negative).

| Claim | Quantity | PASS | KILL |
|---|---|---|---|
| **D1** (primary, clean) | delta of C+R-GRT minus C+R-CFAR | "GRT needed" on all three folds, and on fifth for **both seeds** | "good enough" on all three folds and on both seeds on fifth, **and the control rule below does not overturn it** |
| **D2** (degraded, zero-shot) | the same delta per family (night, rain, snow, smoke, mud), each the mean over S1 to S4 | "GRT needed" on all three folds in **at least 3 of the 5 families** | "good enough" on all three folds in at least 3 of the 5 families |
| **D3** (C+R is best; the C2 analogue) | per row r of the 21: delta_r = AP(C+R-GRT) minus the **better** of AP(R-GRT head) and AP(C) | >= 19 rows "ok" (lower bound >= -0.05) on every fold | >= 3 rows "worse" (upper bound < -0.05) on every fold |

- **Control rule (D1 KILL only).** A KILL stands only if on every fold the equal-frame controls agree: C+R-GRT against C+R-CFAR-1 is also "good enough", and C+R-GRT-5 against C+R-CFAR is not "GRT needed". If a control reads "GRT needed" the result is NOT DECIDED, labelled "sweep-attributed". A PASS needs no control (the asymmetry works against GRT).
- **Radar-not-used guard.** If on a fold neither fusion column beats C by 0.05 (lower bound) on VRU near clean, D1 reads NOT DECIDED ("radar not used") there.
- **Seeds.** D1 outcomes must hold on both seeds on fifth, for PASS and for KILL; if the two seeds disagree: NOT DECIDED. On central and ptbreeze there is one seed, disclosed.
- **GT-source companion to D1 (required).** The delta is also computed on OpenBox-origin boxes and on VoxelNeXt-origin boxes separately (det-v1 records the source). If their outcomes differ, D1 is labelled "depends on the GT source" and is NOT DECIDED.
- **D3 is stronger than v4's C2.** v4 compared with the worse single sensor ("min"); D3 uses the better ("max") because "C+R is best" means that. The v4-style "min" reading is reported as a sensitivity. The radar-only reference is the P1 R-GRT head (a frozen-map head, not an end-to-end network); degraded-row forwards of that head are in the radar-only budget.
- **D2 has no composite.** It counts families, each with its caveat (section 5), on the full-degradation rows; the radar-clean variants (5.2) are descriptive and not counted. Zero-shot AP of clean-trained networks has no separate-head pair check (det-v1 section 4.7's check needs two heads on one map); the in-box response (4.4) says whether a degraded-row failure is in the map or the readout, and degraded-row AP is otherwise unvalidated.
- Vehicle near is secondary, same outcome words, no bar (its AP depends on the target: 0.67 to 0.85 across B2 heads). Far cells are reported with the same words. L and C+L+R are not in v5 (C3 stays out; rule 1).
- If D3 repeats C2's failure that is a second metric agreeing; it motivates the training-regime variant (section 8).

### 4.4 Head-independent measure: in-box map response (descriptive, no bar)
For every counted GT box (near and far, by class), per column, clean and per condition:
- **Definitions are PR #29's** (`realworld/grt_vru.py`): footprint grown by 0.25 m; in-box max; background = mean over the FOV cells at the box's range +-0.5 m outside every grown box; heads' input = the grid max-pooled x4 over azimuth (256 x 256); full grid also reported.
- **Sources:** GRT probability (radar-only and as fed to fusion); CFAR points in the footprint; the **occupancy channel of each C+R network** (sigmoid of the stored logit, inverted from the store's `floor((logit+10)/0.1)` quantiser). This is why the occupancy channel stays in the network.
- **Statistics:** median in-box max and the share of boxes with in-box max >= 0.5 (CFAR: >= 1 point; ASSUMED), with paired CIs.
- **Head gap** = that share minus recall at the validation-chosen 0.1-false-positive operating point (det-v1 section 4.3). It is illustrative: it has no threshold and no tie to any outcome. A small AP gap with a large map-level gap suggests the head; the reverse suggests the map.

### 4.5 Auxiliary
Occupancy Chamfer (m, GRT's definition, `cd_min`) and F@0.5 on the 21 rows from the occupancy channel, with mCE as in v4. No bar. A comparison with the Track A columns shows whether the object heads changed the occupancy output.

### 4.6 Scorer additions (new code; Eng)
`eval/strata_score.py` supports the S1 to S4 mean (`paired_mean`), motion demotion and the paired bootstrap. v5 adds: DiD_M (four series under one set of weights, difference of differences per resample); the D2 family count; the D3 row rule; the skill guard and radar-not-used guard; the GT-source split; the nuScenes-style AP; the label-set and config hash check (the v5 scorer refuses a config whose sha256 differs from the registered one and a label set that does not verify); and a loader that reads margin and motion constants from `configs/v4_strata.yaml` with an assert that `configs/v5_detection.yaml` agrees (the motion tests pin that file's sha256, so it is never edited).

## 5. Conditions

Clean and the 21 v3.2 rows (night, rain, snow, smoke, mud x S1 to S4), plus camera-absent and radar-absent rows as a separate table without bars, plus the radar-clean variants of 5.2 (descriptive). Weather is simulated (radar protocol v3.2, `e682a06`, with the rain change of 5.1); caveats as Amendment A section 7. "GRT needed" in smoke or night describes how a fusion network uses a dense versus a sparse radar when the camera fails, not radar robustness; mud S4 is extrapolated. Real-world is an option: section 9.

### 5.1 Rain radar model in v5: sourced terms only (Po-Lin, 2026-11-12)

Po-Lin, 11/12: 「去掉film吧 rain其他兩塊依照來源」 (drop the film; the other two rain terms follow their sources). The v5 rain radar keeps the two terms that have a source and removes the two that do not:

| Term (`configs/degradation.yaml` `radar.rain`) | v3.2 | v5 | Why |
|---|---|---|---|
| Path attenuation, `k` 1.130, `alpha` 0.7125 | [ITU-R P.838-3, 77 GHz] | **kept** | sourced. It is small at these ranges [own]: two-way at 22.4 m, 0.16 / 0.50 / 0.82 / 1.80 dB at 5 / 25 / 50 / 150 mm/h |
| Backscatter clutter, `eta_a` 1.6e-4, `eta_b` 0.65 | [Bertoldo et al. 2018]; Z = 130 R^0.65; \|K\|^2 = 0.93 ASSUMED | **kept** | sourced. Two small assumptions stay and are named: \|K\|^2, and a white Doppler spectrum (optimistic for static occupancy; Sezgin et al. 2023) |
| Radome water film, `cover_two_way_db` 0.5 / 2 / 4 / 8 | ASSUMED, calibrated | **removed** | no source for the rate-to-film mapping; automotive radomes shed rain ([Arage 2006]: a film thick enough to matter needs standing water); the calibration target ([Zang et al. 2019], about 10 dB and 45 % range loss at 150 mm/h) comes from an abstract that does not give the rain rate and already includes backscatter, so adding clutter on top can count backscatter twice (all noted in the yaml comments). The yaml's equivalent film (0.01 to 0.12 mm) is also being corrected to 0.01 to 0.055 mm (pending comment fix, `docs/experiments.md`) |
| Uneven-film phase error, `phase_error_deg` 0 / 5 / 10 / 20 | ASSUMED, no source | **removed** | a size check only (about 21 degrees per 0.1 mm of film variation); it models the film, so it goes with it |

**Said plainly, so a reader can judge it.** This change was made on 2026-11-12, after Track A showed C+R-GRT behind C+R-CFAR in every rain row (fold-mean C+R-GRT minus C+R-CFAR +0.096 to +0.525 m over S1 to S4; Explore A section 1) and after Explore traced GRT's rain loss to clutter combined with the film (radar-only GRT, rain S3: clutter alone +0.29 m, film alone about 0, both +0.65 m). **It favours GRT.** The argument for it is the sources, not the outcome, and it is registered before any v5 score, but it is informed by Track A. It also makes v5 rain milder than the published severe-rain loss the film was calibrated to: if the film term is real, v5 understates rain.

**The v4 rain rows (with the film) stay as the record.** They are Track A's occupancy rows, unchanged, cited as the with-film reference; no new runs for them. A cheap detection reference with the film is Decision 15.

**What it does to the severity spread** ([own], from the audit's clutter-to-noise ratios at 1 m, +20.8 / +20.7 / +19.8 dB at S2 / S3 / S4 with the film, and eta proportional to R^0.65). With the film the clutter was flat over S2 to S4 because the cover loss cancelled the rate; without it the clutter steps up with the rain rate: +4.5 dB S1 to S2, +2.0 S2 to S3, +3.1 S3 to S4 (9.6 dB in all), so about 22.8 / 24.7 / 27.8 dB at S2 / S3 / S4 and about 18.3 at S1. The target echo is no longer attenuated by the film (up to 8 dB before; at most 1.8 dB of path loss now). Rain S1 to S4 stay **four rows**, differing by rain rate only; they are closer to each other and milder than v3.2, but monotone, and the mean over S1 to S4 (the unit of D2) is unchanged in form. Expect GRT's rain loss to shrink; that is a prediction, not a result.

**Mechanics.** `configs/degradation.yaml` is hashed by Track A (`sbev.common.code_hashes()`) and is not edited. `augment/radar_degrade.py` already reads its parameters from the path in `IQ1M_DEGRADATION_CONFIG`, so v5 adds **`configs/degradation_v5.yaml`**, a full copy of `degradation.yaml` with `radar.rain.cover_two_way_db` and `radar.rain.phase_error_deg` set to `[0, 0, 0, 0]` and nothing else changed (plus the Decision 14 keys if adopted). A test asserts that the two files differ only in those keys. The variable is set per v5 radar-cache job, never globally (the v4 tmux sessions inherit shell variables); `code_hashes_v5()` includes `configs/degradation_v5.yaml`, `configs/degradation.yaml` (the camera and LiDAR degraders still read it) and `augment/radar_degrade.py`. v5 rain radar caches (GRT, CFAR-meta, RA, GRT 20 Hz) are rebuilt into `scoreboard_v5` and must **not** be linked from `scoreboard_v4` (the read-only links of 3.1 exclude the `rain_s*` rows). Camera and LiDAR rain are unchanged.

### 5.2 Radar-clean variants (Po-Lin: radar degraded or not, both are worth discussing)

For each weather family (rain, snow, smoke, mud) and severity S1 to S4, a **radar-clean variant**: the camera (and LiDAR where a column reads it) degraded as now, the radar input the clean one. Night already is this by construction (rule 4: night radar = clean), so it is its own radar-clean row. Registered now:
- **Inputs.** The clean GRT, CFAR-meta and RA caches paired with the degraded camera rows, exactly the pairing the night rows use; no radar regeneration, forwards only. C has no radar input, so its rows are identical in both variants and are not re-run.
- **Place in the rules: a descriptive table, no pass or kill.** D2 stays on the full-degradation rows. Reason: the variants multiply cells (16 rows per column-fold) without a new claim; D2 is about what the networks do when the radar really degrades, and the variants answer a different, diagnostic question. Same outcome words and the same bootstrap as 4.2 are used so the two tables read side by side.
- **Reading rule (fixed now, descriptive).** For a family and fold, compare the outcome of delta_full (radar degraded) and delta_RC (radar clean). If they agree, the family's outcome does not depend on the radar degradation; if they differ, it does. The paper may say which, per family; it may not turn the difference into a verdict.
- **Why it matters.** The radar-clean rows are the cleanest test of "C+R is best when the camera fails" (D3's premise), free of the simulated radar terms that are ASSUMED or extrapolated; and they separate what the camera failing does from what the simulated radar degradation does, which Amendment A section 7 could only caveat.
- **D3** keeps its 21 rows. A radar-clean D3 (same rule on the 16 + 4 rows) is reported as a sensitivity.

### 5.3 Snow and mud: a proposal, not a decision (Po-Lin ruled on rain only)

The rule applied to rain is "terms with a source only". Applied consistently:

| Family | Terms with no source | Proposal |
|---|---|---|
| Snow | `cover_two_way_db` 0 / 1 / 3 / 6 (ASSUMED: dry snow negligible, levels 2 to 4 "slush"); `phase_error_deg` 0 / 5 / 10 / 20 (ASSUMED); clutter `eta_a` 3.1e-5 (ASSUMED scaling of rain's by \|K\|^2 ice / water) | Set snow cover and phase to zero like rain (the sources only support a negligible dry-snow cover, so S1 is already 0). **Keep the snow clutter**, with its scaling named as ASSUMED: dropping it leaves only path attenuation, which at 6 dB/km is about 0.3 dB, i.e. nearly clean radar, and the radar-clean variant already covers that case |
| Mud | `phase_error_deg` 5 / 15 / 30 / 60 (ASSUMED); `cover_two_way_db` 2 / 12 / 30 / 60 is sourced (Kang et al. 2025) except S4 (extrapolated) | Set mud phase error to zero; keep the cover (sourced) and label S4 as extrapolated |
| Smoke | cover and phase already 0 | none |

**Recommendation: apply the same rule to snow (cover, phase) and to the mud phase error.** Reason: otherwise v5 removes the ASSUMED terms of the one family where GRT lost and keeps them where GRT wins, and a reader can fairly call that selective. The cost is small (extra cache regeneration, section 12) and the effect is unknown: removing the snow cover could narrow GRT's snow advantage. If Po-Lin prefers the narrow reading (rain only), snow and mud keep v3.2 and the asymmetry above stays disclosed. Either way the keys go into `configs/degradation_v5.yaml` before any v5 radar cache is built. Decision 14.

## 6. Second axis: motion

Moving, stopped, unknown exactly as Amendment A section 3 (`configs/v4_strata.yaml` `motion`: OpenBox tracks at +-1 s, ego pose from `_radar/pose.npz`, moving >= 0.6 m/s with >= 7 samples, stopped <= 0.3 m/s with >= 9, else unknown; **never radar Doppler and never a map or detection of a method under test**). Applied to VRU near, clean, for the fusion pair and the radar-only pair.
- **H_M (Doppler helps movers).** DiD_M = delta(moving) minus delta(stopped) is below 0. Reported with outcome words only: **supported** (upper bound < 0), **contradicted** (lower bound > 0), **unresolved**. **It carries no PASS or KILL and is not a claim.**
- **Eligibility.** Outcome words are given only on a fold where the near-VRU unknown share is <= 0.40 and both cells have >= 40 counted boxes in >= 15 blocks. On the automatic labels that is at most fifth (0.370), and fifth's stopped cell (61 boxes before the counted filter, roughly 30 after) may fail the minimum; **if it does, H_M is descriptive on every fold**. 6.1 may change this.
- **Attribution.** The radar-only occupancy-only CFAR head against the 3-channel head, moving versus stopped, isolates Doppler on radar-only. Fusion cannot isolate it.
- **Selection.** Moving and stopped exist only where OpenBox tracks persist for 7 to 9 or more samples; VoxelNeXt-only people (13 to 21 % of near VRU boxes, by construction those OpenBox missed) are all unknown. Speed noise is [own], not measured.

### 6.1 Motion ground truth: Claude-assisted labels for the unknown boxes (add-on, 2026-11-11, Po-Lin via main; a decision, not adopted)

Amendment A's automatic labels stay the base. Only boxes the automatic rule leaves **unknown** go to a Claude pass; its answers enter v5 only if an audit passes. **Amendment A's strata keep their registered automatic labels**; the new labels are a separate file, `motion-v5`, used by v5 only.
- **Items.** Unknown boxes of the near bucket that are counted in AP. Unknown counts (section 1): VRU 119 / 647 / 562 = 1,328, vehicle 315 / 1,295 / 1,143 = 2,753; **upper bound 4,081 items**. Expected about **2,400** (VRU about 700, vehicle about 1,700): the provisional counted near boxes are 0.52 (VRU) and 0.63 (vehicle) of the report's boxes, and the unknown share is applied to that (ESTIMATE; Eng prints the exact count at the freeze). Far boxes are not labelled. VRU is the priority; vehicles, two thirds of the items, can be cut.
- **What Claude sees.** Camera crops at t-1 s, -0.5, 0, +0.5, +1 s (the box projected through the I/Q-1M calibration at its ego-compensated world position, so a person who walks away shows displaced) plus one BEV plot of the track in the world frame at those times. **Never radar, Doppler, a map or a detection of any method under test**, and no speed number from the automatic track. The prompt carries Amendment A's definitions (moving about 0.6 m/s or faster, stopped about 0.3 m/s or slower, between or unclear: unsure). Answer: moving / stopped / unsure plus one short reason; a box with no usable crop (out of the image, too dark) is unsure by rule.
- **Pipeline.** The det-v1 pipeline reused (`detect/gt_claude.py`, `gt_claude_api.py`, shuffled opaque items, the Message Batches API, a 50-item consistency check against agent answers first, one re-ask for skipped items; det-v1 Amendment 2). Model `claude-opus-5-5`, effort set explicitly (Opus 5.5 defaults to `medium`); no forced `tool_choice` (a 400 on Opus 5.5). The prompt is committed before the first call; its sha256 goes in the manifest.
- **Cost.** Pricing from the claude-api skill, not memory: `claude-opus-5-5` USD 4 / 20 per million input / output tokens, Batches 50 % off (2 / 10). det-v1 realised USD 0.0325 per call of 10 items (USD 22.76 for 701 batches, 3 views per item). A motion item carries 6 images: as a contact sheet about 2k input and 300 output tokens (USD 0.007), as separate images about 5.8k and 400 (USD 0.016). **VRU only (about 700): USD 5 to 11; VRU + vehicle (about 2,400): USD 17 to 37; the upper bound 4,081: USD 29 to 64**, plus 10 % for the consistency check and re-asks. **Cap USD 100** (ASSUMED), inside the USD 200 Batches credit of 11/06 if still open (not checked).
- **Audit.** Yihao labels a stratified sample blind (never sees Claude's answer or the automatic label): **200 items, 100 VRU and 100 vehicle** (all VRU items if fewer). **Gold gate first**, as det-v1 Amendment 1: 10 items labelled by Po-Lin, at least 9 correct or his labels are not used (his first det-v1 attempt scored 6 of 10, which is why the gate stays); every later page carries 5 more gold items and needs 5 of 5, else it is void. **Pass bar (ASSUMED, det-v1's gold bar): agreement with Claude on items both call moving or stopped >= 0.85 with the lower 95 % Wilson bound >= 0.75, per class.** Disagreements and Yihao-unsure items go to Po-Lin. A class that passes contributes Claude's moving / stopped answers to `motion-v5`; unsure stays unknown; a class that fails keeps automatic labels only. If Yihao fails the gate, Po-Lin audits 100 items himself or the class stays automatic.
- **Hours.** Yihao about 2 h (gate and training 0.3 h, 200 items at 20 to 30 s); Po-Lin about 0.5 h (gold items about 15 min, disagreements of about 30 to 40 items 15 to 20 min). ESTIMATES.
- **Order.** Only after Yihao's det-v1 batches 2 to 6 are merged **and** det-v1 is frozen; it must not delay the freeze (nothing here touches the det-v1 label files). Renders and the consistency check are CPU, then one Batches job (up to 24 h), then the audit: about 11/15 to 11/18. **`motion-v5` is frozen (manifest with the sha256 of the items, prompt, answers and audit result) before the first v5 AP is computed**, so Phase 1 scoring starts after it; if it slips past 11/18, scoring waits (or, if Po-Lin prefers, D1 to D3, which use no motion label, are read first and only the motion cells wait). No Claude answer is edited after the freeze.
- **Effect on the reading.** The unknown share behind the 0.40 rule is recomputed on `motion-v5`; the rule and the 0.40 stay as registered. Every motion cell is reported twice: automatic labels only (the Amendment A reading) and automatic + audited Claude (v5 primary if the audit passes).
- **Caveats.** (1) The labels come from camera pixels, the sensor the C and C+R columns use: labelled boxes are camera-visible ones, which can favour camera columns in a C against C+R contrast; GRT against CFAR, which share the camera, is less exposed, and the same coupling is named for det-v1 (Claude and Grounding DINO read the same image). (2) At night and in poor light more answers are unsure, so the labelled subset is biased to good light. (3) A slow walker (0.3 to 0.6 m/s) is the weakest case; those are meant to be unsure, and the audit measures it. (4) These are object speeds, not what radar measures.

## 7. Radar-only controls, all three folds

| Head | Question |
|---|---|
| R-GRT, R-CFAR-5 (3 ch) | Amendment A P1: is CFAR enough on radar alone? |
| R-CFAR-1 | Does the sweep count explain it (equal frames)? |
| R-CFAR occupancy only | How much is power and Doppler? |
| R-GRT-5 (mean) and R-GRT-5 (max) | Does stacking help GRT, does it smear movers? |
| R-RA | Is a dense classical map enough? |

Amendment A recipe, labels and selection; outcome words of 4.2; no bars. Cost about 12 GPU-h (ESTIMATE): 15 new heads at about 0.65, the degraded-row head forwards, and the GRT 20 Hz maps for the head-training rows and test rows (the fifth fusion maps are in Phase 0).

## 8. Training regime

v4 trained on clean frames only and tested zero-shot. CAPRA-era models trained on a degraded mix. Evidence that clean-only training cannot teach a fusion network when to distrust a sensor: C2 (12 / 13 / 9 of 21), the follow-the-failing-sensor analysis, real night (C+R-GRT 0.13 m worse than R-GRT alone; CFAR phi 0.59), MetaBEV (fixes absent sensors, hurts night, smoke, clean), Explore A (cues carry no within-row information).

| Option | What | For | Against |
|---|---|---|---|
| **R0 clean-only** | as v4 | comparable to Track A; no simulator in training; ImageNet-C trains on clean data and tests on corruptions (Hendrycks and Dietterich, ICLR 2019) | cannot learn reliability; D3 may repeat C2 |
| R1 switched-modality | MetaBEV-style, 1/3 camera, radar, both | fixes absent sensors; already a v4 secondary | hurt night, smoke, clean |
| R2 degraded mix | CAPRA-era mix (25 % clean, 10 cells at 7.5 % in `token_adapter_scale.MIX`) | learns reliability | train and test share an ASSUMED simulator; Explore A suggests selectors key on simulator fingerprints |
| **R3 mix, severity held out** | clean 25 %, the other 75 % uniform over 5 families x S1 to S3 (5 % each; night degrades the camera only); S4 and the captures never trained on | tests reliability learning without claiming it from the simulator | needs degraded training caches that do not exist yet |

**Recommendation: R0 primary; R3 registered now as a variant on fifth for C+R-GRT and C+R-CFAR, run in Phase 3.** R3 needs degraded camera, GRT and CFAR-meta caches for the training traces (v4 built them for test rows only: 3.4 GPU-h and 168 GB for the four dev traces at test rows). **That cost is not estimated here; R3 needs its own estimate and OK** before it runs. Reading metric (fixed now): AP VRU near on S4 rows, R3 minus R0, per column, with the paired CI; a gain counts as "reliability learned" only if the real-world night capture shows the same sign once real-world labels exist (section 9); without them R3 is labelled "simulator-only". The v4 principle "a model never sees a degraded frame in training" is waived for R3 only. The non-goal "no training of single-sensor models on degraded data" is untouched (these are fusion models).

## 9. Real-world detection (option)

What it needs:
- **Teacher boxes:** VoxelNeXt already ran on every test row of the primary windows (day 790, dusk 149, night 588 rows; det-qual); no GPU. OpenBox cannot (no camera segments), so the teacher is LiDAR-only; at night Claude labels from a dark image, so fewer answers are `high` (det-v1 frame audit applies).
- **Claude pass:** the frozen det-v1 pipeline through the Batches API; det-v1's rate (USD 30.38 for about 20,000 items) gives a few thousand boxes at about USD 5 to 10.
- **Po-Lin's audit:** the det-v1 audits plus the near non-high VRU queue; det-v1 budgeted about 2 h for the dev folds, so about 2 to 2.5 h here.
- **Forwards:** the v5 fifth checkpoints on the captures, about 0.3 GPU-h per column, inside the `realworld` line's remaining 1.3 GPU-h for three columns.
- **Pre-registration** in its own note before any score (as `v4-realworld.md`).
Recommendation: after Phase 1, for C, C+R-GRT and C+R-CFAR.

## 10. Statistics

- **Paired 10 s block bootstrap**, 2,000 resamples, seed 0, per fold, never pooled across folds; AP recomputed per resample; the same weights for every series in a comparison (det-v1 section 4.8). All three dev folds.
- **What the bars can resolve, stated before any score.** "Good enough" needs the upper bound below 0.05, "GRT needed" the lower bound at or above 0.05. With a paired half-width h, KILL is reachable only if the estimated delta is below 0.05 - h, PASS only if it is at least 0.05 + h. Fifth is expected to have the widest h, so on fifth **PASS or NOT DECIDED are the likely readings unless CFAR is clearly better; a KILL there needs a clear CFAR advantage.** Before any v5 AP, Eng computes h per fold for VRU near clean from the legacy heads' stored boxes (det-v1 step A6, CPU; a proxy, since they are not v5 networks) and writes it beside the pre-registration; a fold with h > 0.05 is labelled "underpowered" and nothing else changes automatically. The observed v5 CI is what decides.
- **Multiplicity.** Three claims (D1 to D3), each needing all three folds and S0 to S3, so no further correction; everything else is descriptive, with the count of cells per outcome shown.
- **Seeds.** Track A seed 1 moved CFAR clean from 0.418 to 0.444 m and GRT from 0.418 to 0.419 m, so seed noise can be near the margin. Seed 1 of C+R-GRT and C+R-CFAR on fifth is part of Phase 1 and uses **the same test rows as seed 0**. Central and ptbreeze: one seed.
- **11/20 reading.** Whatever is available at the progress oral (Phase 1a, seed 0, one fold) is an **unvalidated preview**, not a D1 outcome.
- **Dev-fold findings.** Everything is a dev-fold finding. **Final folds are not opened.** If Po-Lin approves confirmation (Amendment A date 2026-11-20): `det-gt-v1-final` is labelled once by the frozen pipeline (about 1,000 to 2,000 Claude calls, about 1.5 h of his time; det-v1 section 7.4), then C, C+R-GRT and C+R-CFAR on two final folds, 6 runs, about 78 GPU-h (not approved). **The cells to confirm are named after Phase 2 core** (about 11/24), when "the same outcome on all three dev folds" can be evaluated, in a dated line before any final-fold run; at most six.

## 11. Choices copied from a strong paper

| Choice | Copied from | Not copied |
|---|---|---|
| Fusion network, lifting, decoder, recipe | Simple-BEV (Harley et al., ICRA 2023), official code | single fisheye camera, 0.1 m grid, bf16 (Track A) |
| Segmentation, centre, offset heads; uncertainty-weighted multi-task loss | Simple-BEV code, after FIERY (Hu et al., ICCV 2021) and Kendall et al., CVPR 2018 as implemented there | per-class centre channels |
| Centre-peak decoding | FIERY instance-centre decode, CenterNet (Zhou et al., 2019); Eng verifies against the source | offset grouping |
| Match by centre distance, not IoU; AP from a PR curve | nuScenes (Caesar et al., CVPR 2020) | four thresholds as primary (det-v1 fixes one radius per class; the nuScenes mean is a sensitivity) |
| Report by class and by range | nuScenes by class; Waymo Open Dataset by range bucket; View-of-Delft an entire-area and a driving-corridor AP (the last two read from search results, not the papers) | their bucket edges |
| Corruption error, clean-trained models | ImageNet-C (Hendrycks and Dietterich, ICLR 2019) | their corruptions |
| Switched-modality training | MetaBEV (Ge et al., ICCV 2023), already the v4 secondary | |
| Accumulating ego-compensated radar sweeps | Simple-BEV's radar sweeps (3; we use 5, Po-Lin 11/07) | |
| Gold-gated blind labelling, shuffled opaque batches | det-v1 (own) | |
| Block bootstrap, ignore regions, outcome words, motion definitions | own (det-v1, Amendment A); walking speed from Weidmann 1993, second-hand | |

## 12. GPU-h and schedule (ESTIMATES)

**Unit cost.** One fusion column-fold: 25,000 steps at 0.55 to 0.58 steps/s on GPU 3 is 12.0 to 12.6 h, plus forwards (CFAR-1 booked 0.35) and a margin for the heavier heads: **13 GPU-h**. A6000s (GPUs 0 and 1) train 2.2 times slower; GPU 2 ran 0.25 to 0.27 steps/s with foreign load. Plan on GPU 3 (busy with the RA chain until about 18:30 on 11/12), GPU 2 only at >= 0.55 steps/s. Ledger booking is wall time x 1 GPU.

| Phase | When | Content | GPU-h |
|---|---|---|---|
| **0** | 11/12 to 11/15 | VoxelNeXt gap (3) and GRT 20 Hz maps for fifth's fusion frames and the head rows (5), both on GPUs 0 and 1; **rain radar caches rebuilt under 5.1 for the four dev traces (GRT + CFAR + RA, about 0.9: fifth 0.2, central 0.3, ptbreeze 0.4; CPU part not counted)**; Eng PR; power step; det-v1 freeze; `motion-v5` (6.1, CPU + API) | 8.9 |
| **1a** | from about 11/16, fifth | C, C+R-GRT, C+R-CFAR (3 x 13); radar-only heads (12 minus the maps in Phase 0: 10); radar-clean variant forwards of GRT and CFAR (2 x 0.25) | 49.5 |
| **1b** | fifth | C+R-GRT-5, C+R-CFAR-1 (+ radar-clean forwards 2 x 0.25) | 26.5 |
| **1c** | fifth | seed 1 of C+R-GRT, C+R-CFAR (+ radar-clean forwards 2 x 0.25) | 26.5 |
| **Phase 1 total** | before 11/23 | 0 + 1a + 1b + 1c | **111.4, about 111** (was 109; 1a alone with Phase 0: 58.4) |
| **2 core** | 11/21 to 11/30, detached | C, C+R-GRT, C+R-CFAR on central and ptbreeze (6 x 13) + radar-clean forwards (4 x 0.25) | 79 |
| 2 controls | by the control rule | GRT-5 and CFAR-1 on folds where D1 is not "GRT needed" (up to 4 x 13) plus their GRT-5 maps (about 8) + radar-clean forwards (4 x 0.25) | up to 61 |
| 2 option | after the RA result | C+R-RA fifth (+ 0.25) | 13.3 |
| **3** (after 11/30, conditional) | | R3 variant fifth (26 + degraded caches, not estimated); RA on 2 folds (26); C+R-CFAR-0 (13); real-world forwards (about 1); final folds (6 x 13 = 78) | up to ~145 + R3 caches |

- **Core.** Fusion training for C, GRT, CFAR on three folds is **117 GPU-h** (39 + 78); with Phase 0 prerequisites and radar-only heads about 137 (the 11/12 changes add about 2.4 in Phase 1 and 2 in Phase 2, forwards and one rain cache rebuild; unit cost 13 does not include the radar-clean forwards). Through Phase 2 with every control, seed and option about 265; Phase 3 adds up to about 145 more (without R3 caches). A leaner D1-only scope (GRT and CFAR on three folds) is 78 GPU-h plus Phase 0 and the radar-only heads.
- **Not in the request:** a recipe repair (up to 39), R3 caches, final folds. Rule 7: each needs Po-Lin's OK when its time comes.
- **Wall clock.** Phase 1's seven fusion runs are about 91 h of GPU 3: a 11/16 start ends about 11/19 to 11/20 if nothing fails; the recipe gate (C's validation forward) is read about 12 h after the start. Phase 2 core is 79 h: 11/21 to 11/24; with controls to about 11/28, so the 11/27 pre-read gets Phase 1 and part of Phase 2.
- **No headroom elsewhere:** Track A 176.1 of 178, amend about 63 of 65, explore stop 4.5, realworld 0.71 of 2. v5 needs its own ledger line `v5`. Runs are detached in tmux with logs (rule 9).
- **Cost of the 11/12 changes (ESTIMATE).** Rain cache rebuild: v4 booked 3.4 GPU-h and 168 GB for the radar caches of all four weather families on the four dev traces, so one family is about 0.9 GPU-h and about 42 GB (GRT forwards; CFAR, RA and the degradation are CPU), per fold about 0.2 (fifth, 27 % of test rows), 0.3 (central, 31 %), 0.4 (ptbreeze, 43 %). The GRT 20 Hz rain maps for GRT-5 are new in either model and already in Phase 0's 5. Radar-clean variants are forwards only: v4 booked 0.35 GPU-h for 23 rows per column-fold, so 16 rows are about 0.25 per radar column-fold (C excluded): 6 columns on fifth in Phase 1 (1.5), 4 on central and ptbreeze in Phase 2 core (1.0), up to 4 control columns (1.0). Snow and mud rebuilds under Decision 14 add about 0.9 each (snow) and 0.9 (mud phase), per fold in the same proportions: Phase 1 becomes about 112.3 and 113.2. Total change: Phase 1 +2.4 (109 to 111.4); everything through Phase 2 about +5 (260 to 265).
- **Phase 0 checklist.** Eng PR (new files only, 3.1); `configs/degradation_v5.yaml` and its diff test, then the rain cache rebuild (5.1); VoxelNeXt gap and GRT 20 Hz maps (GPUs 0 and 1); power step (Eng, CPU); acceptance test of GRT-5 (3.3); the gate procedure (3.1); `motion-v5` (6.1); det-v1 freeze (Eng, Po-Lin, Yihao).

## 13. Out of scope

Segmentation and depth tasks (revisit after 11/30); Explore options B to E (B classical-to-GRT normaliser, C dual-radar gated fusion, D anchored residual, E CFAR-to-GRT distillation; estimates only, no v5 column); C3 and Track B; size, yaw and height AP; the Oshkosh deliverable (all runs are `nc_derived`); Tartan and AOP data (rule 10); any final-fold read before approval.

## 14. Decisions for Po-Lin

| # | Decision | Recommendation |
|---|---|---|
| 1 | Adopt v5 as the primary protocol beside v4 (detection AP primary; Chamfer and F@0.5 auxiliary)? Changes the CLAUDE.md "Task / metric" line and `docs/plan.md` (main edits, syncs Notion) | **Yes, after the det-v1 freeze passes its audits**; provisional until then |
| 2 | Primary cell VRU near, clean; vehicle near secondary | **Yes** |
| 3 | Bars: PASS = GRT needed (>= 0.05 AP) on all folds; KILL = good enough on all folds and not overturned by the equal-frame controls; else "not resolved"; D2 by family count; D3 with the better single sensor | **Yes** |
| 4 | End-to-end object heads in the fusion network plus the radar-only heads | **Yes** |
| 5 | Keep the occupancy channel in the network (multi-task); learned loss weights are a named confound | **Yes** (auxiliary Chamfer and the in-box measure come from the same model) |
| 6 | GRT-5 definition (logit mean, 5 frames at 20 Hz) and the control rule | **Yes** |
| 7 | Training regime: R0 primary, R3 registered for Phase 3 (needs its own cache estimate and OK) | **Yes** |
| 8 | GPU: approve Phase 0 to 1c, about **111 GPU-h** (109 before the 11/12 changes), on a new `v5` line now; Phase 2 decided at 11/20 with fifth in hand; a recipe repair (up to 39) comes back to you | **Yes**; if cuts are needed drop 1c (the seed rule is then dropped and disclosed) before 1b |
| 9 | Motion axis: Amendment A definitions; H_M is outcome-words only, never a claim | **Keep** |
| 10 | Real-world detection labels (Claude pass about USD 5 to 10, your audit about 2 to 2.5 h) | **After Phase 1** |
| 11 | Final-fold confirmation (about 78 GPU-h plus labels and 1.5 h of your time), due 11/20 | **Decide at 11/20 with fifth's preview in hand**; cells are named after Phase 2 core |
| 12 | C+R-RA as a detection column | **Fifth first**, after Amendment A's RA occupancy result |
| 13 | **Claude-assisted motion labels for the unknown boxes (6.1)**: Claude API about USD 5 to 11 (VRU) or 17 to 37 (VRU + vehicle), cap USD 100; Yihao about 2 h; you about 0.5 h; frozen before the first v5 AP | **Yes for VRU, vehicles optional**, starting after the freeze; skipping costs only H_M eligibility on central and ptbreeze |
| 14 | **Snow and mud under the sourced-terms-only rule (5.3):** set the snow cover and phase and the mud phase error to zero in `degradation_v5.yaml`? (+0.9 GPU-h per family rebuilt) | **Yes**, for consistency: otherwise only the family GRT lost in loses its ASSUMED terms |
| 15 | **With-film rain detection reference:** forward the v5 networks on the existing v4 rain caches (with film) as an extra descriptive row, about 0.25 GPU-h per column-fold (about 1.5 in Phase 1)? | **Yes** if you want a reader to see the effect of the 11/12 change on detection, not only on Chamfer; no new cache build |

## 15. Risks (what could mislead)

- A failed recipe: the gate and the skill guard cover it; a repair costs up to 39 GPU-h.
- Labels move at the freeze or fail an audit; training does not need the labels (VoxelNeXt targets), scoring does.
- Fifth is thin: on fifth PASS or NOT DECIDED is the likely reading (section 10).
- Small VRU targets may need more than 25,000 steps; not tuned except by the listed repair.
- Doppler cannot be isolated in fusion.
- All weather is simulated; mud S4 is extrapolated; snow and (unless Decision 14) mud keep ASSUMED terms; night radar is clean by construction. The rain change of 5.1 favours GRT and was made after Track A: weigh rain accordingly, and read the radar-clean variants (5.2) beside it.
- The coupling between the VoxelNeXt target and the GT is unmeasured for end-to-end networks; the GT-source split is the check.

## 16. Review record

Two fresh-context reviews on 2026-11-11 (`egm-design`, `egm-implementation-readiness`), 12 findings each, 7 blocking. **Changed in response:**
- D3 now uses the better single sensor (the draft kept v4's `min` with the sign wrong for AP) and an unresolved state; D2 counts families instead of averaging them; H_M lost its undefined "bar" and is outcome-words only.
- The resolution gap is stated instead of a 0.15 "underpowered" line: which outcomes each fold can reach is written down before any score.
- The equal-frame controls are wired into D1: a KILL cannot stand if CFAR-1 or GRT-5 overturns it; the control trigger (a CI on fifth) is replaced by "folds where D1 is not GRT needed".
- Seeds are symmetric (both seeds for PASS and KILL) and 1c is in the request; the margin is marked ASSUMED again; the "saturated vehicle" claim is dropped; "not resolved" replaces "no detection advantage demonstrated".
- GRT-5's transform, warp route, divisor and acceptance test are specified; the recipe gate reads all fifth columns with a closed list of repairs and a "radar not used" outcome.
- Added: an AP split by GT source, the learned loss weights as a named confound, the scorer-enforced label and config hash with recompute-supersedes, fixed in-box definitions, the R3 mix corrected to the code (the draft's 45 % was wrong) with its missing cache cost stated.
- Implementation: "unmodified heads" replaced by new files and an interface contract (outputs, targets, loss weights, decode, frame mapping, validation rows); hashing, `V5_ROOT`, the `fusion/` glob and `COLUMNS` coexistence rules; the scorer's missing pieces listed (4.6).
- GPU arithmetic recomputed (unit cost 13, Phase 0 separated, totals 109 / 117 / 137 / 260).
- Softened: "removes the seam"; the 11/20 reading is an unvalidated preview; confirmation cells are named after Phase 2.
- Not adopted: none of the 24 was rejected. The motion add-on (6.1, Decision 13) came from main after the reviews and has not been reviewed by a fresh context.

**Revision 2026-11-12 (Po-Lin via main; docs only, no fresh-context review).** Rain radar model reduced to its two sourced terms (5.1); radar-clean variants registered as a descriptive table (5.2); snow and mud consistency proposed (5.3, Decision 14); optional with-film detection reference (Decision 15); costs recomputed (Phase 1 111.4, through Phase 2 about 265); `configs/degradation_v5.yaml` mechanism specified.
