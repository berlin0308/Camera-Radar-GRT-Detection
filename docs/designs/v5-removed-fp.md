# v5 analysis: VRU detections on removed boxes (pre-registration, 2026-11-15)

Status: **pre-registered, docs only.** Committed before C+R-CFAR seed 0's forwards on fifth have written any detection (its training was at step 16,100 of 25,000 at 11:15 Taipei on 2026-11-15).
- **Requested by** Po-Lin, via main, 2026-11-15.
- **Place in v5.** Category 4 ("everything else") of the reporting order in `docs/designs/v5-detection-first.md` §17.1. It changes nothing else:
  - not the regime contrast (§17.2), the clean estimate (§17.3) or D1 to D3 (§4.3, §17.4);
  - not any run, constant, GPU figure or `configs/v5_detection.yaml` (sha256 `ceca7e99…`);
  - not the det-v1 labels or `configs/det_protocol.yaml`.
- **Inputs.**
  - The detections that Phase 1, v5 extra (v5x) and Phase 2 produce anyway: `det.npz` before NMS, test rows and `val_clean`.
  - The frozen `det-gt-v1-dev` labels (MANIFEST sha256 `8c3c3f45…`).
  - No new labels, no GPU, no new forward. Development folds only; the final folds are never opened.
- **Code.** A scorer comes later in its own PR (section 7). No file is edited by this commit except this one and the dated line in v5 §17.1.

## 1. Question

How often does each method put a VRU detection on a box that det-v1 removed? det-v1 removes boxes whose final label is `depiction`, `reflection` or `other` (`docs/designs/detection-protocol.md` §2.3), and already scores a detection there as a false positive.
- The question is whether fusion with radar puts fewer VRU detections on such places than the camera alone, or than the radar-only head of the same front end.
- AP already counts these detections, but they are mixed with every other false positive, and S2 (removed boxes as ignore) changes the operating point as well. This analysis isolates them.

## 2. Population

- **Removed boxes.** Every `det-gt-v1-dev` record whose final label is `depiction`, `reflection` or `other` and whose source group is `vru`. That covers OpenBox teacher boxes and VoxelNeXt candidates, as `detect.gt_build.REMOVED` and the record's `group`. The box must also lie on a scored test row of the fold and inside det-v1's evaluation region (`eval.det_score.in_region`, the test a GT box gets).
  - **Scored test rows**: `sbev.data.test_rows`, minus the validation rows of any fold (`sbev.gate_v5.val_rows_v5`). These are the frames v5's AP is scored on.
  - A box seen on several frames counts once per frame, as GT boxes do. The block bootstrap (section 4) handles the repetition.
- **Removed boxes in the vehicle group** (car or truck boxes labelled `reflection` or `other`) are reported beside the primary, **descriptive only**.
  - A VRU detection hits one of them if its centre is within the hit radius of the box **footprint**, as det-v1 measures vehicle distance.
- **Cells.** Per fold, per seed, per column, per row:
  - **category**: `depiction`, `reflection`, `other`, and all three pooled;
  - **bucket**: near [0, 10) m or far [10, 22.37) m, by the box's centre range (det-v1 §4.4).
- **The primary cell** of a fold is: all three categories pooled, near, clean row.

## 3. Measure

### 3.1 Detections and operating point

- **Detections.** The column's VRU detections after NMS. The NMS radius is the one `sbev.gate_v5.choose_nms` chose on the column's validation rows, as for its AP.
- **Operating point.** The det-v1 §4.3 threshold at 0.1 VRU false positives per frame:
  - The threshold is chosen per column, per seed and per bucket (near threshold for near cells, far threshold for far cells).
  - It is chosen on the fold's v5 validation rows (`sbev.gate_v5.val_rows_v5`, `val_truth`, scoring S0), with `eval.det_score.threshold_at_fppf`.
  - **It is never chosen on test rows.** The same threshold serves every test row of that column. Validation is clean only, so on degraded rows the threshold is the clean one; that is det-v1's rule, disclosed.
  - The test VRU false positives per frame at that threshold are reported. Outside [0.05, 0.2], the cell is marked "not transferable" (det-v1 §4.3), and its outcome word, if any, is reported but marked so.
  - If 0.1 is never reached on validation, the column's cells read "n/a".
- **Columns without validation detections.**
  - Every v5 column forwarded so far has a `val_clean` forward, checked on 2026-11-15 under `$V5_ROOT/det/<column>/val_clean`: C, C+R-GRT, C+R-GRT-5, C+R-CFAR-1 and the radar-only heads R-GRT, R-GRT-5 (mean and max), R-CFAR-5, R-CFAR-1, R-CFAR-occ and R-RA.
  - C+R-CFAR's and Phase 2's forwards write one (`sbev/forward_v5.py`), as do the v5x forwards (`sbev/forward_v5x.py`, `sbev/forward_v5xl.py`, used for their NMS radius).
  - A column with no validation detections on a fold is **not scored on that fold**. It is listed as "no validation forward". There is no fallback to test rows, to another column's threshold, or to another fold.

### 3.2 Hit rate on removed boxes

- A removed box on a frame is **hit** if at least one of the column's VRU detections on that frame, at or above the threshold, has its centre within **1.0 m** of the box centre (det-v1 §4.1, strict `<`). **2.0 m is the sensitivity** (`sensitivity_radius_m.vru`).
- A detection may hit more than one removed box. There is no one-to-one assignment, and real GT boxes do not absorb it: the question is whether a detection sits there, not how AP books it.
- **Hit rate** = removed boxes hit / removed boxes, in the cell.

### 3.3 Baseline: hit rate on empty locations

**Rationale.** At a fixed false-positive rate a method can still look better on removed boxes only because its detections sit elsewhere. The baseline is the rate at which the same detections land on empty ground at the same ranges in the same frames.

- **Empty points.** For each removed box on a frame, **K = 5** points are drawn on that frame:
  - **range**: uniform in the box's range ± 0.5 m, clipped to the box's bucket, so the empty points follow the removed boxes' range distribution cell by cell;
  - **azimuth**: uniform over det-v1's region azimuths (−55.9° to 56.3°).
- **Acceptance.** A draw is accepted if both hold:
  - it lies inside `eval.det_score.in_region`;
  - it is at least **3.0 m** from the footprint of **every record** of `det-gt-v1-dev` on that row: any source, any final label, unresolved included, so labelled boxes and candidate boxes both count.
  - Why 3.0 m: it meets "at least 2 m", and it keeps a 2.0 m hit circle at least 1 m from every box, so the sensitivity radius does not reach a labelled object.
  - Up to 200 draws are tried per point. A removed box that gets fewer than K points keeps the ones it got, and the number of such boxes is reported.
- **Seed.** `numpy.random.default_rng([20261115, fold_index])`, with fold_index 0, 1, 2 for fifth, central, ptbreeze.
  - The points are drawn once per fold, in row order, before any detection is read.
  - The same points serve every column, seed and row of that fold. They depend only on the labels.
- **Empty hit rate** = empty points with a VRU detection at or above the threshold within the hit radius, divided by all empty points in the cell (same radius as the removed-box rate it is paired with).
- **Reported quantity: the excess** = removed hit rate − empty hit rate, per cell.
  - Higher means the method fires on removed boxes more than on empty ground nearby.
  - Both rates and the counts are always shown beside it.

## 4. Comparisons and statistics

### 4.1 Pairs

The comparisons are on the excess, `d(F, ref) = excess(ref) − excess(F)`, so a **positive d means F puts fewer VRU detections on removed boxes than ref, beyond the baseline**. Each fusion column F has two comparisons: F against C, and F against R_F. R_F is the radar-only head of the same front end, as in §17.1 and §17.2:

| F | R_F |
|---|---|
| C+R-GRT | R-GRT head |
| C+R-GRT-5 | R-GRT-5 head (logit mean) |
| C+R-CFAR | R-CFAR-5 head |
| C+R-CFAR-1 | R-CFAR-1 head |
| C+R-tok (v5x) | none in v5. Compared with C only, labelled "against C only" |
| C+L, C+L+R (v5x) | **reference only** under rule 1 (CLAUDE.md): their LiDAR is clean on the clean row. C+L+R − C+L is shown as a number on every row, with no word |

Beside them, descriptive, with no word: C+R-GRT − C+R-CFAR on the excess (which front end is ahead, §17.1 row 1).

### 4.2 Statistics

- **Interval.** The paired 10 s block bootstrap of v5 §10:
  - 2,000 resamples, seed 0, per fold, never pooled across folds;
  - the same block weights for every series in a comparison (`eval.v5_score.Fold`'s blocks).
  - Per resample, each rate is a ratio of weighted sums (hits / boxes, and hits / points). The excess and d are recomputed from those; the interval is the 2.5 to 97.5 percentile.
- **Each fold and each seed separately.** Seeds are never averaged; folds are never pooled.

### 4.3 Outcome words

Outcome words follow v5 §4.2 and the D3 "worse" rule of §4.3, applied to d:

| Word | When |
|---|---|
| **"fewer on removed boxes"** | lower bound ≥ margin |
| **"no reduction of margin size"** | upper bound < margin (§4.2's "good enough": F does not reduce the excess by the margin) |
| **"more on removed boxes"** | upper bound < −margin (D3's "worse") |
| **"unresolved"** | otherwise |

- **Margin.** "More on removed boxes" can hold together with "no reduction of margin size"; then both words are shown.
- **Agreement.** A word is stated only if it holds at both hit radii, 1.0 m and 2.0 m. This replaces §4.2's S0 to S3 agreement: S2 changes exactly how removed boxes are scored, so S0 to S3 do not apply to a quantity defined on them, and the threshold is S0's.
- **Rows that get words.** Words are attached only on the **clean** row. Every other row (night, the weather families, the radar-clean variants, camera-absent and radar-absent) shows d with its interval and no word, grouped by §17.2's regimes and never pooled across rows.
- "The interval includes 0" is never "equal".

### 4.4 Margin and minimum count

- **Margin: 0.10 in hit-rate units, ASSUMED.**
  - Reasoning: a change of one removed box in ten is the smallest that would matter for a planner. Below it, the per-cell sampling error at the expected counts dominates: binomial ± 0.06 at n = 60, p = 0.3, before block clustering widens it.
  - **Sensitivities: 0.05 and 0.20**, reported beside the primary, with no new claim.
- **Minimum count: the registered v5 / v4 cell minimum**, `configs/v4_strata.yaml` `cell`: at least **40** removed boxes in the cell (box-frames) held in at least **15** distinct 10 s blocks. No new constant.
  - Below it, the cell is **descriptive only**: numbers and interval, no word.
  - The scorer applies the minimum to its own count, after the region test.

## 5. What the counts allow, stated now

**Source of the counts.** Before this was written, the frozen labels alone were counted on the scored test rows: no detection and no score was read, and the region test was not applied. Fifth has 2,727 rows, central 3,099 and ptbreeze 4,317. VRU-group removed boxes:

| Fold | near: other / depiction / reflection = pooled | far: other / depiction / reflection = pooled | vehicle-group removed boxes (descriptive) |
|---|---|---|---|
| fifth | 22 / 2 / 0 = **24** | 15 / 0 / 0 = 15 | 25 |
| central | 213 / 51 / 60 = **324** | 40 / 16 / 2 = 58 | 84 |
| ptbreeze | 57 / 22 / 1 = **80** | 35 / 6 / 0 = 41 | 20 |

- **On fifth no cell reaches 40 boxes, so every fifth result is descriptive, whether its output exists yet or not.**
  - This includes C+R-CFAR seed 0, C+R-tok, C+L, C+L+R and any seed-1 run.
  - Fifth's numbers are reported with intervals, and no outcome word can be stated there.
- Outcome words are possible only on **central and ptbreeze**, therefore only for Phase 2 columns:
  - central: near pooled, near `other`, near `depiction`, near `reflection`, far pooled;
  - ptbreeze: near pooled, near `other`, far pooled.
  - In each case the block count still has to reach 15.
- **Rows.** The same removed boxes are on every row of a fold (the labels do not change with the degradation), so the counts hold for every row.

## 6. Honest scope

### 6.1 Confirmatory

"Confirmatory" means the detections did not exist when this was committed:
- C+R-CFAR seed 0 on fifth;
- the v5x columns C+R-tok, C+L and C+L+R;
- any seed-1 run;
- every Phase 2 column on central and ptbreeze.

Even so, by section 5, the fifth members of this list are descriptive by count. The comparisons F − R_F on central and ptbreeze are confirmatory because F is, although R_F's detections already exist (6.2).

All of it is development-fold work, and v5 §17.5 applies: reported as exploratory in the sense of that section, with the registered meaning of the words kept.

### 6.2 Post-hoc, labelled exploratory

These columns were produced, and on fifth scored, before this commit:
- **On fifth, seed 0:** C, C+R-GRT, C+R-GRT-5 and C+R-CFAR-1.
  - The interim tables (`docs/results/v5-interim-fifth-s0.md`, PR #56) show the AP of C, C+R-GRT, C+R-GRT-5 and the radar-only heads under S0 to S3. S0 counts removed boxes as false positives and S2 ignores them, so the S0 − S2 difference already showed part of this quantity for those columns.
  - C+R-CFAR-1 was scored in Explore PR #61 (6.3).
- **The radar-only heads** R-GRT, R-CFAR-5, R-CFAR-1, R-CFAR-occ and R-RA, which exist on **all three folds**, and R-GRT-5 (mean and max) on fifth.

Each one's own excess is labelled exploratory on every fold.

### 6.3 Earlier looks at removed boxes, disclosed

- **Explore PR #61** (`docs/explore/standing-vru.md` §2.3; the brief called it §3) scored 12 VRU-group `other` objects within 10 m on fifth:
  - the columns: C, C+R-GRT, C+R-GRT-5, C+R-CFAR-1, the R-GRT and R-CFAR-5 heads, and the Explore R-tok head;
  - the measure: the share above the 0.1 FP/frame threshold. C had 0 %, C+R-GRT 17 %, the radar heads 8 %;
  - that is close to this analysis's hit rate on fifth's near `other` cell.
- **Explore `docs/explore/model-next.md`** found that about 12 % of the Explore R-tok head's VRU false positives sit on unresolved, `other`, `reflection`, `depiction` or `unclear` candidates.
- **Explore `docs/explore/radar-reflection-check-report.md`** measured radar signals (Doppler, amplitude, GRT occupancy) at labelled reflections and depictions on all four development traces. It used no detector output.
- The det-v1 label audit (A5) checked the removals themselves (the "accepted removals" stratum), not any method.

### 6.4 Limits

- **The final folds are never touched.**
- Empty points avoid every labelled and candidate box, but not objects that neither OpenBox nor VoxelNeXt found (det-v1 §3.6: GT recall below 1). A method that finds unlabelled real objects raises its own empty hit rate, and so lowers its excess. The frame audit's GT-recall figure is quoted beside the table.
- The camera found every removed box (they are OpenBox or VoxelNeXt boxes that Claude or Po-Lin looked at in the fisheye image). So this population is camera-visible by construction, and says nothing about phantoms the camera never showed.

## 7. Code and run (later, own PR)

- **Scorer.** A new file `eval/v5_removed_fp.py`. It reads the detections and validation thresholds through `eval.v5_score` and `sbev.gate_v5`, the labels through `eval.v5_score.label_set` (the set must verify), and the region and matching constants from `configs/det_protocol.yaml`.
  - Tests: the empty-point sampler is deterministic and keeps the 3.0 m clearance; a synthetic frame gives known hit rates; a column without validation detections is refused, never filled in.
  - It changes no hash-pinned file: not the Track A `sbev.common.code_hashes()` set, not V5_FILES / V4_DEPENDENCIES, not the v5x files.
- **Run.** CPU on server5 (`docs/second-workspace.md`; nice 19, at most 8 threads, at most 8 GB), once a column's test and validation detections exist.
  - Output: `$V5_ROOT/results/removed_fp/<fold>_s<seed>.{json,md}`.
  - It records the label MANIFEST sha256, the v5 config sha256, this file's git hash and the time the run read each column's `det.npz`.
- **Order.** The scorer is written and tested before it reads any detection. Its first run on a confirmatory column happens after that column's forwards finish.

## 8. Not decided here

- Any use in the paper's claims beyond §17.1 category 4.
- Rows other than clean carrying outcome words.
- A one-to-one assignment variant.
- A score-free (AUC) version of the question.
- Vehicle detections on removed vehicle-group boxes.
