# Protocol v4, Amendment A: strata, controls and the "good enough" rule

Status: **pre-registration, approved by Po-Lin 2026-11-10 ("Approve amend", via main); committed before any strata number exists.** Branch `docs/v4-amend-strata`. Source: Research report to main, 2026-11-10 (reframe assessment), and the Notion pages "Paper positioning options (2026-11-08)" and "Rain at 77 GHz: real evidence vs our simulator". Constants: `configs/v4_strata.yaml`, sha256 `7757c24562db5dcb34b06b5d051fb835b31823be1d0128b7f5df5a15ef5700ff` at this commit. Protocol v4 itself (`docs/experiments.md`) is unchanged.

## 0. State of knowledge when this was written

Seen: Track A on the three development folds (C1 clean, C1 degraded and C2 are KILL; `docs/v4-trackA-results.md`), the MetaBEV secondary on fifth and central, Explore "sensor selection without training" and "radar representation", and the provisional Table 5 (R-head VRU AP in [0, 10) m, clean, with intervals; counted near VRU boxes: fifth 167, central 569, ptbreeze 688; near vehicles 456 / 2,276 / 2,157; det-v1 labels still provisional: Yihao's batches 2-6 are not merged and Po-Lin's queue is open). Used only to size the cells in section 3.

**Not seen:** any AP per stratum; any R-CFAR box head; any motion label; any C+R-RA or CFAR 1-sweep score; any no-sensor prior row on v4 frames; any per-frame "follow" statistic. Order of work (nothing later runs before the earlier step is on `master`): (1) this amendment merged; (2) motion labels generated and their speed distribution and unknown share reported, no AP; (3) controls and heads trained; (4) strata scored.

## 1. What does not change

C1 and C2 keep their pre-registered bars and their KILL verdicts, reported as such. Nothing here is a new claim with a pass bar. The strata answer a different question: **for which case is CFAR good enough without GRT, and for which is GRT needed?** Dev folds only (fifth, central, ptbreeze); `bike/edgewood` and `outdoor/shadyside.west` stay unopened (section 9). Rules 1, 4, 7, 10 and 14 apply (rule 14: any VoxelNeXt run is on GPUs 0-1).

## 2. Systems compared

| pair | GRT side | CFAR side | role |
|---|---|---|---|
| **P1** (primary) | R-GRT box head on frozen GRT occ2d-small's pre-threshold map | R-CFAR box head on the CFAR map: 5 ego-compensated sweeps (as C+R-CFAR), channels occupancy + power + Doppler | radar only: "is CFAR enough?" |
| **P2** (secondary) | box head on the C+R-GRT Simple-BEV output (stored logits) | box head on the C+R-CFAR output | camera + radar; **only if the in-sample check (section 6) passes** |

Heads: det-v1 Amendment 3 exactly (same architecture and recipe for every method; trained on clean maps with the frozen det-v1 labels of the two other development locations; selection on the fold's labelled validation shard rows; never on a label of the scored trace; zero-shot on degraded rows; operating threshold from clean validation per det-v1 section 4.3). Seed 0. The CFAR head gets three channels, which is more than the GRT head's one: this is generous to CFAR on purpose, so a "GRT needed" outcome is not an artifact of throwing CFAR's power and Doppler away. Sensitivities: CFAR with 1 sweep (matched to GRT's single frame) and CFAR occupancy only. Labels: the frozen det-v1 set; if it changes after strata scoring, outcomes are recomputed and the change is noted here.

## 3. Strata

Axes (all fixed in `configs/v4_strata.yaml`):

- **Class:** VRU, vehicle (det-v1 final states; occluded pedestrians with e < 0.5 m and people in vehicles are ignore regions, as in det-v1).
- **Distance:** near [0, 10) m, far [10, 22.37) m, half-open, by GT centre range (det-v1).
- **Motion:** moving, stopped, unknown, from OpenBox teacher boxes of the same group at the stride-4 rows t-5 ... t+5 (+-1.0 s at 5 Hz) with ego pose from `_radar/pose.npz` (planar x, y, yaw; radar frame = LiDAR frame ASSUMED, as for C+R-CFAR). Boxes are chained row to row by nearest neighbour inside a gate (VRU 0.8 m, vehicle 3.0 m after ego compensation; ASSUMED). Speed = slope of the least-squares line through the world-frame centres. **Moving:** speed >= 0.6 m/s with >= 7 samples. **Stopped:** speed <= 0.3 m/s with >= 9 samples. Everything else is **unknown**: a speed in between, a short or broken track, and every box whose source is VoxelNeXt (VoxelNeXt ran on label rows only for central and ptbreeze, and its candidates are by construction boxes OpenBox lacks). **Never radar Doppler and never any map or detection of a method under test**: a motion label from the sensor being scored would be circular.
- **Condition:** clean; night, rain, snow, smoke, mud, each the mean over S1-S4 of the per-severity quantity (the same resampled blocks for all four severities). Night radar = clean by construction (rule 4), so P1 has no night cell; night exists only in P2.

**Why 0.6 / 0.3 m/s, and what is not grounded.** Free walking is 1.34 m/s with SD 0.26 (Weidmann 1993, ETH IVT-Berichte 90; read second-hand through search results; shopping walkers 1.04 m/s), so 0.6 is below almost all walking. The noise of the speed estimate is [own]: sigma_v = sigma_p / sqrt(sum (t - tbar)^2) for samples 0.2 s apart and independent errors, with sigma_p 0.2-0.35 m (self-calibration alone is about 0.35 m at 20 m, det-v1 design). That gives sigma_v 0.19-0.33 m/s at 7 samples and 0.13-0.23 m/s at 9, so 0.6 is about 2-3 sigma above zero and 0.3 about 1.3-2.3 sigma. These are not measured and not tuned; a 0.5 m/s cut with a 0.4 s baseline would sit below the noise (sigma_v about 0.7-1.2 m/s), which is why the window is +-1 s. The speed distribution and the unknown share per fold are reported before any AP stratum; the VoxelNeXt-source share of near VRU boxes (all unknown, and by construction the people OpenBox missed) is reported with it, since moving and stopped cells exclude them; if the VRU-near unknown share exceeds 40 % (ASSUMED) on a fold, Table B is descriptive on that fold.

**Minimum cell.** A cell is scored on a fold only with >= 40 counted GT boxes in >= 15 distinct 10 s blocks (both ASSUMED, sized from the provisional counts above); otherwise it reads "n too small" with no interval. Frames at 5 Hz are correlated: the independent unit is the 10 s block (219 blocks on fifth), not the box.

**Tables (pre-registered):**

| table | rows | columns | frames |
|---|---|---|---|
| **A** class x distance | VRU, vehicle x near, far (4 cells) | P1, P2; AP of each side and the difference | clean |
| **B** VRU-near x motion | moving, stopped, unknown (3 cells; unknown is shown, not interpreted) | P1, P2 | clean |
| **C** class x condition | VRU, vehicle x night (P2 only), rain, snow, smoke, mud, near bucket | P1, P2 | S1-S4 pooled |
| **Grid** class x distance x motion x condition | the full product | AP and interval | **descriptive and underpowered; no outcome words** |

## 4. The "good enough" rule

For a cell on a fold, delta = AP(GRT) - AP(CFAR), with the 95 % paired 10 s block-bootstrap CI (2,000 resamples, det-v1 section 4.8; the same weights on both series). The margin is **0.05 AP** (ASSUMED; the size by which the choice of the head's training target moved the CAPRA - R gap in B2, 0.046 for VRU and 0.052 for vehicles, on provisional labels, so smaller differences are inside the target's own uncertainty). Outcomes:

- **good enough:** the upper bound of delta < 0.05, so CFAR is within the margin or better;
- **GRT needed:** the lower bound of delta >= 0.05;
- **unresolved:** otherwise, and any cell whose outcome differs between det-v1's scorings S0-S3 (an outcome is stated only if it holds under all four).

"The CI includes 0" is never read as "equal". A statement across folds ("CFAR is good enough for vehicles near") needs the same outcome on all three folds; otherwise it reads "fold-dependent". Folds are never pooled to gain power. **Multiplicity:** Tables A-C hold about 100 fold-level outcomes, so single-fold cells are descriptive; a cross-fold statement needs the same outcome on all three folds, and each table reports the count of cells per outcome so chance hits are visible. Margins 0.025 and 0.10 are reported beside 0.05 and change no wording. **Expected power:** a single near-VRU AP has an interval of about +-0.13 on fifth and +-0.07 on central and ptbreeze (provisional R head); a paired difference can be narrower, but fine strata on fifth will mostly read "unresolved", and that is a valid result.

## 5. Added controls

| control | what | cost (ESTIMATE; ~11 GPU-h per Simple-BEV run is measured speed) | outcome statement |
|---|---|---|---|
| **C+R-RA**, 3 folds | radar channel = range-azimuth FFT magnitude map of the same frame GRT sees, no CFAR, no learning (Protocol v4 section 8, item 5). Eng freezes in writing before any RA score: window, Doppler handling, dB scaling, normalisation constant, Cartesian resample. Same recipe, rows, metrics and reference as C+R-GRT | ~33 GPU-h + a small RA cache (not estimated) | per fold, mCE and mean Chamfer of RA - GRT with CI. "Indistinguishable" if the mCE CI lies within +-0.05 (ASSUMED, no source: Track A columns differ by 0.1-0.2 mCE, so it is a tight margin and a null result is weak evidence); then density, not learning, carries GRT's gain; if GRT is better, learning does. Caveats stated with it: RA has no Doppler, and CFAR has 5 sweeps against 1 frame for RA and GRT |
| **CFAR 1 sweep**, fifth | C+R-CFAR with `nsweeps=1` | ~11 GPU-h | difference to the 5-sweep column; separates the sweep asymmetry from the representation |
| **R-CFAR box head** (+ R-GRT head if det-v1 Phase B has not trained it), 3 folds | section 2 | ~2 (+~2); 0.65 GPU-h per head from B2 | feeds P1 |
| degraded-row head forwards | 21 rows x 3 folds x the heads | ~2 | feeds Table C |
| **latency / compute** | per frame: CFAR-CASO (CPU, one core), GRT-small, RA FFT, Simple-BEV C and C+R forwards (batch 1 and 8); median and p95 over 1,000 frames after 50 warm-up; parameters, peak GPU memory, precision and GPU model recorded | ~0.5 | none; the cost axis of "worth it". No statement about embedded targets |

Package: **~50 GPU-h** and Eng ~5-7 days (all ESTIMATES), against 17.4 GPU-h left in the 157 approved. Needs Po-Lin's OK by rule 7; it has been approved in principle ("Approve amend"), and main confirms the number before the queue starts. P2 heads (C+R-GRT and C+R-CFAR, 3 folds, ~4-6 GPU-h) are outside the 50 and need a separate OK.

**No-sensor prior row** (CPU): the scoreboard's fixed map from training rows (`fixed_cd`, n chosen on validation), scored with the v4 Chamfer on exactly the v4 test frames of each fold (the scoreboard's test frames are a different subset) for all 21 rows, and with det-v1's prior detector for Table 5. Reference lines: that prior, and the empty map (64 bins x 0.0874 m = 5.59 m). Reported per model and row: Chamfer against both. The statement tested: R-GRT in heavy mud scores worse than outputting nothing (Track A means for mud S3-S4 are 3.7-8.7 m, above 5.59 m in 5 of the 6 fold-rows).

**Follow the failing sensor** (CPU, per-frame Chamfer records of C, R-GRT, C+R-GRT; also MetaBEV where scored): for each test frame e_C, e_R, e_F. Frames with |e_C - e_R| < 0.2 m are excluded (ASSUMED; the excluded share is reported). phi = clip((e_F - min(e_C, e_R)) / (max(e_C, e_R) - min(e_C, e_R)), 0, 1): 0 = follows the better sensor, 1 = the worse. Per row and fold: mean phi with the block-bootstrap CI and the share of frames with e_F above both. A row reads "follows the worse sensor" if the CI lower bound of mean phi is above 0.5. Descriptive, no pass bar; the C2 failures (9 / 8 / 12 of 21 rows on fifth / central / ptbreeze) are the reference.

## 6. In-sample check for heads on fusion maps

P2 heads train on clean maps of the other development locations. If the Simple-BEV model for a fold was trained on those frames, those maps are in-sample (sharper than held-out maps) and the head sees a different input at test time. Before any P2 head trains, Eng lists per fold the overlap of (trace, frame) between the fusion model's training frames (`fold_items`) and the head-training rows. **Zero overlap:** P2 is scored as P1. **Any overlap:** P2 is labelled "in-sample heads", shown as numbers only with no outcome words, and the overlap and the Chamfer gap between in-sample and held-out frames are reported. P1 is not affected: GRT is frozen and CFAR has no training.

## 7. Reporting rules

Every weather row is simulated (v3.2 radar degradation); the rain radome film is ASSUMED and decides rain S2-S4; mud S4 is extrapolated; night radar = clean and smoke leaves the GRT map almost unchanged, by construction (rule 4). Table C labels each condition with these caveats; "GRT needed" in smoke or night is a statement about how a fusion network uses a dense versus a sparse radar when the camera fails, not about radar robustness. The ground truth is clean single-frame LiDAR; labels are pseudo-labels bounded by LiDAR (det-v1 section 1.1); nothing here says radar sees what LiDAR cannot. Per fold and seed 0 only; the CIs do not cover training variance.

## 8. Config hash rule

`configs/v4_strata.yaml` holds every constant. Each strata output file records the sha256 of the file it was produced under; the scorer refuses to run if the hash differs from the one registered above. A change needs a dated line here stating why and whether any strata number had been seen; if one had, the affected outputs are labelled post hoc.

## 9. Final folds

**Every result of this amendment is a dev-fold finding** and is worded so ("on the development folds ..."). It becomes a claim only if Po-Lin approves final-fold confirmation **by 2026-11-20**. That run would cost ~66 GPU-h for the three Track A columns on two folds, ~22 more for RA, plus heads (ESTIMATES, not approved). If approved: at most six strata, each with the same outcome on all three dev folds, are named in a dated line here **before any final-fold run**; a stratum is confirmed if its outcome on each final fold equals the dev-fold outcome. `bike/edgewood` and `outdoor/shadyside.west` are not opened by anything in this amendment.

## 10. Not decided here

Which statement becomes the paper's insight (Po-Lin asks Matt around 11/27); whether the P2 heads are worth ~4-6 GPU-h; the final-fold run. Related evidence: Explore "sensor selection" and "radar representation" pages; the rain-component Explore result is not on Notion yet.

## 11. Implementation record

**2026-11-11, before any strata number or AP existed (no head trained, no label frozen for this use).** The amendment is silent on three scoring details; `eval/strata_score.py` fixes them, the same way for both sides of every pair:

- **Motion cells and false positives.** The other motion labels' boxes become ignore regions (a detection on one is neither right nor wrong; `gt_build.truth_from_records(demote=...)`), and every detection that matches nothing is a false positive in every motion cell (KITTI-style: a motion cell is a recall slice at the system's whole-frame precision). The alternative, counting only false positives near a box of the cell's motion, is undefined for a false positive that is near no box.
- **Condition cells.** AP per severity row S1-S4, then the mean over the four; the paired difference is the mean over severities of the per-severity difference, per resample, with one set of block weights for all four (section 3: "the same resampled blocks for all four severities").
- **Order of statements.** A cell's outcome is stated only if it holds under S0-S3 (section 4); a cross-fold statement needs the same stated outcome on all three folds, else "fold-dependent". Counts of cells per outcome go with every table.

The scorer loads `configs/v4_strata.yaml` through `detect.motion_labels.strata_config()`, which refuses a file whose sha256 is not the registered one (section 8).
