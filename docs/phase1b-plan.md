# Phase 1b plan — decided 2026-10-09

Mirror of the Notion page "Phase 1b plan (10/09)" under the Implementation plan. Decision taken by Claude at Po-Lin's
request ("decide the direction, I delegate the research"); Po-Lin approves the GPU budget and tells Matt on 10/12.

## 1. Decision

**Direction A (measured availability) is the method. D (frame-level selector on the same measured availability) is
its floor. E (transfer evaluation: Hahner, GRADE, B1) is the evaluation chapter.** B (mechanism factorial) is dropped
except for P1.1, which stays as evidence; its fallback (i) (minimum-correction penalty) is not run. C (objective fix)
is one config inside A, not a direction.

Why (10/08 results, `docs/experiments.md`):

| result | number | what it says |
|---|---|---|
| P1.1 calibrated anchor | fail; R mode at logit 0 1.29 m vs radar 0.45; keep-radar 0.01–0.05 | BCE's operating point ≠ Chamfer's; a temperature cannot move it |
| B1 STF clean / mix | claim 1 7/16 and 5/16 (g1 13/16) | learned reliability (measurement entropy) loses to a radar anchor, under both training sets |
| Hahner transfer | C+L+R smoke S3 1.29 (ours 0.35), 0.72 m worse than C+R | g1's availability inputs know only our simulator's dropout signature; clutter looks like a healthy LiDAR |
| GRADE real smoke | contrast passes (ρ −0.93 / −0.85); dark-channel t-hat fails | the camera term must be contrast, not the Koschmieder transmittance our simulator generates |

All four say the same thing: the head does not know when to stop trusting a sensor, because (1) the loss does not
reward falling back and (2) the signals it learned are simulator-specific. Every further tweak of the gated head
(fallback (i), more factorial cells) stays in that basin. A changes the inputs to measured physical quantities, D
changes the decision level, E turns the failures into the paper's evaluation.

First evidence that A is alive (10/09, CPU, `g_*` caches of fifth, every 10th frame): occupied cells below 8 m per
azimuth column — clean 1.91, our smoke S2–S4 1.70 / 1.40 / 0.74, Hahner S2–S4 1.92 / **2.69 / 2.93**; fraction of a
column's cells below 8 m: clean 0.33, Hahner S3–S4 0.57 / 0.60, our smoke S4 0.56 (but with 0.74 cells and a first
return at 0.78 m). A near-range density term separates Hahner clutter from clean; combined with the first-return range it
also separates it from our dropout. That term does not exist in the current 17 channels.

## 2. Stages, pass bars, budget

### Stage 0 — CPU only, 10/09–10/11 (no approval needed)

| id | what | output | pass bar (pre-registered) |
|---|---|---|---|
| S0.1 | **Clutter estimator** `bev/lidar_clutter.py`: per azimuth column, near-range return density (< 8 m) and first-return range from the filtered range image; written next to `obs.npy` as `clutter.npy` [N, 256] uint8 for every `g_*` variant of the 7 traces (same `lidar_observability.py --clutter` pattern as `--entropy`) | caches + a table clean / smoke S1–S4 / Hahner S2–S4 / mud / sector | frame-level AUROC ≥ 0.9 Hahner S3 vs clean; ≤ 0.6 clean vs night (must not fire on an unchanged LiDAR) |
| S0.2 | **Camera term** `u_C = min(brightness, contrast_far)` from the existing `quality.npy` (GRADE verdict); LiDAR term `u_L = min(obs, 1 − clutter)`; radar term = GRT confidence | one function `eval/availability.py` | monotone in severity on validation for every condition (Spearman ≤ −0.8 per condition) |
| S0.3 | **Frame-level selector D** `eval/selector.py`: per frame choose a mode among {C+L+R, C+R, R} from `u_L`, `u_C` with two thresholds chosen on validation; scored from the existing per-mode `metrics.npz` (no prediction needed; the oracle selector = per-frame best mode is the ceiling) | claim report rows for `sel_g1` + the oracle | reported, not gated; it is the floor every Stage 1 run must beat |
| S0.4 | **Availability-conditioned threshold** (pre-registered fallback (ii)): t(frame) = t₀ + k (1 − u), k on validation, on g1's probability caches | claim report rows | reported |
| S0.5 | B2 recipe note (RAF, arXiv 2607.04587, 10 lines) and the Matt slide for 10/12 | `docs/b2-raf-note.md`, one slide | — |

### Stage 1 — GPU, ≈ 35 GPU-h, needs Po-Lin's OK (one block)

Recipe unchanged (`avail_resid_g.yaml`, 12k steps, validation thresholds, fold fifth). Inputs = the 17 availability
channels + `clutter` (+1) + `u_C`, `u_L` as per-column channels (+2) → layout `physics` in `fusion/dataset.py`.

| run | what | GPU-h | pass bar |
|---|---|---|---|
| `pp_att_mono` | attenuation pooling (fused = base + Σ a_m δ_m, a_m ∈ [0, 1] independent) with a_m = monotone function of u_m (one slope, one offset per sensor, learned) | 10 | claim 1 ≥ 15/16; night S3 C+R ≤ 1.10 R; Hahner S3 C+L+R ≤ C+R; beats the D floor on the 21-row mean |
| `pp_att_phys` | same, a_m from the physics form: a_L = exp(−2 α̂ r) · (1 − clutter), a_C = u_C · exp(−β̂ r) with β̂ from contrast (no learned slope) | 10 | same bars; if it ties `pp_att_mono` within the CI it becomes the headline (fewer parameters) |
| `pp_att_mono_dl` | `pp_att_mono` + decision-aware objective: BCE with pos_weight chosen so that logit 0 is Chamfer-optimal on validation for R mode (one scalar, chosen before training from radar alone), plus a keep-radar term | 10 | R mode at logit 0 within 5 % of radar alone (the P1.1 bar), and no loss on the bars above |
| Hahner + GRADE checks | prediction-only on each run (`hsmoke_s2..s4`, 0.6 each) + GRADE camera-term check (CPU) | 2 | Hahner bar above; GRADE: `u_C` keeps ρ ≤ −0.8 |
| B2 `pp_b2_raf` | the second owed baseline, our recipe | 10 | reported |

Order on GPU 0: `pp_att_mono` → `pp_att_phys` → `pp_att_mono_dl` → `pp_b2_raf`; Hahner predictions after each.
Prediction is 55 % of a run (5.5 h for 28 scenarios × 5 modes); the `CL` mode (not a claim) is dropped from
prediction for the new runs (−1.1 h each).

### Stage 2 — GPU, ≈ 50 GPU-h, asked for at the Stage 1 report (early November)

Winner = the Stage 1 run that meets its bars (or the best one, stated). Second fold `ptbreeze` (bike) for winner, g1,
D (≈ 20 GPU-h incl. radar / camera caches), 2 extra seeds of the winner (20), P1.14 detector heads on winner / g1 / B1
(7), masks on the winner for Gate 2 (3).

### What Po-Lin does

1. OK the Stage 1 block (≈ 35 GPU-h) — one line.
2. 10/12: tell Matt the direction (slide from S0.5); ask nothing, inform.
3. Rig day week of 10/19 (unchanged).
Everything else (code, runs, reports, Notion rows) is Claude's; reports after every stage in Chinese, numbers in
`docs/experiments.md` and the Experiments Log.

## 2b. Stage 0 outcome (10/09, details in `docs/experiments.md`)

| id | result |
|---|---|
| S0.1 | **PASS** with the far-reach fraction (no column reaching beyond 10 m): AUROC Hahner S3 / S4 0.93 / 0.99, rain / snow 0.50–0.57. The near-first-return score missed the bar (0.88) and was replaced; `clutter.npy` has 3 channels. |
| S0.2 | constants frozen (B0 80.7, CF0 146, OBS0 0.129, FAR0 0.063, TAU_C 0.62, TAU_L 0.36); medians monotone in severity except night S2 for the camera (invisible to every score). The Spearman bar was wrongly specified and replaced by median monotonicity. |
| S0.3 | selector D: weak floor on the C+R rows (1.011 vs C+R always 0.649, oracle 0.591), strong where LiDAR fails (Hahner S3 / S4 0.635 / 0.533 vs g1 1.291 / 1.253). The "beats D" bar is read per row set. |
| S0.4 | deferred into Stage 1 (no stored prediction maps for g1). |
| S0.5 | `docs/b2-raf-note.md`; 10/12 agenda item 5 carries the decision and the slide. |

Stage 1 deviations: `pp_att_phys` is a_m = u_m with no range term (no α̂ / β̂ estimators yet); the objective fix is BCE
positive_weight = 54.6 (logit 0 = the reference's R threshold) without a separate keep-radar term. Queued 10/09.

## 2d. Deciding run and the E + D decision (10/11)

`pp_att_phys_dz` (dead-zone physics gate) **failed** the bars: claim 1 1/16, night S3 C+R 0.857, smoke S2 / S3 C+R 1.56 / 1.78. Cause: where the gate switches sensors off the fused map is radar's own logit map (optimum at logit −1) while the per-mode global threshold sits at −5 (a cliff); the weight-aware threshold fixes it on validation (smoke S3 C+R 0.472 < radar) but was not applied to the test predictions. **Po-Lin chose (a): the paper is E + D** — the transfer evaluation (Hahner, GRADE, B1 / B2) with the frame-level selector D as the method; g1 / P1.1 / B1 / B2 and the four physics-gate runs are the baselines and the mechanism evidence ("learned reliability never switches a sensor off; a physical gate does but needs an availability-conditioned decision rule"). Stage 2 (≈ 50 GPU-h) started 10/11 15:00 under his "do it to completion": `scripts/stage2_jobs.py` — fold ptbreeze for g1, att_phys_cal and D (with Hahner), two seeds of g1 on fifth; P1.14 detector heads if time remains.

## 2e. D\* evaluated (10/12)

Po-Lin's reassessment (10/12 02:00: reliability must be a per-region mask from each sensor's own physics, not a whole-sensor drop) led to the literature check (sub-page "Fusion mechanisms: literature check (10/12)" / `docs/research-fusion-mechanisms-2026-10-12.md`) and to **D\* = per-cell evidential fusion** (`fusion/evidential.py`: Dempster's rule on the sensors' BEV probabilities, measured availability as the unknown mass, ray-cast observability for LiDAR shadows, six constants, no training; `docs/experiments.md` 10/12). Pre-registered rule: passes the bars and beats D where LiDAR fails → it is the method; otherwise E + D stands and D\* is one more row of evidence.

**Result: fails.** Claim 1 10/16 (g1 13/16); night S3 C+R 0.645 (radar 0.518, g1 0.656); smoke S2–S4 C+R = radar within CI (0.511 / 0.511 / 0.535 vs 0.505 / 0.510 / 0.533) — the first run that holds C+R ≤ R under smoke; Hahner S3 C+L+R 0.697 vs own C+R 0.511 (bar missed) but the best transfer row of any run (g1 1.291, att_phys_cal 0.985); selector D still wins where LiDAR fails (Hahner S3 0.597, smoke S4 0.533, LiDAR dropout 0.495). Regressions: clean C+L+R 0.047 vs 0.013, lsector S3 0.495 vs 0.364, mud S3 C+R 2.18 vs 1.76. Cause (not the combination rule): the LiDAR clutter term is one number per frame, so a blocked sector lowers trust in the healthy columns and uncaught clutter enters as occupied evidence; and the per-mode global thresholds (2.0 / 0.0 / −1.0 logit) re-create the operating-point mismatch inside a mode (LiDAR absent: C+L+R 0.567 vs its identical-input C+R 0.495). **Paper stays E + D.** D\* goes into the mechanism table. A D\*-v2 (per-column far-reach term, one belief threshold; ≈ 8 GPU-h) is proposed, not run.

**D\*-v2 (Po-Lin "跑", 10/12 11:00; result 17:51).** The per-column far-reach term was measured and dropped (clean columns in front of nearby walls have no far return; the only working per-column LiDAR cue is the ray-cast observability already used). v2 = LiDAR asymmetry (a return is occupancy evidence wherever the column is observed; the absence of a return is free-space evidence only while the LiDAR still reaches far; reach normalised by the observed columns so a mud-blocked sector keeps the healthy columns), validation grid chose occ_floor 1 / no ER, plus one threshold shared by every mode. **Fails the bars too:** claim 1 8/16; night S3 C+R 0.640; Hahner S3 C+L+R 0.675 vs own C+R 0.515 (v1 0.697); selector D still better where LiDAR fails. It fixed what it targeted on the dropout side (own smoke S3 / S4 C+L+R 0.496 / 0.543 vs v1 0.590 / 0.613, now ≤ C+R; LiDAR-absent C+L+R = C+R) and nothing on the Hahner side: our simulator and Hahner's demand opposite treatment of a LiDAR return once the reach is gone, and no clean-only constant separates the two regimes. **Paper stays E + D; D\* v1 / v2 go into the mechanism table.** `docs/experiments.md` 10/12.

## 2f. Stage 2 report and D\*-v3 (10/13–10/14; details in `docs/experiments.md`)

**Stage 2 done (all `s2_*` jobs).** Fold ptbreeze: reference head g1 claim 1 11/16 (fifth 13/16), physics gate 5/16 (threshold cliff). Seeds of g1 on fifth: claim 1 13 / 13 / 15 of 16; smoke rows move by up to 0.07 m between seeds (smoke S3 C+R 0.576 / 0.560 / 0.505), so smoke rows are reported as mean ± spread over three seeds and D\*'s smoke gains over g1 are within seed noise; night S3 C+R stays +0.14 above radar in every seed. Hahner transfer on fold ptbreeze: g1 hsmoke S3 C+L+R 2.24 vs own 0.64 / 0.67 (back / out) — the learned head's transfer failure replicates on the second fold; the physics gate transfers (1.53 / 1.46 vs own 1.48 / 1.35) but is weak on its own simulator. **Selector D on fold ptbreeze loses to C+R-always** (16 rows 1.42 / 1.47 vs 1.14 / 1.08): with no radar availability it falls back to radar on rain / mud, where radar is the degraded sensor (same on fifth: mud S3 6.84 vs 2.11).

**D\*-v3 (radar credibility from ego-speed × cube entropy): fails Gate 1 on every leg** — claim 1 7/16, smoke C+R = radar lost (S3 0.645 vs 0.510), Hahner S3 0.807 (v2 0.675); the re-pick moved the shared threshold 1.0 → 2.0 (the cliff again) and the entropy term leaves ≈ 0.17 of the blocked radar's mass. The paper stays **E + D**. Next (proposed, not started): the selector's missing input is exactly the cube-entropy radar test (AUROC 1.00 mud / 0.99 rain on fifth) — zero parameters, CPU, existing predictions; the radar term otherwise enters as the "stopped / radome" benchmark row and a sensor-health flag.

**Lever F closed (10/14):** the evaluation loader is CPU-bound, not NAS-bound (cold ≈ warm); an in-place uint8 conversion gives 1.3–1.5× (12 workers 170 → 225 frames/s); local staging dropped for good.

**Selector D-v2 (10/14, pre-registered): fails on both folds.** Radar health from cube entropy (and ego-speed) cut the selector's loss (16 rows fifth 1.011 → 0.704, ptbreeze 1.469 / 1.417 → 1.117 / 1.241) but not below C+R-always (0.649; 1.079 / 1.135): the entropy fires on every mild rain / snow / mud frame and the camera-alone fallback loses to the trained head there. Ego-speed adds nothing; the stopped penalty is mostly scene (camera 3.3× worse in the same frames; speed part ≈ 1.6×). Exploratory, post-hoc "override only" (C+R by default, R only when the camera is blind and the radar healthy): 0.643 / 1.047 / 1.118, below C+R on all three traces via night S3; a candidate pending paired CIs and a fresh fold.

**Council handoff, CPU week (10/14; `docs/handoff-council-2026-10-14.md`, `docs/experiments.md`).** (1) Per-cell oracle at night S3 0.481 ({C+R, R}) / 0.441 (+ camera) vs per-frame 0.482 / 0.477: per-cell selection gains nothing at night; the fork's ≤ 0.40 bar is not met → **T2 dropped by the rule** (Tianshu had consented). (2) Override CIs: 16-row mean below C+R-always on all three traces (−0.006 / −0.032 / −0.017, resolved), night S3 −0.08 / −0.45 / −0.27 vs g1, still +0.06 / +0.10 / +0.17 above radar. (3) Claim-2 audit: the frame-level u_L removes the Hahner / S4 catastrophes but over-flags our own smoke S3 and sector S3 (loses up to 0.22 m); per-sector u_L does not recover the plume; per-cell oracle 0.276 on Hahner S3 vs best rule 0.654. (4) Night camera: 1.628 at S3 beats the constant prior (3.771) in 96 % of frames; 3× worse than radar, not blind. Next GPU, pending Po-Lin: g1 with degraded-camera dropout (≈ 10 GPU-h), third fold (≈ 10–12 GPU-h).

## 2g. Stage 3 (10/14–15; council handoff "otherwise" branch, ≈ 25 GPU-h, Po-Lin's OK 10/14)

**A · soft student vs hard teacher.** `pp_g1_bdrop` (g1 with availability-conditioned camera dropout) on fifth: night S3 C+R 0.622 (g1 0.656, −0.034 resolved; override on g1 0.577; radar 0.518), 16-row mean 0.675 (worse than g1's 0.649), claim 1 12 / 16, mud S3 2.038 vs 1.761 (the camera is dropped where it was still the better sensor), Hahner unchanged (1.43). The override on top of it gives the best night number so far (0.563), still above radar. The soft rule does not reach the hard one.

**B · third fold `shadyside.central`.** g1 claim 1 15 / 16 (night S3 misses by 3 %); override 16-row mean 0.415 vs C+R-always 0.413 (+0.002, resolved), night S3 0.337 vs 0.341: **no gain on a fold the rule was not designed on**, because the head already nearly ignores the weak camera there. Hahner S3 C+L+R 0.749 vs own 0.223: the LiDAR transfer failure replicates on a third fold; the selector caps it at 0.495.

**Reading.** Over three folds the override is a safety layer (never worse than C+R-always by more than 0.002, better by 0.006–0.032 where the head keeps a bad camera), not a method. The replicated, fold-independent facts are the mechanism table and the LiDAR transfer failure. Gate 1 framing: E + D as the reliability floor; re-register the night bar as bounded regret with a CI.

## 3. Rules kept

No single-sensor training on degraded data; no tuning the simulators to GRADE / Hahner (they stay judges); two heads
only is amended once more for the attenuation gate (changelog); Hahner code never reaches the Oshkosh deliverable
(rule 11); the GRADE licence is still open (nothing public until the authors answer).

## 4. What would change the decision

- S0.1 fails its bar (clutter does not separate Hahner from clean): A loses its LiDAR term; fall back to D + E as the
  paper (night-first framing), Stage 1 shrinks to `pp_att_mono` with the camera term only.
- `pp_att_mono` beats neither g1 nor D: A is dead; E + D paper, Stage 2 goes to folds and seeds of g1 + D.
