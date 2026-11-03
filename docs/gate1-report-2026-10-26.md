# Gate 1 report (10/26) — draft written 10/15

Mirror of the Notion page "Gate 1 report (10/26)". Audience: Matt (10/26 meeting), Oshkosh (John, Monika), Tianshu.
Numbers: `docs/experiments.md` (10/09–10/15), `results/sweep/*`. Every number is on GRT's held-out traces, metric =
BEV Chamfer in metres at ±56°, ≤ 22.4 m, GT = clean single-frame LiDAR. Degradations are simulated except where
stated; "resolved" = a paired block-bootstrap 95 % CI (10 s blocks) that excludes zero.

## 1. One-paragraph summary

We ran nine fusion-reliability mechanisms across three leave-one-location-out folds (fifth, ptbreeze, shadyside.central)
and two LiDAR simulators (ours as training, Hahner as an untouched judge). Every learned reliability fails the same way:
it never switches a sensor off that is present but useless. A zero-parameter frame-level selector removes every
catastrophe (worst case +0.1–0.3 m instead of +0.7–1.5 m) but loses to the trained head under mild degradation. The
paper is therefore the **benchmark and its protocol** (E) with the **selector as the reliability floor** (D): the
transfer evaluation, the mechanism table and the LiDAR-health flag are the replicated findings. The night bar
"C+R ≤ R at night S3" is met by nothing on any fold and we propose to re-register it as bounded regret with a CI.

## 2. The mechanism table (three folds; claim 1 = C+R ≤ min(R, C) on 16 rows)

| mechanism | fifth | ptbreeze | central | night S3 C+R (R 0.518 / 0.660–0.750 / 0.332) | Hahner S3 C+L+R vs own | verdict |
|---|---|---|---|---|---|---|
| g1 gated head + 17 availability channels (reference) | 13 / 13 / 15 (3 seeds) | 11 | **15** | 0.656 / 1.21 / 0.341 | 1.29 / 2.24 / 0.75 vs 0.35 / 0.64 / 0.22 | the baseline that never switches off |
| P1.1 calibrated anchor | 13 | — | — | 0.659 | — | temperature cannot move the operating point |
| B1 STF entropy · B2 RAF supervised | 7 · 10 | — | — | 0.80 · 0.87 | — | label-free cue fails on probability maps; supervision needs real-weather labels |
| att_mono learned monotone gate | 8 | — | — | 0.634 | 1.22 | saturates at a = 1 |
| physics gate a = u (+ cal) | 12 | 5 | — | **0.495 / 0.511** ✓ | 0.90–0.99 | right signal, one global threshold = cliff |
| D\* evidential v1 / v2 / v3 (no training) | 10 / 8 / 7 | — | — | 0.645 / 0.640 / 0.602 | 0.70 / **0.68** / 0.81 | best transfer, two simulators demand opposite rules |
| g1 + availability-conditioned camera dropout (soft fallback) | 12 | — | — | 0.622 | 1.43 | partial at night, harmful under mud (2.04 vs 1.76) |
| selector D (10/09) → D-v2 (+ radar entropy) → **override** | 16-row mean 1.011 → 0.704 → **0.643** vs C+R 0.649 | 1.47 → 1.12 → **1.047** vs 1.079; 1.42 → 1.24 → **1.118** vs 1.135 | 0.688 → 0.464 → **0.415** vs 0.413 | 0.577 / 0.760 / 0.337 | 0.64 / 0.50 (capped) | a safety layer: never worse than C+R-always by > 0.002, better by 0.006–0.032 where the head keeps a bad camera |

Shared failure: BCE never rewards falling back, and the learned availability signals are simulator-specific. The two
rules that help are physical and hard: a sensor whose availability is below its clean 10th percentile is dropped
(camera at night, radar under blockage), and a LiDAR that lost its far returns is dropped (Hahner clutter, S4).

## 3. The override selector, with confidence intervals (post hoc rule, designed 10/14 after D-v2)

Rule: the trained C+R by default; radar alone only when the camera is unhealthy (u_C < 0.62) *and* the radar's
Doppler-entropy flag is healthy; C+L+R when the LiDAR is healthy (u_L ≥ 0.36).

| trace | 16-row mean: override − C+R always | night S3: override − g1 | night S3: override − radar |
|---|---|---|---|
| bike/ptbreeze.back | **−0.032 [−0.038, −0.026]** | **−0.450 [−0.524, −0.382]** (1.210 → 0.760) | +0.100 [+0.070, +0.135] |
| bike/ptbreeze.out | −0.017 [−0.022, −0.012] | −0.269 [−0.328, −0.212] | +0.172 |
| outdoor/fifth | −0.006 [−0.010, −0.003] | −0.079 [−0.095, −0.064] | +0.059 |
| outdoor/shadyside.central (not used in design) | +0.002 [+0.002, +0.003] | −0.004 [−0.007, −0.002] | +0.004 |

The gain is one row's gain (night S3) and only where the head keeps a 3×-worse camera in the mix. The seed spread of
the trained head is up to 0.07 m on smoke rows, so smoke differences below that are not reported as effects.

## 4. Claim 2 (C+L+R never worse than C+R when LiDAR fails; 14 rows incl. Hahner) — worst cases

| system | fifth | ptbreeze.back / .out | central |
|---|---|---|---|
| g1 C+L+R: rows ≤ C+R, worst excess | 9 / 14, **+0.71** (Hahner S3) | 8 / 14, +1.54 / +1.41 | — / +0.53 |
| frame-level LiDAR-health selection | 9 / 14 strict (12 within 1 cm), **+0.13** (smoke plume) | +0.32 / +0.31 | +0.16 |

The LiDAR-health flag (observability × far-reach fraction) removes every catastrophe but over-flags our own smoke S3
and sector-blockage rows (losing up to 0.22 m where the LiDAR was still the best sensor), and no per-sector version
recovers a moving 60° smoke plume (far reach is a frame-level quantity). Per-cell oracles say the clutter-vs-wall
information exists per cell (Hahner S3: 0.28 vs best rule 0.65); no frame or sector rule reaches it.

## 4b. What the two LiDAR simulators actually do, and a per-cell clutter cue (10/15, CPU; `eval/lidar_clutter_cues.py`)

Every LiDAR return cell is labelled *real* (a clean-GT cell within ±3 azimuth / ±2 range bins) or *clutter*; fifth
(handheld) and ptbreeze.back (bike), ≈ 1,000 frames each, ±56° FOV. Results: `results/sweep/lidar_clutter_cues_*.md`.

**Finding 1: the two simulators fail in opposite ways.** Mean cells per frame, fifth / bike:

| LiDAR variant | real returns | clutter returns | GT cells lost |
|---|---|---|---|
| clean | 1345 / 697 | 0 / 0 | 36 / 13 |
| ours, smoke S3 | 786 / 300 | **0 / 0** | 263 / 255 |
| Hahner, smoke S3 | 1115 / 350 | **451 / 587** | 223 / 286 |
| Hahner, smoke S4 | 698 / 173 | **992 / 916** | 587 / 489 |

Our simulator only removes returns (dropout, never a false return); Hahner's adds a ring of false returns, 95–98 % of
it at 3–6 m (on the bike at S4, 84 % of all returns are clutter). No clutter below 3 m in either, likely because our
LiDAR filter drops sparse returns within 3 m (not verified). This is the direct evidence for why one learned rule
cannot serve both: one simulator asks to trust the absence of a return, the other to doubt its presence.

**Finding 2: radar agreement separates Hahner clutter from real surfaces per cell; temporal persistence does not.**
AUROC of the radar probability at the cell (real vs clutter): **0.94–0.98** on both traces and S2–S4 (clutter cells
0.02–0.06, real 0.4–0.7): smoke does not blind the radar. Persistence over 1 s after SLAM warping: 0.70–0.83 walking,
0.49–0.72 on the bike; real surfaces persist only 81 % (walking) / 45 % (bike) of the time and at S4 the clutter ring
persists as often as walls. Used as a hard filter with a clean-only threshold (radar < 0.008 = clean p5 on a training
trace): LiDAR-alone Chamfer Hahner S3 1.285 → **0.889** (fifth), 2.600 → **1.792** (bike), but clean 0.006 → 0.168 /
0.007 → 0.251, because radar sees far walls weakly (mean probability 0.17–0.21 beyond 10 m). Reading: radar agreement
is per-cell *evidence* that should count only within the range where radar sees well; it is not a deletion rule.
Persistence-only filtering destroys clean maps (0.006 → 0.351 fifth, 0.007 → 1.606 bike) and is dropped.

## 5. Headroom: what any selection could ever win (fifth, 16 rows)

| | C+R | per-frame oracle | per-cell oracle |
|---|---|---|---|
| modes {C+R, R} | 0.649 | 0.591 | 0.572 |
| modes {C+R, R, C} | 0.649 | 0.550 | 0.451 |
| night S3, {C+R, R} / + C | 0.656 | 0.482 / 0.477 | 0.481 / 0.441 |

Per-cell selection gains nothing at night over per-frame; its headroom sits on rain / snow / mud / smoke rows where
camera-alone cells are right. By the pre-registered fork (per-cell ≤ 0.40 at night S3) the GRT decoder adapter (T2)
was dropped on 10/14 although Tianshu had consented. Caveat: Chamfer is a mean over points, so the cell-wise oracle
bounds selection, not representation-level fusion.

**T2 level-B pilot (10/15, Po-Lin's call, ≈ 1 GPU-h).** Camera (the trained camera's thresholded map + per-column
entropy / quality) injected into GRT's frozen decoder tokens through a zero-init adapter, 35 % camera dropout, fold
fifth. Pre-registered kill hit: clean C+R **0.479** (bar < 0.40; g1 0.441, +0.038 resolved). But night S3 **0.497**
vs radar 0.518 (not worse, −0.021 [−0.044, +0.012]) and vs g1 0.656 (−0.159 resolved); night S4 0.501. At night its
output equals its camera-absent output: the first trained head that learned to ignore a degraded camera. The camera
added only −0.017 m in clean (unresolved), so the bearing-sharpening hypothesis was tested with a weak camera input; a
fair test needs camera features instead of the binary map.

**T2 scale-up (10/15–16, ≈ 8 GPU-h).** Same adapter, 4.6× the training frames (GRT's 35 training traces + the
held-out traces outside the fold) with radar degradations in training, three folds, tested live on 21 rows. 16-row
mean vs g1: fifth **0.569 vs 0.649**, ptbreeze **0.876 vs 1.108**, shadyside.central 0.426 vs 0.413; claim 1 13 / 15 / 9
(g1 13 / 11 / 15); night S3 regret vs radar +0.008 / +0.016 / +0.056, all within the proposed +0.10 bar; vs g1 at night
S3 −0.13 / −0.48 / +0.05 and under rain / mud S3 −0.19 to −0.65 (resolved). Central's uniform +0.05 is the radar
operating point (the camera-absent path is +0.049 worse than radar at its own threshold), not the fusion. This is the
method candidate for Gate 2 on the C+R side.

**Threshold rule (10/16, pre-registered).** Anchoring the adapter's threshold to GRT radar's own operating point (on
validation rows from other locations, the camera-absent output keeps as many cells as the radar) leaves fifth and
ptbreeze unchanged (−4.5) and moves central from −5.0 to −4.5. Final three-fold table, 16-row mean vs g1: **0.569 vs
0.649, 0.876 vs 1.108, 0.387 vs 0.413** (better on every fold); claim 1 13 / 15 / 13 (g1 13 / 11 / 15); night-S3 regret
vs radar +0.008 / +0.016 / +0.009. A per-frame occupancy rule was tested in the same diagnostic and rejected (fifth
clean +0.013).

## 6. The night camera is not blind

Camera-only Chamfer at night S3 on fifth: 1.628 m, vs a constant prior map (mean training occupancy) 3.771 m and an
empty map 5.59 m; the camera beats the prior in 96 % of frames and the radar in 2 %. Wording for the paper and the
deliverable: "3× worse than radar, still informative", never "blind".

## 7. Proposed bar change (for Matt to pre-register)

"C+R ≤ R at night S3" is met by no trained head on any fold; the physics gate met it on fifth only, with a 5 / 16
collapse on ptbreeze. Proposal: **night S3 regret = C+R − R with a paired CI, bounded at +0.10 m**, reported next to
the per-frame oracle (0.477 on fifth); or a reliability-map AUROC for the sensor-health flags (radar entropy: mud
1.00, rain 0.99 on our simulator; LiDAR far-reach: Hahner S3 / S4 0.93 / 0.99). Both are measurable on every fold.

## 8. Deliverable to Oshkosh (10/12 wording: 3D detection readout + "perception reliability")

- g1 head (fold fifth, seed 0) as the fusion, the override selector as the reliability layer: per-frame sensor-health
  flags (camera u_C, LiDAR u_L, radar entropy, ego-speed) and the chosen mode; per-cell weights from the gate.
- Licence provenance log (T4): Hahner (CC BY-NC) is evaluation-only and excluded (`# NOT FOR THE OSHKOSH DELIVERABLE`
  header); LISA (GPL-3.0) not yet integrated; GRT (Tianshu, consent 10/14) used frozen; everything else ours.

## 9. Next (to 11/9, Gate 2)

1. Rig day (week of 10/19): capture real radome blockage (wet cloth, mud) and stops with LiDAR GT — the only
   non-simulator judge of the radar entropy flag and of the stopped-vehicle row.
2. Per-cell clutter cue: temporal consistency tested 10/15 (§4b) and dropped. Instead, radar agreement with a
   range-aware threshold (clean p5 per range band, from a training trace); CPU; pass = clean LiDAR-alone Chamfer worse
   by ≤ 0.02 m and Hahner S3 clearly lower; then as a per-cell input to the LiDAR-health rule.
3. Conditioned dropout (drop the camera only when u_C is low *and* the radar is healthy) if a second soft attempt is
   wanted (≈ 10 GPU-h); otherwise freeze numbers for 11/20.
4. Paper draft: RA-L; chapters = benchmark + protocol, mechanism table, selector floor, transfer (Hahner, real capture).
