**Verdict: raw, the registered v5 6.1 bar passes for vehicles (23/25 = 0.92, Wilson lower bound 0.7503 ≥ 0.75, by a hair) and FAILS for VRU (18/24 = 0.75, lower bound 0.55). After Po-Lin adjudicated the 8 misses (2026-11-18), both classes pass: VRU 24/24 = 1.00 [0.862, 1.000] and vehicle 24/25 = 0.96 [0.805, 0.993].** He sided with the consensus on all 6 VRU misses (4 are cyclists riding ahead of the bike rig, which Yihao called stopped or unsure) and on 1 of the 2 vehicle misses. Letting adjudication change the verdict is a **post-hoc decision**: it was made after the raw FAIL and after he read this session's own reading of the misses, and the paper must say so and give both readings.

**Motion-stratified AP (§4b, descriptive):**
- On fifth, C+R-GRT loses AP on standing people against C+R-CFAR (−0.26 [−0.37, −0.07]).
- Radar alone, learned radar beats CFAR on stopped vehicles: +0.37 AP on central, +0.23 on ptbreeze.
- H_M ("Doppler helps movers") is contradicted on 3 eligible cells and supported on none.

Exploratory; dev folds only.

# Motion audit (Yihao, 11/17): score, usable motion labels, what the labels make possible

Explore lane, branch `explore/motion-audit`, 2026-11-18. **EXPLORATORY.** It uses development folds only (fifth, central, ptbreeze). Final folds, Tartan and AOP data were never opened. No GPU, no API.
Inputs (read only): Yihao's export `labels/motion_v5/audit_yihao/motion_audit_yihao-zhao_export_2026-11-17.json`, `sheet/audit_key.json`, `key.json`, `consensus.json`, the Amendment A labels `results/v4_amend/motion_labels/*.json`, `labels/det_gt/det-gt-v1-dev/boxes.json`, and the stage-1 match tables of explore/standing-vru.
Code: `explore/motion_audit.py` (about 2 s on CPU) and `detect/motion_score.py` (unchanged). Full tables: [motion-audit-assets/tables.md](motion-audit-assets/tables.md), the scorer's report: [score_report.md](motion-audit-assets/score_report.md), numbers: `results.json`.

## 1. Score

**Checks.** The export has 200 audit ids, and they equal the audit key's 200 ids exactly (0 missing, 0 extra). The gate shows 10/10 passed, and all ten gold answers match `docs/designs/motion-rubric/gold/CONFIRMED.md`. Yihao left no comments. Yihao's answers: 105 stopped, 61 moving, 27 ignore, 7 unsure. The motion tests pass (4 files, 24 tests).

**A. The registered bar** (v5 §6.1: agreement with Claude on items *both models call moving or stopped* ≥ 0.85, Wilson 95 % lower bound ≥ 0.75, per class):

| class | agreement [Wilson 95 %] | bar | weighted to the pass | consensus moving → Yihao moving | consensus stopped → Yihao stopped | Yihao's unsure / ignore dropped |
|---|---|---|---|---|---|---|
| VRU | 18/24 = 0.750 [0.551, 0.880] | **FAIL** | 0.721 | 6/12 = 0.50 | 12/12 = 1.00 | 18/21 = 0.857 |
| vehicle | 23/25 = 0.920 [0.750, 0.978] | **PASS** (lower bound 0.7503) | 0.921 | 11/12 = 0.92 | 12/13 = 0.92 | 23/25 = 0.920 |

The scorer's headline "all" row, consensus 60/200 = 0.30, is **not** the bar. It counts every item where the consensus is `unsure` (125 of 200, because the sample oversamples disagreements), and Yihao almost never answers unsure (7 of 200).

**The 8 misses on definite consensus labels** (d = the models' displacement estimate over 2 s; n = automatic track samples). I viewed the camera crops of all 8:

| id | class | consensus | Yihao | fold | range | n | Opus / Fable d (m) | what the crops show (my reading, not a rater's) |
|---|---|---|---|---|---|---|---|---|
| pd01954 | VRU | moving | stopped | ptbreeze | 6.5 | 1 | 11 / 5 | cyclist riding ahead of the bike rig at the rig's speed: moving |
| p055f50 | VRU | moving | stopped | ptbreeze | 7.8 | 1 | 8 / 7 | cyclist ahead in the bike lane: moving |
| p66ed80 | VRU | moving | unsure | ptbreeze | 4.5 | 1 | 5 / 9 | road cyclist ahead, pulling away: moving |
| pced05b | VRU | moving | unsure | ptbreeze | 4.5 | 2 | 10 / 3 | same road cyclist: moving |
| p4be16b | VRU | moving | unsure | ptbreeze | 6.2 | 2 | 6 / 3 | same road cyclist: moving |
| p497673 | VRU | moving | stopped | central | 8.5 | 6 | 2.5 / 2.4 | two people crossing the street; the boxed one appears mid-stride: probably moving |
| p8b5678 | vehicle | moving | stopped | ptbreeze | 8.6 | 6 | 4 / 4 | bus in traffic ahead of the rig: unclear from stills |
| p22da2a | vehicle | stopped | moving | ptbreeze | 1.6 | 7 | 0.1 / 0.1 | car hidden behind a cyclist at a light (automatic speed 0.002 m/s): stopped, or ignore |

This is the "walks alongside the rig" trap of rubric v1, here met on the bike rig. Gold items g01 and g10 tested it and Yihao got both right.

**A2. Adjudication (Po-Lin, 2026-11-18, POST-HOC).** Po-Lin chose to let adjudication change the verdict. He then answered the 8 cards on a page that showed the camera crops (±1 s), the BEV track and the rubric v1 thresholds, without the model or Yihao answers. He had already seen my reading in the table above. Record: `labels/motion_v5/audit_yihao/adjudication_polin_2026-11-18.json`. The export, `consensus.json` and `audit_key.json` are unchanged.

| class | items adjudicated | Po-Lin = consensus | bar after adjudication | bar raw |
|---|---|---|---|---|
| VRU | 6 (all moving) | 6 | 24/24 = 1.000 [0.862, 1.000] **PASS** | 18/24 = 0.750 [0.551, 0.880] FAIL |
| vehicle | 2 | 1 (p22da2a stopped; p8b5678 unsure, consensus moving) | 24/25 = 0.960 [0.805, 0.993] **PASS** | 23/25 = 0.920 [0.750, 0.978] PASS |

Before he answered, the pass rule was set: VRU passes only if at least 5 of its 6 misses are overturned (23/24, lower bound 0.798; 22/24 has a lower bound of 0.742). He overturned 6.

**B. Agreement over all 200 items** (the scorer's rows; Wilson 95 %):

| items | consensus | Opus | Fable |
|---|---|---|---|
| all | 60/200 = 0.30 [0.24, 0.37] | 97/200 = 0.49 | 91/200 = 0.46 |
| VRU | 31/92 = 0.34 [0.25, 0.44] | 43/92 = 0.47 | 43/92 = 0.47 |
| vehicle | 29/108 = 0.27 [0.19, 0.36] | 54/108 = 0.50 | 48/108 = 0.44 |
| models agreed | 58/100 = 0.58 [0.48, 0.67] | same | same |
| models disagreed | 2/100 = 0.02 [0.01, 0.07] | 39/100 = 0.39 | 33/100 = 0.33 |
| weighted to the pass | 0.270 | 0.300 | 0.468 |

Per stratum, the only cells near the bar are the definite-agreement strata: VRU agree/stopped 12/12 (lower bound 0.758), vehicle agree/stopped 12/13 and agree/moving 11/12. VRU agree/moving is 6/12, and agree/unsure is 1/12 (VRU) and 0/13 (vehicle): where both models say unsure, Yihao gives a definite answer. Every stratum: `tables.md` B and the scorer's report.

**C. Confusion, consensus × Yihao** (sample counts):

| class | consensus \ Yihao | moving | stopped | unsure | ignore |
|---|---|---|---|---|---|
| VRU | moving | 6 | 3 | 3 | 0 |
| VRU | stopped | 0 | 12 | 0 | 0 |
| VRU | unsure | 9 | 35 | 3 | 8 |
| VRU | ignore | 0 | 3 | 0 | 10 |
| vehicle | moving | 11 | 1 | 0 | 0 |
| vehicle | stopped | 1 | 12 | 0 | 0 |
| vehicle | unsure | 32 | 35 | 0 | 3 |
| vehicle | ignore | 2 | 4 | 1 | 6 |

**D. Opus vs Fable, where they disagree** (100 audited):

| class | audited | Yihao = Opus only | = Fable only | neither | Opus, weighted | Fable, weighted |
|---|---|---|---|---|---|---|
| VRU | 43 | 14 | 14 | 15 | 0.18 | 0.49 |
| vehicle | 57 | 25 | 19 | 13 | 0.08 | 0.66 |

The raw counts are even because the sample takes six items per answer pair. Weighted to the pass, Yihao sides with **Fable**. The biggest disagreement strata are Opus unsure / Fable stopped (vehicle 649, VRU 98), where Yihao says stopped in 5 of 6 for each class. Where one model is unsure and the other definite, Yihao takes the definite answer in 17/24 (VRU) and 21/24 (vehicle). Opus's caution is the main source of consensus `unsure`. Each model's own definite answers against Yihao (weighted): VRU stopped Opus 1.00, Fable 0.90; VRU moving Opus 0.50, Fable 0.50; vehicle moving 0.93 / 0.88; vehicle stopped 0.92 / 0.87.

**E. Yihao's 27 ignore and 7 unsure.** Under 6.1, Yihao-unsure and disagreement items go to Po-Lin; ignore is not a motion label. Only the 8 items that decide the bar were adjudicated; the other disagreements (mostly consensus-unsure items Yihao answered definitely) do not change any label, because consensus unsure stays unknown.
- *Ignore* (VRU 18, vehicle 9) falls mainly in strata where at least one model also said ignore: VRU agree/ignore 10, ignore-stopped 2, ignore-unsure 2, unsure-ignore 2, agree/unsure 1, unsure-stopped 1; vehicle agree/ignore 6, ignore-unsure 2, agree/unsure 1. **All 27 are candidate boxes that det-v1 did not make an S0 counted truth.** The same holds for 319 of the 320 VRU and 219 of the 232 vehicle boxes the models call ignore (sampled reasons: shop-window reflections, mannequins, shrubs, sidewalk signs). The motion pass and the det-v1 labelling, done separately, agree on what is not a real object. For AP strata, ignore barely matters.
- *Unsure* (7): 3 are VRU agree/moving (the ptbreeze cyclists above), 1 VRU agree/unsure, 1 VRU unsure-moving, 1 VRU moving-ignore, and 1 vehicle agree/ignore.
- *What a human says about consensus-unsure boxes* (weighted to the pass): VRU 0.22 moving / 0.60 stopped / 0.07 unsure / 0.11 ignore (764 items); vehicle 0.37 / 0.58 / 0.00 / 0.05 (1,957). A human resolves about 80 % (VRU) to 95 % (vehicle) of what the models leave unsure.

## 2. What it means for motion GT

- **Vehicle: usable as is.** It passes raw (thin margin) and after adjudication. Consensus moving and stopped (564 boxes in the pass) join `motion-v5`, and consensus unsure and ignore stay unknown. No registered table uses vehicle motion (Table v5-5 is VRU only), so this adds labels without changing a planned number. One audited item, p8b5678, is consensus moving and Po-Lin unsure. Whether audited items take the adjudicated answer in the frozen `motion-v5` file is for main and Eng to decide at the freeze (6.1: no Claude answer is edited after the freeze).
- **VRU: usable after adjudication (post-hoc).** The consensus moving and stopped labels (244 boxes in the pass) join `motion-v5`. Every motion cell is still reported twice, as 6.1 requires: automatic only, and automatic + `motion-v5`. The paper also gives the raw FAIL and why it was overturned. The weakest part is consensus *moving* on the bike rig, ptbreeze: Yihao, a human rater, misread it, and that misreading is the evidence that it is hard.
- **Distance:** the pass labelled near boxes only (< 10 m). Far boxes keep their automatic labels.

**Usable counts** (moving / stopped / unknown; det-v1-dev **S0 counted truths** of the same class, which is what an AP stratum scores; before the evaluation-region filter; final folds excluded). The candidate-box counts that the plan's Table v5-5 quotes are in `tables.md` F1.

| fold | class | range | automatic only | 6.1 raw (vehicle adopted) | **6.1 after adjudication (VRU + vehicle)** |
|---|---|---|---|---|---|
| fifth | VRU | near | 141 / 60 / 76 | 141 / 60 / 76 | 154 / 73 / 50 |
| fifth | VRU | far | 171 / 25 / 72 | same | same |
| fifth | vehicle | near | 247 / 39 / 192 | 340 / 46 / 92 | 340 / 46 / 92 |
| fifth | vehicle | far | 121 / 30 / 262 | same | same |
| central | VRU | near | 416 / 188 / 275 | 416 / 188 / 275 | 431 / 237 / 211 |
| central | VRU | far | 292 / 63 / 213 | same | same |
| central | vehicle | near | 1,285 / 664 / 612 | 1,294 / 862 / 405 | 1,294 / 862 / 405 |
| central | vehicle | far | 127 / 228 / 585 | same | same |
| ptbreeze | VRU | near | 379 / 197 / 438 | 379 / 197 / 438 | 487 / 211 / 316 |
| ptbreeze | VRU | far | 92 / 11 / 323 | same | same |
| ptbreeze | vehicle | near | 1,384 / 314 / 621 | 1,448 / 362 / 509 | 1,448 / 362 / 509 |
| ptbreeze | vehicle | far | 282 / 142 / 735 | same | same |

**Effect on H_M eligibility** (near-VRU unknown share ≤ 0.40, on the plan's candidate counts), with the adjudicated labels: fifth 0.37 → 0.29, central 0.50 → 0.43 (still ineligible), **ptbreeze 0.49 → 0.38 (eligible on the share rule)**. The ≥ 40 boxes in ≥ 15 blocks rule was not checked.

**Fold fifth rows with v5 detector outputs.** Test rows: all 2,725 labelled rows of `outdoor/fifth` have stored `det.npz` for the v5 columns. Their near S0 truths are VRU 141 moving + 60 stopped automatic, plus consensus 13 moving / 13 stopped / 50 unsure; vehicle 247 + 39 automatic, plus consensus 93 moving / 7 stopped / 89 unsure / 3 ignore. Fold fifth's validation rows (central 462, ptbreeze.back 316) carry **no** motion labels: Amendment A labelled the det-v1 test-label rows only.

## 3. What the labels make possible (ranked; ★ = top 3)

| # | exploration | question | needs | cost | would change | main risk |
|---|---|---|---|---|---|---|
| ✅1 | **Po-Lin adjudicates the 8 misses: DONE 11/18** | Are the VRU moving misses rater errors (bike-rig cyclists)? | done: 6/6 VRU and 1/2 vehicle to consensus | Po-Lin about 10 min | VRU `motion-v5` exists; Table v5-5 gets the audited VRU labels; ptbreeze becomes H_M-eligible on the share rule | Post-hoc; must be disclosed with both readings |
| ✅★1 | **DONE 11/18 (§4b): Table v5-5 on all 2,725 fifth test rows** (fusion pair C vs C+R-GRT; radar-only pair R-GRT vs R-CFAR-5), reported twice: automatic, and automatic + `motion-v5` | Does Doppler or radar help movers more than stopped people (H_M, DiD_M)? It also gives standing-vru's walking/standing contrast with up to 60 to 73 standing truths before the region filter, against standing-vru's 33 | stored v5 `det.npz` of fifth; `eval/v5_score` Fold with a motion demote filter; a stratum-filter script | CPU about 0.5 to 1 h; code half an Eng session; GPU 0 | Fills Table v5-5 (fifth); can firm up or weaken slides 22–24 | Fifth may fail the ≥ 40 boxes / ≥ 15 blocks rule (standing is 5 to 6 episodes in 985 rows; more in 2,725, not counted); descriptive only |
| ✅★2 | **DONE 11/18 (§4b): learned vs classical radar on stopped objects, 3 folds, radar-only heads** (R-GRT vs R-CFAR-5, moving vs stopped; VRU and vehicles, automatic and + `motion-v5`) | Is GRT worth it where Doppler has nothing (stopped)? This is "when is learned radar worth it" | standing-vru stage-1 tables (R-GRT and R-CFAR-5 exist for all 3 folds); this repo's `svru_lib` | CPU about 0.2 h; $0 | A paper paragraph for Amendment A P1; for VRU this is the only 3-fold motion result, because the C+R columns exist on fifth only | Single seed; the radar-only heads are weak on stopped people (0.02 to 0.12 recall), so the VRU difference may be floor vs floor; vehicles are the informative class |
| ★3 | Yihao labels fifth's remaining near-VRU unsure truths (50, test rows), with a rubric reminder about cyclists alongside the rig | Fifth VRU motion fully human-labelled | `motion_sheet.py` with an item list; the gold gate again | Yihao about 30 min; Po-Lin 5 min; CPU 0.1 h | Removes "unknown" from fifth's near-VRU cell (50 → 0) for ★2 | One rater; the trap he missed here; it adds about 1 episode's worth of standing people at most |
| 5 | Rubric v2 calibration from the disagreements | Is Opus's caution (unsure at 0.5–1.0 m) the problem? Would a Fable-primary rule pass? | the audit only | Po-Lin 15 min reading; CPU minutes; $0 now (a re-run of all 4,081 items cost about $36 with Opus and $61 with Fable) | Rubric for any future motion labelling (real-world sets); not v5 (labels are frozen before the first AP) | Tuned on the audit sample; cannot be re-validated without a new audit |
| 6 | Label-noise bound for stratified results | How far does a moving/stopped cell move if consensus labels are wrong at the audited rate? | the counts above | CPU minutes | One caveat sentence | Small: on fifth, consensus adds 13 moving of 154 and 13 stopped of 73 (VRU); even at Yihao's raw VRU-moving agreement of 0.5 (the pessimistic case), about 6 to 7 of 154 moving truths could be wrong, a recall shift of at most about 0.03 |
| 7 | Motion labels for the real-world sets (det-gt-rw-A-v1 / B-v1) | A real-world moving / stopped row | tracks and ego pose on red-rover captures (not built), renders, a two-model pass, an audit | Eng about 1 day; API about $0.024 per box for both models; Yihao about 1 h; GPU 0 | A motion row in the real-world benchmark (paper) | Short captures and few people; pose and track pipeline not built for red-rover; not before 11/20 |

Dropped: "which scenes are ambiguous" as a standalone study. It is answered above: Opus's unsure band, plus the bike-rig alongside trap for the human. Also dropped: oral changes before 11/20 beyond the sentence in §4, because nothing here changes slides 22–24.

## 4. The cheapest option, run (DESCRIPTIVE, not a formal result)

The standing-vru fifth recall table, with the motion strata re-drawn using the VRU consensus. Same 985 model-next rows, thresholds (0.1 FP/frame), matching and 10 s block bootstrap (2,000 draws). **The VRU consensus failed the bar raw and passes only after the post-hoc adjudication.** ep. = episodes.

| column | walking, auto (n=95, 19 ep.) | standing, auto (n=33, 5 ep.) | walking, + consensus (n=103, 20 ep.) | standing, + consensus (n=42, 6 ep.) | still unknown (n=39) |
|---|---|---|---|---|---|
| C | 0.93 [0.86, 0.98] | 0.88 [0.72, 1.00] | 0.93 [0.87, 0.98] | 0.88 [0.71, 1.00] | 0.54 [0.33, 0.71] |
| C+R-GRT | 1.00 [1.00, 1.00] | 0.88 [0.73, 1.00] | 1.00 [1.00, 1.00] | 0.86 [0.70, 0.97] | 0.59 [0.41, 0.84] |
| C+R-CFAR-1 | 0.97 [0.93, 1.00] | 0.88 [0.69, 1.00] | 0.97 [0.94, 1.00] | 0.88 [0.71, 0.98] | 0.67 [0.52, 0.82] |
| R-GRT head | 0.61 [0.46, 0.74] | 0.09 [0.00, 0.20] | 0.56 [0.41, 0.70] | 0.12 [0.03, 0.20] | 0.08 [0.00, 0.19] |
| R-CFAR-5 head | 0.59 [0.47, 0.71] | 0.03 [0.00, 0.09] | 0.56 [0.44, 0.68] | 0.02 [0.00, 0.07] | 0.08 [0.00, 0.20] |
| R-tok | 0.89 [0.83, 0.95] | 0.06 [0.00, 0.19] | 0.85 [0.77, 0.93] | 0.07 [0.00, 0.17] | 0.18 [0.00, 0.41] |

Paired differences on the re-drawn strata: C+R-GRT − C, walking +0.07 [+0.02, +0.13], standing −0.02 [−0.23, +0.20]; R-GRT − R-CFAR-5, walking +0.00 [−0.19, +0.16], standing +0.10 [−0.04, +0.20]. C+R-GRT-5 and the added-only cells are in `tables.md` H.

**Reading.** The audited-style labels do not change the standing-vru picture: the camera columns find standing people (0.86–0.88), the radar-only heads do not (0.02–0.12), and the fusion gain sits on walking people. They add 9 standing truths but only 1 episode, so the bottleneck is people, not labels. **Slides 22–24 hold** under the consensus labels; the safe sentence stays "standing people are found by the camera, not the radar; fusion keeps the camera's detection".

## 4b. Table v5-5 and learned vs classical radar by motion (run 11/18 on Po-Lin's go; DESCRIPTIVE)

**Method.** Label hashes were pinned before any motion AP was computed ([label_pin.json](motion-audit-assets/label_pin.json), commit bf479d71). The run uses the v5 scorer's pieces (`eval/v5_score.Fold`), with these settings:
- det-v1-dev S0, near bucket inside the evaluation region, clean row, seed 0
- each column's validation-chosen NMS radius
- the config's 10 s block bootstrap

A stratum keeps the counted truths of its motion; every other counted truth becomes an ignore region. Two readings: **auto** = Amendment A only; **v5** = auto + consensus moving / stopped. CPU about 4 min (tmux `maudit_strata`). Code `explore/motion_strata.py`; full tables [motion_strata.md](motion-audit-assets/motion_strata.md). Outcome words appear only for the two registered pairs on eligible folds. They are mechanical: H_M has no PASS or KILL and is not a claim.

**Correction to the ★1 premise.** Inside the evaluation region, the 2,725 fifth rows hold the **same 184 near-VRU truths** as standing-vru's 985 rows: 95 / 33 / 56 auto, 103 / 43 / 38 v5. The 60–73 stopped counted in §2 are before the region filter. So fifth VRU stays H_M-ineligible: stopped is 43 boxes in 10 blocks, short of the ≥ 40 boxes in ≥ 15 blocks rule.

**Table v5-5 (VRU near, clean, fifth): AP differences**

| motion | boxes (blocks), auto / v5 | fusion pair C+R-GRT − C+R-CFAR, auto | v5 | radar-only pair R-GRT − R-CFAR-5, auto | v5 |
|---|---|---|---|---|---|
| moving | 95 (25) / 103 (26) | +0.04 [−0.01, +0.12] | +0.03 [−0.01, +0.11] | −0.22 [−0.39, −0.06] | −0.22 [−0.38, −0.06] |
| stopped | 33 (8) / 43 (10) | −0.29 [−0.44, −0.06] | −0.26 [−0.37, −0.07] | +0.00 [−0.03, +0.03] | +0.01 [−0.02, +0.03] |
| unknown | 56 / 38 | | | | |
| DiD_M | | +0.33 [+0.12, +0.47] descriptive | +0.29 [+0.12, +0.40] descriptive | −0.22 [−0.39, −0.06] descriptive | −0.23 [−0.38, −0.06] descriptive |

**VRU AP levels on fifth (v5):**

| column | stopped | moving |
|---|---|---|
| C | 0.64 [0.42, 0.80] | 0.89 |
| C+R-GRT | 0.51 [0.34, 0.70] | 0.96 |
| C+R-CFAR | 0.77 [0.57, 0.88] | 0.92 |
| C+R-CFAR-1 | 0.80 [0.60, 0.90] | 0.94 |
| R-GRT head | 0.01 | 0.25 |
| R-CFAR-5 head | 0.01 | 0.47 |
| R-CFAR occupancy-only head | 0.01 | 0.25 |

**Reading:**
1. **Fusing GRT costs AP on standing people.** Against C+R-CFAR the cost is −0.26 [−0.37, −0.07]; against C it is −0.13 [−0.25, +0.06]. Fusing CFAR does not cost AP: C+R-CFAR-1 − C is +0.16 [−0.03, +0.33]. Recall at 0.1 FP/frame was equal (§4), so the loss is in how standing people are scored, not in finding them. DiD_M is therefore positive, the opposite sign to H_M; fifth is ineligible, so this is descriptive.
2. **Radar alone on fifth.** R-CFAR-5 beats R-GRT on walking people (−0.22). Its Doppler and power channels account for it: R-CFAR-5 − occupancy-only is +0.22 [+0.10, +0.33] on movers and +0.00 on stopped people. Every radar-only head is at AP ≈ 0.01 on stopped people.

**Learned vs classical radar alone, by motion: R-GRT − R-CFAR-5 (v5 reading)**

| fold | VRU moving | VRU stopped | VRU DiD_M | vehicle moving | vehicle stopped | vehicle DiD_M |
|---|---|---|---|---|---|---|
| fifth | −0.22 [−0.38, −0.06] | +0.01 [−0.02, +0.03] | −0.23 [−0.38, −0.06] descriptive | +0.33 [+0.22, +0.42] | −0.06 [−0.26, +0.13] | +0.38 [+0.18, +0.60] contradicted |
| central | +0.02 [−0.06, +0.10] | +0.01 [−0.00, +0.02] | +0.01 [−0.07, +0.09] unresolved | +0.32 [+0.28, +0.36] | **+0.37 [+0.32, +0.41]** | −0.05 [−0.10, +0.00] unresolved |
| ptbreeze | +0.14 [+0.09, +0.20] | +0.02 [+0.01, +0.05] | +0.12 [+0.05, +0.18] contradicted | +0.63 [+0.60, +0.67] | **+0.23 [+0.13, +0.33]** | +0.40 [+0.30, +0.51] contradicted |

Stopped vehicles: 45 (21 blocks) on fifth, 755 (174) on central, 326 (86) on ptbreeze. Under v5 every fold is eligible for vehicles; for VRU, central and ptbreeze are eligible and fifth is not.

The audited labels change two cells:
- ptbreeze VRU becomes eligible (unknown share 0.44 → 0.34) and reads "contradicted"
- fifth vehicle becomes eligible (0.41 → 0.20) and reads "contradicted"

Every other point estimate moves by ≤ 0.06, and no sign flips.

**Reading: when is learned radar worth it?**
- **Stopped vehicles: yes.** R-GRT beats R-CFAR-5 by +0.37 AP on central and +0.23 on ptbreeze. On fifth, with 45 boxes, the difference is −0.06 and the interval is wide. GRT's advantage is not just a Doppler or movers effect.
- **H_M is not supported on any eligible cell.** It is contradicted on 3 cells (ptbreeze VRU, fifth vehicle, ptbreeze vehicle): GRT's gain over CFAR is *larger* on movers.
- **Stopped people: it does not matter.** No radar-only head finds them (AP ≤ 0.02 on every fold); the camera is what finds them (standing-vru).

Oddity, not interpreted: on central and ptbreeze vehicles, the occupancy-only CFAR head beats the 3-channel head (−0.10 to −0.39). That is a difference between trained heads, not a Doppler effect.

**For the oral.** Slides 22–24 hold. One nuance if asked: "fusion keeps the camera's detection" holds for recall. In AP, C+R-GRT ranks standing people lower than C (0.51 vs 0.64; the interval of the difference includes 0), and C+R-CFAR does not.

**Caveats.**
- Seed 0 only, and S0 only: 4.2's "same under S0–S3" was not checked.
- Eligibility is computed on S0 region truths; the registered share was stated on the candidate counts in `report.json`.
- The radar-only VRU stopped cells are at the floor.
- Eng should re-derive these numbers in the formal Phase 1 scoring once `motion-v5` is frozen.

## 5. Recommendation

1. Done (11/18): Po-Lin adjudicated the 8 misses, and VRU and vehicle both pass after adjudication (post-hoc).
2. Main freezes `motion-v5` (manifest with the adjudication file) before the first v5 motion AP, as 6.1 requires.
3. Done (11/18, §4b): ★1 and ★2. Two findings worth carrying into the paper:
   - Learned radar wins on stopped vehicles: R-GRT − R-CFAR-5 is +0.37 on central and +0.23 on ptbreeze.
   - H_M ("CFAR's Doppler helps movers") is contradicted on 3 eligible cells and supported on none.
   
   ★3 (Yihao, about 30 min) is not worth it: fifth's standing cell is limited by people (10 blocks), not by labels.
4. In the paper: "VRU motion labels failed the human-audit bar raw (0.75 [0.55, 0.88]) because the rater misread cyclists riding alongside the bike rig as stopped; after adjudication by a second human, 24/24 [0.86, 1.00]". Give both numbers.

## 6. Not done, caveats

- My reading of the 8 misses is a Claude reading (same family as Opus and Fable), not an independent rater. Po-Lin saw it before he adjudicated, so his answers are not blind to it.
- Wilson bounds are per class over the sample. Weighted rates are point estimates without an interval: the strata hold 1 to 13 items.
- The ≥ 40 boxes / ≥ 15 blocks eligibility rule was not computed. No evaluation-region (FOV) filter is applied in the count tables (it is applied in §4).
- `sbev.gate_v5.val_rows_v5` needs the nrdk submodule, which this worktree lacks, so it was run once from the main checkout's code (read-only). The row lists are saved as `labels/motion_v5/audit_yihao/val_rows_v5.json`.
- Nothing frozen was edited: the export, `consensus.json`, `audit_key.json`, `key.json`, det-v1 label sets and the scoreboard were read only. New files outside git: `labels/motion_v5/audit_yihao/{score_report.md, score_report.json, val_rows_v5.json, adjudication_polin_2026-11-18.json, nms_radii_v5_s0.json, motion_strata.log}`. §4b read the v5 `det.npz` of 7 columns on fifth and 3 on central / ptbreeze (3.4 MB each), read-only; nothing under `scoreboard_v5` was written. NAS reads: 8 item images (about 0.8 MB) and the small label and match tables; no caches.

## Reproduce

```bash
export IQ1M_DATA=/home/nas/Personal/Andy/data_s4 IQ1M_STRIDE=4
A=$IQ1M_DATA/labels/motion_v5/audit_yihao
nice -n 19 /home/nas/Personal/Andy/envs/grt/bin/python detect/motion_score.py $A/motion_audit_yihao-zhao_export_2026-11-17.json --key $IQ1M_DATA/labels/motion_v5/sheet/audit_key.json --out $A/score_report.md
nice -n 19 /home/nas/Personal/Andy/envs/grt/bin/python explore/motion_audit.py --export $A/motion_audit_yihao-zhao_export_2026-11-17.json --out docs/explore/motion-audit-assets --val-rows $A/val_rows_v5.json --adjudication $A/adjudication_polin_2026-11-18.json
# section 4b: NMS radii from the main checkout (sbev.gate_v5.choose_nms via eval/v5_score.Fold.nms; needs the nrdk submodule) -> $A/nms_radii_v5_s0.json, then
SCOREBOARD_ROOT=$IQ1M_DATA/scoreboard_v5 V5_ROOT=$IQ1M_DATA/scoreboard_v5 SCOREBOARD_PROFILE=v31 nice -n 19 /home/nas/Personal/Andy/envs/grt/bin/python explore/motion_strata.py --nms $A/nms_radii_v5_s0.json --out docs/explore/motion-audit-assets
```
