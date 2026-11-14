# Model-next: are the R-tok results sound, and is a new decoder, head or temporal model worth testing?

Explore lane, branch `explore/model-next`, 2026-11-15. **EXPLORATORY: development folds only (fifth, central, ptbreeze); CPU only; no GPU job was started; final folds were never loaded.** Nothing here changes a registered claim, a bar or a constant. Question from Po-Lin: "目前結果看起來都還可以嗎？如果證實出來還可以的話，值得再度嘗試改模型嗎？例如把現在的 BEV decoder 還有 head 改成 cross attention 或是加入 temporal information，值得測試嗎？或是有什麼 insight 可以幫助我們思考怎麼樣讓模型表現得更好，或是基於目前的失效模式來找解決方案。"

Provenance tags: `[sourced]` read from a file or a paper this session; `[own]` our computation from stored predictions and labels; `ASSUMED` our guess. Scripts: `analysis/model_next/` (section 8). Figures and full tables: `docs/explore/model-next-assets/`.

## 0. Verdict

1. **The R-tok result is solid for what it claims** (R-tok beats R-map, R-logits and the no-sensor prior on all three folds and both seeds, 24 of 24 labels). I re-ran the stored heads on CPU and reproduced the reported AP to within 0.001 (section 1). **It is thin in four places**: the ptbreeze vehicle margin over R-map (+0.031 [+0.01, +0.05] on seed 1), head-training variance (two seeds), a clear overfit of the head, and the absolute VRU AP.
2. **The low VRU AP is mostly not a model problem.** Near VRUs that are *stopped*, or seen while the *ego is stationary*, are almost never detected (recall 0.10 and 0.08), although the GRT map responds on most of them. Moving VRUs seen from a moving ego reach recall 0.77. 52 % of near-VRU ground truth carries at least one "hard" tag (stopped, ego < 0.3 m/s, VoxelNeXt-only, non-high Claude confidence, extent < 1.0 m) and has recall 0.20; the other 48 % have recall 0.65 (section 3). A single radar frame cannot separate a standing person from static clutter; the camera can. That is the project's own claim (C+R), not a defect to fix in the radar head.
3. **It is not token resolution, and not "the decoder is a bottleneck".** Localisation of true positives is 0.14 m median with no position-in-patch pattern (section 3.4); the decoder that makes the tokens is already a 4-layer cross-attention transformer (section 4). The head overfits instead: training loss 0.08 to 0.17 against a held-out loss of 6.7 to 8.5 that rises from step 2,000 (section 1).
4. **Temporal information has real, cheap signal.** A zero-parameter late fusion of R-tok scores across the previous cache row (0.2 s) raises near-VRU AP by +0.044 [+0.026, +0.066] on fifth, +0.031 [+0.020, +0.040] on central, +0.011 [+0.004, +0.017] on ptbreeze (CPU, section 3.5). Persistent misses (stopped people) are untouched.
5. **Recommendation.** Do not change the model before the 11/20 oral: no GPU is free, Table 5's R-tok row stays frozen, and the oral is better served by the failure analysis than by a new head. After the oral, test in this order (section 6): (a) a temporal R-tok variant on two folds (about 0.5 GPU-h), judged against the free late fusion; (b) a regularisation / early-stop variant (about 0.6 GPU-h); (c) only then a larger head or more training rows. **A cross-attention head is last**, because the evidence points at overfitting and at the objects themselves, not at head expressiveness.

## 1. Results health check

Sources: `data_s4/results/det_v1/rtok/rtok_report_seeds.md`, `eval/rtok_seeds.py`, `docs/designs/r-tok.md`, `docs/designs/v5-detection-first.md` (section 17.1), the v5 interim log `scoreboard_v5/logs/interim_fifth.log` (not reviewed, one fold, one seed, no CI).

**Solid.**

| Check | Result | Source |
|---|---|---|
| R-tok − R-map, VRU, S0, lower CI bound | s0: +0.20 / +0.21 / +0.12; s1: +0.30 / +0.21 / +0.13 (fifth / central / ptbreeze); `better` on every fold, S0–S3, both seeds | `[sourced]` rtok_report_seeds.md |
| R-tok − R-logits (same trunk, null-space information) | +0.18 to +0.47 VRU, +0.10 to +0.15 vehicle, all `better` | `[sourced]` |
| R-tok − prior | VRU +0.35 to +0.59, `better` everywhere | `[sourced]` |
| Reproduction | my CPU fp32 re-inference of the stored seed-0 heads, scored with a copy of the det-v1 matcher that I asserted equal to `match_frame` on 40 frames per fold, gives AP within 0.001 of the report: fifth R-tok VRU 0.540 vs 0.539, vehicle 0.908 vs 0.908; central 0.482 vs 0.482, 0.821 vs 0.821; R-logits 0.146 / 0.787 vs 0.146 / 0.787 | `[own]` `build_tables.py` |
| Spread over two seeds | R-tok VRU AP max − min 0.050 / 0.009 / 0.006; vehicle 0.005 / 0.010 / 0.011 | `[sourced]` |

**Thin.**

| Weak spot | Number | Why it matters |
|---|---|---|
| ptbreeze vehicle, R-tok − R-map | +0.069 [+0.04, +0.10] (s0), **+0.031 [+0.01, +0.05] (s1)**, mean +0.050 | The CI is above 0 but R-map's own seed spread on this fold is 0.027 and on fifth 0.056; a third seed could move the sign of "better" on this one cell. Say "R-tok is ahead on 3 of 3 folds", not "by 0.05". |
| Head-training variance | two seeds; each CI covers frame sampling only | A claim is made per fold on the 6-label rule; no seed variance is estimated. |
| R-logits − R-map has mixed signs | VRU `worse` on 2 folds, `unresolved` on ptbreeze; vehicle `better` on fifth, `worse` on the other two | R-tok − R-map therefore mixes trunk size, the 64×16 grid and the input. R-tok is a method row, as the design note says; it is not an ablation of the occupancy output. |
| Overfit | R-tok training loss 0.17 (fifth) / 0.08 (ptbreeze) at step 8,000, held-out loss on 256 selection rows 6.7 / 8.5, **rising from 3.6 / 5.7 at step 2,000**; R-logits the same (ptbreeze 0.05 vs 9.0) | `[sourced]` `head_log.jsonl`. A rising loss on an over-confident head does not prove a falling AP, but training rows are about 5,000 frames of 3 locations for a 1.4 M-parameter head. |
| Absolute VRU AP | 0.54–0.59 / 0.48 / 0.36 (fifth / central / ptbreeze) | Explained mostly by section 3, not by the head. ptbreeze: 30 % of its near VRU are seen from a stationary ego (recall 0.08). |
| Counts | near counted VRU: fifth 184, central 671, ptbreeze 786 (`[own]`, S0, 0–10 m) | fifth's CI is about ±0.17 on AP. |
| Disclosure | the probes that motivated R-tok were scored on these same folds with other labels (`r-tok.md` §1) | Development folds are exploratory; final folds stay closed. |

**v5 interim, fifth, seed 0** (unreviewed, no CI; absolute S0 AP computed with `eval/v5_score.Fold`, the log itself holds only differences). `[own]`
`C` = camera only, `C+R` = C+R-GRT. Radar-only R-tok is shown for context: it is a different pipeline (3 other locations), clean radar, no CI.

| Regime (VRU AP) | near C | near C+R | far C | far C+R |
|---|---|---|---|---|
| clean | 0.792 | 0.854 | 0.331 | 0.554 |
| night S1 / S2 / S3 / S4 | 0.792 / 0.685 / 0.437 / **0.141** | 0.856 / 0.819 / 0.689 / **0.481** | 0.317 / 0.255 / 0.137 / 0.026 | 0.547 / 0.523 / 0.334 / 0.149 |
| rain S1–S4 (radar degraded) | 0.762 / 0.732 / 0.688 / 0.409 | 0.848 / 0.785 / 0.687 / 0.510 | 0.297 / 0.250 / 0.253 / 0.141 | 0.429 / 0.335 / 0.263 / 0.143 |
| snow S1–S4 | 0.772 / 0.700 / 0.646 / 0.569 | 0.828 / 0.787 / 0.716 / 0.626 | 0.309 / 0.262 / 0.197 / 0.152 | 0.440 / 0.383 / 0.315 / 0.237 |

Three readings, none of them claims: (i) the camera is near saturation at 0–10 m on clean fifth (0.79), so the radar adds +0.06 there and +0.22 at 10–22 m; the radar's value is at range and when the camera fails (night S4: +0.34). (ii) The legacy R-GRT head inside D3 sits near 0.20 (C+R-GRT minus the logged `cr_grt-r_grt` difference of 0.653 at clean), far below radar-only **R-tok at 0.54 / 0.59 on the same fold**; at night S4 radar is clean by construction and C+R-GRT (0.481) is below R-tok. D3 as registered uses the R-GRT head, so it is unaffected, but a reviewer who compares against the best radar-only head would see the C+R-GRT point estimate *below* radar-only at night S4. Different pipelines, one fold, no CI: a risk to prepare an answer for, not a result. (iii) In mud S3 the log shows `cr_grt − c = −0.178` (fusion below camera when the radar degrades), the "network follows the failing radar" pattern of section 8 of the v5 design.

## 2. Method of the failure analysis

`[own]` For each dev fold, seed 0, the stored R-tok, R-logits and R-map heads were run on CPU (fp32, nice 19, 8 threads) on the fold's 10,115 det-v1 test rows (R-map included for the clean slices). Detections were post-processed with each head's selected NMS radius and matched with a copy of `eval/det_score.match_frame` that also records the reason for every non-match (asserted identical to `match_frame`'s entries). Each counted truth carries: range, size, teacher source and class, Claude confidence, visible extent `e`, Amendment A motion label (`results/v4_amend/motion_labels`), ego speed (pose, ±0.2 s), the maximum GRT probability inside the grown footprint, CFAR point counts (1 and 5 sweeps), crowding. The **operating point** is the score per head and class that gives 0.1 false positives per frame over all ranges *on the test rows themselves* (descriptive; Table 5's own threshold is chosen on validation rows). Rates carry 95 % 10 s block-bootstrap intervals. No outcome words.

## 3. What the failure modes say

### 3.1 Range

![recall by range](model-next-assets/figures/recall_by_range.png)

R-tok and R-map, all folds pooled (AP per range bin; recall at each head's own operating point; "found" = any detection within the match radius):

| class | range m | n GT | R-tok AP | R-tok recall@op | R-tok found | R-map AP | R-map recall@op | R-map found |
|---|---|---|---|---|---|---|---|---|
| VRU | 0–2.5 | 160 | 0.57 | 0.49 | 0.67 | 0.54 | 0.24 | 0.81 |
| VRU | 2.5–5 | 405 | 0.46 | 0.47 | 0.60 | 0.26 | 0.28 | 0.68 |
| VRU | 5–7.5 | 530 | 0.35 | 0.37 | 0.49 | 0.14 | 0.18 | 0.61 |
| VRU | 7.5–10 | 546 | 0.38 | 0.39 | 0.51 | 0.10 | 0.15 | 0.58 |
| VRU | 10–15 | 712 | 0.36 | 0.41 | 0.56 | 0.08 | 0.12 | 0.62 |
| VRU | 15–22.4 | 371 | 0.10 | 0.21 | 0.33 | 0.01 | 0.01 | 0.37 |
| vehicle | 0–2.5 | 622 | 0.93 | 0.78 | 0.93 | 0.98 | 0.52 | 0.98 |
| vehicle | 2.5–5 | 1738 | 0.94 | 0.86 | 0.95 | 0.92 | 0.60 | 0.96 |
| vehicle | 5–7.5 | 1176 | 0.81 | 0.70 | 0.87 | 0.66 | 0.45 | 0.95 |
| vehicle | 7.5–10 | 1357 | 0.79 | 0.67 | 0.85 | 0.58 | 0.44 | 0.94 |
| vehicle | 10–15 | 1827 | 0.51 | 0.45 | 0.77 | 0.30 | 0.20 | 0.89 |
| vehicle | 15–22.4 | 556 | 0.10 | 0.16 | 0.45 | 0.07 | 0.04 | 0.78 |

R-tok's VRU recall is flat from 2.5 to 15 m and collapses only beyond 15 m, so the near-range VRU deficit is not a range effect. Vehicles are found (0.77 at 10–15 m) but ranked low there: AP 0.51 against found 0.77. R-map *finds* more near VRUs than R-tok (0.81 vs 0.67 at 0–2.5 m, 0.62 vs 0.56 at 10–15 m) and ranks them far worse: its VRU AP drops from 0.54 at 0–2.5 m to 0.08 at 10–15 m while R-tok's stays at 0.35–0.46. R-tok's gain over R-map is a gain in separating objects from clutter, not in finding peaks.

### 3.2 Where the misses are: the head or the map?

Near VRUs (0–10 m), 963 misses of 1,641. Head-independent measure: the maximum GRT probability inside the box.

| GRT map in the box | n GT | R-tok recall | R-map recall | R-logits recall |
|---|---|---|---|---|
| < 0.05 | 72 | 0.01 | 0.00 | 0.00 |
| 0.05–0.3 | 186 | 0.06 | 0.03 | 0.01 |
| 0.3–0.7 | 358 | 0.24 | 0.06 | 0.04 |
| ≥ 0.7 | 1,025 | 0.57 | 0.29 | 0.20 |

![recall by map response](model-next-assets/figures/recall_by_map_response.png)

62 % of the VRU misses (596 of 963) have a *strong* map response (≥ 0.5): GRT sees something there and R-tok still does not output a person. What R-tok did on all 963 misses: no peak ≥ 0.01 within the 1.0 m radius 55 %; a peak of the other class (vehicle head) 21 %; a peak below the operating score 20 %; removed by NMS 3 %; consumed by a neighbouring truth 1 %. (Vehicles, 1,189 misses of 4,893: 58 % below the operating score, 38 % no peak.) So the typical VRU miss is **"GRT responds, the head decides it is not a pedestrian"**, a classification problem on static returns, not a localisation or resolution problem. Where the map is strong (≥ 0.7), R-map reaches 0.29 and R-tok 0.57: the token head recovers about half of what the map head throws away, and the other half is still thrown away.

### 3.3 The dominant factor: motion and ego speed

![motion x ego](model-next-assets/figures/motion_ego.png)

Near VRUs, R-tok recall by Amendment A motion label and ego speed (`[own]`, 95 % block bootstrap in `tables_miss.md`):

| motion label | ego < 0.3 m/s | ego 0.3–1.2 | ego ≥ 1.2 m/s |
|---|---|---|---|
| moving | 0.21 (n=67) | 0.13 (n=68) | **0.77** (n=557) |
| stopped | **0.03** (n=118) | 0.14 (n=14) | **0.14** (n=198) |
| unknown | 0.06 (n=53) | 0.10 (n=41) | 0.35 (n=525) |

With the ego moving at ≥ 1.2 m/s, **moving VRUs 0.77, stopped VRUs 0.14, with the same GRT map response (median 0.93 vs 0.80)**. Per fold, moving VRUs: fifth 0.94, central 0.84, ptbreeze 0.36; stopped: 0.12 / 0.17 / 0.03. ptbreeze is a bike trace with stops: 238 of its 786 near VRU lie on rows with ego < 0.3 m/s (recall 0.08, half of them labelled stopped). R-map has the same shape at lower levels (moving 0.36, stopped 0.07, pooled over folds and ego speeds). Dropping stopped ground truth lifts R-tok's recall from 0.41 to 0.49, keeping only moving ones gives 0.66, dropping stationary-ego rows 0.47. Weather leaves the stopped floor where it is: R-tok under rain S1 / S3, moving 0.49 / 0.31, stopped 0.09 / 0.08 (section 3.6).

The "hard" tags compound. VRU ground truth with none of {stopped, ego < 0.3 m/s, VoxelNeXt-only source, Claude confidence not `high`, visible extent < 1.0 m} (48 %, n = 783) has recall **0.65**; with any of them (52 %, n = 858) **0.20**. Single tags: stopped 0.10 (20 % of GT, 31 % of misses), ego < 0.3 m/s 0.08, VoxelNeXt-only 0.08 (n = 118; 7 % of GT), non-high Claude confidence 0.14 (15 % of GT), extent < 1.0 m 0.25 (26 % of GT). The tags overlap and are not independent. Crowding also costs: alone 0.48, one other person within 2 m 0.34, two or more 0.21.

Two readings, both honest. (a) Physical: a standing person has no Doppler and the same range-azimuth footprint class as a pole or a bush, and a single frame has nothing else. The labels are camera-confirmed (Claude), so camera sees them and radar does not; this **is** the C+R argument and should be stated as such. (b) Label-side: VoxelNeXt-only and non-high-confidence boxes are the ones the teacher is least sure about, and R-tok recalls almost none of them; part of that may be label noise. S0 counts them; the stratified table is the disclosure.

### 3.4 Token resolution

True positives (VRU, 0–10 m, n = 872): median |range error| 0.139 m, median |lateral error| 0.150 m, 90th percentile 0.42 / 0.47 m, against a 1.0 m match radius and a 1.4 m range patch. |range error| by position inside the range patch is 0.115–0.178 m (patch edge 0.178, middle 0.115: a small seam effect of about 0.05 m); recall by range phase and by azimuth phase is flat within sampling noise.

![patch phase](model-next-assets/figures/patch_phase.png)

**No evidence that the 64×16 token grid limits detection.** A sub-patch or range-aware output design would not address a failure mode that is visible here.

### 3.5 Single-frame sparsity and temporal persistence

Test rows are 4 cache rows (0.8 s) apart; the token cache holds every cache row (0.2 s). Two measurements.

*Persistence at 0.8 s* (links of the same class within the Amendment A gate, ego-compensated; 837 of 1,641 near VRU have a neighbour). P(hit | neighbour hit) 0.59, **P(hit | neighbour miss) 0.13**: misses are persistent, and only 18 % of linked VRU misses have a hit on the neighbouring row. Recall if a hit on a neighbouring row counted: 0.41 → 0.48 (±0.8 s) → 0.50 (±1.6 s). For vehicles 60 % of linked misses have a hit neighbour (0.76 → 0.88 → 0.91): their misses flicker, their problem is score ranking, and AP is already 0.83–0.91.

*Late score fusion at 0.2 s* (`[own]`, `temporal_rescore.py`, no training, beta fixed to 0.5 and 1.0 before looking): add beta × the best same-class score of the previous cache row within a world-frame gate (VRU 1.0 m, vehicle 2.5 m); the scorer's own matching on the new scores. This needed R-tok detections on the neighbouring rows (CPU inference, `infer_neighbours_cpu.py`).

| fold | near-VRU AP, one frame | + previous row (0.2 s), beta 0.5 | + previous and next row, beta 0.5 | + previous row at 0.8 s |
|---|---|---|---|---|
| fifth | 0.540 | +0.044 [+0.026, +0.066] | +0.053 [+0.034, +0.077] | +0.014 [−0.001, +0.031] |
| central | 0.482 | +0.031 [+0.020, +0.040] | +0.037 [+0.027, +0.049] | +0.015 [+0.005, +0.023] |
| ptbreeze | 0.356 | +0.011 [+0.004, +0.017] | +0.016 [+0.008, +0.024] | +0.004 [+0.001, +0.008] |

Vehicle AP moves by −0.005 to +0.006 at 0.2 s (beta 1.0: `tables_temporal_rescore.md`). Reading: flicker costs a little VRU AP and a trivial temporal filter recovers about +0.03 on the two folds with moving ego; it recovers nothing where the ego is stationary or the person stands still (ptbreeze). This is a late fusion of detections (a tracker without a track); a model that integrates the *signal* over frames is a different, untested thing. Caveat: seed 0, one head, intervals cover frame sampling only; two-sided use needs the next frame (not causal).

### 3.6 False positives, label noise, weather

False positives at the operating point (R-tok): 1,011 per class by construction (0.1 per frame). VRU: **72 % have no teacher candidate within 2.5 m**; 10 % sit on a labelled object of the other class, 7 % on a labelled same-class object (offset), about 12 % on unresolved, `other`, `reflection`, `depiction` or `unclear` candidates, 1 % duplicates; 45 % are inside 10 m. Of the no-candidate VRU FPs 28 % have GRT map ≥ 0.5 at the spot (radar sees something that no LiDAR candidate explains) and 37 % have map < 0.1 (context hallucination). So **label ambiguity explains roughly a tenth of VRU false positives, not most**; most are either radar returns the LiDAR teacher cannot confirm (28 % of the 72 %) or head errors. Vehicles: 83 % have no candidate, map ≥ 0.5 at 13 % of them.

Weather (R-tok and R-map, clean-trained, v5 simulator, seed 0, three folds pooled; `weather_strata.py`; the registered scoring is the weather run's, this is a stratified companion on the rows it had inferred when I looked: rain S1, S3, snow S2):

| condition | head | VRU AP | VRU recall (own 0.1 FP/frame) | moving | stopped | vehicle AP |
|---|---|---|---|---|---|---|
| clean | R-tok / R-map | 0.41 / 0.17 | 0.41 / 0.20 | 0.66 / 0.36 | 0.10 / 0.07 | 0.87 / 0.76 |
| rain S1 | R-tok / R-map | 0.24 / 0.07 | 0.31 / 0.09 | 0.49 / 0.15 | 0.09 / 0.05 | 0.71 / 0.62 |
| rain S3 | R-tok / R-map | 0.12 / 0.03 | 0.19 / 0.06 | 0.31 / 0.06 | 0.08 / 0.03 | 0.49 / 0.47 |
| snow S2 | R-tok / R-map | 0.35 / 0.13 | 0.38 / 0.15 | 0.59 / 0.26 | 0.10 / 0.06 | 0.80 / 0.72 |

R-tok loses about a quarter of its VRU recall at rain S1 and half at S3 (R-map: 0.20 to 0.09 to 0.06); moving VRUs carry the loss, stopped ones are already at the floor.

## 4. Literature

Every row was opened or seen in search results this session by me (web search) or by a fetch agent. "Numbers" says what I could confirm. **Nothing below is cited from memory.**

| Paper | URL | What it shows (verified part) | Numbers status |
|---|---|---|---|
| Huang et al., *Towards Foundational Models for Single-Chip Radar* (GRT), ICCV 2025 | arxiv.org/abs/2509.12482 | The model whose decoder tokens R-tok reads; raw-radar input. | Existence, authors, venue verified by search. **Own code reading** (`GRT/nrdk/src/nrdk/models/grt.py`, `iq1m-checkpoints/occ2d/small/model.yaml`): the occ2d decoder is a learned query grid cross-attending to the encoder tokens through `nn.TransformerDecoder` (4 layers, 8 heads, d 512); R-tok's 64×16×512 tokens are that decoder's output. |
| Peng et al., *MoRAL*, arXiv 2025 | arxiv.org/abs/2505.09422 | Table III, 4D radar only, PointPillars, View-of-Delft: Pedestrian AP entire area / corridor 29.05 / 34.95 (1 frame), 29.87 / 36.18 (3), 30.74 / 37.01 (5). Stacking frames stretches moving objects into a "tail". | Verified by fetch (Table III, text). Radar-LiDAR fusion paper; the radar-only table is an ablation. |
| Musiat et al., *RadarPillars*, ITSC 2024 | arxiv.org/abs/2408.05020 | Table I, Pedestrian AP25 entire area / corridor, RadarPillars: 35.5 / 47.1 (1 frame), 39.2 / 51.4 (3), 38.6 / 52.3 (5). Decomposing compensated radial velocity into x/y is the best velocity feature (+3.8 mAP, text). | Fetched; Table I verbatim, the +3.8 row identification is inferred by the fetcher. |
| Li et al., *M³Detection*, arXiv 2025 (journal version listed as T-ITS 2026) | arxiv.org/abs/2510.27166 | Camera + 4D radar, multi-frame trajectory-level fusion on a single-frame baseline (HGSFusion), VoD: Pedestrian +10.23 (entire area) / +12.57 (corridor), Cyclist +3.46 / +0.76. | Gains read from a model-extracted summary of the page; I checked that each equals the table difference. Not radar-only; different baseline. |
| Chu et al., *RaCFormer*, CVPR 2025 | arxiv.org/abs/2412.12725 | Table 4, nuScenes val, radar + camera: BEV concat 35.9 mAP / 42.7 NDS; deformable attention 38.6 / 45.1; queries on BEV 40.5 / 47.6; queries on BEV + image view 43.6 / 51.7. Also circular (polar) query initialisation and a Doppler-based temporal radar BEV encoding. | Table 4 read verbatim; polar-init numbers from a summary (not used). The decoder change is bundled with the fusion change; this is not a same-feature head ablation. |
| Bai et al., *TransFusion*, CVPR 2022 | arxiv.org/abs/2203.11496 | Transformer-decoder detection head (heatmap-initialised queries, soft association). | Existence and design verified. **The head-versus-CenterPoint ablation numbers (reported by the scan agent as +2.6 / +4.2 mAP) were not confirmed: the PDF was unreadable to my fetch. Not relied on.** |

Seen only as names (no numbers used): CRN, RCBEVDet, BEVDet4D, StreamPETR, TransRadar, SRFF, Radical. Not verified and left out: any claim about RADIANT, RadarFormer, RaTrack, Sparse4D-Radar, MVFAN.

**What the literature supports, and what it does not.** (1) Multi-frame radar helps pedestrians in sparse-point-cloud detectors, by about +1.7 to +2.1 AP (MoRAL radar-only, 1 → 5 frames) and +3.7 AP at 3 frames (RadarPillars), and more in radar-camera fusion (M³Detection), but saturates by 3 to 5 frames and smears movers unless compensated. That is the same order as the +0.03 of my late fusion. (2) Query-based decoders beat concat or deformable-attention fusion on nuScenes (RaCFormer), but the change is bundled with fusion; **I found no radar-only, same-features, per-class ablation of a cross-attention head against a conv head**, and none of a frozen radar-transformer probe. So "cross attention gives +X on our features" has no direct support. (3) Our decoder already is cross-attention (own code reading).

## 5. Candidates, ranked

GPU-h are measured R-tok ledger costs scaled up: R-tok training 8,000 steps 0.16 to 0.24 GPU-h (ledger: 743 s central, 853 s fifth), R-logits 0.11, plus a few minutes of selection and scoring `[sourced]`. "Gain" is ASSUMED unless a measurement is cited. "Breaks protocol" is read against det-v1 Amendment 3 (heads train on the other dev locations' labels, clean radar, single frame) and the v5 columns.

| # | Candidate | Failure mode it targets | Evidence | Expected gain (near-VRU AP) | GPU-h | Breaks frozen protocol / v5 comparability | Risk to oral / paper |
|---|---|---|---|---|---|---|---|
| 1 | **Temporal R-tok**: tokens of rows t and t−1 (0.2 s) stacked, ego-compensated by the pose | flicker; isolated misses; static-clutter false positives | free late fusion already gives +0.044 / +0.031 / +0.011 (3.5); persistent misses are not helped (P(hit given neighbour miss) 0.13) | learned fusion: +0.03 to +0.08 on fifth and central, ≈ 0 on ptbreeze (ASSUMED, floor is the late-fusion number) | 0.5 (fifth, central, seed 0) to 0.8 (three folds) | Single-frame becomes two-frame: a new method row, not a replacement for R-tok. v5 already has a 5-frame control (GRT-5), so the asymmetry is defensible. Movers smear if not compensated (MoRAL). | Low if run after the oral and labelled exploratory. Medium if it displaces the frozen R-tok row in Table 5. |
| 2 | **Regularise / shorten R-tok** (2k / 4k steps, larger weight decay, dropout) | overfit: train loss 0.1 vs held-out 6.7–8.5, rising from step 2,000 | head logs (section 1) | 0 to +0.03 (ASSUMED); the main value is knowing whether capacity can be added at all | 0.6 (ptbreeze + central × 2 variants) | Changes recipe item 11: a variant row. Choose by the selection-row AP in `selection.json`, never by test AP. | Low. Cheap and informative whatever it returns. |
| 3 | **More training rows** (the 31 GRT traces with VoxelNeXt boxes, Explore B1) | overfit at the root: 4,900–6,300 training rows | gap above; but VoxelNeXt-only truth is recalled 0.08, so teacher-only labels differ from the audited ones | +0.03 to +0.10 (ASSUMED, wide) | about 2.5 (B1 1.7 + heads) | **Yes**: Amendment 3 fixed `det-gt-v1-dev` as the only training label set; it needs an amendment and Po-Lin's decision | High: changes the label story weeks before the freeze. After the oral only. |
| 4 | **Global-attention / cross-attention head** over the 1,024 tokens (2 transformer layers, d 128) or DETR-style queries | context for "pedestrian vs static clutter" | none in the failure modes (localisation fine, miss = classification); literature has no radar same-feature ablation; head overfits already | ≤ +0.03 (ASSUMED) and may be negative | 1.0 (3 folds × 1 variant); 2–3 if encoder tokens are cached (extra export about 0.2 plus disk) | A new method row | Medium: spends the compute the above would use, answers a question the data do not ask |
| 5 | **Head or loss change for class confusion**: one softmax over {none, VRU, vehicle} instead of two sigmoid heatmaps | 21 % of VRU misses carry a vehicle-class peak | miss anatomy (3.2); riders are not over-represented in them (11 % vs 12 %) | 0 to +0.02 (ASSUMED) | 0.25 per fold-run | Variant row | Low, low value |
| 6 | **C+R-tok fusion** (R-tok features into Simple-BEV) | radar branch inside fusion is weaker than radar-only R-tok (section 1) | 0.54 vs 0.48 at night S4 on fifth | unknown | 13 per column-fold plus token export for the fusion frames (about 0.7) | **Yes**: feature-level fusion is a stretch non-goal, and no v5 column is comparable | High; after Phase 1 and only on Po-Lin's decision |
| 7 | Doppler-specific tokens (GRT `vel` decoder tokens added) | stopped vs moving | stopped VRUs have no motion to read | ≈ 0 for stopped, small for moving (already 0.77) | about 1 | New cache and head | Low value |
| 8 | Range-aware anchors, sub-patch outputs | resolution | none (3.4): error 0.14 m, no phase pattern | 0 | – | – | Do not spend |
| 9 | Label fixes | label noise | VoxelNeXt-only 0.08, non-high confidence 0.14, 12 % of FPs on ambiguous candidates | – | 0 | **Yes**: det-v1 is frozen | Report the strata (3.3); do not change S0 |

## 6. Recommendation

**Is it worth changing the model? Not now, and not by making it bigger.** The data say the head is overfit and that the hard cases are objects a single radar frame cannot separate from clutter. A larger or cross-attention decoder does not address either, and the literature has no same-feature evidence for it. The one thing with a measured, free signal is temporal information at 0.2 s.

**Before 11/20 (CPU only, nothing new on GPU):**
1. Put the stopped / stationary-ego / label-provenance strata in the oral as the explanation for the VRU AP and for why C+R is needed (these are `[own]` descriptive; label them exploratory).
2. State the radar-only-versus-fusion point (section 1, reading ii) as a prepared answer, not a result.
3. Keep R-tok's frozen configuration as Table 5's row. Do not add a variant to the oral's numbers.
4. Ask a third R-tok seed only if the ptbreeze vehicle margin is going to be quoted as a number.

**After 11/20, in this order, each a separate Explore run, each judged against the same seed-0 R-tok with the paired block bootstrap, selection by the selection rows only:**
1. **Temporal R-tok on fifth and central, seed 0 (about 0.5 GPU-h).** Success: its paired gain over R-tok is above the free late-fusion gain (about +0.04 fifth, +0.03 central), lower bound above 0. If it only matches the late fusion, drop it and report the zero-parameter filter instead.
2. **Regularised R-tok (about 0.6 GPU-h).** Success: selection-row VRU AP up on both folds. If yes, capacity may be worth adding (candidate 4); if no, the overfit is not what limits AP and candidates 3 and 4 lose their case.
3. Only then decide between candidate 3 (needs an amendment) and candidate 4.

**Smallest decisive experiment for the top item.** `detect/rtok.py` train/score with the stem widened to 1,024 + 2 channels and the second input the token map of cache row r − 1 from `TOK_DIR` (all rows are cached; ego shift of ≤ 0.3 m at 1.4 m/s is under a patch, so no warp is needed for a first test), same recipe, rows, labels and selection; fifth and central, seed 0, 2 × 0.25 GPU-h; scored with `det_score` and compared with R-tok seed 0 under one set of bootstrap weights. It needs no new data and no GPU hour beyond 0.5; it is below rule 7's 1 GPU-h line, but all four GPUs are busy until the v5 Phase 1 jobs end, so it waits.

## 7. Not done, and caveats

- Seed 0 only for the failure analysis; R-tok seed 1 was not re-inferred. Block-bootstrap intervals cover frame sampling, not head variance.
- Operating point chosen on the test rows (descriptive); thresholds at Table 5's validation-chosen point would shift recall levels, not the strata contrast.
- Motion labels exist for OpenBox-tracked boxes only (VoxelNeXt-source boxes are `unknown` by construction) and exist mainly for near boxes; the "stopped" label is a ≤ 0.3 m/s track speed, not a ground-truth stillness.
- The ego-speed dimension is confounded with fold (ptbreeze is the bike trace with stops). The motion × ego table (3.3) is the cleanest cut I could make; I cannot separate "stopped person" from "stationary radar" for the 118 stopped-with-stationary-ego boxes.
- Late fusion: seed 0, one head, beta two values pre-fixed; a learned temporal model could be better or worse, and mover smear was not measured separately.
- R-map is included for the clean range, map-response and motion slices (seed 0); the temporal persistence and late-fusion tests are R-tok only.
- v5 interim numbers are unreviewed, one fold, one seed, no CI. Weather numbers are the rows that had been inferred (rain S1, S3, snow S2), not the registered run.
- Final folds and Tartan / AOP data were not touched. `GRT/nrdk` was read, not edited. No existing pipeline file was modified.

## 8. Reproduce

All CPU, `nice -n 19`, `IQ1M_DATA=/home/nas/Personal/Andy/data_s4 IQ1M_STRIDE=4`, GRT env python.

```bash
bash analysis/model_next/run_infer.sh                                   # clean R-tok / R-logits / R-map detections -> data_s4/explore/model-next/dets
python analysis/model_next/infer_neighbours_cpu.py --fold fifth --offsets -1 1   # neighbour rows for the 0.2 s late fusion (per fold)
python analysis/model_next/build_tables.py --fold fifth --seed 0 --kinds rtok rmap rlogits   # per-truth / per-detection tables (per fold; --weather rain_s1 for a condition)
python analysis/model_next/report.py --out docs/explore/model-next-assets      # tables.md, results.json, figures
python analysis/model_next/miss_anatomy.py --out docs/explore/model-next-assets
python analysis/model_next/temporal_rescore.py --out docs/explore/model-next-assets
python analysis/model_next/weather_strata.py --conds clean rain_s1 rain_s3 snow_s2 --out docs/explore/model-next-assets
python analysis/model_next/v5_absolute_ap.py --out <json>                    # needs the v5 env variables of scripts/v5_interim_contrast.py
```

`failure_lib.py` holds the traced matcher (with `check_against_match_frame`) and the per-fold context. Outputs outside the repo: `data_s4/explore/model-next/{dets,tables,logs}`.
