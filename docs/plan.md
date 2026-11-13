# Fall 26 Plan — MSCV Capstone Part II

Mirror of the Notion page [Fall 26 Plan](https://app.notion.com/p/3e3503add8a68161a1a3cf75478cef08). Keep both in sync: edit here with a changelog line, then make a targeted edit in Notion.

> Status: Active (kick-off done 9/28) · Last updated: 2026-10-01

## Changelog
- 2026-11-12 — Added (Po-Lin asked, via main): **v5 target tables** (Tables v5-1 to v5-7) under "Expected results", drawn in the style of Tables 0–5 from `docs/designs/v5-detection-first.md`. The expectations in them are guesses, not bars; the v5 bars and `configs/v5_detection.yaml` are unchanged. Tables 0–5 are now labelled Chamfer-era history.
- 2026-11-10 — Decided (Po-Lin, "Approve amend", via main): **Protocol v4 Amendment A** (`docs/designs/v4-amendment-strata.md`, `configs/v4_strata.yaml`): after the Track A KILL (C1, C2), keep C1 as the reported test and add a pre-registered secondary, "for which case is CFAR good enough without GRT" (strata class x distance x motion x condition on the development folds, a "good enough" rule with a 0.05 AP margin), with controls C+R-RA, CFAR 1 sweep, an R-CFAR box head, a no-sensor prior row and latency; ~50 GPU-h, ESTIMATE. Results are dev-fold findings unless Po-Lin approves final-fold confirmation by 11/20.
- 2026-11-09 — Result (Track A, Protocol v4, PR #16): **C1 clean, C1 degraded and C2 are KILL on the three development folds** (fifth, central, ptbreeze; seed 0). C1 clean: C+R-GRT minus C+R-CFAR -0.001 / +0.004 / -0.095 m (only ptbreeze excludes 0); C1 degraded: mCE 0.872 / 1.010 / 0.904 but the worst row is worse on every fold; C2: 12 / 13 / 9 of 21 rows (bar 19). Final folds not touched. Details: `docs/v4-trackA-results.md`.
- 2026-11-08 — Dropped (Po-Lin): the **radome capture** (`docs/designs/radome-validation.md`) is not run. No claim changes.
- 2026-11-07 — Decided (Po-Lin, via main): **paper target is a CVPR 2027 workshop paper; Protocol v4 adopted** (`docs/experiments.md`, revision 3 plus the 5-sweep change for C+R-CFAR): Simple-BEV (official code, MIT) with GRT's occupancy output against CFAR radar as the radar input, trained on clean data and tested zero-shot on v3.2 radar degradation; claims C1 (GRT beats CFAR) and C2 (C+R no worse than its best single sensor in ≥ 19 of 21 rows). **CAPRA and our own heads become appendix only.** Timeline to 12/7: fifth by about 11/10, all three folds by about 11/16, C3 and Track B to be approved before 11/23 and run 11/25–11/29, poster / video / website 12/7. Budget for the first package 157 GPU-h (approved).
- 2026-11-07 — Decided (Po-Lin, "全照建議", via main): **the v3.1 claim gate is adopted as proposed, at `cd_min`** (logic unchanged; gate states at F-max and R1 stay unadopted). Labels updated in `docs/experiments.md`, `docs/baselines-clean-split-results.md`, `docs/designs/baselines-clean-split.md` and the v3.1 report generator.
- 2026-11-07 — Explore branches `claude-label-check` and `detection-semantics` archived as tags `archive/explore-claude-label-check` and `archive/explore-detection-semantics` (main).
- 2026-11-07 — In progress: **radar degradation protocol v3.2** (`docs/experiments.md`, branch `eng/radar-v32`), from the Research audit "Radar degradation audit vs sources": noise-floor estimator fixed against its own docstring (it sat 1.6–3.1 dB above the thermal floor, so all clutter and restored noise were too strong), mud cover losses from Kang et al.'s 77–78 GHz columns (S1 6 → 2 dB), mud S4 labelled extrapolated, rain radome film and every phase error labelled ASSUMED, a rain S4 cover 0 vs 8 dB sensitivity row added, and the radome validation protocol (`docs/designs/radome-validation.md`) committed before the Tianshu capture. Rerun not started: its GPU-h estimate waits for Po-Lin (rule 7). No claim changes.
- 2026-11-09 — Decided (Po-Lin, relayed by main): **R-tok, an extra Table 5 method** (a box head on GRT's frozen decoder tokens), budgeted ≤ 6 GPU-h, with controls R-logits (same trunk on `Wt + b`), the R-map head and the no-sensor prior, trained on the frozen det-v1 labels by location (Amendment 3). Clean row only, radar only. Design and pre-registered outcomes: `docs/designs/r-tok.md`. Training waits for the `det-gt-v1-dev` freeze.
- 2026-11-07 — Decided (Po-Lin, in the det-v1 session): **det-v1 Amendment 4.** Yihao's batch 1 missed the gold gate (6 of 10, needs 9: two in-vehicle occupants, two hard pedestrians); Po-Lin keeps the second rater, batch 1 stays in use, later batches (2–6, in progress) keep their own gate. `docs/designs/detection-protocol.md` §8.
- 2026-11-07 — Decided (Po-Lin, in the det-v1 session): **det-v1 Amendment 3.** Table 5's box heads train on the frozen det-v1 labels of the other development locations (split by location, never on the scored trace) instead of VoxelNeXt boxes; replaces D2. Reason: B2 showed the training target alone moves the CAPRA − R gap by about 0.05 AP. GPU for the heads (≈ 14 GPU-h at seed 0) still needs Po-Lin's OK. `docs/designs/detection-protocol.md` §8.
- 2026-11-06 — Decided (Po-Lin, "都照建議 go", via main): **detection protocol det-v1** for Table 5 (`docs/designs/detection-protocol.md`, PR #10). Classes VRU + vehicle; GT = OpenBox teacher boxes plus VoxelNeXt-only candidates, labelled blind by Claude (`high` accepted), Po-Lin reviews uncertain VRU within 10 m (cap 800), two blind audits; vehicle matching within 2.5 m of the GT footprint, VRU centre within 1 m; AP in 0–10 m primary, recall at 0.1 FP per frame, occluded-VRU and in-sector recall, no-sensor prior with skill; detection heads must not train on OpenBox or Claude output (VoxelNeXt target; a one-fold coupling check decides how many heads are retrained, Po-Lin's call). Replaces the non-goal "no hand-labelled 3D box dataset" (below), amends Protocol v3 item 11 (`docs/experiments.md`) and reverses the 10/16 "take OpenBox as correct". Approved budget: Phase A (CPU, ≈ 0.4 GPU-h, ≈ 1,800 Claude labels via Claude Code agents) and the coupling check (≈ 5 GPU-h).
- 2026-11-05 — Decided (Po-Lin): **Protocol v3.1, clean split** (`docs/experiments.md`, `docs/designs/baselines-clean-split.md`): no development-fold run trains, validates or picks a threshold on a final-trace frame; found after v3 results were seen; old results stay in place and are disclosed as trained with final-trace frames. Methods and baselines rerun on the same corrected split (package budget 100 GPU-h, 300 GB). No claim changes; the claim gate stays `PROPOSED: not adopted`.
- 2026-11-05 — Amends the non-goal "two heads only" for baselines, as `docs/paper-goal.md` §3 requires: our ports of entropy-steered fusion (Seeing Through Fog style) and reliability supervision (RAF style), U-Net fusion, a C+L head with no radar, R (CFAR) and a no-training fusion floor are comparison baselines under protocol v3.1. These are baselines, not an architecture search; no cross-attention is added.
- 2026-11-04 — Project root renamed from `/home/nas/Personal/Berlin` to `/home/nas/Personal/Andy`; paths now come from `configs/paths.env` through `iq1m_paths.py` and `scripts/lib/paths.sh` (`docs/designs/path-migration.md`). No scope change.
- 2026-10-18 — Decided (Po-Lin): **protocol v3** (Notebook deck #161 `res-protocol-v3`, English; supersedes v1 / v2), pre-registered in `docs/experiments.md` "Protocol v3 (10/18)": the v2 settings unchanged plus item 11, the detection-head protocol (one CenterNet-style BEV head per method reading that method's pre-threshold map, one fixed recipe, clean training maps, validation-chosen score threshold / NMS radius, VRU @ 1 m / vehicle @ 2 m / AP, and the question whether the detection ranking differs from the Chamfer ranking). OpenBox teacher on ptbreeze started now; every run config states protocol v3.
- 2026-10-18 — Decided (Po-Lin): **protocol v2** (Notebook deck #160 `res-protocol-v2`, the only reference), pre-registered in `docs/experiments.md` "Protocol v2 (10/18)". Names: RALF (R+C) / RALF (R+C+L) = Radar-Anchored Late Fusion (the gated residual head, run ids g1 / g1r), RAA (R+C) / RAA (R+C+L) = Radar-Anchored Adapter (the decoder-token adapter); brackets = sensors seen in training, a sensor missing at test time is a row. All three methods train on the same assigned frames with the same scenario sampler, R1 threshold per method, folds fifth / central / ptbreeze × seeds 0 / 1, 31 scenarios, Chamfer + F@0.5 m, four report tiers. Claim 2 is now judged against RALF (R+C+L) (worst row and 15-row mean, CIs excluding 0 on every fold and seed); the three bars against RAA's own C+R become internal checks. shadyside.west and edgewood are run once each only at the final-table stage (west's 10/17 detection-pilot outputs are void).
- 2026-10-17 — Decided (Po-Lin): **protocol v1** (Notebook deck `res-protocol`). (1) GRT's 35 training traces join the fusion training set for every method, replacing the 9/24 rule "do not train fusion on GRT's training traces": T2 already trains on them, and a baseline trained on fewer frames would mix data volume into the main results table. (2) One threshold rule for every method, g1 included: R1 anchor (camera and LiDAR absent, FOV cell count = GRT radar's on the fold's validation frames). g1 is re-run under it (g1r: T2's assigned frames, clean 25 % / 10 weather-levels 7.5 % each, seeds 0 / 1, folds fifth / central / ptbreeze; pre-registered in `docs/experiments.md` 10/17); the 10/16 g1r attempt is void.
- 2026-10-16 — Decided (Po-Lin, 10/16 evening): **the Table 5 pseudo-GT teacher is the OpenBox-style camera + LiDAR teacher, not VoxelNeXt** (`detect/openbox_pilot.py`: public Grounding DINO base + SAM2 instance masks on the raw fisheye frame, lifted onto the clean above-ground LiDAR points, one box per instance; `cache/det/openbox_fifth`, all 10,907 fifth frames, 6,995 boxes = 2,785 VRU / 4,210 vehicle, 3.5 GPU-h). Reasons: the camera side finds 1.8× the vehicles VoxelNeXt keeps (VoxelNeXt's nuScenes classes drift on handheld data and its config drops buses), the two camera models (public and OpenBox's finetuned) agree 0.96–1.00 so the 2D side is saturated, and a teacher that does not depend on a LiDAR detector keeps the LiDAR-student comparison honest. Known limits: boxes cover the visible surface (thin, centre offset ≤ 1 m), window reflections can appear as vehicles on walls (planarity does not separate them), no hand labels (Po-Lin: take OpenBox as correct, no 100-frame check). VoxelNeXt stays only as a cross-check (agreement tables in `results/det3d/`). Students re-scored against the new teacher: `results/det3d/boxes_vs_openbox_fifth.json`. Open: the same teacher on shadyside.central / west (≈ 3.5 GPU-h each).
- 2026-10-16 — Decided (Po-Lin): **formal-benchmark LiDAR preprocessing = no filter, only returns within 0.6 m removed**; the filter v2 (`augment/lidar_filter.py`, the `g_*` / `f_*` caches) becomes an ablation. Everything so far (incl. T2 and the T2 + LiDAR pilot) ran on filter v2 and is the validation stage. The other formal rules (F@0.5 m next to Chamfer, an untouched final test, one threshold rule for all methods, ≥ 2 seeds per method, all baselines re-run on the same inputs) are a draft on the Notebook deck slide `res-rules`, not yet decided. Same day: T2 scale-up final with the anchored threshold beats g1 on all three folds (16-row mean 0.569 / 0.876 / 0.387 vs 0.649 / 1.108 / 0.413); the T2 + LiDAR pilot L2 passes its feasibility bars on fold fifth (Hahner S3 +0.056 over C+R vs g1 +0.71) (`docs/experiments.md` 10/15–16).
- 2026-10-15 — Stage 3 done (`docs/phase1b-plan.md` §2g): the soft availability-conditioned dropout does not reach the override; the override gives no gain on the third fold (0.415 vs 0.413): a safety layer, not a method. Gate 1 (10/26) framing: E + D as the reliability floor; propose the night bar as bounded regret with a CI.
- 2026-10-14 (later) — Fork of the council handoff decided by the measured per-cell oracle: night S3 0.481 / 0.441 vs the ≤ 0.40 bar → **T2 (GRT decoder adapter) dropped by the pre-written rule**; proposed GPU instead: g1 with degraded-camera dropout (≈ 10 GPU-h) + a third fold for the override CIs (≈ 10–12 GPU-h), both pending Po-Lin's OK. Override selector CIs resolved on three traces; claim-2 audit and night-camera audit done (`docs/experiments.md`).
- 2026-10-14 — Tianshu consented (Po-Lin asked) to hooking GRT's decoder tokens for a frozen-GRT adapter (T2). T2 still runs only if the 10/24 fork passes (per-cell oracle at night S3 ≤ 0.40 vs per-frame 0.477; `docs/handoff-council-2026-10-14.md`), behind the written kill criterion (night S3 C+R ≥ 0.55 on fifth).
- 2026-10-13 — Draft (Claude, at Po-Lin's request): **Fall 26 Plan v2** (`docs/plan-v2-2026-10-13.md`, Notion "Fall 26 Plan v2 (draft 10/13, assumes stakeholder consent)") consolidating this plan, the Phase 1b plan, the 10/12 meeting notes (Matt: Doppler as reliability only, no tracking; 3D detection stays the scope; licensed code OK for academic use if documented; provenance log; Tianshu visit), the re-framing research and the 10/13 pilots (stopped radar 7 × worse on our chirp; vel head = SLAM ± 0.06 m/s; decoder tokens exact; cube entropy detects blockage / rain) into six tracks with Gate 1 10/26 and Gate 2 11/9. **Not in force**: each assumed consent is listed on the page and this plan stays the source of truth until Po-Lin confirms.
- 2026-10-13 — Proposed (Claude, at Po-Lin's request to look outside the frame; `docs/research-redirection-2026-10-13.md`, Notion "Re-framing research (10/13)", deck https://claude.ai/artifact/VScXH2MyHPEzuqJ7akHu3F): **six levers outside the 9/30 frame** — A radar-native reliability (ego-speed vs max Doppler from GRT's own paper; statistics of the model's internal cube; learned gates re-tested as DS mass), B a zero-init adapter into GRT's decoder tokens (needs Tianshu's wrapper), C K-Radar as a real-weather judge for the LiDAR simulators + LISA (GPL-3.0) as a commercially clean third judge, D the corruption × severity × relative-robustness protocol (no public benchmark covers radar), E the sponsor's own wording ("perception reliability", "3D perception" — never "3D detection"), F local staging of caches (NAS random read 6.8 ms). Three tracks, Gate 1 10/26, Gate 2 11/9; Stage 2 (E + D) stays the fallback paper. **No decision taken**; needs Po-Lin, Matt, Oshkosh (task wording, IP classes), Tianshu, Yannis.
- 2026-10-12 — Result (Claude; `docs/experiments.md` 10/12 D\*-v2, `docs/phase1b-plan.md` §2e): **D\*-v2 (LiDAR asymmetry + shared threshold) failed the bars as well** (claim 1 8/16; night S3 C+R 0.640; Hahner S3 C+L+R 0.675 vs own C+R 0.515; selector D still better where LiDAR fails). It fixed the dropout side (own smoke S3 / S4 C+L+R now ≤ C+R) and not the Hahner side: the two simulators demand opposite treatment of a LiDAR return once the reach is gone. **Paper stays E + D**; D\* v1 / v2 enter the mechanism table; D\* closed unless reopened.
- 2026-10-12 — Result (Claude; `docs/experiments.md` 10/12, `docs/phase1b-plan.md` §2e): **D\* failed the pre-registered bars** (claim 1 10/16; night S3 C+R 0.645; Hahner S3 C+L+R 0.697 vs own C+R 0.511; selector D still better where LiDAR fails) while holding C+R = radar under smoke and giving the best Hahner transfer row of any run. **The paper stays E + D**; D\* enters the mechanism table. D\*-v2 (per-column LiDAR clutter term + one belief threshold, ≈ 8 GPU-h) proposed, waits for Po-Lin's OK. Stage 2 unchanged.
- 2026-10-12 — Decided (Po-Lin, in chat, after the literature check `docs/research-fusion-mechanisms-2026-10-12.md` / Notion "Fusion mechanisms: literature check (10/12)"): **D\* = per-cell evidential fusion** (Dempster–Shafer / ER rule on the sensors' BEV probabilities, measured availability as unknown mass, 3 credibility scalars from validation, no training; `fusion/evidential.py`) is built and scored now (≈ 1–2 GPU-h, prediction-only, alongside Stage 2, nothing stopped). Pass bar as for Stage 1: beats D where LiDAR fails, C+R ≤ R on the smoke rows, Hahner S3 C+L+R ≤ C+R → it becomes the method; else E + D stands.
- 2026-10-11 — Decided (Po-Lin, in chat, "(a)"): **the deciding run `pp_att_phys_dz` failed the pre-registered bars → the paper is E + D** (transfer evaluation with the frame-level selector as the method; g1 / P1.1 / B1 / B2 / the physics gates as baselines and mechanism evidence). Po-Lin: "do it to completion, don't stop" → Stage 2 (≈ 50 GPU-h: second fold ptbreeze for g1, att_phys_cal and D; two seeds of g1; Hahner on ptbreeze; P1.14 detector heads) starts now under that approval. `docs/experiments.md` 10/11.
- 2026-10-11 — Approved (Po-Lin, in chat, "A"): **`pp_att_phys_dz` (dead-zone physics gate) + its Hahner check, ≈ 10.5 GPU-h beyond the Stage 1 block**, as the deciding run before Stage 2 (`queue/state/ok_stage1_extra.done` touched on his instruction). Stage 1 report: `docs/experiments.md` 10/10 / Notion Phase 1b plan §2c.
- 2026-10-09 — Approved (Po-Lin, in chat): **Phase 1b Stage 1 GPU block (≈ 35 GPU-h)**; Stage 0 starts now, Stage 1 queued behind it; report at the Stage 1 report.
- 2026-10-09 — Decided (Claude, at Po-Lin's request to decide and delegate the research): **Phase 1b direction** — A (measured availability) is the method, D (frame-level selector on the same availability) its floor, E (Hahner / GRADE / B1 transfer) the evaluation chapter; B dropped (P1.1 stays as evidence, fallback (i) not run); C (decision-aware objective) is one config of A. Stage 0 (CPU) now, Stage 1 ≈ 35 GPU-h pending Po-Lin's OK, Stage 2 ≈ 50 GPU-h in November. Amends "two heads only" once more for the attenuation gate. `docs/phase1b-plan.md` / Notion "Phase 1b plan (10/09)".
- 2026-10-08 — Decided (Po-Lin): **the Hahner LiDAR fog simulator is used directly** (`third_party/LiDAR_fog_sim` @ 1cb9e07, CC BY-NC 4.0) for the mismatched-simulator test (P2.4); research and publication are non-commercial use, but the capstone work product is licensed to Oshkosh incl. commercial use (CMU Educational Project Agreement template §5; the signed EPA OSP00019201 of 2026-03-11 is in DocuSign, not yet re-read), so every file that uses it carries a `NOT FOR THE OSHKOSH DELIVERABLE` header and is left out of the hand-over (CLAUDE.md rule 11). Note found while checking: under the template, students own the work product and Oshkosh gets a non-exclusive licence (§3, §5) and students may publish it (§8.2), which contradicts the Open line "capstone fusion IP belongs to Oshkosh"; to be confirmed against the signed EPA before that line is changed.
- 2026-10-08 — Approved (Po-Lin): the **Phase 1 GPU block** (≈ 55–65 GPU-h on GPU 0; `queue/state/ok_phase1.done` touched on his instruction). **B1 entropy = measurement entropy, faithful to Seeing Through Fog** (local Shannon entropy of each sensor's 8-bit measurement image, 16 × 16 windows, normalised against clean references; entered by conv + sigmoid scaling of the features at several resolutions; trained on clean data only, sensors dropped with their entropy set to 0): camera = the degraded image the camera model sees, LiDAR = the range image, both reduced per azimuth to the BEV grid; radar = GRT's 8-bit probability map. Replaces the implementation plan's 8-bit camera-probability caches (`tcp_*`, ≈ 190 GB, ≈ 3 GPU-h).
- 2026-10-08 — **Go Phase 1** (Po-Lin, in chat; before the planned 10/12, so the 10/08 decisions are still to be confirmed with Matt: the first week runs only direction-independent items, P1.1 calibrated anchor, B1, the teacher fix (P1.14) and the Hahner transfer (P2.4); the A-specific runs `pp_att_*` come after them in the queue). Amends the non-goal "two heads only, no architecture search": the re-implemented baselines B1 (entropy-steered, Seeing Through Fog) and B2 (RAF-style reliability), decided in `docs/paper-goal.md` §3, and the pooling / exponent options of the gated head (implementation plan P1.2) are in scope as baselines and ablations; still no architecture search and no uncertainty modelling. GPU work goes through `scripts/paper_jobs.py` (ids `pp_*`, configs `configs/fusion/pp_*.yaml` derived from `avail_resid_g.yaml`) on GPU 0 (`slots.json` switched 10/08), every GPU chain behind `queue/state/ok_phase1.done` (Po-Lin; block ≈ 55–65 GPU-h = Phase 1 45–55 + P1.14 ≈ 7 + Hahner ≈ 1). First code: `GatedFusion(anchor_temp=...)` for P1.1 (default unchanged, old checkpoints load; `learn` starts at T = 1 = today's model).
- 2026-10-08 — Decided (Po-Lin): **Phase 1 runs on GPU 0** (`data_s4/queue/slots.json` → `{"gpus": [0], "cpu_jobs": 3}` when "go Phase 1" arrives), relaxing the 9/30 "GPU 0 is left free" rule: GPUs 1–3 are held by another tenant (≈ 37–38 GB of 48 GB each, 60–100 % utilisation) and P0.4 died of CUDA OOM there; one GPU is enough because fusion runs are serial anyway (60 GiB RAM). Safety net in case GPU 0 has to be given back: `eval/polar_chamfer.py` = nrdk's PolarChamfer2D computed in row chunks (bit-identical to nrdk on CPU and on GPU, real dense maps of up to 30k cells; peak 0.5 GiB instead of several GiB), now used by every caller (`eval/chamfer_eval.py`, `eval/radar_threshold.py`, `eval/resid_threshold_check.py`, `fusion/pick_mask.py`, `fusion/pick_threshold.py`, `fusion/train.py`, `camnet/train.py`, `camnet/pick_threshold.py`); the nrdk submodule is untouched.
- 2026-10-08 — Decided (Po-Lin, preliminary: to confirm with Matt on 10/12; from a grilling of the 10/07 proposals in chat): (1) **paper headline = direction A, measured availability** (per-cell availability from each sensor's own signal: physics gives the form, ML fits the few parameters; Po-Lin's "physics-constrained learned filter" is the implementation plan's P1.3 medium-return posterior, not a separate line); "Chamfer misleads" becomes an evaluation section; candidate B stays a demoted ablation. (2) **Venue: RA-L primary**; ICCV 2027 only if every condition of the review's section 5 holds at the 1/15 stop-loss, and the real-fog condition cannot hold without a fog capture (see 3). This changes the 10/05 "ICCV primary"; `docs/paper-goal.md` stays verbatim (note in `docs/paper-goal-notes.md`). (3) **Rig day without the fog segment** (no fogger, contrast charts or PM2.5 logger): radome contamination with the reflector, taped LiDAR sector, covered lens and the day route stay (`realworld/capture_protocol.md`); the LiDAR / camera extinction estimators are therefore validated in simulation only. (4) **Object-level evaluation stays and goes into the paper as evidence** (Table 5 teacher-student; implementation plan P1.14, ≈ 7 GPU-h): teacher thresholds re-chosen on a training trace (≈ 1 GPU-h; fifth only as test, fixes the 9/29 leak); small BEV → box detector heads trained on the VoxelNeXt pseudo-GT for 3 inputs only (R, best C+R, best C+L+R); every other model read out by the clustering / class-aware student with parameters chosen on validation (a fixed student favours one map density); the finding to test is whether detection recall ranks the models differently from Chamfer. (5) Oshkosh is not asked which classes matter (Po-Lin); risk: Table 5 may cover the wrong classes (e.g. cones). (6) **The Hahner mismatched-simulator transfer (implementation plan P2.4) moves into Phase 1**, done before Gate 1 (11/7): with no fog capture it is the only independent check of the estimators left; it adds a second LiDAR fog model to the Rule 4 parameter table (`augment/lidar_fog_hahner.py`, ≈ 1 GPU-h + CPU). Nothing of Phase 1 starts before "go Phase 1".
- 2026-10-07 — Corrected (Po-Lin, from Phase 0 P0.1, `docs/experiments.md` 10/07): the paper bar's "C+R 0.82 vs 0.81" (10/05 line, `docs/paper-goal.md` §5) is the 10/02 25-row value of the first sweep heads. On stated row sets (`eval/claim_report.py --rows`, fifth, validation thresholds, residual head `avail_resid_g1`): 16 trained rows (clean + S1–S3) C+R 0.649 vs 0.733 for the per-row best single sensor (an oracle selection, not a rule; −11.5 %); 21 rows (+ S4) 0.763 vs 0.869; 21 without mud S3 / S4 0.632 vs 0.695. Claim 1 is still not met: C+R > R at night S3 (0.656 vs 0.518) and smoke S2 / S3; the paired block-bootstrap CIs of these differences exclude 0. The 10/02 and 10/05 lines and `docs/paper-goal.md` stay as written (note: `docs/paper-goal-notes.md`).
- 2026-10-07 — Added (no decision changed): two **proposals, not decisions**, written by a Claude Code cloud session for the 10/12 meeting: the paper-direction review (`docs/paper-review.md`, mirror of [Paper-direction review](https://app.notion.com/p/3f1503add8a681768d7fd393370fde70)) and its server execution plan (`docs/paper-implementation-plan.md`, mirror of [Implementation plan](https://app.notion.com/p/3f1503add8a6815c8079d8407267a7d0)). This plan stays the scope authority: nothing in them counts until its own dated line exists here; "evidence attenuation", "RA-L default" and "rig day mandatory" in particular are proposals. Before 10/12 only their Phase 0 runs (CPU checks, doc hygiene, rig-day infrastructure, and one prediction-only GPU job behind Po-Lin's gate); no novelty work.
- 2026-10-06 — Decided (Po-Lin), after Phase 1 (`docs/experiments.md` 10/03 entry): **claim framing** = the method must handle clean and S1–S3; S4 (never trained on) is reported as a stress test, not a target. The availability masks (hard: 15 / 19 of the 10/03 criteria, soft: 12 / 19) stay as ablations. **Order:** (1) a residual-on-radar variant of the gated head: every expert corrects GRT radar's own logit and the gate can keep radar alone, because the head's own radar path was already worse than radar alone (0.552 vs 0.518), which blocks "C+R ≤ R" wherever the camera is useless; (2) the LiDAR filter v2 (near-range coherence test against dense smoke, chosen on training traces, robust to clumpy smoke in a sensitivity test) on the residual head; (3) learned feature-level fusion stays a 10/12 question for Matt, with the residual head as the baseline to beat. Runs `avail_resid_v1` / `avail_resid_g1` (≈ 8.6 GPU-h, approved). Still two heads, no architecture search: the residual is an option of the gated head.
- 2026-10-05 — Added (Po-Lin, `docs/paper-goal.md`): **publication goal on top of this plan** — a first-author paper by Po-Lin, ICCV 2027 primary (deadline ~March 2027, to verify on the CFP), RA-L fallback, **stop-loss 2027-01-15** (if the 10/12 novelty does not clearly beat the residual-on-radar head by then, write for RA-L); CVPR 2027 and ICCP ruled out; Oshkosh IP confirmed publishable. Claim: a low-cost single-chip radar read through a raw-ADC foundation model, with availability-aware fusion, becomes a dependable fallback when camera or LiDAR cannot see (dense occupancy; handheld / bike; framed as robust multi-sensor perception). Paper bar: clearly beat per-row rule-based sensor selection (C+R 0.82 vs 0.81 now) and hold C+R ≤ R at night S3–S4 / smoke S2–S4; real night (November capture) consistent with augmented night, all weather rows labelled simulated; two re-implemented baselines (entropy-steered fusion, RAF-style reliability supervision) under the same threshold rule; the 10/12 novelty (A physics-derived availability vs B GRT feature-level fusion). New section **Publication** below. The baselines are listed there **pending Po-Lin's confirmation**; if confirmed they change the non-goal "two heads only" (baselines, not an architecture search). No novelty work before 10/12.
- 2026-10-03 — Decided (Po-Lin): **availability-aware fusion in two phases**, because the 10/02 sweep fails exactly where a sensor cannot see (night S3–S4, smoke, a blocked LiDAR sector) and the heads get no evidence of it. Phase 1: LiDAR weather filter + observability maps from the range image, per-azimuth camera quality, a cheap radar proxy, as extra inputs (7 → 17 channels) to the existing U-Net and gated heads, trained with local failures made by mixing cached variants along azimuth; S4 stays unseen; pass criteria fixed up front (`docs/experiments.md` 10/03). Phase 2: camera person / vehicle channels so the fusion outputs classes (uses the class-aware Table 5 work). Non-goal unchanged in spirit: still two heads, no architecture search; **learned feature-level fusion is deferred to the 10/12 discussion with Matt**. Order: availability first, then the second-trace teacher and the degraded-camera naming for Table 5.
- 2026-10-02 — First fusion results of the sweep (`docs/experiments.md`, Result 2) and a rule change (mine, for Po-Lin to confirm 10/12): **every model's decision threshold is chosen on the validation frames of the training traces**, one value per model (per mode for the fusion heads) for all conditions, never on the held-out location. Reason: at GRT's logit > 0 the fusion heads under-predict without LiDAR (C+R 1.045 m vs camera alone 0.733 m on fifth), and GRT's own radar map goes from 1.04 m to 0.40 m on validation when its threshold is lowered (prob > 0.03); comparing a tuned head against an untuned baseline would credit the threshold to the fusion. Table 0 keeps GRT's convention (logit > 0); Tables 1–3 and 5 get an "R (GRT, threshold on validation)" column and the thresholded fusion runs (`sweep_tc_v1t`, `sweep_tc_gated_v1t`; approved by Po-Lin 10/02, ≈ 3.4 GPU-h, done). **Result at validation thresholds (fifth):** C+R clean 0.480 (U-Net) / 0.483 (gated) vs radar 0.518 and trained camera 0.733; C+R is below both single sensors in 16–17 of the 25 condition × level rows and on average matches picking the right sensor per row (0.82 vs 0.81; radar always 1.22, camera always 1.35), but it is worse than radar at night S3–S4 and smoke S2–S4 (camera useless, radar untouched) — the "C+R ≈ R at night" check passes at S1–S2 only. C+L+R under sector occlusion 60° / 120° / 180°: 0.26 / 0.45 / 0.54 vs C+R 0.48; smoke S3 0.53 ties radar; full dropout 0.47 ≈ C+R. Also found: rain / snow barely remove LiDAR BEV cells within 22.4 m (the single-sensor L numbers are near-range false returns from ASSUMED scatter parameters), so **Table 3's LiDAR-failure claim rests on smoke and occlusion**; and beyond the trained severities both heads trust a present-but-empty LiDAR (smoke S4, 180° sector) and fall below radar alone → sensor-validity signal is an open item for 10/12.
- 2026-10-01 — Tianshu meeting at WiSE Lab (Anthony Rowe's group, CIC), notes: `docs/meetings/2026-10-01-tianshu-notes.md` (Notion: [Tianshu meeting (10/1)](https://app.notion.com/p/3ea503add8a681088ee5ff0d3555764c)). Decided (Po-Lin): (1) **real-world demo uses red-rover, self-recorded**; Tartan\* is not used anywhere in the capstone (AOP 4×3 layout our tokenizer can't read, Tianshu calls the AOP checkpoint "junky", output grid unknown, ≈190 GB/h to move to the Taiwan server). (2) **CP final project also uses red-rover captures Po-Lin records himself**; no Tartan\* sessions for CP. (3) **Rig day week of 10/19** at WiSE Lab: fix the rig with Tianshu, learn it, short test capture; same-route day + night capture in November serves both the capstone demo and CP. (4) Paper contribution with Tianshu deferred to after 12/7. Rig is in good shape. Po-Lin is away 11/25–11/29 and out of Pittsburgh Dec–Feb, so all capture must finish by 11/20. Follow-up email to Tianshu drafted (rig day timing, course / website use of captures, I/Q-1M occlusion frames, papers).
- 2026-09-30 (night) — Decided (Po-Lin): **fusion uses the trained camera model only.** On fifth the trained C reaches 0.733 m clean vs 1.722 m for the zero-shot Depth Pro pipeline (and 1.005 m for R_GRT), so the zero-shot C is kept only as a single-sensor comparison on the test trace (clean + the 20 degraded variants). Its degraded variants on the training traces and the two fusion runs built on it (23 GPU-h) are dropped for now (`ZERO_SHOT_FUSION = False` in `scripts/sweep_jobs.py`); revisit only if needed.
- 2026-09-30 — Decided (Po-Lin), after Tianshu's answers and a review of the fusion design:
  (1) **Severity sweep is in scope**: every condition is simulated at 4 levels (mild → extreme; level 4 for fire-apparatus / ARFF / off-road environments), and **smoke** and **mud / dirt on the sensors** are added to night / rain / snow. The non-goal "no rain-intensity sensitivity curve" is dropped; eval no longer waits for anyone. Parameters and sources: `configs/degradation.yaml`. Numbers are on every 4th frame of fifth first (`data_s4/`); other folds and full frame rate later.
  (2) **Adaptive fusion is in scope** (Oshkosh wants to *see* the weights): a gated head (one expert per sensor + explicit per-cell sensor weights that sum to 1) is trained next to the black-box U-Net on the same data. Both are recorded, plus a modality ablation of both; which one is the headline is decided from the numbers. The non-goal "no adaptive fusion" is dropped.
  (3) **Camera**: Depth Pro stays as the **zero-shot C**; a **trained C** (camera → polar BEV, LiDAR-supervised like GRT, trained on GRT's *train* traces only so the 7 held-out traces stay unseen, **clean images only** for parity with GRT) is added. A trained C with degraded images in training is noted as later work, not started.
  (4) Tianshu (9/28–9/29): I/Q-1M has **no camera / LiDAR calibration** and known timing issues → self-calibration is the plan, not the fallback; bike traces share the handheld extrinsics; the red-rover URDF radar offset is **60 / 110 mm**; the rig can be borrowed after minor maintenance. **Tartan\*** (new campaign, AWR1843AOP, stereo RGB, 60 of 100 h, night but no rain / snow yet) is a candidate for the real-world demo; its antenna layout differs, so our GRT checkpoint cannot read it. The "inclement weather DLC" he mentioned is a future *dataset* add-on (real rain / snow recordings), not a model, and will not exist before 12/7; GRTv2 (MAE pre-training) is also "some time" away. The benchmark treats the radar model as a black box (I/Q in, BEV out), so either can be swapped in later. Meeting with Tianshu: 10/1 14:30, CIC 2313.
- 2026-09-29 (later) — Decided (Po-Lin): **3D bbox detection is in scope** as Table 5, taking up Matt's and Oshkosh's kick-off suggestion (thank them on 10/12). No off-the-shelf occupancy → detection converter exists; instead a pseudo-GT teacher (nuScenes-pretrained VoxelNeXt on clean LiDAR, thresholds by persistence) and an occupancy → boxes student, scored by object recall vs the pseudo-GT (no human labels, so the non-goal is now "no hand-labelled box dataset"). Finding that feeds the BEV-vs-3D question: GRT's BEV GT band slices cars to one beam → Table 5 uses the 3D occupancy. Added agenda page "10/12 Meeting". Spelling: GRT's first author is Tianshu (was written Tianchu).
- 2026-09-29 — From the 9/28 kick-off (Matt, Oshkosh): real-world capture becomes a **demo-only stretch goal gated at ~10/19** (drop the 11/9 stop rule; rig via Tianshu, not guaranteed, backup package being assembled); degradation is **synthetic and first-order** (refine after baselines) — resolves the radar-model question; scope pivot to occupancy accepted by Matt and Oshkosh (A6 resolved), with a new ask to look for an occupancy → 3D detection converter; extrinsics not in GRT — emailed Tianshu, self-calibrate if no reply in ~1 week; schedule = biweekly Monday 3:30 PM from 10/12, progress oral 11/20, final 12/7. New `[Open]`: BEV vs 3D voxel occupancy; Q3 Chamfer / Q5 CP / Q6 CFAR + URDF not discussed, follow up 10/12. Also synced the 9/25 scope wording that the plan body never absorbed: fusion trains only on GRT held-out traces (5-fold by location), clean-row claim is "C+R not worse than R", rain / snow rows labelled simulated, sector occlusion replaces beam dropout everywhere.
- 2026-09-27 — Decided (Po-Lin): camera baseline = **Depth Pro (true focal) + ground-plane scale correction**, replacing Depth Anything V2. On 1 min of outdoor/fifth, raw monocular metric depth is off ~5× (DA V2 too far) / ~4× (Depth Pro too near), C = 8.0 m; with ground scaling Depth Pro reaches ~1.0 m (R 0.34 m on the same frames). H = camera height, one constant per platform from the training traces' LiDAR ground height (handheld ≈ 1.00 m across 19 train traces, range 0.93–1.13; bike ≈ 1.12 m, 1.07–1.16); own capture uses the measured rig height. Not per-test-trace LiDAR scaling (that would flatter C).
- 2026-09-25 — Sector occlusion made persistent (one position per 10 s) instead of re-drawn every frame: physically more plausible (mud / dust stays) and needed for a readable video. Changed after seeing pilot results, so the per-frame v1 numbers are kept (renamed `*_perframe_v1`) and marked superseded. Added R_CFAR (xwr CFAR-CASO, library defaults) as the classical radar baseline for Table 1's optional column. Camera orientation verified: BEV index 0 = left, camera not mirrored.
- 2026-09-24 — Decided (Po-Lin): Table 3's partial-LiDAR-failure row uses **sector occlusion** (one azimuth sector with no returns, e.g. 30° / 60°, mud or dust on the sensor window) instead of beam dropout. Reason: GT only uses the middle 26 of 128 beams, so beam dropout ×4 still leaves L at 0.12 m (~10× better than R) and the row shows nothing. Full LiDAR dropout stays.
- 2026-09-24 — Decided (Po-Lin): Chamfer definition = nrdk pinned @682b4fb (3D Chamfer on first-return depth map; matches the authors' released eval files). Do not bump the nrdk submodule. Upstream `main` (992c384) uses a full-occupancy Chamfer that likely explains the paper's "4.9 bins ≈ 1.6 m"; mention to Matt at kick-off. Table 0 smoke test reproduced the released eval exactly (outdoor/fifth 1.7013 bins = 0.595 m).
- 2026-09-23 — Created from Notion (as of 2026-09-22). Resolved: server GPU/storage, repo location + layout, GRT BEV checkpoint exists (`occ2d`). Added facts from the Session 1 repo inventory (see "Session 1 findings").

## Problem
In Spring we built a synthetic data generation pipeline with Cosmos-Transfer2.5 and trained BEVFusion (mono camera + LiDAR). Radar was not used in the NuScenes line: NuScenes radar point clouds are too sparse and noisy to show that radar helps. On top of that, synthetic pretraining did not help on real NuScenes val (baseline 66.8 vs ours 66.7), and the only strong number we have (fire 74.7 → 94.9) was trained and validated on synthetic data.

The direction proposed on 5/1 is to bring in Matt's GRT (Generalizable Radar Transformer, ICCV 2025) and show that radar is useful in fusion. GRT takes raw ADC directly and outputs a dense, robust radar representation.

This semester we ground that direction in GRT's I/Q-1M dataset. I/Q-1M has no human labels, so the only GT is LiDAR, and when LiDAR is both an input and the GT the model is just copying the answer. So the claim becomes two statements: **C+R is best** (when there is no LiDAR) and **C+L+R is most robust** (best worst case when LiDAR fails).

Why now: this is the final semester, with the final meeting on 12/7. The 9/28 kick-off needs to align scope with Matt and Oshkosh first.

Constraints: 3–6 hours per week. Coding goes to Claude Code, training runs on the server GPU. Also taking 15-662 CG and 15-663 CP this semester.

## Goals
1. **Augmented adverse-weather benchmark.** Starting from I/Q-1M, build night / rain / snow augmented versions, plus LiDAR failure conditions (persistent sector occlusion, full dropout). Every sample pairs a clean GT with a degraded input, which real bad-weather data can't give you.
2. **Main result: C+R fusion, with C+L+R as a robustness extension.**
   - C+R: on clean data not worse than R (and better than C); no worse than the best single sensor under every adverse condition. Rain / snow rows are labelled simulated.
   - C+L+R: doesn't compete on clean numbers (with clean LiDAR as input it is close to an oracle). Instead it shows that when LiDAR fails it falls back to C+R level instead of collapsing, with the best worst case of all models.
   - How radar handles weather must have a physical basis, and the parameter values and sources go on the poster.
3. **Real-world demo (stretch goal, decided 9/28).** Hardware is not part of the plan: bring the rig in only if we are ahead of schedule by ~10/19, and only for a final demo (same route by day and night, C / R / C+R video, numbers with LiDAR as GT if time allows). Matt's reason: hardware setup can eat the whole project if it starts too early. The poster leads with the benchmark either way. **Source decided 10/1: red-rover, self-recorded** (same AWR1843 layout as I/Q-1M, so the GRT checkpoint, trained camera model, and fusion heads run unchanged). Tartan\* is not used in the capstone.
4. **Deliverables.** Progress oral presentation; end-of-semester poster / video / website.

## Publication (added 2026-10-05; source `docs/paper-goal.md`)
Goal on top of the capstone deliverables; it changes no logged decision, and anything that changes scope still needs Po-Lin's OK and a changelog line.

| | Target | Notes |
|---|---|---|
| Primary | ICCV 2027 (deadline ~March 2027; verify on the CFP) | needs a method-level novelty (10/12 decision) |
| Fallback | RA-L (rolling; IROS presentation option) | same core results |
| Stop-loss | **2027-01-15** | novelty not clearly better than the residual-on-radar head → RA-L |

*2026-10-08 (Po-Lin, preliminary, to confirm 10/12): RA-L primary, ICCV only if the review's section-5 conditions hold; headline = A (changelog 10/08).*

- **Claim:** a low-cost single-chip radar (AWR1843), read through a radar foundation model (GRT, raw ADC) and combined with availability-aware fusion, becomes a dependable fallback when camera or LiDAR cannot see. Differences from prior work: single-chip radar via a raw-ADC foundation model (not 4D imaging radar or sparse point clouds); dense occupancy (not only boxes); handheld / bike, low speed. Framed as robust multi-sensor perception (egocentric / wearable generalizes), Oshkosh's smoke / dust / rain as motivation.
- **Related work to cite:** RAF (ECCV 2026, arXiv 2607.04587; closest competitor: camera + LiDAR + 4D radar with per-pixel reliability supervision), SAMFusion (ECCV 2024; weighting by distance and visibility), Seeing Through Fog (CVPR 2020; entropy-steered fusion, unseen real weather), MetaBEV (ICCV 2023; corruption / missing sensors), RadarOcc (NeurIPS 2024; 4D-radar occupancy in adverse weather).
- **Baselines (pending Po-Lin's confirmation; same data, inputs, thresholds rule and criteria as our heads; estimates by Claude Code):**

  | baseline | re-implementation on our BEV grid | code | GPU | Po-Lin |
  |---|---|---|---|---|
  | B1 entropy-steered fusion (Seeing Through Fog style) | per-sensor, per-cell measurement entropy from each input map (binary entropy of the radar / camera probabilities, local occupancy entropy for LiDAR) scales that sensor's features before a shared fusion head; two runs: trained on clean only (as in the paper) and on our S2–S3 mix | ≈ 1 day | ≈ 8.6 GPU-h (2 runs × train + thresholds + predict) | ≈ 1 h review |
  | B2 RAF-style reliability supervision | an auxiliary head predicts per-cell, per-sensor reliability; targets from agreement of each sensor's own map with clean LiDAR GT; fusion weights from the predicted reliability. Lesson from `avail_gated_gs_v1` (10/04): supervise only cells where the sensors disagree, otherwise the ~98% empty cells give tied targets | ≈ 1–2 days | ≈ 8.6 GPU-h (1 run + 1 fix iteration) | ≈ 1 h review |

  Method details for both are to be checked against the papers before implementation (RAF's reliability target in particular).
- **Novelty candidates (decided at 10/12 with Matt; not implemented before):** A physics-derived availability (Phase 1 observability as the core contribution; claim: generalizes to unseen S4 better than learned reliability); B GRT feature-level fusion (camera interacts with GRT's intermediate features; claim: beats late fusion where the camera is partially useful). One-pagers in `docs/meetings/2026-10-12-agenda.md`.
- **Paper bar (on top of the acceptance criteria):** (1) clearly beat rule-based per-row sensor selection and hold C+R ≤ R at night S3–S4 / smoke S2–S4 (job of the residual head, 10/06; current numbers in the 2026-10-07 "Corrected" changelog line: 0.649 vs 0.733 on the 16 trained rows, C+R ≤ R not met); (2) real night consistent with augmented night (November capture = the only real-data validation; weather rows labelled simulated); (3) both baselines under the same thresholds rule; (4) the novelty beats the residual head by 2027-01-15 (ICCV only).
- **Reviewer risks:** circularity of radar robustness (literature parameters; mud rows as the counter-example); closeness to RAF (related work + one ablation); low-speed handheld / bike only; self-calibrated extrinsics and timing for the zero-shot camera.
- **Schedule:** written back after 10/12 against the stop-loss and the ICCV deadline, including writing time. `docs/experiments.md` stays paper-grade: every table number traceable to a run, config and commit.

## Non-goals
- No building our own training dataset. Real-world captures are inference- and demo-scale only.
- No hand-drawn 3D boxes. Table 5's GT is teacher and LiDAR-detector boxes whose labels are audited by Claude, with Po-Lin reviewing uncertain near VRU (protocol det-v1); label quality is measured and reported. **Changed 2026-11-06 (Po-Lin)** from "No hand-labelled 3D box dataset". *Earlier text:* **Changed 2026-09-29 (Po-Lin):** 3D detection *is* in scope as an object-level readout of the occupancy (Table 5), scored against pseudo-GT boxes from a pretrained LiDAR detector on clean LiDAR, not against human labels. The primary task and Tables 1–3 stay GRT's native occupancy.
- No mounting the rig on a car, no changing the radar config. I/Q-1M has no in-vehicle data; that's future work.
- No expanding the SDG line: no new long-tail scenarios, no VLM filtering. Only reuse Spring's Cosmos pipeline for camera augmentation.
- No training GRT from scratch. Use the released checkpoint and fine-tune if needed.
- No fusion architecture *search*. Two heads only: the plain BEV U-Net (reference) and a gated head with explicit per-cell sensor weights (added 2026-09-30 for interpretability). No cross-attention, no uncertainty modelling. Feature-level fusion is a stretch goal only. *(Pending, 10/05: the two paper baselines B1 / B2 in Publication would be added as re-implemented baselines, not as our method, once Po-Lin confirms them.)*
- No using C+L+R's clean-condition numbers as a claim.
- ~~No rain-intensity sensitivity curve~~ dropped 2026-09-30: every condition has 4 severity levels. Still a non-goal: tuning the simulation to real measurements (no real adverse data exists yet).
- No training of single-sensor models on degraded data this semester (GRT saw clean radar only, the trained C sees clean images only); robustness has to come from the fusion head. A degradation-augmented C is later work.

## Users / Scenarios
- **Prof. Matthew:** sees GRT actually helping in fusion, extended to a driving / adverse setting, with the device running for real.
- **Oshkosh (John, Monika):** their vehicles operate in smoke / dust / rain, and they care whether the system still works when camera or LiDAR fails. This is the poster's main story.
- **CP final project (individual):** shares the rig and captures. CP does physics-based radar 3D imaging; the capstone does learned GRT + fusion. See the CP section.
- **Poster reviewers:** can get the conclusion from two tables and one real-world video.

## Scope
**In scope:**
- Download and loader for the I/Q-1M outdoor subset (outdoor-handheld + bike-mounted, closest to driving). Note: in I/Q-1M these are two separate splits, `outdoor` (handheld) and `bike`.
- Weather augmentation for camera / LiDAR / radar (night, rain, snow), plus LiDAR corruption (persistent sector occlusion, full dropout with a sensor health check)
- GRT inference and fine-tuning; camera-only baseline; LiDAR-input reference
- BEV late fusion head (C+R and C+L+R), trained with modality dropout
- Eval table for each condition
- Stretch (gated ~10/19): 1–2 red-rover real-world captures, plus C / R / C+R inference, demo only
- One public dataset with real adverse weather as a sanity check (if time allows)

**Out of scope:** in-vehicle deployment, radar config changes, a hand-labelled detection dataset, fusion architecture search, new SDG long-tail scenarios.

## Approach
### A. Benchmark: Augmented I/Q-1M
- Download only what's needed. Full I/Q-1M is 3.2 TB (2.9 TiB); `outdoor` ≈ 1.2 TB and `bike` ≈ 1.05 TB (estimated from sample counts). Server storage is not a constraint (NAS ~36 TB free), but each download > 100 GB is confirmed first.
- **Camera:** reuse Spring's Cosmos pipeline first (depth / edge conditions → night / rain / snow). If I/Q-1M's camera resolution or timing makes Cosmos work poorly, fall back to physics-based 2D augmentation: attenuation + airlight model from the Spring lit review for fog / rain, exposure plus sensor noise for night. If Matt wants the radar model to use both literature parameters and real-world calibration, drop Cosmos entirely and use physics augmentation only for camera.
- **LiDAR:** physics-based scattering augmentation for rain / snow (mature literature methods, e.g. Hahner et al.'s fog and snowfall simulation), plus sporadic noisy returns from snow / water droplets (Matt, 9/28), and two sensor-failure modes: persistent sector occlusion (30° / 60°, moves every 10 s) and full dropout with a sensor health check. Augmented LiDAR is only ever the degraded input; GT is always clean LiDAR.
- **Radar:** this is what decides whether the whole claim holds up.
  - Night: radar is physically unaffected by lighting, so a no-op is honest.
  - Rain / snow (decided 9/28 with Matt): **first-order synthetic model** — two-way attenuation (ITU-R P.838 at 77 GHz) + rain clutter, plus ground-reflectance change in rain. Literature parameters only; the lab has no real rain captures. Matt: don't get lost in full light-transport or radar simulation; refine the corruption models once baseline results exist. Physics caveat for the poster: rain / snow particle size is close to the mm-wave wavelength, so radar is less certain there than in fog.

### B. Models and eval
- **GRT (R):** use the released code and checkpoint, reproduce one number from the paper, then evaluate on the augmented split. Released checkpoints: `base` (3D occupancy), `occ2d` (2D/BEV occupancy), `semseg`, `vel`.
- **Camera (C):** compute 3D points with metric monocular depth and convert to BEV occupancy. The I/Q-1M camera is fisheye: undistort first. Model (decided 9/27): **Depth Pro with the true focal length + ground-plane scale correction** — raw monocular metric depth is off by ~4–5× on this low, 112° HFOV camera; per frame, depth is rescaled so the camera's height above the fitted ground equals H, one constant per platform taken from the *training* traces (handheld ≈ 1.00 m, bike ≈ 1.12 m; our own capture: measured on the rig).
- **LiDAR (L):** convert single-frame augmented / corrupted LiDAR directly to BEV occupancy. It's a legitimate competitor only in rows where LiDAR is degraded; under clean and night it's an oracle.
- **Fusion (C+R, C+L+R):**
  - Late fusion on the BEV polar grid: C, R, and L each produce BEV occupancy, stacked as channels into a small 2D CNN fusion head, trained with BCE against clean LiDAR GT.
  - Train with modality dropout: randomly drop or corrupt LiDAR, and randomly drop camera. One model then covers both C+R (mask the L channel at eval) and C+L+R, and it can't learn to just copy LiDAR.
  - Training data: only GRT's held-out traces (outdoor 3 + bike 4), 5-fold by location, so the released GRT checkpoint never saw the fusion training data. Mix clean and augmented conditions. Split train / test by sequence, not by frame.
  - Stretch: feature-level fusion using GRT encoder intermediate features.
- **Camera↔LiDAR extrinsics:** do not exist (Tianshu, 9/28: I/Q-1M's calibration was not rigorous and has timing issues). Self-calibrated from the data by edge alignment (LiDAR depth steps ↔ image edges, `calib/self_calibrate.py`), checked with overlays; bike traces use the same extrinsics. The trained C does not need them (it is supervised in BEV).
- **Camera models:** *zero-shot C* = Depth Pro (true focal) + ground-plane scale + extrinsics → BEV (no training, ~2.9 frames/s per GPU); *trained C* = image → polar BEV network supervised by the LiDAR BEV, trained on GRT's train traces, clean images only (the fair counterpart of GRT for radar). Degradations are applied to the image, so both share them.
- **Fusion heads:** black-box BEV U-Net and a gated head (expert per sensor, gate with explicit per-cell weights; absent sensors and the camera outside its FOV get weight 0 by construction). Deliverables of the gated head: weight maps and "mean sensor weight vs severity" curves, cross-checked with a modality ablation of both heads.
- **Metric (decided): BEV occupancy + Chamfer distance.** All models are cropped to the common FOV and within 22.4 m. Use GRT's code for the metric definition so numbers compare with the paper. nrdk's Chamfer returns grid units; the conversion to metres must be explicit.
- Note: GRT's segmentation labels are likely produced by a camera segmentation model (confirm in paper appendix B.3), so they can't serve as independent GT.

### C. Real-world experiment (red-rover)
- **Stretch goal only (decided 9/28).** Gate: start hardware only if the benchmark is ahead of schedule by ~10/19; otherwise skip it entirely. Rig contact is Tianshu (has trained students on it); the rig is expensive and may be in use, so it isn't guaranteed. A backup camera + LiDAR + radar package is being assembled in the lab as a fallback. If it happens, bring-up (DCA1000 streaming, multi-sensor sync) is shared with the CP final project.
- **Update 10/1:** saw the rig at WiSE Lab (Anthony Rowe's group, CIC). It's in good shape, and Tianshu can fix it quickly. Plan:
  - **Rig day, week of 10/19** (after E2 with Yannis on 10/7 and E3 with Matt on 10/12), time-boxed to one afternoon and counted as CP hours: fix the rig together with Tianshu, learn it, then a short test capture: a static scene with simple geometry at known distances (to check range / angle against LiDAR), a few minutes handheld outdoors (pipeline + sync check), and the measured rig height (needed by the camera model).
  - **November:** the same route once by day and once by night, shared by the capstone demo and CP. Must finish by 11/20 (Po-Lin away 11/25–11/29).
- Conditions: night is guaranteed; rain depends on the weather; smoke / fog machine depends on what the lab has.
- Platform: handheld, using I/Q-1M's outdoor radar config. The outdoor split was itself collected handheld, so pretrained GRT works as-is. GRT does worse at low speeds, but collecting on a bike at night is too risky.
- Record the same route once by day and once by night; the day run is the paired clean reference.
- Output: C, R, C+R comparison video, plus Chamfer distance with LiDAR as GT. C+L+R can't be evaluated on real-world data (LiDAR is the GT).
- No stop rule any more: the 10/19 gate replaces it. The poster leads with the benchmark regardless; Table 4 / Figure B are bonus.

### D. Roles and time budget
- Budget: about 11 weeks × 3–6 hr ≈ 35–65 hours. The extra fusion training is carried by Claude Code and the GPU; Po-Lin's hours come from cutting the sensitivity curve.
- **Po-Lin:** biweekly meetings, scope decisions, reviewing Claude Code's results, rig testing, slides / poster.
- **Claude Code:** loaders, augmentation, baselines, fusion training, eval scripts, results tables; maintains `CLAUDE.md` and the experiments log so every session can pick up where the last left off.
- **Yihao:** not on any critical path. The plan assumes Po-Lin + Claude Code can finish everything, including poster / video / website; Yihao helps when available.

**Needs a trial run before estimating:** Cosmos quality and VRAM on I/Q-1M camera data · whether the GRT checkpoint runs on the server as-is · how long one fusion head training run takes · how long rig bring-up takes.

## Assumptions
- A1: GRT code / checkpoint and red-rover are open source and usable; the server GPU can run GRT inference, fine-tuning, and fusion training. **Resolved 2026-09-23:** 4× RTX A6000 (48 GB each).
- A2: The server has enough storage for the I/Q-1M outdoor subset. **Resolved 2026-09-23:** NAS `/home/nas` has ~36 TB free.
- A3: Matt is willing to lend the rig, and someone in the lab can help with bring-up. **Updated 2026-09-28:** willing, but not guaranteed (rig may be in use); Tianshu is the contact; a backup sensor package is being assembled.
- A4: The CP instructor agrees that the CP final project and capstone can share the rig / data, with each submitting a different part. Matt will ask on Po-Lin's behalf, and Po-Lin has decided Matt's verbal confirmation is sufficient.
- A5: "No self-collection" means no training dataset. The real-world experiment is 1–2 small captures for inference and demo only.
- A6: Oshkosh doesn't weigh in much on project content, so switching from 3D detection to occupancy needs no separate approval. **Resolved 2026-09-28:** no objection from Oshkosh or Matt; a 3D detection head can be attached later. The poster's motivation still centers on Oshkosh's scenarios (smoke, dust, rain).
- A7: Spring's Cosmos pipeline can be ported to I/Q-1M camera data.
- A8: The progress presentation date and format follow the Piazza manual. Not seen yet.
- A9: I/Q-1M's camera, LiDAR, and radar are synchronized with extrinsic calibration, so all three can be mapped to the same BEV grid. **False (Tianshu, 2026-09-28):** no calibration exists and timing has issues. Extrinsics are self-calibrated; every zero-shot C number carries that uncertainty.

## Risks & open questions
- `[Risk]` **Circular claim.** If radar gets no weather augmentation, GRT trivially doesn't degrade. With the sensitivity curve cut, the radar parameters rest only on the literature and Matt's input, so the poster must list the parameter values and sources. Night is the physically cleanest main condition.
- `[Risk]` **In the augmented night row, GRT's number equals clean by construction.** Label this honestly on the poster; the only row where both C and R are truly measured is real night.
- `[Risk]` **Fusion learns to copy LiDAR.** Mitigation: modality dropout; at eval, check that C+L+R in the LiDAR-dropout row is close to C+R.
- `[Risk]` **Fusion dragged down by a failed camera.** If C+R is worse than R alone at night, fusion hasn't learned to trust radar when the camera fails. Mitigation: training data must include night / rain augmented samples.
- `[Risk]` **Limited driving generalization.** I/Q-1M has no vehicle-speed data, so conclusions can only be framed as urban outdoor / low-speed; in-vehicle is future work.
- `[Risk]` **Cosmos port fails or is too slow.** If there's no usable augmented camera data by the 10/26 checkpoint, switch straight to the physics-based fallback.
- `[Risk]` **Time.** CG + CP + capstone at once, plus the extra fusion training. Merging with CP is the only buffer; if A4 falls through, real-world shrinks to a lab demo.
- `[Risk]` **CP approval is only relayed verbally.** Mitigation: state the shared scope in the Resources section of the 11/20 proposal (written record).
- `[Risk]` **CP topic feedback comes too late.** Mitigation: go to office hours in October to confirm the topic's scope.
- `[Risk]` **Three things collide 11/30–12/7.** Capstone poster, CP report, and CP HW6. Mitigation: finish R+C's plan-to-achieve before 11/30.
- `[Risk]` **Rig bring-up stalls.** Controlled by the 10/19 gate: no hardware unless ahead of schedule, and it is demo-only.
- `[Risk]` **Self-calibrated extrinsics + timing.** Quality of the self-calibration caps how good the zero-shot C can look; the trained C absorbs the geometry but also any systematic time offset. Report both.
- `[Risk]` **The weight plot is partly circular.** In the simulation the radar degrades least by assumption, so "radar weight rises in bad weather" shows that the head moves weight to the sensor that still works, not that a real radar is reliable in real weather. Say so on the poster; the mud rows (radome loss up to 60 dB two-way) are the counter-example where radar weight must fall.
- `[Risk]` **CP code policy.** CP requires writing your own code; whether Claude Code may help write CP code depends on the course's AI-tool policy, so until that's checked, assume the CP half is self-written.
- `[Open]` CP option A (R-only 3D camera) or B (classical R+C 3D camera); B recommended
- `[Decided 9/28]` Radar degradation model: first-order, literature parameters only (see Approach A)
- `[Open]` **BEV vs 3D voxel occupancy.** Matt's notes say "3D occupancy volume (voxelized)"; our plan and eval stack are BEV. Settle before building more fusion on top. **Proposal (9/29, for 10/12):** BEV Chamfer for Tables 1–3 as planned; **3D occupancy (`base`) for Table 5**, because GRT's BEV GT band (0.8–1.7 m above ground) slices cars to one beam (Experiments Log 9/29).
- `[Resolved 9/29]` Off-the-shelf occupancy → 3D detection converter: none exists (panoptic-occupancy models need instance labels). Replaced by Table 5: pseudo-GT teacher (nuScenes-pretrained VoxelNeXt on clean LiDAR, thresholds by temporal persistence) + a student that turns our occupancy into boxes; branch `research/occ-to-det`, `detect/`.
- `[Open]` Not discussed at kick-off, follow up by email or at the 10/12 meeting: Q3 Chamfer definition (pinned nrdk) OK to report? · Q5 sharing rig / captures with the CP project, and Matt mentioning it to Yannis · Q6 xwr CFAR-CASO defaults as a fair baseline, and the red-rover URDF radar offset (60 / 110 mm vs 6 / 11 mm)
- `[Decided 9/27]` Camera baseline model: Depth Pro + ground-plane scale (see Camera (C) above)
- `[Open]` Which public dataset for the sanity check: K-Radar or Coloradar
- `[Open]` I/Q-1M OSN access keys (Spring's rclone config was on another machine)
- `[Resolved 2026-09-24]` Paper's 3D Chamfer (~1.6 m) vs released eval (~0.6 m): different Chamfer definitions across nrdk versions. We use the pinned version (matches released eval files). Units: 3D bin = 4 × 0.0874 m = 0.35 m outdoor; 2D bin = 0.0874 m.
- `[Resolved 2026-09-23]` Repo location: existing repo `git@github.com:berlin0308/MSCV-Capstone.git`; Fall code in new top-level folders (see File structure). The GRT code is the existing submodule `GRT/nrdk`.
- `[Resolved 2026-09-23]` Server GPU and storage: 4× RTX A6000 48 GB; NAS ~36 TB free. Claude Code runs on the server; GRT env via uv at `/home/nas/Personal/Berlin/envs/grt`.
- `[Resolved 2026-09-23]` GRT BEV checkpoint: released as `occ2d`.
- `[Open]` Lab permission (WiSE / Tianshu; possibly Anthony Rowe or Matt) to use self-recorded red-rover captures in the CP project and on the public capstone website. Asked by email 10/1.
- `[Open]` Whether the CP instructor approves sharing
- `[Open]` Who is this year's 16-622 instructor (check Piazza / Canvas)
- `[Open]` IP: capstone fusion IP belongs to Oshkosh. Confirm there's no conflict before sharing data with CP. **Publication: confirmed publishable (Po-Lin, 2026-10-05).**

## Session 1 findings (2026-09-23)
- Spring already has GRT work on I/Q-1M (`GRT/experiments/results/`): R-CFAR / R-GRT / L / R+L on the **bike** split, scored by **8-class BEV segmentation mIoU** (≈0.50–0.56), not Chamfer. Official semseg checkpoint reproduced mIoU 0.665 vs paper 0.69. Spring's "R_GRT" runs did not load pretrained nrdk weights. None of these numbers feed Fall tables.
- One Spring re-run of the official 3D `base` checkpoint on `bike/edgewood.back` (258 frames): Chamfer 1.354 in grid units (not metres).
- GRT's trace splits (outdoor test: `fifth`, `shadyside.central`, `shadyside.west`) are by sequence, satisfying the split rule.

## Acceptance criteria
- [x] After the 9/28 kick-off, Matt agrees to the Fall scope; Oshkosh gets a heads-up; decisions recorded in Notion (done 9/28)
- [ ] The augmented I/Q-1M split has night, rain, snow plus LiDAR sector occlusion and full dropout, each paired with clean GT, reproducible with one script
- [ ] Tables 1 and 2 filled in: C / R / C+R × clean, night, rain, snow
- [ ] Table 3 filled in: L / C+R / C+L+R × each LiDAR-failure row, including the worst-case row
- [ ] Radar weather handling, parameter values, and sources on the poster
- [ ] Stretch: one real night capture with C / R / C+R video (only if the 10/19 gate is passed)
- [ ] Progress oral presentation done (11/20)
- [ ] Poster / video / website updated; Spring's fire result on the website labeled as synthetic val
- [ ] Repo has a README and `CLAUDE.md` so anyone can reproduce every results table

## Expected results (target tables)

### v5 target tables (detection first; protocol `docs/designs/v5-detection-first.md`, adopted 2026-11-12, provisional)
These are the tables v5 fills, drawn in the same style as Tables 0–5 below, which are the Chamfer-era (v1–v4) tables and stay as history. "?" is a cell to fill. The "expect" entries are guesses from the evidence in v5 §1, **not bars**: the bars are in v5 §4.3 and nothing here changes them.

Shared setup: metric is 101-point AP on the frozen det-v1 labels with det-v1 matching (VRU centre < 1.0 m; vehicle < 2.5 m to the footprint); near = [0, 10) m, far = [10, 22.37) m. Delta = AP(GRT column) − AP(CFAR column), with a paired 10 s block-bootstrap 95 % CI (2,000 resamples) per fold, never pooled. Outcome words with margin 0.05 AP: **GRT needed** (lower bound ≥ 0.05), **good enough** (upper bound < 0.05), **unresolved**. Every outcome must hold under scorings S0–S3. Three dev folds: fifth / central / ptbreeze. The final folds are not opened.

#### Table v5-1: D1, clean, class × distance (primary cell = VRU near)
| Cell | C | C+R-CFAR | C+R-GRT | Delta [CI] per fold | Outcome per fold | What this row shows |
|---|---|---|---|---|---|---|
| **VRU near** | ? | ? | ? | ? / ? / ? | ? | **D1**: does fusion need GRT, or is CFAR good enough? PASS = "GRT needed" on all 3 folds and on both seeds on fifth |
| VRU far | ? | ? | ? | ? | ? | same words, no bar |
| Vehicle near | ? | ? | ? | ? | ? | secondary, no bar (its AP depends on the target) |
| Vehicle far | ? | ? | ? | ? | ? | same words, no bar |
| Seed 1, fifth, VRU near | — | ? | ? | ? | ? | D1 must agree on both seeds |
| GT-source split, VRU near | — | ? | ? | OpenBox-origin ? / VoxelNeXt-origin ? | ? | if they differ, D1 = "depends on the GT source" |

Guards: each of C, C+R-CFAR and C+R-GRT must beat the no-sensor prior + 0.05 on validation VRU-near AP (recipe gate), and some fusion column must beat C by 0.05 ("radar not used" otherwise). Expect: the GRT map is strong at VRUs (in-box max median 0.70–0.73, 10–14× background) and Track A Chamfer was near-tied clean on fifth and central (−0.001 / +0.004 m) with GRT ahead on ptbreeze (−0.095 m), so VRU near is the cell where GRT is most likely to separate; "unresolved" on central is a live outcome.

#### Table v5-2: D1 equal-frame controls (on every fold where D1 is not "GRT needed", and always on fifth)
| Pair, VRU near clean | Delta [CI] per fold | Outcome | What this row shows |
|---|---|---|---|
| C+R-GRT − C+R-CFAR (D1, 5 sweeps vs 1 frame) | from Table v5-1 | ? | the primary delta |
| C+R-GRT − C+R-CFAR-1 (1 vs 1) | ? | ? | does CFAR's sweep count explain a KILL? |
| C+R-GRT-5 − C+R-CFAR (5 vs 5) | ? | ? | the asymmetry the other way |
| C+R-RA − C+R-CFAR (fifth first) | ? | ? | is a dense classical map enough? |

A D1 KILL stands only if the CFAR-1 row is also "good enough" and the GRT-5 row is not "GRT needed"; otherwise "sweep-attributed", NOT DECIDED. Expect: GRT-5 adds at most ~0.02 m on radar-only Chamfer and smears movers (+0.043 vs +0.020 m), so it may lose on moving VRUs.

#### Table v5-3: D2, degraded, zero-shot (VRU near, mean over S1–S4), with the radar-clean variant beside it
| Family | C | C+R-CFAR | C+R-GRT | Delta_full [CI] | Outcome (radar degraded) | Delta_RC [CI] | Outcome (radar clean) | What this row shows |
|---|---|---|---|---|---|---|---|---|
| Night | ↓↓ | ? | ? | ? | ? | = full (radar is clean by construction) | — | how fusion uses dense vs sparse radar when the camera fails |
| Rain | ↓ | ? | ? | ? | ? | ? | ? | path loss + clutter (ITU-R P.838, Bertoldo); film and cover not modelled |
| Snow | ↓↓ | ? | ? | ? | ? | ? | ? | effectively clutter only |
| Smoke | ↓↓ | ? | ? | ? | ? | ? | ? | camera fails, radar barely changes |
| Mud | ? | ? | ? | ? | ? | ? | ? | sourced cover loss; S4 extrapolated |
| **Families "GRT needed" on all 3 folds** | | | | **? of 5** | | ? of 4 (descriptive) | | **D2 PASS needs ≥ 3 of 5** (the full-degradation column only) |

Reading rule for the radar-clean columns (descriptive): if the two outcomes agree, the family's result does not depend on the simulated radar degradation; if they differ, it does. Expect: v5 weather is milder for radar than v3.2 (no film), so the radar-degraded and radar-clean outcomes are likely to agree more often than they would have under v3.2.

#### Table v5-4: D3, "C+R is best" (21 rows: clean + 5 families × S1–S4)
| Row group | AP(C+R-GRT) | better of AP(R-GRT head), AP(C) | Rows "ok" (lower bound ≥ −0.05) per fold | Rows "worse" (upper bound < −0.05) per fold | What this row shows |
|---|---|---|---|---|---|
| Clean | ? | ? | ? | ? | fusion at least matches its best single sensor |
| Night S1–S4 | ? | ≈ R-GRT | ? | ? | falls back to radar when the camera fails |
| Rain / snow / smoke / mud S1–S4 | ? | ? | ? | ? | the sensors still complement each other |
| **Total** | | | **? of 21** | **? of 21** | **PASS ≥ 19 ok on every fold; KILL ≥ 3 worse on every fold** |

Sensitivities: the v4-style "min" reading, and a radar-clean D3 on the 16 + 4 rows. Expect: v4's C2 failed (12 / 13 / 9 of 21) and D3 uses the stricter "better" reference, so a D3 failure is likely under clean-only training. That would motivate the registered R3 training variant (v5 §8); it would not change the bar.

#### Table v5-5: motion, VRU near, clean (descriptive; H_M has no PASS or KILL)
| Motion | Boxes per fold | Delta, fusion pair [CI] | Delta, radar-only pair [CI] | What this row shows |
|---|---|---|---|---|
| Moving | 142 / 426 / 381 | ? | ? | where Doppler (CFAR meta) could help |
| Stopped | 61 / 228 / 198 | ? | ? | no Doppler signal to use |
| Unknown | 119 / 647 / 562 | ? | ? | reported, not scored as a stratum |
| **DiD_M** = moving − stopped | | ? (supported / contradicted / unresolved) | ? | H_M: does Doppler help movers? Eligible only where the unknown share ≤ 0.40 and both cells have ≥ 40 boxes in ≥ 15 blocks |

Counts are near boxes before the counted filter (automatic labels); the Claude-assisted, Yihao-audited motion pass (v5 §6.1) may change them.

#### Table v5-6: radar-only controls, all 3 folds (Amendment A heads; outcome words, no bars)
| Head | VRU near AP per fold | vs R-CFAR-5 | Question |
|---|---|---|---|
| R-GRT | ? | ? | is CFAR enough on radar alone? (B2, fifth: R legacy 0.416) |
| R-CFAR-5 (3 channels) | ? | — | the reference |
| R-CFAR-1 | ? | ? | does the sweep count explain it? |
| R-CFAR occupancy only | ? | ? | how much is power and Doppler worth? |
| R-GRT-5 mean / max | ? | ? | does stacking help GRT, and does it smear movers? |
| R-RA | ? | ? | is a dense classical map enough? |

#### Table v5-7: head-independent check and auxiliary (descriptive, no bar)
| Column | In-box max, median (VRU near) | Share of boxes with in-box max ≥ 0.5 | Recall at 0.1 FP | Head gap | Occupancy Chamfer clean (m) | mCE | What this row shows |
|---|---|---|---|---|---|---|---|
| R-GRT map | 0.70 (fifth) | ? | ? | ? | — | — | the GRT map is not empty at VRUs |
| CFAR points | (≥ 1 point) ? | ? | ? | ? | — | — | how often CFAR has any return on a VRU |
| C+R-CFAR occupancy channel | ? | ? | ? | ? | ? | ? (ref = 1) | did the object heads change the occupancy output? |
| C+R-GRT occupancy channel | ? | ? | ? | ? | ? | ? | small AP gap + large map gap points to the head; the reverse points to the map |

Not in v5: L and C+L+R (C3 stays out, rule 1). The real-world detection table (v5 §9) is optional, after Phase 1. Whatever exists at the 11/20 oral is an unvalidated preview, not a D1 outcome.

### v1–v4 target tables (Chamfer era, history)
Shared setup: metric is BEV occupancy Chamfer distance (m, lower is better), GT is always clean LiDAR, all models cropped to the common FOV and within 22.4 m. Decision thresholds (added 10/02): one per model, chosen on the validation frames of the training traces for all conditions (camera logit > −3.5; radar prob > 0.01; fusion heads per mode); Table 0 alone uses GRT's logit > 0.

### Rule: when a LiDAR-input model counts
| Condition | LiDAR input | Can L / C+L+R numbers be a claim? |
|---|---|---|
| Clean | = GT | ❌ Near oracle, reference only |
| Night (aug) | = GT (active sensor) | ❌ Near oracle |
| Rain / Snow (aug) | LiDAR with scattering added | ✅ |
| Sector occlusion (was: beam dropout) | No returns in one azimuth sector | ✅ |
| Full LiDAR dropout | None | ✅ (L has no output; C+L+R should fall back to C+R) |
| Real night | Is the GT itself | ❌ Can't be evaluated |

### Table 0: Sanity check (before 10/12)
| Item | Paper | Ours | Target |
|---|---|---|---|
| GRT 3D occupancy Chamfer, I/Q-1M outdoor | ≈ 1.6 m (new Chamfer definition); released eval files 1.815 bins ≈ 0.63 m | ? | Match the released eval files (pinned nrdk definition) |
| GRT BEV Chamfer (our eval pipeline, `occ2d`) | Paper's if reported | ? | Establish the clean baseline |

### Table 1: Main — C+R fusion, Augmented I/Q-1M outdoor
| Condition | C | R (GRT) | **C+R** | What this row shows |
|---|---|---|---|---|
| Clean | ? | ? | ≤ R | C+R not worse than R in normal weather |
| Night (aug) | ↑↑ | = clean (by construction) | ≈ R, not worse | Fusion falls back to radar when camera fails |
| Rain (aug) | ↑ | slight ↑ (per radar model) | Lowest | Sensors still complement each other |
| Snow (aug) | ↑↑ | slight ↑ (per radar model) | Lowest | Same |

Optional column: R (classical CFAR, from CP), only if ready before 11/23.

### Table 2: Relative degradation Δ% (poster headline)
Δ% = (CD_condition − CD_clean) / CD_clean.

| Condition | C Δ% | R Δ% | C+R Δ% |
|---|---|---|---|
| Night | clearly > 0 | 0% (by construction) | ≈ 0% |
| Rain | ? | ? | ? |
| Snow | ? | ? | ? |

Success: C+R not worse than R (and beats C) on clean; C+R no worse than the best single sensor in every adverse row; C+R ≈ R at night (key sanity check).

### Table 3: C+L+R robustness — LiDAR-failure rows
| LiDAR condition | L | C+R | **C+L+R** | What this row shows |
|---|---|---|---|---|
| Clean | ≈ oracle | ? | ≈ L (reference) | C+L+R isn't worse than L |
| Rain (aug) | ↑ | = Table 1 | Lowest | C and R fill in |
| Snow (aug) | ↑↑ | = Table 1 | Lowest | Same |
| Sector occlusion (30° / 60°) | ↑ | = clean C+R | Lowest | C and R fill in the blocked sector |
| Full LiDAR dropout | No output | = clean C+R | ≈ C+R | Falls back instead of collapsing |
| **Worst case** | Fails | ? | **Lowest** | Best worst case |

### Table 4: Real-world (red-rover, handheld, same route day + night) — stretch, gated 10/19
| Capture | C | R | C+R | What this row shows |
|---|---|---|---|---|
| Real day | ? | ? | ? (lowest) | Clean real starting point; domain gap vs Table 1 |
| Real night | ↑↑ | ? | ≈ R | C and R both truly measured |
| Real rain (bonus) | ? | ? | ? | Filter noise out of GT first |

Target: camera Δ% at real night in the same ballpark as augmented night (validates the benchmark).

### Table 5: Object-level readout — occupancy → 3D boxes vs pseudo-GT (added 2026-09-29, from the kick-off ask by Matt / Oshkosh)
> **2026-11-06:** scored under protocol det-v1 (`docs/designs/detection-protocol.md`): audited GT, footprint matching for vehicles, AP in 0–10 m. The VoxelNeXt-teacher text and numbers below are history. **2026-11-07 (Amendment 3):** the box heads train on the frozen det-v1 labels of the other development locations.

No box labels exist in I/Q-1M, so the reference is a **pseudo-GT**: nuScenes-pretrained VoxelNeXt (OpenPCDet) on the clean LiDAR, per-class thresholds chosen by temporal persistence (`configs/det_teacher.yaml`; ped ≥ 0.4, vehicle ≥ 0.5; barrier / construction / trailer / bus / motorcycle dropped). Metric: **recall @ 1 m / 2 m centre distance** of pseudo-GT boxes inside ±56°, < 22.4 m, and (for the sector rows) inside the blocked sector; precision reported alongside. Student = occupancy → boxes; the 9/29 clustering + size-rule student is the baseline, a shape-independent classifier (GRT semantic seg or a small head trained on the pseudo-GT) is the planned version. Occupancy source: **3D** (`base`, 64 × 128 × 64) for vehicles, since the BEV GT band slices cars to one beam.

| Input | pedestrian R@1 m | vehicle R@1 m | What this row shows |
|---|---|---|---|
| L clean (upper bound of the student) | 0.66 (sweep 10/02, whole FOV, 3,391 frames of fifth) | 0.14 (R@2 m 0.26) | How much the converter itself loses |
| L, sector occlusion 60° (whole FOV; inside-sector scoring pending) | 0.33 | 0.05 | LiDAR alone misses everything in the blocked sector |
| R | 0.33 | 0.01 (R_CFAR 0.10) | Radar sees into the sector; GRT's BEV radar does not keep vehicle extent |
| C (trained) | 0.02 | **0.10 (R@2 m 0.28)** | The camera is the vehicle sensor in BEV |
| C+R | 0.34 | 0.01 (logit > 0; re-run at validation thresholds pending) | |
| **C+L+R**, sector 60° | **0.44** (U-Net, logit > 0) vs L 0.33 / R 0.33 | 0.06 | The Oshkosh question: does fusion still find the pedestrian the LiDAR cannot see? Yes, for pedestrians; vehicles are lost with the camera (threshold issue, 10/02) |

Success: C+L+R (sector) ≥ R on both classes. 10/02: met for pedestrians at sector 60° (0.44 ≥ 0.33) and 120° (0.28 vs 0.33 — not met), not for vehicles. **At validation thresholds (10/02, later):** pedestrians C+L+R 0.46 / 0.30 / 0.24 at 60° / 120° / 180° vs L 0.33 / 0.08 / 0.00 and R 0.16 (met at every width; R at GRT's logit > 0 is 0.33); vehicles 0.13–0.16 vs L 0.05–0.00 but R 0.27 (not met); C+R clean: pedestrians 0.16, vehicles 0.30 (R@2 m 0.58) — the Chamfer-optimal threshold trades small objects for large ones. Precision 0.06–0.12 throughout (size rule) → **class-aware student** (cluster position from occupancy, class from the camera's 2D semantics; approved 10/02): Stage A clean camera with the shipped `_camera/segment` labels, Stage B degraded camera after Po-Lin's OK. 9/29 baseline: inside the sector L+R ≈ R for pedestrians (the Chamfer gain of L+R comes from the unblocked part), so the fusion head has to be shown to add recall where LiDAR is blind, not only Chamfer.

### Figure B: Qualitative
Camera image | C BEV | R BEV | C+R BEV | LiDAR GT BEV, one set by day, one by night. If the 10/19 gate isn't passed, Table 4 and the night column of Figure B are dropped and the poster leads with Tables 1–3.

## CP Final Project Integration (15-663) — summary
Full text lives in Notion. Key constraints for this repo:
- CP is individual and requires self-written code. CP code lives in a separate private repo `cp-radar-imaging/`, never in this repo, and Claude Code does not write it unless Po-Lin confirms the CP AI-tool policy allows it.
- Split: CP = classical radar imaging (FFT → angle → CFAR → 3D, optional classical R+C depth completion); capstone = learned GRT + fusion. Overlap is only the rig, captures, and one optional baseline column (R classical) in Table 1.
- CP dates: 11/19 ideas (Slack), 11/20 proposal (Gradescope), 12/14 report + video. Office hours with Yannis on 10/7.
- **Data source (decided 10/1):** red-rover captures Po-Lin records himself (rig day week of 10/19 + the November day / night route). No Tartan\* sessions for CP. Lab permission to use these captures in CP and on the public capstone website was asked by email on 10/1.
- **Related work to cite and differentiate:** Prabhakara et al. (WiSE Lab), mmWave radar + camera fusion for high-resolution, long-range depth imaging. Close to Option B, so the proposal must say how ours differs.

## Implementation plan
| # | What | Output | Who | When |
|---|---|---|---|---|
| 1 | Fill in missing info: repo, GPU/storage, Piazza manual; ask Matt about CP sharing | `[Open]` info | Po-Lin | 9/23–9/27 |
| 2 | Kick-off slides (Spring recap; Fall scope; asks for Matt) | Slides | Po-Lin | 9/27 |
| 3 | ~~Kick-off meeting~~ done | Notion notes | Po-Lin + Yihao | 9/28 |
| 3a | ~~Email Tianshu: extrinsics, bike camera mount, rig availability + DCA1000 quirks~~ sent | Reply or self-calibration decision by ~10/5 | Po-Lin | 9/28 |
| 3b | Settle BEV vs 3D voxel occupancy before more fusion work | Decision in this plan | Po-Lin | before 10/12 |
| 3c | ~~Research off-the-shelf occupancy → 3D detection converters~~ done 9/29: none; pseudo-GT + student built (`detect/`) | Experiments Log 9/29 | Claude Code | 9/29 |
| 8b | Table 5: 3D occupancy (`base`) → boxes with a classifier (GRT semseg or a small head on the pseudo-GT); pseudo-GT on all 7 test traces (~1 GPU-h each) | Table 5 | Claude Code | 11/2–11/23 |
| 3d | Follow up with Matt on Q3 Chamfer / Q5 CP / Q6 CFAR + URDF | Answers in Notion | Po-Lin | email or 10/12 |
| 4 | GRT env, I/Q-1M outdoor download, checkpoint inference, reproduce one paper number | Env + Table 0 | Claude Code | 9/28–10/12 |
| 5 | Camera / LiDAR augmentation (Cosmos first, physics fallback) + LiDAR dropouts | Augmented split | Claude Code | 10/5–10/26 |
| 6 | First-order degradation models: radar (attenuation + rain clutter + ground reflectance), LiDAR (snow / droplet noise on top of sector occlusion); refine after baselines | `augment/radar_degrade.py`, `augment/lidar_weather.py` | Claude Code | 10/12–10/26 |
| 7 | Single-sensor baselines (C, R, L) → BEV + eval pipeline | Single-sensor columns | Claude Code | 10/19–11/2 |
| 8 | Fusion head (modality dropout) training + eval | Tables 1–3 | Claude Code | 11/2–11/23 |
| 9 | Hardware gate: only if ahead of schedule on 10/19 → rig via Tianshu, bring-up with CP | Go / no-go | Po-Lin | 10/19 |
| 10 | Stretch: real-world capture + C / R / C+R inference (demo only) | Table 4 + video | Po-Lin | after gate, by 11/23 |
| 11 | Progress oral presentation | Slides | Po-Lin | 11/20 |
| 12 | Poster / video / website | Final deliverables | Po-Lin | 11/23–12/7 |

Milestones (Notion checkboxes): 10/12 Table 0 (done 9/24) + first biweekly meeting · 10/19 hardware go / no-go · 10/26 augmented split + Cosmos go/no-go · 11/9 baselines · 11/20 progress oral · 11/23 Tables 1–3 + 5 (+4 if gated in) · 12/7 final + poster. Meetings: every other Monday 3:30 PM starting 10/12. Keep 11/30–12/7 free of new experiments.

## File structure (approved 2026-09-23)
```
MSCV-Capstone/
├── CLAUDE.md
├── docs/{plan,experiments,handoff}.md
├── augment/   camera_cosmos.py, camera_physics.py, lidar_weather.py, lidar_corrupt.py, radar_degrade.py
├── bev/       grt_to_bev.py, camera_to_bev.py, lidar_to_bev.py
├── fusion/    model.py, train.py
├── eval/      chamfer_eval.py, make_tables.py
├── realworld/ capture_notes.md, infer_capture.py
├── configs/
├── data -> ../data   (symlink in the main checkout only, gitignored)
├── GRT/nrdk/  existing submodule (RadarML/nrdk) — used instead of a new third_party/grt
└── Spring code, untouched: Cosmos-Drive-Dreams/, OpenPCDet/, GRT/{models,scripts,tools,experiments}, visualize/, carla-examples/
```
