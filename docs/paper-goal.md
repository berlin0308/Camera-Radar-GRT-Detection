# Handoff: Capstone → first-author paper (2026-10-05)

From Po-Lin, for Claude Code working in the capstone repo. Read this together with the Fall 26 Plan and docs/experiments.md. It adds a **publication goal** on top of the plan. It does not overturn any logged decision. Anything below that changes scope still needs Po-Lin's OK and a changelog line in the plan.

## 1. The new goal

Turn the capstone into a **first-author paper by Po-Lin**.

| | Target | Notes |
|---|---|---|
| Primary | **ICCV 2027** (deadline expected ~March 2027; verify on the official CFP) | Needs a method-level novelty (see §4). |
| Fallback | **RA-L** (rolling submission, IROS presentation option) | Same core results; no deadline collision. |
| Stop-loss | **2027-01-15** | If the novel method does not clearly beat the residual-on-radar head by this date, drop ICCV and write for RA-L. |

Ruled out: CVPR 2027 (Nov 2026 deadline, before the 12/7 final) and ICCP (wants an imaging-level contribution; this work is perception/fusion).

Oshkosh IP: **confirmed publishable** (Po-Lin, 2026-10-05).

## 2. Positioning (the one-sentence claim)

> A low-cost single-chip radar, read through a radar foundation model (GRT, raw ADC) and combined with availability-aware fusion, becomes a dependable fallback sensor when camera or LiDAR cannot see.

What separates us from prior work:
- **Radar:** single-chip, low-cost (AWR1843) via a raw-ADC foundation model, vs. automotive 4D imaging radar or sparse radar point clouds.
- **Output:** dense occupancy, not only object detection.
- **Data:** handheld / bike, low speed.

Framing preference: write it as **robust multi-sensor perception**, not driving-only. The handheld split and "knowing where each sensor can't see" generalize to always-on egocentric / wearable perception. Keep Oshkosh's smoke / dust / rain scenarios as the motivation.

## 3. Related work to cite and baselines to implement

| Paper | Why it matters |
|---|---|
| **RAF**, ECCV 2026, arXiv 2607.04587 | Camera + LiDAR + 4D radar with explicit per-pixel reliability supervision; K-Radar / VoD. **Closest competitor**; we must differentiate. |
| **SAMFusion**, ECCV 2024 (Palladin, …, Bijelic, Heide) | Sensor-adaptive fusion weighting by distance and visibility. |
| **Seeing Through Fog**, CVPR 2020 (Bijelic, …, Heide) | Entropy-steered adaptive fusion, trained on clean data, tested on unseen real adverse weather. |
| **MetaBEV**, ICCV 2023 | Sensor corruption and missing-sensor robustness on nuScenes; relevant to Table 3. |
| **RadarOcc**, NeurIPS 2024 | 4D-radar occupancy in adverse weather; relevant to the occupancy framing. |

**Baselines to add (Po-Lin decided: both):**
1. **Entropy-steered fusion** (Seeing Through Fog style), re-implemented on our BEV grid.
2. **RAF-style reliability supervision**: per-cell reliability targets derived from agreement with clean LiDAR GT (we have no labels), re-implemented on our BEV grid.

Scope note: these are baselines, not architecture search. Still, add a changelog line to the plan, because the non-goal "two heads only" changes.

## 4. Novelty candidates (decision at the 10/12 meeting with Matt)

Do **not** start implementing either one before 10/12. Prepare both for the meeting.

**A. Physics-derived availability.** Extend the Phase 1 observability maps (LiDAR weather filter, range-image observability, per-azimuth camera quality, radar proxy) into the core contribution. Key claim to test: availability derived from sensor physics generalizes to **unseen severities (S4)** better than RAF-style learned reliability.

**B. GRT feature-level fusion.** This is the existing stretch goal: the camera interacts with GRT's intermediate features instead of late fusion on BEV outputs. Key claim to test: it beats late fusion where the camera is partially useful.

For each candidate, write for 10/12:
- a **minimum experiment runnable in ≤ 2 weeks**, with an estimate of GPU-hours and Po-Lin's hours;
- the **pass criterion**, stated up front;
- one sentence on how it differs from RAF and SAMFusion.

## 5. The bar the paper must clear

These are acceptance criteria for the paper, on top of the plan's own criteria.
1. **Beat rule-based sensor selection clearly.** The current C+R is 0.82, against 0.81 for "pick the best single sensor per row". Also hold C+R ≤ R at night S3–S4 and smoke S2–S4. This is the job of the residual-on-radar head (10/06 decision).
2. **Real night consistent with augmented night.** The November capture is the only row where camera and radar are both truly measured. Po-Lin decided this is the only real-data validation; label all weather rows as simulated.
3. **Both baselines in §3**, run under the same thresholds rule (validation-chosen, one per model).
4. **The 10/12 novelty**, beating the residual head by the 2027-01-15 stop-loss (ICCV only).

## 6. Reviewer risks to keep visible

- **Circularity:** radar degradation comes from literature parameters, so radar robustness is partly assumed. State it plainly. Mud rows are the counter-example where radar weight must fall.
- **RAF closeness:** the related-work section and one ablation must make the difference explicit.
- **Generalization:** low-speed handheld / bike data only; no in-vehicle data.
- **Self-calibrated extrinsics and timing:** report the uncertainty for the zero-shot camera.

## 7. Constraints (unchanged, restated)

- Po-Lin has 3–6 hours a week; Claude Code carries code and runs. The research idea, experiment design and writing are Po-Lin's, so don't fill those gaps silently. Ask.
- All capture must finish by **11/20**. Po-Lin is away 11/25–11/29 and out of Pittsburgh Dec–Feb (server still reachable).
- Milestones: 10/12 Matt meeting · 11/20 progress oral · 12/7 final. The paper contribution with Tianshu is to be discussed after 12/7.
- Ask before any run over the usual GPU budget, and before any download over 100 GB.
- CP (15-663) code stays out of this repo, as before.

## 8. What to do next

1. Add a **"Publication"** section to the Fall 26 Plan with a 2026-10-05 changelog line summarizing §1–§5, then mirror it to Notion.
2. Add the two baselines (§3) to the plan as items pending Po-Lin's confirmation, with time and GPU estimates.
3. Draft the **10/12 agenda item**: novelty A vs B, each with the §4 one-pager. Keep the existing open items (threshold rule, sensor-validity signal, feature-level fusion).
4. Keep docs/experiments.md paper-grade: every table number traceable to a run, config and commit.
5. After 10/12, write the schedule back to the stop-loss date (2027-01-15) and the ICCV deadline, including writing time.
