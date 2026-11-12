# Reviewer working notes (direction review, 2026-11-12) — my own verified facts, so nothing is lost

Worktree: /home/nas/Personal/Andy/MSCV-Capstone-explore-direction (branch explore/direction-review, from origin/master 109fd8c).
Research notes dir: research_notes/Capstone direction literature check/ (6 files expected). Scratch: this folder (pitch_current.md, d1_power.py).

## Later goals (Notion, read 11/12)
- Career hub https://app.notion.com/p/3f5503add8a680bd9a67c9da021f33b9 (Now callout last updated 2026-10-10; timeline line 2026-11-01).
- Career Plan V0 (V0.2, 2026-10-10) https://app.notion.com/p/3f5503add8a680a5859ac9d2898d9e34 :
  graduate 2026-12-16; OPT; full-time OurLife Labs co-founder & CTO (AI glasses; older adults; NIH SBIR Phase I due 2027-01-05, Victor PI; OHSU/ORCATECH line);
  research identity "always-on egocentric perception: sensing & optics → on-device 3D scene understanding → VLM, under power/thermal/compute cumulative-cost limits";
  next degree dual track, apply 2028-12, enter fall 2029: MIT Media Lab MAS (Maes Fluid Interfaces; Paradiso Responsive Environments) first, PhD insurance (Wetzstein — "O'Toole is his former postdoc"; Sze+Karaman; Carlone; Reddi; Liang);
  "no first-author top-venue paper → PhD nearly closed; 1–2 papers move up a tier"; rec letter: O'Toole (= Matt, capstone advisor, GRT senior author);
  first paper = capstone (ICCV 2027 primary, stop-loss 2027-01-15 → RA-L) ; second paper later (1-fps cross-day object memory; privacy-preserving always-on sensing); HCI supplement CHI LBW / ASSETS;
  portfolio: OurLife glasses, capstone radar+camera, precision-ag embedded vision, 15-663 radar 3D imaging; Michael Lin (City Science, mobility) intro via father "use capstone radar perception to open".
- Next 12 months row (2026-11-01) https://app.notion.com/p/40b503add8a6817f88d1ccfafc35b921 : "paper venue is now open (ICCV 2027 or RA-L)"; "research beyond the capstone parked"; outreach to CMU egocentric/3D-VLM people before 12/16.
- Memory file paper-target-cvpr-workshop.md (2026-11-07): CVPR 2027 workshop, modest contribution, "tired of protocol churn", freeze one protocol.
- CONFLICT: Career Plan (10/10) says ICCV 2027/RA-L; hub timeline (11/01) says venue open; memory + plan.md changelog (11/07) say CVPR 2027 workshop. Latest dated source = workshop. Career plan not updated. docs/paper-goal.md:28 already says "handheld split … generalize to always-on egocentric / wearable perception".

## Prior direction reviews (each recommended a different paper)
- 10/05 paper-goal: availability-aware fusion method, ICCV 2027. 10/11: paper = E + D (transfer eval + frame selector). 10/13 council + re-framing (6 levers). 10/18 gap-to-ICCV.
- 11/04 deep research "fix the scoreboard". 11/06 research assessment + council https://app.notion.com/p/40f503add8a681a8859bdb13a24ea240 : evaluation-first "Silent or Lying?" removal vs injection, unknown state, silent-miss rate, abstention; real radome capture top priority (dropped 11/08); Table 5 detection → appendix; P7 three-state GT from accumulated LiDAR (optional).
- 11/07 Protocol v4 (GRT vs CFAR in Simple-BEV; CVPR workshop). 11/08 feasibility https://app.notion.com/p/411503add8a6819297bcf0bb4277ddec (analysis paper RQ1–5) and positioning https://app.notion.com/p/412503add8a681168bccd3bd664c56c3 (A analysis+protocol recommended; B–G).
- 11/09 explore radar-repr https://app.notion.com/p/413503add8a681838e0ada7e85c3e3ff (token probe; "multi-frame LiDAR aggregation and independent GT escape the ceiling" one line). 11/10 Amendment A. 11/11 Explore A/B1; 11/12 v5 adopted, D-lite KILL.
- Protocol count: v1 10/17, v2 10/18, v3 10/18, v3.1 11/05, det-v1 11/06, v3.2 11/07, v4 11/07, Amend A 11/10, v4-realworld 11/11, v5 11/12 = 10 pre-registrations in 26 days on the same 3 dev folds.

## My own computations
- D1 outcome probabilities (scratch d1_power.py; normal approx; h = 0.061/0.035/0.033 from docs/v5-phase0.md:76-78): true delta 0.00 → KILL 0.24, ND 0.76; +0.02 → ND 0.97; +0.05 → ND 1.00; +0.08 → PASS 0.03; +0.10 → PASS 0.25; +0.12 → 0.59; +0.15 → 0.89; −0.02 → KILL 0.59; −0.05 → 0.89. With seed sd 0.02: +0.10 → PASS 0.14, 0.00 → KILL 0.14. Before S0–S3 and control rule (both only add ND). Pooled (inverse-variance) half-width over 3 folds ≈ 0.022.
- Dedup rule checked in MSCV-Capstone-eng-det-protocol/detect/gt_build.py (def dedup): any two counted same-class boxes within the matching radius (VRU 1.0 m) are merged, regardless of source.
- experiments.md:853: GRT in-sample gap checked once (10/15) at logit 0: 1.403 m train traces vs 1.382 m held-out; "no in-sample advantage at this metric".

## Label/GT audit agent (done) — key items (its [own] counts not re-run by me)
- Nothing frozen on 11/12; Amendments 3–4 of det-v1 only on unmerged branch eng/det-v1-labels; Yihao gold 6/10, gate waived (Amendment 4).
- Effective n: counted near VRU 167/569/688 sit in 39/83/103 blocks, ≈28/64/103 encounters; fifth: half the boxes in 11 blocks.
- Dedup removes 83/250, 158/727, 165/853 accepted near pedestrians (19–33 %); median merged distance 0.56 m.
- GT-source companion (v5 §4.3) infeasible: VoxelNeXt-origin near-VRU high boxes 2/28/60 vs 40-box minimum.
- Head-seed AP spread 0.05–0.08 on identical maps (provisional_table5.md:9–12) ≥ margin 0.05.
- ptbreeze validation: 37 counted near VRU for threshold/NMS selection.
- VoxelNeXt-only near-VRU candidates 31 % pedestrian by Claude labels (training target unaudited). OpenBox near "VRU" 80.5 % pedestrian.
- ~86 % of fusion training frames lie on GRT's 35 training traces.
- D3 compares end-to-end net (VoxelNeXt targets, 43.7k frames) vs frozen-map R-GRT head (det-v1 labels, ~6k rows).
- Occluded near VRU n = 9/18/57. Far VRU: ~320 likely-real people act as FP traps under S0.
- Location independence unverified (cmu.*, forbes.*, oakland.* training traces near fifth; real captures on CMU campus).
- Token cache: data_s4/cache/grt_tokens/occ2d_small/clean/<trace>/tokens.npy (fifth 11 GB, central 12, ptbreeze 17; 31 training traces 37 GB).
- Real captures: 3 day (1,232/593/256 s), dusk 407 s, night 1,292 s; no labels; primary windows day 790 rows/71 blocks, dusk 149/15, night 588/51.

## Candidate directions (mine, before lit results)
F1 estimation-not-conjunction for D1 (pooled hierarchical bootstrap + equivalence bound). F2 fair GRT interface column (tokens / semseg+vel heads). F3 state weather-model timing. F4 seeds.
N1 visibility-aware GT (accumulated LiDAR + poses) → "does LiDAR supervision blind the radar model?" hidden-surface response GRT vs CFAR vs RA. CPU only.
N2 representation ladder incl. tokens = consolidation paper ("what does fusion need from radar").
N3 raw-I/Q-worth-it / compute-aware egocentric framing (on-chip CFAR vs DCA1000 raw + FM; camera-triggered policy; real night).
N4 indoor/egocentric split extension (OurLife). N5 VLM-audited pseudo-GT protocol short paper. N6 public real-degradation anchor.
Already considered by project (not new): selectors, normaliser, C-lite, D-lite, distillation E, R-tok, R3 training, abstention/unknown state (11/06), three-state GT (11/06 P7, optional), K-Radar judge (10/13), GRADE camera-side check (10/07), radome capture (dropped 11/08), person-behind-car capture (pending).
