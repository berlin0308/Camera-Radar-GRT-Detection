# Re-framing the capstone: what the evidence allows (2026-10-13)

Deep-research run (6 search angles, 111 agents, 28 primary sources fetched, 140 claims extracted, 25 adversarially
verified by 3 votes, 13 confirmed, 12 refuted) plus a supplementary run on the fusion representation level
(33 sources, 67 fetches), triggered by Po-Lin's request to look outside the frame set on 9/30: "Doppler, any
simulator, IP (CP / capstone / Oshkosh), the task spec, workflow, leverage outside and from Matt". Mirror of the
Notion page "Re-framing research (10/13)"; the proposal deck is
https://claude.ai/artifact/VScXH2MyHPEzuqJ7akHu3F (private until shared). Only verified findings are stated as
facts; refuted claims and gaps are listed in §8. Cost figures are engineering estimates for one shared A6000 and
the NAS, not sourced numbers.

## 1. The frame we never chose

| assumption since 9/30 | status | relaxed by |
|---|---|---|
| fusion reads only GRT's 2D occupancy probability (late fusion) | a choice, never tested | A, B |
| radar trust = the probability map's maximum (`P_ALIVE`) | stop-gap | A |
| our own dropout-based LiDAR degradation simulator is the trainer | never validated on real point clouds | C |
| no classical radar signal processing (CP boundary, rule 5) | boundary | A (read the model's internal cube) |
| degradations are simulated only | no real adverse data | C |
| task = occupancy, read out as 3D boxes | kick-off suggestion, not the sponsor's wording | E |

Phase 1b established, inside those assumptions: learned reliability never switches a sensor off; the physics gate
is the right signal with the wrong decision rule; D\* gives the best transfer and exposes that our simulator and
Hahner's demand opposite treatment of a LiDAR return once reach is gone (`docs/experiments.md` 10/10–10/12).

## 2. Lever A — radar-native reliability signals

**A1 ego-speed relative to the chirp's maximum Doppler (GRT, ICCV 2025, arXiv 2509.12482; verified 2-1).**
Table 4: without the Doppler FFT the test loss rises +22.5 ± 1.8 % (slow-time shuffled +23.1 %, CFAR +31.5 %,
AoA-only +28.0 %, amplitude-only +0.04 %). App. C.3: "when the sensor's speed is low relative to its maximum
Doppler, it captures less Doppler information … leading to degraded performance". Fig. 20 (bike subset, values read
from the figure ± 1 pt): BEV-occupancy relative loss ≈ 128 % in the 0–5 % bin of v/max-Doppler, 108–112 % at
5–20 %, 100–110 % above; Fig. 19: stopped at a red light the Doppler spectrum collapses to one bin and the output
shows patch-aligned artifacts; App. C.1: static people are missed without micro-Doppler. Odometry head (Table 10):
speed error 0.025 m/s (0.091 m/s bike). Corrections: the bike is the *fastest* platform (5.4 m/s average); the
degradation is relative to the *configured* max Doppler (1.2 / 1.8 / 8.0 m/s per platform, Table 7), so walking on
the handheld chirps is ≈ 80 % of max, not a low-Doppler regime. What it changes: w_radar = f(v_ego / v_maxDoppler)
with v_ego from the released `vel` checkpoint (or vehicle CAN), curve lifted from the figure; a "stopped /
creeping" row in the degradation grid; recommend a slow-speed chirp to Oshkosh for yard / airport operation. Cost
≈ 1 week, inference only. Risk: in-distribution curve (fair weather, bike chirp); must be re-measured on our chirp
and occ2d; low speed is confounded with intersections; the vel head is no oracle when the radar itself is degraded.

**A2 GRT exposes no per-cell uncertainty (verified 3-0 against the paper, nrdk 0.2.1 and the released weights).**
Released checkpoints: base, occ2d, semseg, vel. The vel head is one ego-velocity vector per frame (3-layer MLP);
occupancy is a single BCE logit per cell; the paper has zero mentions of uncertainty, confidence or calibration;
nrdk ships an unused `DepthWithConfidence` loss. UNRIO (Huang, Huang, Rowe, Kaess; arXiv 2604.13584, GRT
architecture) adds per-pixel depth log-variance and a per-angle Doppler velocity map, no code or weights. Routes:
(a) an NLL / evidential head on frozen GRT features with LiDAR as target (tens of GPU-h, 2–4 weeks); (b)
zero-training statistics (Doppler spread, power, noise floor) read from the model's internal doppler × elevation ×
azimuth × range cube (days) — reading the cube is not re-implementing the CP course's FFT / CFAR chain, to be
confirmed with Yannis.

**Signal or consumer? (verified 3-0 / 2-1).** Rai et al. (FUSION 2025, arXiv 2506.14294): a learned per-frame
radar covariance fed into a Gaussian EKF did not help (the covariance variant wins 2 of 12 MSE entries on four
ColoRadar sequences; "the uncertainty predicted by the neural network may not follow a Gaussian distribution").
UNRIO Table III: the same kind of learned covariance in an uncertainty-weighted pose-graph backend wins on 22/23
I/Q-1M sequences vs a constant. Our failed learned gates were consumed by BCE and a global threshold: re-test them
as Dempster–Shafer mass or conformal bounds before discarding them. Ronecker et al. (ICRA 2024, arXiv 2402.01488):
per-scan normalised RCS blends low-amplitude detections toward "no evidence" inside the inverse sensor model
(crossing-vehicle recall 61 → 97 %, never ablated); relative per scan, so blind to global degradation — pair it with
an absolute per-frame term. Cost 2–5 days. Risk: cube power is not range-compensated RCS; UNRIO cannot be
reproduced on our backbone.

## 3. Lever B — where the fusion happens (supplementary run; details in `scratchpad/redirect/supplement_representation_level.md`, copied below in §9)

- GRADE (MobiCom '26, arXiv 2609.10756; IWR1843 + DCA1000, > 40K real-smoke frames) is camera-view depth, not BEV:
  its own radar transformer → 128 × 256 depth, a Marigold-initialised diffusion refiner, RGB through a zero-init
  ControlNet-style adapter trained with fog / smoke / occlusion. Its GRT+Image baseline concatenates ResNet-18
  features before GRT's decoder with GRT retrained: Chamfer −37 % clear / −30 % smoke vs radar-only GRT; the
  point-cloud camera-view fusers collapse in smoke (CaFNet CD × 10); the frozen-GRT variant underperformed.
- Missing-modality rule (BEVFusion, MetaBEV ICCV'23, UniBEV IV'24, Grace-BEV 2026): static concat collapses to ≈ 0
  mAP when a sensor vanishes; every fix = 25–33 % single-modality training iterations + an operator defined with one
  input; recovery ≈ half the loss. The training recipe matters more than the level.
- No published work injects camera features into a frozen radar foundation model's tokens. Proposal: one zero-init
  gated cross-attention (Flamingo / LLaMA-Adapter pattern, < 2 % trainable parameters) reading camera / LiDAR
  polar-BEV features patch-embedded to GRT's 1024 × 512 decoder tokens, GRT frozen, 25–50 % camera dropout +
  synthetic degradation, final unfreeze epoch; 20–60 A6000-h, 3–6 weeks; needs a wrapper exposing the decoder
  queries (Tianshu) and a cache of frozen decoder tokens. Measured 10/13 with forward hooks on occ2d-small (29.7 M parameters): tokenizer squeezes the spectrum to (64 doppler × 256 range × 32 channels = 8 az × 2 el × amp/phase), patches it to a 32 × 64 range-Doppler grid → **encoder tokens 2049 × 512** (2048 + readout; no azimuth axis, angle is inside the channels; 2.1 MB/frame fp16), then 1024 queries on the 64 × 16 BEV patch grid → **decoder tokens 1024 × 512** (1 MB/frame fp16) → linear unpatch → 1024 × 256 logit. Neither is stored today; `bev/grt_to_bev.py` keeps only the logit map. For BEV-level fusion the decoder tokens are the right feature (already in BEV coordinates, GRT's own map is a linear function of them); the encoder tokens are the Doppler-aware radar representation for lever A. Evidential late fusion on
  logits (D\*) stays underneath as the fallback and the per-cell conflict map. Camera-view / diffusion fusion is not
  recommended for a BEV-occupancy deliverable.

## 4. Lever C — real adverse-weather data and licensed simulators

**C1 K-Radar (NeurIPS 2022 D&B, arXiv 2206.08171; repo pushed 2026-06-26; verified 3-0).** ≈ 35K frames over
58 sequences (23 at night); weather counts summed from the per-sequence table: normal 12,781, fog 3,578, rain
4,780, sleet 7,040, light snow 2,237, heavy snow 3,753; Ouster os2-64 + os1-128, four ZED2i stereo cameras,
RTK, 93.3K boxes. The radar is a post-FFT RETINA-4ST magnitude tensor (64 × 256 × 107 × 37, ≈ 250 MB/frame,
12–15 TB, shipped HDD, no I/Q) that cannot pass through GRT; the Google-Drive portion (Doppler-collapsed polar
tensor, radar point clouds, LiDAR 0.6 TB, cameras 0.4 TB) can feed the fusion stage and, above all, adjudicate
between our dropout simulator and Hahner's clutter at the point-cloud level with no radar bridge. Licence: data
CC BY-NC-ND (no root LICENSE file, version unstated; commercial route via Zeta Mobility), code Apache-2.0; nothing
derived enters the deliverable. Cost: subsets of the 1 TB portion, 2–3 weeks for an adapter and metric re-targeting.

**C2 licence map (LICENSE files and headers fetched 10/13; verified 3-0).** Hahner fog (ICCV'21) and snowfall
(CVPR'22): CC BY-NC 4.0. MultiCorrupt (IV 2024) is labelled MIT but its `converter/lidar.py` is ≈ 76 % verbatim
Hahner code with licence headers stripped (NC is non-sublicensable): treat its LiDAR fog / snow as NC; its camera,
beam-reduction and misalignment converters are RWTH-authored MIT and portable. LISA (Kilic et al. 2021) is
GPL-3.0 with no NC clause, archived: usable as an unshipped judge / augmenter whose outputs carry no GPL obligation
(its physics description was refuted 0-3 → validate in-house; bundled `mie.c` of unstated origin). RoboBEV / Robo3D
corruption code and the nuScenes-C / MultiCorrupt data: CC BY-NC-SA 4.0 (metric formulas can be re-implemented).
Our dropout simulator must stay clean-room with respect to Hahner's code and tables. Proposal: leave-one-simulator-
out with three judges (ours, Hahner, LISA); LISA integration 2–5 days; a retrain per direction ≈ 12–15 GPU-h.

## 5. Lever D — the open evaluation slot (verified 3-0 / 3-0 / 2-1 / 3-0)

MultiCorrupt (IV 2024): LiDAR + camera, 10 corruptions × 3 severities, RA / mRA and RRA / mRRA vs BEVFusion; the
words "radar" and "rain" appear nowhere. RoboBEV (TPAMI 2025 ext., arXiv 2405.17426): camera, 8 × 3, mCE / mRR vs
DETR3D; its fusion experiment excluded fog / snow; its sensor-failure ablation keeps LiDAR only in a frontal
[−45°, 45°] FOV (a precedent for our sector blockage). Robo3D (ICCV 2023): LiDAR-only, 8 corruptions, mCE / mRR
plus absolute scores. Dong et al. (CVPR 2023): 27 LiDAR + camera corruptions × 5, code MIT. None covers radar. The
protocol chapter should adopt RA / RR + CE with the ratio inverted for Chamfer, 4 severities, a fixed in-house
baseline (selector D), absolutes alongside ratios, and position itself as the first grid with a raw-ADC radar branch
and radar-specific corruptions (radome blockage, stopped-vehicle Doppler collapse, interference). Cost 1–2 days
metrics, 2–4 days porting the MIT converters.

## 6. Lever E — the task wording (direct fetches 10/13; the run's claims about the page were refuted, the fetch confirms the wording)

Official page (mscvprojects.ri.cmu.edu/2026teamf2): "Multi-Modal Fusion and Synthetic Data Generation for Adverse
Driving Scenarios"; three components (world-model synthetic data, radar representation learning with GRT, sensor
fusion); "Oshkosh vehicles operate in harsh and dynamic environments" where "perception reliability is critical";
rain, snow, fire and dust storms; "evaluating its effectiveness for 3D perception". The words "3D detection" and
"occupancy" do not appear. Advisors: Matthew O'Toole, John Zucca, Monika Sri Vyshnavi Nagalla; team Po-Lin Chen,
Yihao Zhao. Oshkosh in public (Construction Equipment, 17 Jan 2022, ExLF leader-follower with U.S. Army GVSC;
secondary source): radar + LiDAR with learned classification; "A radar is very good at seeing through dust, smoke
and rain"; LiDAR "capable of detecting the ground surface and other objects with high precision"; needs: speed on
slopes and rough terrain, obstacle avoidance, ignoring vegetation and heavy dust. Options: (1) perception
reliability as the deliverable (per-cell belief + conflict + sensor-health flags; mostly built); (2) free space and
traversable ground with uncertainty for low-speed convoy / yard operation (the stopped / creeping regime of A1);
(3) keep occupancy with boxes as a readout. The sponsor's current requirement is not verifiable from public
sources: ask John and Monika directly.

## 7. IP, CP boundary, workflow (practice, not cited findings)

- CC BY-NC 4.0: publication yes, commercial no, non-sublicensable, notices kept; whether a model trained or
  evaluated on NC material is an "adaptation" is unsettled (Creative Commons FAQ) → treat such weights as NC. ND
  adds no sharing of adapted material. GPL-3.0: outputs not covered. Three artefact classes (code, caches /
  simulated data, trained weights) × three provenance tags (clean / NC-touched / ND-eval); the deliverable is
  assembled from clean-tagged artefacts only; the paper may use all with disclosure. Open: Oshkosh (which classes
  must be clean; evaluation-only NC / ND use), the MSCV program office (agreement text; the public sponsorship page
  could not be read on 10/13), Yannis (cube statistics inside the capstone; CMU academic-integrity disclosure to
  both courses).
- Workflow, measured 10/13 on the pod: NAS sequential 400 MB/s; NAS random 4 KiB read 6.8 ms (147/s) — the memmap
  access pattern; local overlay disk 621 GB free, 2.9 GB/s; caches 1.7 TB (fusion_bev 1.1 TB); one (scenario, mode)
  evaluation row 2.3 min (140 rows ≈ 5.4 h); A6000 48 GB shared, 60 GiB cgroup. Practice: stage per-fold hot
  caches locally, frame-major chunked layouts, precompute frozen features once, 300-frame pilots with bootstrap CIs
  before any full run; expected 3–5 × on the evaluation loop (estimate). The research angle on workflow produced
  no verified claims.

## 8. What did not survive verification (do not cite)

Refuted 0-3 unless noted: radome / fascia blockage from a normalised-Doppler "clutter ridge" and its three
statistics (patent US10162046); 77 GHz rain backscatter as a near-range cluster of ≈ 5 m at 16 mm/h / ≈ 11 m at
98 mm/h (arXiv 2305.01336); a 0.5 m/s range-rate static / moving threshold (RadarScenes; 1-2); LISA's rain / snow
Monte-Carlo description; "phase can be dropped to halve the caches" (the CFAR +31.5 % figure itself is confirmed);
"GRT asserts weather robustness but never tests it; ColoRadar fine-tuning is a demonstrated path"; CV-RDCNet
architecture details; three claims about the MSCV project page (confirmed later by a direct fetch, not by the run);
nuScenes fusion losing 89 % / 95 % mAP without LiDAR. Angles with no verified claim: radar self-diagnostics,
measured 77 GHz weather effects, sponsor-stated requirements, IP norms beyond licence texts, workflow, temporal
BEV memory / test-time adaptation / conformal occupancy (dropped by the verification budget, not refuted). Caveats:
GRT Fig. 20 values read from the figure; K-Radar weather counts summed from a table; Rai et al. four sequences, no
CIs; licence readings are not legal advice.

## 9. Proposed plan (needs Po-Lin's OK; Stage 2 keeps running as the fallback paper)

- Track 1, weeks 1–2, ≤ 10 GPU-h, no permissions needed: ego-speed curve on our chirp and occ2d; cube statistics as a
  radar-side unknown mass; learned gates re-tested as DS mass; LISA as a third judge; RA / RR metrics. Gate 1 (10/26):
  a radar-side term improves the mud / rain / stopped rows with Hahner unchanged; learned gates beat D\* as DS mass
  or are closed.
- Track 2, weeks 2–7, 20–60 GPU-h, needs Tianshu's wrapper by week 2: frozen-feature cache → zero-init token adapter
  with camera dropout → judges ours / Hahner / LISA. Gate 2 (11/9): beats D\* and the selector where LiDAR fails on
  two judges, no clean-row regression beyond CI; otherwise one paragraph and E + D ships.
- Track 3, weeks 1–4, CPU + NAS, needs the licence answer: K-Radar fog / snow / rain / night subsets → simulator
  adjudication → "transfer to real weather" table.
- Decisions this week: Oshkosh (task wording, IP classes), Tianshu (wrapper, vel checkpoint), Yannis (cube
  statistics), Matt (Gate 1 bars, chirp recommendation). Rig day week of 10/19 and the 2027-01-15 stop-loss unchanged.

## 10. Who unlocks what

Matt O'Toole (bars, leave-one-simulator-out claim, radome signature at 77 GHz, chirp retuning) · Tianshu Huang
(decoder wrapper, vel checkpoint, raw-ADC adverse captures, overlap with an inclement-weather GRT paper) · Anthony
Rowe (co-authorship norms, collection plans) · John Zucca, Monika Nagalla (deliverable wording, IP classes,
evaluation-only NC / ND use, vehicle logs) · MSCV program office (agreement text) · Yannis (cube statistics vs the
CP chain, disclosure) · Yihao Zhao (local staging, K-Radar subset) · external: GRADE authors (Rice), Hahner (ETH),
Kilic (JHU), K-Radar (KAIST); CMU groups to consider if dust / smoke perception becomes the task: AirLab, the mmWave
sensing group, NREC.

## Sources (verified set)

GRT https://arxiv.org/abs/2509.12482 · nrdk docs https://radarml.github.io/nrdk/grt · UNRIO https://arxiv.org/abs/2604.13584 ·
Rai et al. FUSION 2025 https://arxiv.org/abs/2506.14294 · Ronecker et al. ICRA 2024 https://arxiv.org/abs/2402.01488 ·
K-Radar https://github.com/kaist-avelab/K-Radar, https://arxiv.org/abs/2206.08171 · LISA https://github.com/velatkilic/LISA ·
MultiCorrupt https://github.com/ika-rwth-aachen/MultiCorrupt, https://arxiv.org/abs/2402.11677 · Hahner fog
https://github.com/MartinHahner/LiDAR_fog_sim · Hahner snow https://github.com/SysCV/LiDAR_snow_sim · Robo3D
https://github.com/ldkong1205/Robo3D · RoboBEV https://arxiv.org/abs/2405.17426, https://github.com/Daniel-xsy/RoboBEV ·
Dong et al. https://github.com/thu-ml/3D_Corruptions_AD · GPL FAQ https://www.gnu.org/licenses/gpl-faq.html · CC and AI
training https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/ · CMU academic integrity
https://www.cmu.edu/policies/student-and-student-life/academic-integrity.html · project page
https://mscvprojects.ri.cmu.edu/2026teamf2/ · ExLF article
https://www.constructionequipment.com/oshkosh-partners-army-autonomous-project · GRADE https://arxiv.org/abs/2609.10756 ·
MetaBEV https://arxiv.org/abs/2304.09801 · UniBEV https://arxiv.org/abs/2309.14516 · Grace-BEV https://arxiv.org/abs/2605.30983 ·
BEVFusion https://arxiv.org/abs/2205.13542 · Flamingo https://arxiv.org/abs/2204.14198 · LLaMA-Adapter
https://arxiv.org/abs/2303.16199 · Denoeux https://arxiv.org/abs/1807.01846 · Wei et al. ITSC 2023 https://arxiv.org/abs/2305.12409.
