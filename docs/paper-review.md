# 🧭 Paper-direction review: what to build for ICCV 2027 / RA-L, and why not ICCP (cloud session 10/07)

*Verbatim mirror of the Notion page https://app.notion.com/p/3f1503add8a681768d7fd393370fde70 (fetched 2026-10-07; Notion last edited 2026-10-06 23:03 UTC). Proposal, not a decision: `docs/plan.md` stays the scope authority.*

> 🛰️ Written 2026-10-07 by a Claude Code cloud session: planning only, nothing executed, nothing changed in the repo. For the 10/12 meeting with Matt. Method: 2 read-only code readers, 5 literature agents (web), 4 proposers (physics / learning / benchmark / robotics lenses), 3 judges (ICCV area chair / Matt-as-advisor / feasibility), one adversarial Reviewer 2 per top direction, one completeness critic. 15 candidate directions were generated and scored; they collapse into 6 clusters (section 3). Anything that depends on the lab server or on GPU numbers is marked UNVERIFIED where it could not be checked from the cloud. Companion (10/07): the server-side implementation plan for the recommended direction, with the paste-ready server prompt: <https://app.notion.com/p/3f1503add8a6815c8079d8407267a7d0>

# 0. Bottom line

1. **One paper, not three.** The three best-scored proposals (PHY-1, ROB-1, ML-2; judges' mean 7.5 / 7.5 / 7.3 of 10) are the same paper in three vocabularies: Po-Lin's A+ made operational. Working title: *Measured, not learned: per-cell sensor availability in physical units makes a single-chip radar foundation model a dependable fallback for camera and LiDAR*. Section 4 is its paper review.
2. **Default venue RA-L; ICCV 2027 is an upside to be earned.** All three adversarial reviewers put the ICCV acceptance probability at roughly 20-30 % even if everything lands, because four liabilities cannot be removed by 1/15: one non-public dataset; a threshold-dominated metric (GRT 1.005 → 0.518 m by threshold alone; an empty map scores 5.59 m while a dead radar scores 6.9 m); simulated weather whose equations ARE the proposed estimator; and re-implemented baselines on a custom grid. Submit to ICCV only if the five conditions of section 5 hold at the 1/15 stop-loss. Otherwise the same manuscript goes to RA-L (6+2 pages, rolling, presented at IROS 2027 / ICRA 2028). The RA-L version already exists in the experiments log today.
3. **ICCP: no.** ICCP wants an imaging-level inverse problem validated against an instrument on real captures. The only ICCP-shaped cut (PHY-3, an extinction meter from LiDAR backscatter statistics plus radar-ranged camera transmission, with a Cramér-Rao bound) has no instrument data and cannot have any by its 2027-03-16 deadline, which is also 10 days after ICCV's (mutually exclusive). O'Toole's group has used ICCP only for demos and posters since 2022; ICCP 2024-2026 had no radar or weather-fusion papers. This agrees with the 10/05 decision.
4. **The decisive work before 10/12 is CPU and conversation only** (section 7): fix and freeze the residual head's objective, recompute the claim-1 numbers on a stated row set with confidence intervals, count the LiDAR false returns on one smoke frame, and get the hardware / non-goal / IP / Tianshu-ownership questions answered. No novelty implementation.
5. **Two cheap additions move the paper more than any new head**: a real paired fog-machine + wet-radome capture on the already scheduled rig day (the only non-circular check, and the demo Matt rewards), and a degradation-trained camera control (1-2 GPU-h) that kills the confound "fusion saw degraded data, the single sensors did not".
6. **Candidate B (GRT feature-level fusion) is demoted** to a Tianshu-gated ablation: smallest headroom (late fusion already ties or beats the best single sensor on 13 of 16 rows), largest sim-to-real gap, about 280 GB of token cache, and the highest collision risk with a GRTv2 paper. O'Toole is a middle author on GRT (6th of 7) and RadarSim (7th of 8); the radar backbone is Rowe's and Tianshu's territory.

# 1. What the review established

## 1.1 Strengths a reviewer will credit

- Exact GRT reproduction on all 7 held-out traces; a bit-exact re-implementation of GRT's Occupancy2D; per-frame metrics saved for every run (CIs can be added without re-running anything); every degradation parameter tagged with a source or ASSUMED; a model-agnostic I/Q-level radar degradation hook (any raw-ADC model can be scored, nothing stored). It is the only benchmark found that degrades the radar signal itself (L4DR, MVDNet/RaLiBEV, V2X-R, OPV2V-R all leave radar untouched "to avoid artefacts").
- Three verified mechanistic findings that are publishable as analysis: (i) the convex-logit veto; (ii) the smoke shell is observed, not unobserved, so no gate rule can fix it (87-92 % of spurious smoke-S4 cells are LiDAR input); (iii) a no-training measured mask extrapolates to unseen severities where the learned gate does not (sector-180 LiDAR weight 0.041 → 0.005; night-S4 camera weight 0.267 → 0.061; 10 → 15 of 19 criteria).
- The residual-on-radar head: the untrained model equals radar alone (identity check 0.5217 = 0.5217 m); clean C+R 0.453 vs R 0.518.

## 1.2 Liabilities every ICCV reviewer will stack (none removable by 1/15)

- **Single non-public test location** (outdoor/fifth, stride 4, about 10.9k autocorrelated frames), one fold of five, one seed, no CIs anywhere, bike never tested, handheld / bike at walking speed, 22.4 m range, self-calibrated extrinsics fitted on test-trace sensor data (shallow optimum: edge score 0.296 vs 0.275 all-zero vs 0.245 null).
- **Threshold-dominated, non-monotone metric**: GRT 1.005 → 0.518 by threshold; heads 1.045 → 0.480; the validation threshold is tuned to the reported metric; an empty map is capped at 5.59 m while a wrong map is unbounded (mud S3 radar 6.94 m); Chamfer only (no IoU, precision/recall or AP); the pinned nrdk Chamfer differs from the GRT paper's number.
- **Circularity by construction**: the LiDAR false-return MLE inverts the simulator's own pdf; camera β equals LiDAR α by construction; radar transparency in smoke is assumed; the radome water film that dominates the rain rows is ASSUMED; filter v2 was tuned to the simulator's i.i.d. draws. In-sim "α-hat within 20 %" and "extrapolates to S4" are unit tests of the simulator, not results. Any "two alphas agree" result in simulation is vacuous.
- **Baselines**: B1 (Seeing Through Fog entropy) and B2 (RAF-style reliability) are still pending confirmation; RAF's actual recipe needs image-level clean/noisy/mixed labels, which the simulator could provide for free; no published camera-BEV baseline (camnet is PON-like but custom); CFAR not threshold-tuned (1.22 vs tuned GRT 0.52 is unfair); no classical fixed-ISM Bayesian or Dempster-Shafer no-learning baseline; no train-on-S4 ceiling.
- **Confound**: fusion heads trained on S2-S3, single sensors on clean only, so "fusion is robust" is partly "the single sensors never saw degradation" (a declared non-goal this semester).
- **Ownership and naming**: "availability-aware" is ASF (NeurIPS 2025), "reliability-aware" is RAF (ECCV 2026), "observability awareness" is ObsDriveBench (2026); GRADE (MobiCom 2026) already owns "zero-init residual on a raw-I/Q single-chip radar anchor" (depth, no LiDAR); a GRT robustness or fusion follow-up is the GRT owners' natural next paper and nothing public rules it out.

## 1.3 Advisor profile (literature agent; some items unverified)

- O'Toole is NOT a co-author of DART (CVPR 2024). He is 6th of 7 on GRT (ICCV 2025, Rowe senior) and 7th of 8 on RadarSim (3DV 2026, Ramanan senior); the radar program belongs to Rowe's WiSE Lab and Tianshu. A first-author paper with him must satisfy his taste AND the GRT group's stake.
- His recurring perception theme: exploit raw or richer measurements the standard pipeline discards (Multi-Echo LiDAR ICCV 2021; ADC azimuth super-resolution CVPR 2023; GRT's raw I/Q beats point clouds; ST-MVDNet CVPR 2022 with simulated sensor noise). Real captures and demos (Best Demo awards 2015 / 2023 / 2026; partly unverified).
- Since 2022 his ICCP presence is posters and demos of CVPR / ICCV / SIGGRAPH work; his last ICCP-track papers are from 2021.
- RadarSim's future work: "a neural-implicit multi-sensor field that dynamically adapts to available modalities"; GRT's limitations: I/Q-1M is daylight and fair weather only. Nothing public from the group on fusion, weather, GRTv2, Tartan or an inclement-weather add-on (only the repo's meeting notes mention them) → ask Tianshu.
- Flavour he would most plausibly champion (agents' judgement): #1 measured availability with units from each sensor's own raw signal, validated on a real degradation; #2 radar-anchored metric depth (but GRADE just did dense raw-ADC radar depth, Sep 2026); #3 feature-level fusion (Rowe's and Tianshu's, not his); #4 benchmark; #5 object readout.

## 1.4 Venue facts (verified on official sites where marked; the rest extrapolated)

| Venue | Deadline | Status | Fit for this work |
|---|---|---|---|
| ICCV 2027, Hong Kong, Oct 2-8 (verified) | about early March 2027 (extrapolated; CFP not out) | primary upside | 20-30 % with the full package; simulated-only weather is not fatal by itself (HRCP CVPR 2026 precedent, unverified) but stacks with the other liabilities |
| ICCP 2027, College Park, Aug 2-4 (verified) | Mar 16, 2027 (one agent; not retrievable from the site) | no | mutually exclusive with ICCV; wants instrument-validated imaging; no radar or weather papers 2024-26 |
| RA-L (verified: 6+2 pages, first decision within 3 months) | rolling | **default** | the honest home; present at IROS 2027 / ICRA 2028 (270-day rule unverified) |
| IROS 2027 / ITSC 2027 | about Mar 1, 2027 (RAS calendar, unverified) | same-week alternative to ICCV, not an addition |  |
| CVPR 2027 | Nov 16, 2026 (verified) | ruled out | before the 12/7 final |
| NeurIPS 2027 Evaluations and Datasets | about May 2027 (extrapolated) | only for a co-authored benchmark with Tianshu | data and code must be hosted at submission (IP not cleared) |
| RSS 2027 | Dec 4, 2026 (verified) | optional 6-page gamble | collides with the 11/20-12/7 crunch |
| WACV 2028 Applications / ICRA 2028 (Sep 2027) | mid-2027 | after an ICCV rejection |  |

# 2. Literature verdict (five agents: what is taken, what is open)

**Taken (cite, do not claim):**
- Non-learned cue steering fusion, trained clean, tested on unseen weather types: Seeing Through Fog (CVPR 2020).
- Learned reliability / availability / routing under weather or sensor failure: RAF (ECCV 2026), ASF (NeurIPS 2025), SAMFusion (ECCV 2024), MoME (CVPR 2025), MetaBEV (ICCV 2023), VG-SAF (TVT, submitted 2026: learned reliability calibrated to injected severity and evaluated BEYOND the training range → "first severity-extrapolation test" is gone; "learned reliability does not extrapolate" must be shown with a fair B2).
- Radar range as the geometric anchor for camera-contrast fog density: Mori et al. 2006/2007 (Denso). Road-plane camera visibility: Hautière et al. 2006. Dark channel: He et al. 2009. LiDAR-only extinction → per-sensor max visibility range: Waymo patent US11656629B1. LiDAR-only Bayesian visibility in fog AND smoke on real chamber data: Montalban et al. (JQSRT 2023), a direct competitor to α-hat from LiDAR. Raycast "where beams reached" as an input: Hu et al. WYSIWYG (CVPR 2020).
- Dense raw-ADC single-chip radar as a metric depth anchor with the camera as a zero-init residual, real smoke, particle sensor, public data: GRADE (MobiCom 2026, arXiv 2609.10756). "Radar works in smoke" in learning papers: milliMap (MobiSys 2020), RadarHD (ICRA 2023, Rowe group), PanoRadar (MobiCom 2024).
- The combination rule "additive log-odds with per-sensor exponents, abstain = no evidence": Bayesian occupancy grids (Moravec and Elfes 1985; Elfes 1989), Dempster-Shafer evidential grids (Pagac 1998; Nuss 2018), logarithmic opinion pools (Genest and Zidek 1986), product of experts (Hinton 2002; Cao and Fleet 2014). Not a contribution.
- Forward models (used to simulate, never to estimate): Hahner ICCV 2021 (fog) / CVPR 2022 (snow), LISA 2021, Rasshofer 2011, Kim et al. 2001 (wavelength independence only for fog with V below 500 m; NOT for sub-micron smoke).
**Open (defensible; no paper found does it):**
- Label-free per-cell availability for ALL THREE sensors, computed analytically from each sensor's own measurement (LiDAR false-return statistics and reach; camera transmittance anchored on radar or flat-ground range; radar echo margin over its measured noise floor), used as evidence weights in one dense BEV occupancy head, compared head-to-head with entropy (STF), learned reliability (RAF-style) and learned availability (ASF/MoME-style) at HELD-OUT severity, on a frozen radar foundation model.
- Wavelength-scaled cross-sensor extinction consistency (camera vs 865 nm LiDAR, radar as the unattenuated reference) as an online fault or obscurant-type cue, measured on real fog rather than asserted.
- A paired, physically parameterised, multi-severity degradation of RAW single-chip radar I/Q + LiDAR + camera with clean-LiDAR GT; no public real set combines raw-ADC radar, LiDAR, camera and measured visibility (GRADE lacks LiDAR; MuFoRa lacks radar; K-Radar and DENSE lack per-frame visibility or dense raw radar).
- Characterising a raw-ADC radar foundation model's silent failure under radome contamination and predicting it from a measurement-side health statistic (every weather benchmark leaves radar untouched).

# 3. The direction menu (15 proposals in 6 clusters)

Scores are the mean overall (1-10) of the three judges; R2 is the adversarial reviewer's verdict.

| # | Cluster (proposal ids) | Score | R2 verdict | One-line claim | Cost to a decisive result | Venue |
|---|---|---|---|---|---|---|
| A | **Measured-availability fusion on a radar anchor** (PHY-1, ROB-1, ML-2 = A+ corrected) | 7.5 / 7.5 / 7.3 | survives, borderline (20-30 % ICCV; RA-L likely accept) | per-cell availability with units (LiDAR transmittance × medium-return posterior, camera transmittance / photon SNR, radar echo margin) replaces the learned gate and extrapolates to never-trained severities | about 16 GPU-h core + 20 for B1/B2; 12-15 Claude days; Po-Lin 15-20 h | RA-L default, ICCV if section 5 holds |
| B | **Abstain, don't vote: pooling fix + mechanism analysis** (ML-1, BENCH-2) | 6.8 / 6.0 | does NOT survive as an ICCV headline; solid RA-L | the softmax-convex gate vetoes radar; evidence attenuation with monotone measured exponents removes it; threshold dominance and a trust-map protocol | about 14 GPU-h; 2-3 Claude days; verdict by 11/10 | Stage 0 of A; the RA-L paper if A's estimator fails |
| C | **Paired real capture: fog machine, wet or muddy radome, day/night route** (BENCH-3, ROB-3) | 6.3 / 5.8 | not a paper; "fund this before anything that needs GPU" (AC) | first-order models vs measured statistics of the same static scene; a radar health flag from the I/Q noise floor validated on a real radome | 2-3 h on rig day + 2-3 h night route; 2-3 GPU-h; about 100-150 USD; Po-Lin 12-16 h | component of A; the only non-circular check |
| D | **Extinction meter from perception sensors** (PHY-3) | 4.2 | likely reject (no instrument data) | per-azimuth α from LiDAR backscatter + radar-ranged camera transmission with a CRB, validated vs measured visibility | under 5 GPU-h but needs chamber data or an instrumented capture | the only ICCP-shaped cut; not reachable by Mar 2027 |
| E | **I/Q-1M-Adverse benchmark** (PHY-2, BENCH-1) | 5.2 / 4.3 | borderline NeurIPS E&D, weak ICCV | first I/Q-level multi-sensor severity benchmark; measured radar detectability predicts GRT error | 30-60 GPU-h + 2-4 weeks release engineering; IP and licence audit | co-author with Tianshu after 12/7, or the evaluation section of A |
| F | **GRT feature-level fusion, candidate B** (ML-3, ROB-4) | 4.2 / 3.3 | "GRT plus an adapter"; highest collision risk | camera tokens cross-attend into GRT's frozen occ2d decoder (+ availability-biased attention) | 4-5 Claude days + about 15 GPU-h + about 280 GB cache | Tianshu-gated ablation only |
| G | Sections, not papers: object readout "radar localizes, camera names" (BENCH-4, ROB-2); radar-as-night-teacher test-time adaptation of the camera (ML-4) | 3.3-4.3 | section-level |  | 4-8 GPU-h each | one table / the real-night section of A |

## 3.1 What each cluster needs, and its one biggest objection

**A. Measured-availability fusion (recommended core).** Keep from A+: α-hat from the pre-filter LiDAR false-return distribution; camera transmittance anchored on radar or flat-ground range; radar SNR from the measured noise floor; "measure, don't learn"; honest limits (rain α ≤ 0.008 per m is not identifiable; night has no airlight). Five corrections the reviewers insist on:
1. Radar ANCHORS geometry, it does not "measure the medium" (a 77 GHz single-chip radar does not sense fog or smoke particles).
2. Drop the two-α agreement as a simulated result (identical by construction); report the camera/LiDAR ratio as a MEASUREMENT on real fog (expected about 1 for fog, different for soot) and use disagreement as a fault cue.
3. Change the combination rule to evidence attenuation (an unavailable expert contributes zero evidence; the output equals GRT by construction) AND add a medium-return likelihood, because the S4 failure has two causes already isolated: the veto, and the shell being observed rather than unobserved.
4. Read the LiDAR range image BEFORE the filter and use a legitimate inference-time depth (radar or flat ground), never the clean Depth Pro depth the simulator used.
5. Use an asymmetric LiDAR inverse sensor model: transmittance scales FREE-space evidence; the false-return posterior P(medium given r, α-hat) gates OCCUPIED evidence. Transmittance alone would switch the LiDAR off at 2 m at S4 and halve it at 5 m at S2, where the filtered LiDAR is still the best sensor.
Biggest objection: circularity, plus "the best case is to switch the dead sensor off, which two thresholds already nearly do" (hard mask night S4 0.588 vs target 0.570). Answer with intermediate held-out severities (V = 30 / 10 / 7 m; night 1/256) plotted as Chamfer-vs-α curves with the fitted LiDAR-to-radar crossover range, and with the local or partial failures (sector 60/120, mud S1/S2, plume) where a binary mask loses (sector 60: 0.111 → 0.165) and a graded availability should keep the gain.
**B. Pooling fix + mechanism (Stage 0 of A; the RA-L fallback).** Full factorial on the residual recipe: pooling rule (softmax-convex vs independent exponents) × exponent source (free CNN gate vs monotone-in-availability vs hard mask) × objective (as is vs calibrated anchor + minimum-correction), 3 seeds, block-bootstrap CIs. The cells "softmax + calibrated objective" and "softmax + monotone exponent" are mandatory, otherwise the pooling claim is unfalsifiable (the gain may come from the objective fix: the 10/06 diagnosis found "keep radar" used 0.01-0.07 because BCE's operating point is not the Chamfer one). Biggest objection: the fix is a 35-year-old Bayesian / Dempster-Shafer update with a two-parameter gate, and the mud "abstention works" criterion is met by predicting nothing (5.59 m cap). So report precision/recall at 1-2 m and both directed Chamfer terms, and show the output equals the anchor, not merely empty.
**C. Real paired capture (the non-circular check, and Matt's demo).** On the already scheduled rig day, bounded to about 2 h and argued within Matt's own "hardware can eat the project" rule: tripod, static outdoor scene (2 people, a parked car, cones at 3-15 m), one clean pass as LiDAR GT, 3 fog-machine densities (theatrical glycol fog, about 60 USD), a black/white contrast chart at 3 / 6 / 10 m (a Koschmieder visibility meter: α for the camera without any prior), a 30 USD PM2.5 logger (as GRADE did), a corner reflector or metal plate for the radar echo margin; then 20 minutes of wet radome / mud smear / wet cloth as a calibrated attenuator; plus the planned day/night handheld route. Pass criteria written before the capture (section 4.4). Cheap mandatory subset if no fog space is permitted: the radome test + the night route (P about 70 %); the fog segment (P about 40-50 %) needs a permitted space and Tianshu's OK on a borrowed rig. Glycol fog is not soot: a stated limitation, not a blocker. Enables ROB-3's crisp claim: GRT fails silently under radome loss (6.9 m, worse than empty, with no drop in its own confidence) and a noise-floor statistic predicts it (target AUROC ≥ 0.9).
**D. Extinction meter (ICCP cut).** Keep the estimator code (about 80 % shared with A) and the identifiability / CRB analysis as a supplement; do not plan an ICCP submission. Revisit for CVPR 2028 / ICCP 2028 only if an instrumented fog session or chamber data (DENSE, MuFoRa) materialises.
**E. Benchmark.** The I/Q-level protocol, measured radar detectability and the radome validation go INTO paper A as its evaluation section and radar-availability term; the release-oriented benchmark (one dataset, one radar, one raw-ADC model, simulated rows) cannot meet the breadth bar of Robo3D / RoboBEV / RoboDepth and belongs to a co-authored NeurIPS E&D or RA-L letter with Tianshu after 12/7, after the IP and licence audit (Depth Pro, SegFormer labels, nuScenes-trained VoxelNeXt).
**F. Candidate B.** Feasible without editing the submodule (hydra target swap or forward hooks; the local older GRT copy shows a 1024-query-token decoder; nrdk layout UNVERIFIED here). Run only if ML-1/A pass early, GPUs are idle and Tianshu agrees in writing; expected outcome: a marginal or negative ablation ("does fusing earlier help where late fusion already ties?").
**G. Sections.** Object readout: fix the protocol (teacher thresholds and τ tuned OFF fifth; Hungarian one-to-one matching; the headline 0.16 → 0.83 precision is at GRT's logit above 0, it is 0.07 → 0.25 at the paper's own validation threshold; the `_camera/segment` id order conflicts with the red-rover docs and needs a citable source; add the cone class Oshkosh asked about, 5,674 teacher cone boxes already exist). Night TTA (ML-4): a known mechanism in a new pairing; worth doing only as the real-night section (turns the single real row into a method result; about 5 GPU-h) and it renegotiates the "no training on degraded data" non-goal.

## 3.2 Directions nobody proposed that deserve one line each (critic)

- **Ego-motion / temporal consistency as a label-free medium detector**: smoke returns are sensor-fixed and incoherent over time, surfaces are world-fixed; I/Q-1M ships poses and the unused `vel` checkpoint; CPU-only on cached BEVs; independent of Beer-Lambert (a second way to break circularity); trivially easy in-sim (i.i.d. draws), so its real test is the fog capture. Candidate for the medium-return likelihood in A.
- **Night-first framing**: the only real row is night (camera physically degraded, radar unaffected, LiDAR GT valid); a paper whose headline figure is the real day/night route with photometric-SNR availability, and whose smoke rows are the simulated stress test, is more defensible than smoke-first. No new physics needed.
- **Availability-conditioned operating point**: a per-frame decision threshold that is a monotone function of measured availability, plus temperature-scaling GRT's probabilities before they anchor the residual head (one parameter; fixes the 10/06 objective mismatch and the dead-radar rows); CPU-only on existing prob caches.
- **Day-run LiDAR map as GT for the night run** (red-rover ships a Cartographer pipeline): the only way to get a real C+L+R row on the November route.
- **Public-benchmark transfer of the mechanism, not the sensors**: brightness-availability abstention in Spring's BEVFusion setup on nuScenes night / rain would supply the "one public real-weather number" every reviewer asks for (about 1-2 weeks, 20 GPU-h). Optional; it answers the non-public-dataset objection without raw-ADC radar.

# 4. Paper review of the recommended direction (cluster A)

## 4.1 Title candidates

- Measured, not learned: per-cell sensor availability in physical units for dependable camera-LiDAR-radar occupancy.
- Abstain where the measurement did not reach: transmittance- and SNR-weighted evidence fusion on a radar foundation model.
Avoid "availability-aware" (ASF), "reliability-aware" (RAF), "observability-aware" (ObsDriveBench), "radar measures smoke" (it does not), "physically valid" (say "estimated from the degraded measurements, validated on one real fog capture").

## 4.2 Claim and contributions (three, no more)

> Claim: a low-cost single-chip radar read through a frozen raw-ADC foundation model becomes a dependable fallback when camera or LiDAR cannot see, if each optical sensor's per-cell availability is MEASURED from its own degraded signal (LiDAR: extinction from pre-filter false-return statistics → free-space transmittance and a medium-return posterior; camera: transmittance anchored on radar or flat-ground range, photon SNR at night; radar: echo margin over its measured noise floor) and combined by evidence attenuation on the radar anchor, so that on severities never trained on the fused map is within 10 % of the best available sensor subset, where learned gates, entropy steering and learned per-cell reliability each miss by 10 % or more, at no more than 3 % cost on trained rows.
1. The mechanism: softmax-convex pooling of expert logits lets a confidently empty expert veto the radar; measured availability as evidence exponents removes it (the hard mask is the binary special case). Verified in the log.
2. Per-cell availability with units for all three sensors from quantities the standard pipeline discards (pre-filter false returns, the radar noise floor), with declared identifiability limits (rain, night) and an asymmetric LiDAR inverse sensor model.
3. A held-out-severity protocol on a paired I/Q-level benchmark plus one real paired capture (fog / radome / night), with the camera/LiDAR extinction ratio and radar invariance reported as measurements.

## 4.3 Method sketch (small changes to existing code)

- `bev/lidar_observability.py`: tap `degrade()` between the weather step and the filter; per-azimuth truncated MLE of exp(−2αr)/r² on no-target beams (truncation known, 10 m) plus ground-beam survival at the known ground range; emit α-hat(θ), free-space transmittance exp(−2 α-hat r), and the medium-return posterior; on real data use the Ouster `rfl` channel.
- Camera: dark-channel transmittance on the linearised pinhole image, airlight from the sky rows; β-hat = −ln(t) / d with d from the first radar-occupied cell per azimuth (object pixels) or flat-ground geometry with the known camera height (ground pixels; the Hautière path); photometric-SNR column availability for night (brightness only fires at S3/S4 by construction, since gain compensates S1-S2).
- Radar: save `p_noise` and the range-power profile from `augment/radar_degrade.py`; per-frame echo margin of persistent reflectors (ground / static clutter); detectability D_R; a "radar dead" flag.
- `fusion/model.py` ([GatedFusion.parts](http://GatedFusion.parts)): fused = base + Σ a_m · δ_m with independent a_m in 0..1 (no softmax); a_L split into free-space and occupied terms; one or two scalars per sensor fixed on S2-S3 validation (pick_mask template) or analytic as the main row; the learned-gate version as an ablation.
- Objective: calibrate the radar anchor inside the loss (a temperature on logit(p_R)) and freeze it across all rules and baselines before any ablation.

## 4.4 Experiments the reviewers call must-have (merged from the three R2 reviews)

1. Stage 0 "rule vs source" on the existing measured maps with the objective fixed and frozen; plus a no-expert Bayesian OGM baseline (a_m × logit p_m on the single-sensor maps), an oracle-α row and a train-on-S4 ceiling.
2. Estimator study (CPU): α-hat from LiDAR vs true α on fifth smoke S1-S4, snow S3-S4, rain (declared non-identifiable), per-azimuth on the 60-degree plume; camera β-hat with three anchors (flat ground / radar / LiDAR reference) scored against the simulator's EXPORTED effective β field, not the nominal 3.912/V; the three-way comparison must include a scene where only radar can anchor, or "radar-anchored" leaves the title.
3. Intermediate held-out severities (smoke V = 30 / 10 / 7 m; night 1/256) and S1: Chamfer-vs-α curves per method with the fitted crossover range; the claim is a monotone, moving crossover, not two S4 points.
4. Mismatched simulators: Hahner ICCV 2021 LiDAR fog on `lidar/rfl` (zero download), clumpy smoke (`corr_block`), a different camera veil renderer; re-score the S4 FUSION on the regenerated weather, not only the estimator.
5. Faithful baselines under one threshold rule: B1 entropy (STF; clean-only and S2-S3 training), B2 with RAF's actual recipe (image-level labels are free in the simulator) plus a monotone-calibrated variant (VG-SAF-like), hard and soft masks, filter v2, per-frame rule-based sensor selection on the same measured scalars (the paper-goal bar), a SAMFusion-style global distance prior, fixed-ISM OGM and Dempster-Shafer no-learning grids; release the code.
6. Real rows: (a) the November day/night route (C+R ≤ R with real radar; the camera SNR term); (b) the rig-day fog capture with the contrast chart: camera α from the chart, LiDAR α from the histogram, their ratio, radar range error through fog, GRT occupancy vs pre-fog GT; (c) wet or muddy radome: measured dB vs D_R and GRT's silent failure. Written pass criteria: the two α within ±30 % at 2 or more densities (a systematic disagreement is a wavelength finding, reported); the histogram matches exp(−2αr)/r² (KS p above 0.05) or the coherent shell is characterised; the radar echo margin changes under 1 dB across fog densities; radome loss within a factor of 2 of the assumed 6-60 dB two-way.
7. Statistics and metrics: the other two outdoor folds (+ one bike fold), 3 seeds for the headline, block-bootstrap 95 % CIs (10-30 s blocks, paired per frame) from the existing per-frame `metrics.npz`; both directed Chamfer terms, BEV IoU, precision/recall at 1-2 m, Chamfer-vs-threshold curves, medians next to means, the empty-map rate per row; empty-map and radar-only rows in every table; D_R must make mud S3 beat the empty map.
8. Degradation-trained camera control (camnet fine-tuned on the S2-S3 training images, 1-2 GPU-h; needs a changelog line) and reliability diagrams per expert per condition.
9. Sensitivity: ±50 % on every validation-chosen scalar; scatter gain, ρ median, airlight, patchiness, extrinsics ±2°, timing ±1 frame.
10. Head-to-head of the LiDAR α-hat vs a Montalban-style estimator and the camera α-hat vs Hautière's road-plane method.

## 4.5 Figures and tables

- Fig 1 the veto (toy plus one real smoke-S4 cell); Fig 2 trust maps re-expressed as availabilities with units (a_L, a_C per cell; α-hat(θ) polar plot; the plume wedge); Fig 3 α-hat vs α by level with per-frame σ and the mismatched-simulator curve; Fig 4 smoke S4 before/after the medium-return posterior with the pred→GT / GT→pred split; Fig 5 the real capture (chart, histogram, ratio, radar invariance; day/night route).
- Table 1 single sensors; Table 2 C+R claim rows with CIs; Table 3 C+L+R LiDAR-failure rows; Table 4 the ablation grid (rule × source × medium likelihood × radar availability × objective); Table 5 baselines; Table 6 real rows; appendix: every degradation parameter with source / ASSUMED and simulated / real labels on every row; a related-work table with columns (cue: learned / statistical / physical) × (sensors with availability) × (labels needed) × (severity extrapolation tested) × (output).

## 4.6 What not to claim

"First adverse-weather radar benchmark"; "radar measures the medium"; "the two alphas agree" in simulation; "no learning" (say: a 2-3-constant parametric form derived from sensor physics vs a 100k-parameter gate); vehicle-scale claims (frame as robust egocentric / mobile-robot perception, Oshkosh as motivation); a conformal or selective wrapper in the ICCV version (its guarantee is with respect to S2-S3, not S4).

# 5. Venue decision rule (apply at the 1/15 stop-loss)

ICCV 2027 only if ALL hold: (1) the real fog row with the contrast chart exists and both α estimates are reported against it; (2) the Hahner mismatched-simulator transfer keeps the estimator within 50 % and keeps the S4 fusion gain; (3) B1 / B2 (faithful recipes) are beaten at S4 with non-overlapping block-bootstrap CIs on 2 or more folds; (4) a second, threshold-free metric is in every table; (5) Tianshu has confirmed in writing that late fusion on GRT outputs plus the degradation protocol is Po-Lin's. Otherwise RA-L in Feb-Mar 2027 (same manuscript, 6+2 pages, drop the public-benchmark ask), presented at IROS 2027 or ICRA 2028. Never ICCP with this content. Keep one manuscript convertible between the ICCV and RA-L templates. If Stage 0 alone closes S4, the paper is a mechanism-plus-measurement paper and α-hat carries the physics section rather than the headline.

# 6. Schedule and budget to the stop-loss

| Date | Gate | Work (Claude Code unless stated) | GPU / hours |
|---|---|---|---|
| by 10/12 | decisions with Matt | section 7 checks (all CPU); one-pagers for A and the capture; the questions below | 0 GPU-h; Po-Lin 3 h |
| 10/13-10/31 | Stage 0 + estimators | fix and freeze the objective; evidence-attenuation rule with existing maps; α-hat / β-hat / p_noise exports; B1 / B2 queued; CIs from existing npz | about 8 (Stage 0) + 17 (B1/B2) GPU-h; Po-Lin 3 h |
| week of 10/19 | rig day | about 2 h bounded addition: radome test (mandatory), fog + chart (if permitted), taped LiDAR sector / covered lens as free real rows; the realworld loader written BEFORE rig day | Po-Lin 4-6 h |
| 11/7 | kill gate 1 | LiDAR α-hat within 50 % at S3? camera β-hat within 50 % at S2-S3? else drop the estimator, keep cluster B |  |
| 11/14 | kill gate 2 | attenuation head beats the hard-mask head on smoke S4 / night S4 while holding S1-S3 within 3 %? else the mask pair is the method (RA-L) | about 8 GPU-h |
| by 11/20 | oral + capture done | night route; the oral shows Stage 0-2 and the capture | Po-Lin 6 h |
| 12/1-12/20 | rigor block, unattended | second fold (bike), 3 seeds, factorial ablation, intermediate severities, Hahner transfer, camera control; one block approval | about 40-60 GPU-h, 2-3 wall weeks (runs serialise) |
| 12/15 | kill gate 3 | Hahner transfer holds? else claim within-model only, write RA-L |  |
| 1/10-1/15 | freeze + stop-loss | section 5 rule; results table frozen |  |
| Jan-Feb | writing (Po-Lin remote) | one manuscript, two templates | Po-Lin 15-20 h |
| early March | submit | ICCV or RA-L/IROS (one of them) |  |

Budget reality check (critic): the full package is about 80-100 GPU-h (2-4 wall weeks on the shared pod, approve as blocks) and 40-50 h of Po-Lin's time if everything in sections 3-4 is attempted; his real budget before 1/15 is about 20-30 h. Hard cap to set on 10/12: Stage 0 + estimators + radome/night capture + B1/B2 + CIs are mandatory; the fog segment, second fold and camera control are the next tier; everything in cluster G and candidate B is cut unless GPUs sit idle.

# 7. Before 10/12 (no novelty implementation; CPU and conversation only)

**Checks to run on the server (each under 1 h CPU):**
1. Re-run `eval/claim_report.py` for `avail_resid_g1` and record the C+R mean on three stated row sets (16 trained rows; 21 rows; 21 rows without mud S3/S4) with medians; fix the docstring (25 → 21); correct the stale "0.82 vs 0.81" in `docs/paper-goal.md` section 5 and `docs/plan.md`. Decide whether claim 1 of the paper bar is already met.
2. Paired block-bootstrap CIs from the existing per-frame `metrics.npz` for the rows every pass criterion hinges on (night S3/S4, smoke S2-S4, plume, sector 180, clean, mud S3). Several "passes" are 1-2 mm apart (0.568 vs 0.569; 0.469 vs 0.471) and may be noise; rewrite criteria as effect sizes if so.
3. Count, on one cached smoke S1-S4 range image of fifth (pre-filter), the no-return pixels in the FOV crop and the false returns per frame; compute the MLE α-hat on that frame. This decides whether the estimator has 1e3 or 1e4 samples and whether the 10 m truncation biases it (the "about 1e4 per frame" figure is an unverified estimate).
4. Run the existing hard and soft masks and `eval/resid_threshold_check.py` on the `avail_resid_g1` checkpoint (prediction only, about 4.5 GPU-h: needs Po-Lin's OK) to establish the cheap-physics floor any new head must beat.
5. On the server read nrdk's Occupancy2D (range weighting, Dice), PolarChamfer2D (on_empty) and the occ2d decoder module names (15 min): resolves every UNVERIFIED line above and candidate B's hook feasibility.
6. Check that I/Q-1M poses and the `vel` checkpoint are usable for fifth (gates the temporal-consistency idea).
7. Doc hygiene before the log becomes a paper source: the duplicated Table 5 Stage A entry and the orphaned Result-2 fragment in `docs/experiments.md` (lines 458-490); files referenced by the docs but missing from the repo (`docs/meetings/2026-10-01-tianshu-notes.md`, `scripts/cosmos_q3_summary.py`, `scripts/run_cosmos_q3.sh`): commit or recover from the server.
**Ask Matt on 10/12:**
- Does he want the measured-availability paper (section 4) and would he champion it at ICCV, or does he prefer RA-L from the start given handheld data and a non-standard metric? ICCP: confirm "no".
- A roughly 2 h hardware addition on the scheduled rig day (fog machine + contrast chart + PM2.5; wet or muddy radome with a reflector; taped LiDAR sector) against his "hardware can eat the project" rule; where theatrical fog is permitted.
- Non-goals to renegotiate explicitly (each needs a changelog line): "no architecture search / no uncertainty modelling" (the ablation grid and the no-learning DS baseline), "no single-sensor training on degraded data" (the camera control; night TTA), "no tuning the simulation to real measurements" (validating is in scope; re-tuning after the radome / fog measurement is a plan change), "no hand-labelled boxes" (only if the object readout becomes a claim).
- Oshkosh IP: is releasing baseline code and derived caches allowed (reviewers will ask; NeurIPS E&D requires it)?
- Sign-off on the pinned Chamfer definition and on adding threshold-free metrics; CFAR threshold-tuning as the fair classical column; the BEV-vs-3D question for Table 5; which classes matter (pedestrian / vehicle / cone).
**Ask Tianshu before the rig week (add to the existing agenda C1 / C4 / A4 / D3):**
- Is a GRTv2 / inclement-weather / fusion paper in progress (collision for A, B, E)? Which tables are the capstone paper's, in writing; the degradation protocol offered as a shared contribution.
- Is reading GRT's decoder tokens through a wrapper acceptable (only matters for candidate B)?
- Has the rig's camera mount or radar chirp config changed since I/Q-1M (the self-calibrated extrinsics and the occ2d checkpoint both assume not)? Can roverd record Ouster dual-return? Water or mud on the radome of a borrowed rig?
- The source of the `_camera/segment` id order; the nature of the I/Q-1M timing issue.
**Ask Yannis (10/7 office hours, item E2):** whether the capstone's classical range-FFT / SNR chain and the shared captures can be touched by the CP project at all; until answered, keep every classical-radar line in the capstone repo only.

# 8. Risks and constraint violations the directions carry (stated, not discovered)

- Circularity (section 1.2) is by construction, not a risk; only the mismatched simulator and the real capture answer it.
- Wavelength dependence: one α for a visible camera and an 865 nm LiDAR holds in fog (V below 500 m) but not in sub-micron soot, i.e. exactly Oshkosh's smoke; glycol fog validates the fog branch; say so.
- The rain rows rest on an ASSUMED radome film; rain α is not identifiable; keep rain secondary.
- Night camera availability is separate physics (no airlight) and the simulator has no light sources; the real night route may disagree with augmented night for a reason unrelated to the method.
- Metric: a method whose main effect is deleting LiDAR cells is favoured by the empty-map cap; threshold-free companions are mandatory.
- Hardware: rig day may slip; no fog space; condensation couples atmosphere and contamination (also a finding).
- Ownership: a GRT robustness study is the GRT owners' territory; late fusion on GRT outputs is the least intrusive framing; never touch tokens without written clearance.
- Po-Lin's hours and the Dec-Feb absence: queue December work as approved blocks; the research design, pass criteria and claim wording are his and cannot be delegated (paper-goal section 7).

# 9. Corrections the review found in the current docs and code

- `eval/claim_report.py` averages 21 rows = clean + 5 conditions × S1-S4, so the 0.763 vs 0.869 mean INCLUDES the never-trained S4 rows and the dead-radar mud S3/S4 rows; the docstring still says 25. The paper-goal "0.82 vs 0.81" is the stale 10/02 25-row set. Claim 1 of the paper bar may already be met on the 16 trained rows: recompute before quoting.
- O'Toole is not on DART; he is a middle author on GRT and RadarSim (section 1.3).
- The `_camera/segment` id mapping (code: 4 = person, 7 = vehicle, validated empirically) conflicts with the red-rover docs (person = 6); the code's order is alphabetical; the paper needs the citable processing source.
- The Table 5 headline (radar pedestrian precision 0.16 → 0.83) is at GRT's logit above 0; at the paper's own validation threshold it is 0.07 → 0.25 and vehicle recall falls from 0.53 to 0.45. The teacher's persistence thresholds and the extrinsics were both chosen on the test trace (no labels involved, but it must be disclosed).
- "R is unaffected by smoke" (0.51-0.53 at S1-S4) is a simulator choice: smoke path loss 5/20/45/90 dB/km with only the S4 value sourced and no clutter.
- The `~1e4 false returns per frame` and Fisher-information estimates behind the α-hat feasibility are back-of-envelope; count them (section 7, item 3).
- The radar noise floor `p_noise` is computed per frame in `augment/radar_degrade.py` and discarded; the current "radar proxy" availability is a statistic of GRT's OUTPUT, not of the measurement.
- All LiDAR availability maps are computed AFTER the DROR filter, which deletes the false returns that carry α; `reach` measures the smoke shell itself, so the reach-based mask cannot remove the shell.
- Night S1 and S2 come out exactly as bright as clean (gain compensates), so brightness-based camera availability can only fire at S3/S4.
<details>
<summary>Appendix A. All 15 proposals with the judges' mean scores</summary>

- PHY-1 7.5 (sharpened A+: measure the medium, not the trust) · ROB-1 7.5 (measured, not learned: evidence-attenuated fusion on a radar anchor) · ML-2 7.3 (extinction-anchored fusion as a differentiable medium layer) · ML-1 6.8 (abstain, don't vote: availability-exponent pooling) · BENCH-3 6.3 (paired real capture: fog, night, radome) · BENCH-2 6.0 (what decides robust-fusion tables: thresholds, vetoes, extrapolation) · ROB-3 5.8 (silent failure of a radar foundation model; measured radar self-health; real radome validation) · PHY-2 5.2 (I/Q-1M-Adverse with measured radar availability) · ML-4 4.3 (radar as the night teacher: test-time adaptation of the camera) · BENCH-1 4.3 (I/Q-1M-Adverse benchmark release) · PHY-3 4.2 (extinction meter, the ICCP cut) · ML-3 4.2 (availability-biased camera adapter on GRT's decoder) · ROB-2 3.7 (abstaining object readout) · BENCH-4 3.5 (radar localizes, camera names, as a protocol) · ROB-4 3.3 (candidate B under the robotics lens).
- Judges' top 3: ICCV area chair = ML-2, ML-1, BENCH-3; Matt-as-advisor = PHY-1 (merged), BENCH-3, ML-1 + BENCH-2; feasibility = ROB-1, ML-1, BENCH-2. All three judges flagged PHY-1 + ML-2 + ROB-1 as duplicates to merge.
- Reviewer 2 verdicts: PHY-1 survives (borderline, 20-30 %); ROB-1 survives (borderline trending reject as ICCV; RA-L likely accept); ML-2 survives only with a mismatched simulator and an instrumented real capture; ML-1 does not survive as an ICCV headline.

</details>
<details>
<summary>Appendix B. Key prior art (agent-verified unless marked)</summary>

- RAF, ECCV 2026, [arXiv 2607.04587](https://arxiv.org/abs/2607.04587): camera-only learned reliability, frozen LiDAR-radar backbones, K-Radar / VoD.
- ASF, NeurIPS 2025, [arXiv 2503.07029](https://arxiv.org/abs/2503.07029): owns "availability-aware".
- SAMFusion, ECCV 2024: learned distance / visibility weighting. Seeing Through Fog, CVPR 2020, [arXiv 1902.08913](https://arxiv.org/abs/1902.08913): entropy steering; DENSE / STF data.
- VG-SAF, [arXiv 2608.24366](https://arxiv.org/abs/2608.24366) (TVT, submitted): reliability extrapolation beyond the trained severity. MoME CVPR 2025; MetaBEV ICCV 2023, [arXiv 2304.09801](https://arxiv.org/abs/2304.09801).
- WYSIWYG, CVPR 2020, [arXiv 1912.04986](https://arxiv.org/abs/1912.04986): raycast visibility as an input.
- GRADE, MobiCom 2026, [arXiv 2609.10756](https://arxiv.org/abs/2609.10756): raw IWR1843 I/Q depth anchor + camera residual, real smoke, particle sensor; no LiDAR. FIRE-LIVWO, [arXiv 2609.05325](https://arxiv.org/abs/2609.05325).
- L4DR, AAAI 2025, [arXiv 2408.03677](https://arxiv.org/abs/2408.03677): VoD-fog protocol, radar untouched. RadarOcc, NeurIPS 2024, [arXiv 2405.14014](https://arxiv.org/abs/2405.14014). Rad-R, [arXiv 2608.30896](https://arxiv.org/abs/2608.30896): raw-ADC radome-fault dataset.
- K-Radar, NeurIPS 2022 D&B, [arXiv 2206.08171](https://arxiv.org/abs/2206.08171). MuFoRa, VISAPP 2025 (camera + LiDAR with measured visibility; no radar). Probably Unknown, ICRA 2019, [arXiv 1810.08151](https://arxiv.org/abs/1810.08151).
- Hahner et al., ICCV 2021, [arXiv 2108.05249](https://arxiv.org/abs/2108.05249): LiDAR fog simulation, the mismatched-simulator candidate. Multi-Echo LiDAR, ICCV 2021, [arXiv 2107.11470](https://arxiv.org/abs/2107.11470): O'Toole's "use what the pipeline discards" precedent. RadarSim, 3DV 2026, [arXiv 2605.26328](https://arxiv.org/abs/2605.26328): O'Toole 7th of 8.
- Mori et al. 2006 / 2007 (radar range + camera contrast → fog density; abstracts only). Hautière et al. 2006 (road-plane visibility). He et al. 2009 (dark channel). Waymo patent US11656629B1 (LiDAR extinction → per-sensor range; continuation unread). Montalban et al., JQSRT 2023 (LiDAR-only Bayesian visibility in fog and smoke; unverified). Kim et al. 2001 (wavelength independence only in fog, V below 500 m). milliMap MobiSys 2020, RadarHD ICRA 2023, PanoRadar MobiCom 2024 ("radar sees through smoke" is established).

</details>

```mermaid
flowchart LR
  subgraph C["耗電元件 (pt/h, 從各 arm 解出)"]
    B["c_link<br/>BT 連線待機"]
    S["c_session<br/>DAT session 開著"]
    V["c_fps × fps<br/>影片 stream"]
    P["e_photo × 每小時照片數<br/>每張的能量"]
    M["c_mic<br/>Speech 在聽"]
  end
  C --> SUM["Σ = 這個模式的基本耗電 k"]
  SUM --> G["× g(SoC)<br/>電池特性：電量越低越耗"]
  G --> R["rate(SoC)"]
  R --> L["續航 L = ∫ dSoC / rate"]
```
