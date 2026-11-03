# Per-cell sensor reliability in BEV fusion — literature check (2026-10-12)

Deep-research run (5 search angles, 23 sources fetched, 114 claims extracted, 25 adversarially verified, 2 refuted),
triggered by Po-Lin's reassessment of the E + D decision ("dropping a whole sensor per frame is too crude; reliability
should be a per-region mask; each sensor's own failure physics should be used; what about temporal aggregation,
feature-level fusion, diffusion, detection-aware training?"). Mirror of the Notion page "Fusion mechanisms: literature
check (10/12)". Only verified findings are listed; coverage gaps are stated at the end.

## 1. What the literature says, mapped onto our runs

| mechanism | verified evidence | what it says about our failures | cost on our frozen-radar + late-BEV setup |
|---|---|---|---|
| **Free per-cell gate trained through the task loss** (our g1 gate, `att_mono`) | RAF (ECCV 2026, K-Radar): the same per-pixel camera gate trained only through the detection loss *hurts* (AP3D 39.1 → 33.1 with a frozen backbone); it helps only with direct reliability supervision (cross-modal agreement pseudo-labels), 33.1 → 41.9 | Explains Stage 1: nothing in BCE / detection loss teaches a gate to distrust a sensor. Our B2 port used RAF's supervision and still lost to g1 — but ours supervised agreement against a *degraded* reference too; RAF's reference is the frozen LiDAR–radar branch on clear-weather-tagged sequences | — |
| **Label-free spatial cue: local entropy** (our B1) | Seeing Through Fog (CVPR 2020): trained on clear weather only, generalises to real dense fog, +2.8 AP over the same net without the cue; camera-only SSD already scores 74.96 so the gate's margin is small | Our faithful BEV port did not reproduce this (claim 1 7/16): on a BEV *probability map* entropy is not the same cue as on an 8-bit image | done |
| **Ray-cast observability mask** (Occ3D NeurIPS 2023, WYSIWYG CVPR 2020) | per voxel, per sensor, first hit along each ray observed, everything behind unobserved; zero parameters; Occ3D evaluates only on voxels observed by both sensors | This *is* our `obs.npy` (LiDAR traversability per column) and the shadowing Po-Lin describes. Caveat from the literature: a kept clutter return is treated as occupied, so clutter must be removed or flagged separately — our far-reach term does that | exists |
| **Evidential-reasoning grid fusion** (Richter et al., FUSION 2022; Yang & Xu ER rule) | per-cell conflict mass K between sensors modulates the fusion with **two per-sensor scalars** r_i = 1 − (1 − b_i) K; reduces to Dempster's rule when sensors agree; credibilities set by a tiny grid search (+0.4 pp eIoU over Dempster, +2.9 over b = 0); LiDAR + stereo on KITTI-360, no radar, no weather | The principled per-cell version of selector D: each sensor's BEV probability becomes a belief (occupied / free / unknown), the measured availability u becomes the *unknown* mass (Shafer discounting), conflict decides who wins per cell, 3 scalars total. No training. It also replaces the global logit threshold with a decision on beliefs | **prediction-only on existing caches**: radar `prob.npy`, camera `tc_*`, LiDAR `g_*`, `obs` / `clutter` / `quality`; CPU or ≈ 1–2 GPU-h for all rows + Hahner |
| **Temporal BEV memory as reliability** (ModalPatch ICRA 2026; AAAI-26 variance-weighted BEV) | 6-frame ego-motion-compensated history on frozen detectors, per-location Gaussian-NLL variance down-weights attention: +1.0–1.4 mAP from the uncertainty term alone, +11.9 mAP under 50 % modality drop; AAAI-26: per-cell inverse-variance combination of predicted vs observed BEV beats naive addition (+1.1 mAP). Both tested in-distribution only (full modality drop / sparse LiDAR), no weather | A label-free second availability cue (smoke returns are sensor-fixed, walls are world-fixed); I/Q-1M ships poses; the critic proposed it on 10/07 | moderate: history buffer + ego-motion warp on cached BEV maps + per-cell variance; CPU prototype first |
| **Fixed early / late fusion** | STF: in real dense fog AVOD / Concat / Fusion SSD all fall *below* the image-only detector; 2024–25 BEVFusion studies: modern fusion usually stays above camera-only | the failure mode every reliability mechanism must beat; our g1 is this family plus a learned gate | baseline, done |
| **Frame-level scalar gate** (ReliFusion, arXiv 2025) | one sigmoid per modality, trained on synthetic corruptions, never tested on unseen corruption types; its robustness numbers were refuted in verification | the family selector D belongs to; the literature does not support it as a method | — |
| **Physics LiDAR fog simulator** (Hahner ICCV 2021) | pure optics, no learned parameters; training on fog-simulated clear data improves real-fog detection modestly (+1.4–1.7 AP) | our judge, used correctly as one; not validated point-distribution-wise against real fog (2023 review) | done |

## 2. Not answered by the verified set (open, not negative)

- Diffusion / generative occupancy completion under missing or degraded sensors (DiffBEV, OccGen, world models): no verified evidence either way; the open question is whether they complete or hallucinate when a sensor is gone.
- MetaBEV / UniBEV / RoboFusion / SAMFusion / ProFusion3D missing-modality mechanisms beyond their use as frozen baselines.
- Any radar-specific physics prior (time-of-flight stability, multipath, Doppler consistency) or single-chip radar at all.
- Corruption benchmarks as protocols (nuScenes-C, Robo3D, MultiCorrupt) — mentioned only in passing.
- Whether a detection objective changes which reliability mechanism works: only RAF's negative (gate through detection loss alone hurts).

Robustness to degradation *unseen in training* is demonstrated only by Seeing Through Fog (2D AP) and indirectly by Hahner's sim-to-real; RAF, ModalPatch, ReliFusion and the AAAI-26 paper test in-distribution.

## 3. Reading for our paper

1. Po-Lin's three intuitions are all supported: reliability must be per cell (every working mechanism is spatial), the sensor's own failure physics is the right source of it (ray-cast observability is the canonical per-cell prior; clutter must be flagged separately — which our far-reach term does), and a free gate trained through the task loss is the one thing the literature says *not* to do (RAF) — which is what g1, att_mono and the 10/03 gated head did.
2. The Stage 1 physics gates were on the right track (physics signal, few parameters) and failed on the **decision rule**, not the signal. The evidential grid is the standard answer to exactly that: a per-cell combination rule with its own decision (belief), three scalars, no training, and the availability enters as "unknown" mass rather than as a multiplicative attenuation of a logit correction.
3. Temporal consistency is the second label-free cue worth adding, and the only one in the list that would separate smoke clutter from a wall without a simulator.
4. Nothing verified supports a diffusion / world-model route or a detection-specialised fusion for this problem; both stay open and would be new work with no prior evidence of robustness to unseen degradation.

## 4. Proposed next step (needs Po-Lin's OK; Stage 2 keeps running)

**D\* = per-cell evidential fusion on the existing caches** (`fusion/evidential.py`, prediction-only, no training):
- per cell and sensor: m_occ = u·p, m_free = u·(1 − p), m_unknown = 1 − u, with p the sensor's BEV probability (radar: GRT prob; camera: `tc_` prob; LiDAR: occupancy with a fixed confidence) and u the measured availability (`eval/availability.py`, per column; LiDAR additionally the ray-cast observability per cell);
- combine with the ER rule (Dempster + conflict-modulated credibility, b_R / b_L / b_C chosen on validation by grid search = the only 3 parameters);
- decision: occupied if m_occ exceeds the validation-chosen belief threshold — the operating-point problem of Stage 1 disappears because an absent / unknown sensor contributes no evidence instead of a correction at the wrong scale;
- evaluate on all fifth rows, the Hahner rows and fold ptbreeze when its caches exist; compare with g1, D and the physics gates with the same CIs.
Cost ≈ 1–2 GPU-h (Chamfer scoring), implementation ≈ half a day. If it beats D where LiDAR fails and holds C+R ≤ R on the smoke rows, it is the paper's method (per-cell, physics-sourced, three parameters, transfers across simulators); if not, E + D stands and this is one more row of evidence.

## Sources (verified set)
RAF https://arxiv.org/pdf/2607.04587 · Seeing Through Fog (CVPR 2020) https://openaccess.thecvf.com/content_CVPR_2020/papers/Bijelic_Seeing_Through_Fog_Without_Seeing_Fog_Deep_Multimodal_Sensor_Fusion_CVPR_2020_paper.pdf · Occ3D https://arxiv.org/pdf/2304.14365 · WYSIWYG https://arxiv.org/abs/1912.04986 · Richter et al. evidential grid fusion https://arxiv.org/abs/2204.08780v1 · ModalPatch https://arxiv.org/html/2603.02481v1 · AAAI-26 variance-weighted BEV https://ojs.aaai.org/index.php/AAAI/article/view/37960/41922 · Hahner fog sim https://arxiv.org/abs/2108.05249 · ReliFusion (preprint, refuted numbers) https://arxiv.org/abs/2502.01856v1
