# Fall 26 Plan — MSCV Capstone Part II

Mirror of the Notion page [Fall 26 Plan](https://app.notion.com/p/3e3503add8a68161a1a3cf75478cef08). Keep both in sync: edit here with a changelog line, then make a targeted edit in Notion.

> Status: Draft · Last updated: 2026-09-24

## Changelog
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
1. **Augmented adverse-weather benchmark.** Starting from I/Q-1M, build night / rain / snow augmented versions, plus LiDAR failure conditions (beam dropout, full dropout). Every sample pairs a clean GT with a degraded input, which real bad-weather data can't give you.
2. **Main result: C+R fusion, with C+L+R as a robustness extension.**
   - C+R: better than C alone and R alone on clean data, and no worse than the best single sensor under every adverse condition.
   - C+L+R: doesn't compete on clean numbers (with clean LiDAR as input it is close to an oracle). Instead it shows that when LiDAR fails it falls back to C+R level instead of collapsing, with the best worst case of all models.
   - How radar handles weather must have a physical basis, and the parameter values and sources go on the poster.
3. **Real-world result (as important as the benchmark; each takes half the poster).** Capture real night data with Matt's red-rover rig, compare C, R, and C+R, and compute numbers with LiDAR as GT. Night is the only real adverse condition that needs no radar model and is guaranteed to be capturable; add rain if the weather allows. If the rig isn't working by 11/9, real-world drops to a demo and the poster leads with the benchmark.
4. **Deliverables.** Progress oral presentation; end-of-semester poster / video / website.

## Non-goals
- No building our own training dataset. Real-world captures are inference- and demo-scale only.
- No 3D bbox detection. There are no labels, so the task is GRT's native occupancy.
- No mounting the rig on a car, no changing the radar config. I/Q-1M has no in-vehicle data; that's future work.
- No expanding the SDG line: no new long-tail scenarios, no VLM filtering. Only reuse Spring's Cosmos pipeline for camera augmentation.
- No training GRT from scratch. Use the released checkpoint and fine-tune if needed.
- No fusion architecture novelty: use the simplest BEV late fusion, no adaptive / uncertainty-aware fusion. Feature-level fusion is a stretch goal only.
- No using C+L+R's clean-condition numbers as a claim.
- No rain-intensity sensitivity curve (cut to free up time for fusion).

## Users / Scenarios
- **Prof. Matthew:** sees GRT actually helping in fusion, extended to a driving / adverse setting, with the device running for real.
- **Oshkosh (John, Monika):** their vehicles operate in smoke / dust / rain, and they care whether the system still works when camera or LiDAR fails. This is the poster's main story.
- **CP final project (individual):** shares the rig and captures. CP does physics-based radar 3D imaging; the capstone does learned GRT + fusion. See the CP section.
- **Poster reviewers:** can get the conclusion from two tables and one real-world video.

## Scope
**In scope:**
- Download and loader for the I/Q-1M outdoor subset (outdoor-handheld + bike-mounted, closest to driving). Note: in I/Q-1M these are two separate splits, `outdoor` (handheld) and `bike`.
- Weather augmentation for camera / LiDAR / radar (night, rain, snow), plus LiDAR corruption (beam dropout, full dropout)
- GRT inference and fine-tuning; camera-only baseline; LiDAR-input reference
- BEV late fusion head (C+R and C+L+R), trained with modality dropout
- Eval table for each condition
- 1–2 red-rover real-world captures, plus C / R / C+R inference
- One public dataset with real adverse weather as a sanity check (if time allows)

**Out of scope:** in-vehicle deployment, radar config changes, 3D detection, fusion architecture novelty, new SDG long-tail scenarios, sensitivity curve.

## Approach
### A. Benchmark: Augmented I/Q-1M
- Download only what's needed. Full I/Q-1M is 3.2 TB (2.9 TiB); `outdoor` ≈ 1.2 TB and `bike` ≈ 1.05 TB (estimated from sample counts). Server storage is not a constraint (NAS ~36 TB free), but each download > 100 GB is confirmed first.
- **Camera:** reuse Spring's Cosmos pipeline first (depth / edge conditions → night / rain / snow). If I/Q-1M's camera resolution or timing makes Cosmos work poorly, fall back to physics-based 2D augmentation: attenuation + airlight model from the Spring lit review for fog / rain, exposure plus sensor noise for night. If Matt wants the radar model to use both literature parameters and real-world calibration, drop Cosmos entirely and use physics augmentation only for camera.
- **LiDAR:** physics-based scattering augmentation for rain / snow (mature literature methods, e.g. Hahner et al.'s fog and snowfall simulation), plus two sensor-failure modes: beam dropout (e.g. only half the beams left) and full dropout. Augmented LiDAR is only ever the degraded input; GT is always clean LiDAR.
- **Radar:** this is what decides whether the whole claim holds up.
  - Night: radar is physically unaffected by lighting, so a no-op is honest.
  - Rain / snow: needs a radar-side degradation model, e.g. adding attenuation and clutter in the raw IQ or range-Doppler domain. Otherwise "radar doesn't degrade" is true by construction. Method `[Open]`; ask Matt at kick-off.

### B. Models and eval
- **GRT (R):** use the released code and checkpoint, reproduce one number from the paper, then evaluate on the augmented split. Released checkpoints: `base` (3D occupancy), `occ2d` (2D/BEV occupancy), `semseg`, `vel`.
- **Camera (C):** compute 3D points with metric monocular depth and convert to BEV occupancy. The I/Q-1M camera is fisheye: undistort first. Model (decided 9/27): **Depth Pro with the true focal length + ground-plane scale correction** — raw monocular metric depth is off by ~4–5× on this low, 113° camera; per frame, depth is rescaled so the camera's height above the fitted ground equals H, one constant per platform taken from the *training* traces (handheld ≈ 1.00 m, bike ≈ 1.12 m; our own capture: measured on the rig).
- **LiDAR (L):** convert single-frame augmented / corrupted LiDAR directly to BEV occupancy. It's a legitimate competitor only in rows where LiDAR is degraded; under clean and night it's an oracle.
- **Fusion (C+R, C+L+R):**
  - Late fusion on the BEV polar grid: C, R, and L each produce BEV occupancy, stacked as channels into a small 2D CNN fusion head, trained with BCE against clean LiDAR GT.
  - Train with modality dropout: randomly drop or corrupt LiDAR, and randomly drop camera. One model then covers both C+R (mask the L channel at eval) and C+L+R, and it can't learn to just copy LiDAR.
  - Training data mixes clean and augmented conditions. Split train / test by sequence, not by frame (GRT's trace splits already do this).
  - Stretch: feature-level fusion using GRT encoder intermediate features.
- **Metric (decided): BEV occupancy + Chamfer distance.** All models are cropped to the common FOV and within 22.4 m. Use GRT's code for the metric definition so numbers compare with the paper. nrdk's Chamfer returns grid units; the conversion to metres must be explicit.
- Note: GRT's segmentation labels are likely produced by a camera segmentation model (confirm in paper appendix B.3), so they can't serve as independent GT.

### C. Real-world experiment (red-rover)
- Borrow the rig from Matt's lab. Hardware bring-up (DCA1000 streaming, multi-sensor sync) is done together with the CP final project, with the hours counted mainly toward CP. CP is due 12/14, but CP work is front-loaded: bring-up finishes before 11/9 and counts as CP progress.
- Conditions: night is guaranteed; rain depends on the weather; smoke / fog machine depends on what the lab has.
- Platform: handheld, using I/Q-1M's outdoor radar config. The outdoor split was itself collected handheld, so pretrained GRT works as-is. GRT does worse at low speeds, but collecting on a bike at night is too risky.
- Record the same route once by day and once by night; the day run is the paired clean reference.
- Output: C, R, C+R comparison video, plus Chamfer distance with LiDAR as GT. C+L+R can't be evaluated on real-world data (LiDAR is the GT).
- **Stop rule:** if the rig still can't record raw ADC by 11/9, real-world drops to a demo recorded in the lab, no outdoor capture, and the poster leads with the benchmark.

### D. Roles and time budget
- Budget: about 11 weeks × 3–6 hr ≈ 35–65 hours. The extra fusion training is carried by Claude Code and the GPU; Po-Lin's hours come from cutting the sensitivity curve.
- **Po-Lin:** biweekly meetings, scope decisions, reviewing Claude Code's results, rig testing, slides / poster.
- **Claude Code:** loaders, augmentation, baselines, fusion training, eval scripts, results tables; maintains `CLAUDE.md` and the experiments log so every session can pick up where the last left off.
- **Yihao:** not on any critical path. The plan assumes Po-Lin + Claude Code can finish everything, including poster / video / website; Yihao helps when available.

**Needs a trial run before estimating:** Cosmos quality and VRAM on I/Q-1M camera data · whether the GRT checkpoint runs on the server as-is · how long one fusion head training run takes · how long rig bring-up takes.

## Assumptions
- A1: GRT code / checkpoint and red-rover are open source and usable; the server GPU can run GRT inference, fine-tuning, and fusion training. **Resolved 2026-09-23:** 4× RTX A6000 (48 GB each).
- A2: The server has enough storage for the I/Q-1M outdoor subset. **Resolved 2026-09-23:** NAS `/home/nas` has ~36 TB free.
- A3: Matt is willing to lend the rig, and someone in the lab can help with bring-up.
- A4: The CP instructor agrees that the CP final project and capstone can share the rig / data, with each submitting a different part. Matt will ask on Po-Lin's behalf, and Po-Lin has decided Matt's verbal confirmation is sufficient.
- A5: "No self-collection" means no training dataset. The real-world experiment is 1–2 small captures for inference and demo only.
- A6: Oshkosh doesn't weigh in much on project content, so switching from 3D detection to occupancy needs no separate approval. The poster's motivation still centers on Oshkosh's scenarios (smoke, dust, rain).
- A7: Spring's Cosmos pipeline can be ported to I/Q-1M camera data.
- A8: The progress presentation date and format follow the Piazza manual. Not seen yet.
- A9: I/Q-1M's camera, LiDAR, and radar are synchronized with extrinsic calibration, so all three can be mapped to the same BEV grid.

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
- `[Risk]` **Rig bring-up stalls.** Controlled by the 11/9 stop rule.
- `[Risk]` **CP code policy.** CP requires writing your own code; whether Claude Code may help write CP code depends on the course's AI-tool policy, so until that's checked, assume the CP half is self-written.
- `[Open]` CP option A (R-only 3D camera) or B (classical R+C 3D camera); B recommended
- `[Open]` Radar degradation model: literature parameters and/or real-world calibration; ask Matt at the 9/28 kick-off
- `[Decided 9/27]` Camera baseline model: Depth Pro + ground-plane scale (see Camera (C) above)
- `[Open]` Which public dataset for the sanity check: K-Radar or Coloradar
- `[Open]` I/Q-1M OSN access keys (Spring's rclone config was on another machine)
- `[Resolved 2026-09-24]` Paper's 3D Chamfer (~1.6 m) vs released eval (~0.6 m): different Chamfer definitions across nrdk versions. We use the pinned version (matches released eval files). Units: 3D bin = 4 × 0.0874 m = 0.35 m outdoor; 2D bin = 0.0874 m.
- `[Resolved 2026-09-23]` Repo location: existing repo `git@github.com:berlin0308/MSCV-Capstone.git`; Fall code in new top-level folders (see File structure). The GRT code is the existing submodule `GRT/nrdk`.
- `[Resolved 2026-09-23]` Server GPU and storage: 4× RTX A6000 48 GB; NAS ~36 TB free. Claude Code runs on the server; GRT env via uv at `/home/nas/Personal/Berlin/envs/grt`.
- `[Resolved 2026-09-23]` GRT BEV checkpoint: released as `occ2d`.
- `[Open]` Whether the CP instructor approves sharing
- `[Open]` Who is this year's 16-622 instructor (check Piazza / Canvas)
- `[Open]` IP: capstone fusion IP belongs to Oshkosh. Confirm there's no conflict before sharing data with CP.

## Session 1 findings (2026-09-23)
- Spring already has GRT work on I/Q-1M (`GRT/experiments/results/`): R-CFAR / R-GRT / L / R+L on the **bike** split, scored by **8-class BEV segmentation mIoU** (≈0.50–0.56), not Chamfer. Official semseg checkpoint reproduced mIoU 0.665 vs paper 0.69. Spring's "R_GRT" runs did not load pretrained nrdk weights. None of these numbers feed Fall tables.
- One Spring re-run of the official 3D `base` checkpoint on `bike/edgewood.back` (258 frames): Chamfer 1.354 in grid units (not metres).
- GRT's trace splits (outdoor test: `fifth`, `shadyside.central`, `shadyside.west`) are by sequence, satisfying the split rule.

## Acceptance criteria
- [ ] After the 9/28 kick-off, Matt agrees to the Fall scope; Oshkosh gets a heads-up; decisions recorded in Notion
- [ ] The augmented I/Q-1M split has night, rain, snow plus LiDAR beam dropout and full dropout, each paired with clean GT, reproducible with one script
- [ ] Tables 1 and 2 filled in: C / R / C+R × clean, night, rain, snow
- [ ] Table 3 filled in: L / C+R / C+L+R × each LiDAR-failure row, including the worst-case row
- [ ] Radar weather handling, parameter values, and sources on the poster
- [ ] At least one real night capture with C / R / C+R numbers against LiDAR GT, plus a comparison video (or a lab demo if the rig isn't working by 11/9)
- [ ] Progress oral presentation done
- [ ] Poster / video / website updated; Spring's fire result on the website labeled as synthetic val
- [ ] Repo has a README and `CLAUDE.md` so anyone can reproduce every results table

## Expected results (target tables)
Shared setup: metric is BEV occupancy Chamfer distance (m, lower is better), GT is always clean LiDAR, all models cropped to the common FOV and within 22.4 m.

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
| Clean | ? | ? | ? (lowest) | Fusion helps even in normal weather |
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

Success: C+R beats C and R on clean; C+R no worse than the best single sensor in every adverse row; C+R ≈ R at night (key sanity check).

### Table 3: C+L+R robustness — LiDAR-failure rows
| LiDAR condition | L | C+R | **C+L+R** | What this row shows |
|---|---|---|---|---|
| Clean | ≈ oracle | ? | ≈ L (reference) | C+L+R isn't worse than L |
| Rain (aug) | ↑ | = Table 1 | Lowest | C and R fill in |
| Snow (aug) | ↑↑ | = Table 1 | Lowest | Same |
| Sector occlusion (30° / 60°) | ↑ | = clean C+R | Lowest | C and R fill in the blocked sector |
| Full LiDAR dropout | No output | = clean C+R | ≈ C+R | Falls back instead of collapsing |
| **Worst case** | Fails | ? | **Lowest** | Best worst case |

### Table 4: Real-world (red-rover, handheld, same route day + night)
| Capture | C | R | C+R | What this row shows |
|---|---|---|---|---|
| Real day | ? | ? | ? (lowest) | Clean real starting point; domain gap vs Table 1 |
| Real night | ↑↑ | ? | ≈ R | C and R both truly measured |
| Real rain (bonus) | ? | ? | ? | Filter noise out of GT first |

Target: camera Δ% at real night in the same ballpark as augmented night (validates the benchmark).

### Figure B: Qualitative
Camera image | C BEV | R BEV | C+R BEV | LiDAR GT BEV, one set by day, one by night. If the rig fails the stop rule, Table 4 becomes a lab-demo figure and the poster leads with Tables 1–3.

## CP Final Project Integration (15-663) — summary
Full text lives in Notion. Key constraints for this repo:
- CP is individual and requires self-written code. CP code lives in a separate private repo `cp-radar-imaging/`, never in this repo, and Claude Code does not write it unless Po-Lin confirms the CP AI-tool policy allows it.
- Split: CP = classical radar imaging (FFT → angle → CFAR → 3D, optional classical R+C depth completion); capstone = learned GRT + fusion. Overlap is only the rig, captures, and one optional baseline column (R classical) in Table 1.
- CP dates: 11/19 ideas (Slack), 11/20 proposal (Gradescope), 12/14 report + video. Office hours with Yannis on 10/7.

## Implementation plan
| # | What | Output | Who | When |
|---|---|---|---|---|
| 1 | Fill in missing info: repo, GPU/storage, Piazza manual; ask Matt about CP sharing | `[Open]` info | Po-Lin | 9/23–9/27 |
| 2 | Kick-off slides (Spring recap; Fall scope; asks for Matt) | Slides | Po-Lin | 9/27 |
| 3 | Kick-off meeting | Notion notes | Po-Lin + Yihao | 9/28 |
| 4 | GRT env, I/Q-1M outdoor download, checkpoint inference, reproduce one paper number | Env + Table 0 | Claude Code | 9/28–10/12 |
| 5 | Camera / LiDAR augmentation (Cosmos first, physics fallback) + LiDAR dropouts | Augmented split | Claude Code | 10/5–10/26 |
| 6 | Radar degradation model | `augment/radar_degrade.py` or rationale | Po-Lin decides, Claude Code implements | 10/12–10/26 |
| 7 | Single-sensor baselines (C, R, L) → BEV + eval pipeline | Single-sensor columns | Claude Code | 10/19–11/2 |
| 8 | Fusion head (modality dropout) training + eval | Tables 1–3 | Claude Code | 11/2–11/23 |
| 9 | Rig bring-up (with CP); stop-rule decision 11/9 | Raw ADC + LiDAR + camera | Po-Lin | 10/19–11/9 |
| 10 | Real-world capture + C / R / C+R inference | Table 4 + video | Po-Lin | 11/9–11/23 |
| 11 | Progress oral presentation | Slides | Po-Lin | Per Piazza |
| 12 | Poster / video / website | Final deliverables | Po-Lin | 11/23–12/7 |

Milestones (Notion checkboxes): 10/12 Table 0 · 10/26 augmented split + Cosmos go/no-go · 11/9 baselines + rig stop rule · 11/23 Tables 1–4 · 12/7 final. Keep 11/30–12/7 free of new experiments.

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
├── data -> /home/nas/Personal/Berlin/data   (symlink, gitignored)
├── GRT/nrdk/  existing submodule (RadarML/nrdk) — used instead of a new third_party/grt
└── Spring code, untouched: Cosmos-Drive-Dreams/, OpenPCDet/, GRT/{models,scripts,tools,experiments}, visualize/, carla-examples/
```
