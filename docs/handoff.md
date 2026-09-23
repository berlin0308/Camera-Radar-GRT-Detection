# Handoff: MSCV Capstone Part II (Fall 2026) — GRT Radar Fusion for Adverse Driving

> Historical document (written 2026-09-22 in a claude.ai planning chat that could not see the code).
> After Session 1, `CLAUDE.md` + `docs/plan.md` are the source of truth.

You are Claude Code, taking over implementation of this project. Planning happened in a claude.ai chat that could not see the code. You can see the code but not that chat. This document bridges the two.

**How to use it:**
1. Save this file as `docs/handoff.md` in the repo.
2. Do the Session 1 tasks (section 9) in order.
3. After Session 1, `CLAUDE.md` + `docs/plan.md` become the source of truth, and this file is historical.

Po-Lin may write to you in Chinese. Reply in the language he uses, but **write everything that goes into the repo or Notion in English.**

---

## 1. People and context
- **Po-Lin Chen:** CMU MSCV student, owns this work. Budget: **3–6 hours/week**. Coding is delegated to you; training runs on the server GPU.
  - He is also taking 15-662 Computer Graphics and 15-663 Computational Photography (CP) this semester.
- **Yihao Zhao:** teammate, **not on any critical path**. Plan everything so Po-Lin + you can finish alone.
- **Advisors:**
  - Prof. Matthew O'Toole (CMU), a co-author of GRT; owns the red-rover radar rig we'll borrow.
  - Oshkosh (sponsor): John Zucca, Monika. They care about perception when cameras or LiDAR fail (smoke, dust, rain) but don't weigh in much on project content.
- **Course:** 16-622 MSCV Capstone Part II (Part I was Spring 2026). Final meeting 12/7. Biweekly meetings: 9/28 (kick-off), 10/12, 10/26, 11/9, 11/23, 12/7.

## 2. What exists from Spring (verify against the repo)
Known from slides and the website; confirm what's actually in the code:
- **Synthetic data generation (SDG)** with NVIDIA Cosmos-Transfer2.5: 4+ weather variants, 1 long-tail scenario (fire).
- **BEVFusion** (mono camera + LiDAR) on OpenPCDet, evaluated on NuScenes.
- **Honest status of Spring results:**
  - Synthetic pretraining did **not** help on real NuScenes val (66.8 baseline vs 66.7 ours).
  - The fire result (mAP 0.747 → 0.949) was synthetic-train / synthetic-val.
- **Radar was never used.** NuScenes radar point clouds were too sparse.
- **Likely reusable for Fall:** the Cosmos camera-augmentation pipeline, and any eval / visualization utilities.
- **Oshkosh's internal stack:** OpenPCDet (training), Autoware, CARLA. Fall scope does not depend on these.

## 3. Fall plan (decided)
**Claim, in two sentences:**
- **C+R is best** (camera + radar beats either alone, when there is no LiDAR).
- **C+L+R is most robust** (best worst case when LiDAR fails).

**Why this framing:**
- We use GRT's **I/Q-1M** dataset: raw single-chip radar (TI AWR1843) + LiDAR + fisheye camera, handheld / bike, outdoor, about 3.5 TB total.
- It has no human labels, so **GT = clean single-frame LiDAR**.
- When LiDAR is both an input and the GT, the model is just copying the answer. So C+L+R never competes on clean numbers.

**Components:**
- **Data:** download only the I/Q-1M **outdoor** subset (handheld + bike).
- **Task and metric:** **BEV occupancy, Chamfer distance (meters)**, following GRT's code and definitions. Crop every model to the common FOV and ≤ 22.4 m.
- **Augmented benchmark:** paired clean GT / degraded input for these conditions:
  - Night, rain, snow (camera, LiDAR, and radar sides)
  - LiDAR beam dropout
  - Full LiDAR dropout
- **Camera augmentation:** reuse Spring's Cosmos pipeline first. Fallback: physics-based 2D augmentation (attenuation + airlight for fog/rain; exposure + sensor noise for night).
- **LiDAR augmentation:** physics-based scattering for rain/snow (e.g. Hahner et al. fog/snowfall simulation), plus beam dropout and full dropout.
- **Radar degradation:**
  - Night = no-op (physically honest).
  - Rain / snow need a radar degradation model, e.g. attenuation + clutter in the raw IQ or range-Doppler domain. **The method is open**; Matt will advise at kick-off.
- **Models:**
  - **R:** GRT released checkpoint (fine-tune if needed).
  - **C:** metric monocular depth → 3D points → BEV. Default candidate: Depth Anything V2 metric outdoor. Final choice is open.
  - **L:** single-frame LiDAR → BEV.
- **Fusion:**
  - BEV late fusion: stack per-sensor BEV occupancy as channels into a small 2D CNN head, trained with BCE against clean LiDAR GT.
  - **Modality dropout** during training: randomly drop or corrupt LiDAR, randomly drop camera. One model covers C+R (mask the L channel at eval) and C+L+R.
  - Feature-level fusion is a stretch goal only.
- **Real-world:**
  - Borrow red-rover and capture handheld, same route by day and by night; rain if weather allows.
  - Compare C / R / C+R against LiDAR GT.
  - **Stop rule:** if the rig can't record raw ADC by 11/9, real-world becomes a lab demo and the poster leads with the benchmark.

**Non-goals (do not drift into these):**
- No building our own training dataset.
- No 3D bbox detection.
- No in-vehicle mounting or radar config changes.
- No new SDG long-tail scenarios or VLM filtering.
- No training GRT from scratch.
- No fusion architecture novelty, and no adaptive or uncertainty-aware fusion.
- No rain-intensity sensitivity curve.
- No using C+L+R clean numbers as a claim.

## 4. Rules you must not break
1. **LiDAR oracle rule.** Any model with clean LiDAR input (L, C+L+R) is near-oracle on clean and night rows. Report those only as reference. L and C+L+R numbers are claims only in rain/snow/beam-dropout/full-dropout rows.
2. **Split by sequence, not frame.** Train/test splits are by trajectory, so no leakage.
3. **Metric definitions come from GRT's code.** This keeps our numbers comparable to the paper.
4. **Radar augmentation must be honest.** Record the radar degradation parameters and their sources in `docs/experiments.md`; they go on the poster. The augmented-night row for R equals clean by construction; label it that way.
5. **CP boundary (academic integrity).** Po-Lin's CP final project reuses the red-rover rig and captures, but CP requires self-written code.
   - **Do not write code for the CP project** (`cp-radar-imaging/`, or a classical radar FFT → 3D imaging chain intended for CP) unless Po-Lin confirms the CP AI-tool policy allows it.
   - Never copy GRT / red-rover / TI SDK processing code into the CP repo.
   - Capstone code is fine.
6. **Notion safety.** Add rows, tick checkboxes, and make targeted edits freely. Don't delete pages or databases, and don't rewrite whole pages, without asking.
7. **Compute and storage.** Before launching anything expected to take more than ~1 GPU-hour or download more than ~100 GB, state the estimate and wait for OK.

## 5. Target tables (fill these by the end)
All numbers are BEV Chamfer (m), lower is better, against clean LiDAR GT.

- **Table 0 — Sanity (by 10/12).**
  - Reproduce GRT's 3D occupancy Chamfer on I/Q-1M outdoor (paper ≈ 1.6 m; target within 10%).
  - Establish our own BEV Chamfer clean baseline.
- **Table 1 — Main (C+R).** Rows clean / night / rain / snow; columns C, R, C+R.
  - Targets: C+R lowest on clean; C+R ≈ R at night (the key sanity check — if C+R is worse than R, the failed camera is dragging fusion down); C+R lowest on rain / snow.
  - Optional column: R (classical CFAR) from the CP project, only if ready by 11/23.
- **Table 2 — Relative degradation.** Δ% = (CD_cond − CD_clean) / CD_clean for C, R, C+R. This is the poster headline.
- **Table 3 — C+L+R robustness.** Rows clean (reference only) / rain / snow / beam dropout / full LiDAR dropout / **worst case**; columns L, C+R, C+L+R.
  - Targets: C+L+R lowest in every failure row; ≈ C+R under full dropout; best worst case.
- **Table 4 — Real-world (red-rover).** Rows real day / real night / real rain (bonus); columns C, R, C+R.
  - C+L+R can't be evaluated here (LiDAR is the GT).
  - Target: camera Δ% at real night is in the same ballpark as augmented night, which validates the benchmark.
- **Figure B.** Side-by-side panels: camera image | C BEV | R BEV | C+R BEV | LiDAR GT BEV, day and night.

## 6. Timeline and milestones
| When | Capstone work | Milestone (Notion checkbox) |
|---|---|---|
| 9/23–9/27 | Setup check, repo inventory, kick-off slides (Po-Lin) | — |
| 9/28 | Kick-off with Matt + Oshkosh | — |
| 9/28–10/12 | GRT env, I/Q-1M outdoor download, checkpoint inference, reproduce | **10/12: Table 0** |
| 10/5–10/26 | Camera/LiDAR augmentation + LiDAR dropout; radar degradation model (10/12–10/26) | **10/26: augmented split done; Cosmos go/no-go** |
| 10/19–11/2 | Single-sensor baselines (C, R, L) → BEV + eval pipeline | — |
| 10/19–11/9 | Rig bring-up (Po-Lin, counted as CP hours) | **11/9: baselines; rig stop-rule decision** |
| 11/2–11/23 | Fusion head training + eval | — |
| 11/9–11/23 | Real-world capture + C/R/C+R inference | **11/23: Tables 1–3; Table 4** |
| 11/23–12/7 | Poster / video / website | **12/7: final** |

Crunch week: 11/30–12/7 (capstone poster + CP report + CP HW6). Keep that week free of new experiments.

## 7. Notion map
Connect the Notion MCP first (section 9, task 1).

| What | Link / ID | How to use it |
|---|---|---|
| Capstone page | https://app.notion.com/p/adb503add8a682ce940d8180d1563f00 | `## Milestones` checkboxes: tick when a milestone is met |
| Fall 26 Plan (English, full plan) | https://app.notion.com/p/3e3503add8a68161a1a3cf75478cef08 | Mirror of `docs/plan.md`. Targeted edits when the plan changes; fill `[Open]` items as they're resolved |
| Meeting Notes (Fall) | https://app.notion.com/p/3e3503add8a681fe899cf8521e09c52b | One child page per meeting, using the template on that page |
| 9/28 Kick-off | https://app.notion.com/p/3e3503add8a68100ac20e5dba6a35961 | Agenda already filled |
| Experiments Log (database) | https://app.notion.com/p/7c8175d802084843a663731c519b0fee · data source `collection://1b06d95e-136d-4643-b003-89861ec565b9` | **One row per experiment.** See columns below |
| Real-world Captures (database) | https://app.notion.com/p/65b273784af048d389c1dec452f57d1d · data source `collection://5b07abb3-a30a-4256-b4b7-ad64b7b9563a` | One row per capture. See columns below |
| 26 Fall Academic (database) | data source `collection://49b503ad-d8a6-83b4-a319-07f754673c4f` | Course deadlines. `16-622 CV` rows not added yet; add only if Po-Lin asks |

Database columns:
- **Experiments Log:** Experiment (title), Date, Table (Table 0–4), Condition (clean / night / rain / snow / beam dropout / LiDAR dropout / real day / real night / real rain), Modality (C / R / L / C+R / C+L+R / R (classical)), BEV Chamfer (m), Commit, Takeaway.
- **Real-world Captures:** Capture (title), Date, Location, Condition (day / night / rain / smoke / fog / lab), File location, Used for (capstone / CP), Notes.

Other links:
- Google Drive (Spring slides, poster): https://drive.google.com/drive/folders/158NBvxSjABXsQTsrU3pwyXAnU7UJYEmn
- Project website: https://mscvprojects.ri.cmu.edu/2026teamf2/
- Piazza: https://piazza.com/class/mt60w2roy9y5k1
- GRT project site: https://wiselabcmu.github.io/grt/
- GRT paper: https://arxiv.org/html/2509.12482v1 (task definitions in Sec 4.2–4.3; segmentation labels in App B.3; absolute metrics in App C.2)
- Depth Anything V2: https://github.com/DepthAnything/Depth-Anything-V2 (`metric_depth/`, outdoor model)

**Update protocol:**
- After each experiment: add an Experiments Log row and append to `docs/experiments.md`.
- When the plan changes: update `docs/plan.md` (with a changelog line) and make a targeted edit to the Notion Fall 26 Plan.

## 8. Open questions (resolve and record)
- [ ] Repo URL, and whether this repo is the right home for Fall code (or a new folder / repo)
- [ ] Server GPU model, count, and VRAM; free storage on the data volume
- [ ] Radar degradation model for rain/snow (Matt advises at 9/28 kick-off)
- [ ] Camera baseline model (Depth Anything V2 metric outdoor is the default candidate). I/Q-1M camera is fisheye: **undistort first**
- [ ] Does the GRT release include a BEV checkpoint? If not, collapse 3D occupancy over elevation
- [ ] Are I/Q-1M camera / LiDAR / radar synchronized and extrinsically calibrated?
- [ ] Can Spring's Cosmos pipeline run on I/Q-1M camera frames (resolution, VRAM)?
- [ ] Public dataset for an adverse-weather sanity check (K-Radar or Coloradar), only if time allows
- [ ] Progress presentation date and format (Piazza manual)

## 9. Session 1: do these in order, then report
1. **Setup check.**
   - Run `claude mcp list`. If Notion isn't there, ask Po-Lin to run `claude mcp add --transport http notion https://mcp.notion.com/mcp`, then authenticate via `/mcp`.
   - On the server: `nvidia-smi`, `df -h` for the data volume, and the Python / CUDA / PyTorch versions.
2. **Repo inventory (read-only).**
   - Directory tree, git remotes, branches, recent commits.
   - What Spring code exists: Cosmos / SDG scripts, OpenPCDet / BEVFusion configs, NuScenes eval, visualization.
   - What's reusable for Fall. **Don't modify anything yet.**
3. **Read the Notion Fall 26 Plan in full.** It has more detail than this summary: CP section, lecture plan, risks.
4. **Propose a layout.**
   - Map Fall work onto the repo. Target layout: `augment/`, `bev/`, `fusion/`, `eval/`, `realworld/`, `configs/`, `third_party/grt/` (submodule), `data/` (symlink, not in git).
   - Prefer adding a new folder over restructuring Spring code.
   - **Wait for Po-Lin's OK.**
5. **Create project docs.**
   - `CLAUDE.md`: goals, non-goals, the rules in section 4, common commands, current status.
   - `docs/plan.md`: English, mirroring Notion.
   - `docs/experiments.md`.
6. **Start Step 4.**
   - Add GRT as a submodule.
   - Estimate the I/Q-1M outdoor download size (confirm before downloading).
   - Run checkpoint inference and reproduce one paper number.
   - Log it as a Table 0 row in the Experiments Log.
7. **Update Notion.** Write resolved `[Open]` items (GPU, storage, repo) into the Fall 26 Plan; tick the 10/12 milestone once Table 0 is done.

**Report format** (short — Po-Lin has 3–6 hours/week):
- What you found
- What you changed
- Numbers, if any
- The one decision you need from him
- The next step
