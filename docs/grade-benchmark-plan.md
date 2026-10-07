# GRADE real-smoke benchmark (side track) — plan

Status: proposal, 2026-10-07. Owner: Po-Lin. Executor: a separate Claude Code session, in parallel with the main paper work.
Lives at `docs/grade-benchmark-plan.md`. Read with `CLAUDE.md`, `docs/paper-goal.md` and `docs/plan.md` for context.

## 1. Why

The main paper's weakest point is "all degradations are simulated". GRADE (Zhao, Chiou, Garg, MobiCom 2026, arXiv 2609.10756) released ~95K indoor frames, over 40K in real smoke, each with an IR particle-sensor reading. That gives us one real check on the **camera side**: does our camera availability score track measured smoke density, and does it transfer from sim to real better than a learned reliability model?

This is a side track. It must never block Gate 1 (11/7) or Gate 2 (11/14) of the main plan.

## 2. Facts about the dataset (from the paper and project page)

- Radar: TI IWR1843BOOST + DCA1000EVM, raw I/Q, 10 Hz (not needed here).
- Cameras: DJI Osmo Action 5 Pro inside an acrylic smoke box (**degraded RGB**); Stereolabs ZED 2i outside the box (clear reference RGB + depth GT). 720p, 30 FPS.
- Smoke: smoke machine, **confined to the box around the DJI lens**. The scene and radar are never in smoke. Transmittance is therefore roughly uniform across the image, not a function of scene distance.
- Density label: MAX30105 IR reading. Bins: light IR < 2000, medium 2000 ≤ IR < 4000, heavy IR ≥ 4000.
- Indoor, 12 buildings; evaluation split 25K+ frames from buildings disjoint from training.
- Links: code https://github.com/phi-lab-rice/GRADE (MIT; `processing_code/processor.py` writes `radar.npy`, `dji_rgb.npy`, `zed_depth.npy`), data https://huggingface.co/datasets/phi-lab-rice/GRADE_Dataset, weights https://huggingface.co/phi-lab-rice/GRADE
- **Dataset license is not stated.** Po-Lin emails the authors before any result leaves the repo.

Verify every fact above against the actual files before relying on it; report anything that differs.

## 3. Scope

In scope (CPU only):
- Table R1: camera availability scores vs the IR density reading.
- Table R2: image statistics of our simulated smoke S1–S4 vs GRADE's light/medium/heavy.
- One qualitative figure: per-pixel transmittance maps on real smoke frames.

Out of scope (do not attempt):
- Radar-anchored β̂ or anything that needs scene distance (the smoke sits at the lens).
- Any radar, LiDAR, BEV or fusion experiment on GRADE data.
- Running or re-training GRADE's own model.
- Re-tuning our simulator to match GRADE (validation only; a non-goal unless Matt approves).
- Building the B2 baseline (that belongs to the main session).

## 4. Rules

1. Work in a separate git worktree on branch `research/grade-bench`. Do not edit files the main session owns (`docs/experiments.md`, `docs/plan.md`, `docs/paper-goal.md`, anything under the fusion / augment code). New code goes under `grade_bench/`; results under `docs/grade-benchmark.md` and `results/grade_bench/`.
2. Never commit dataset files. Data lives under `<DATA_ROOT>/grade/` on the NAS; ask Po-Lin for `DATA_ROOT` before downloading.
3. Before any download: list the Hugging Face repo and report its size and structure. Download at most one evaluation sequence (or ≤ 5 GB) without approval. Full download needs Po-Lin's OK.
4. CPU only, except G5, which needs explicit approval.
5. If the data format cannot be read within about 2 hours of work, stop and report what blocked you.
6. Pass bars below are fixed now. Do not change them after seeing results; report failures as failures.
7. Until the authors confirm the license, nothing from GRADE goes on a public poster, website or paper draft.

## 5. Phases and dependencies

```
G0 setup ──► G1 scores ──► G2 Table R1 ──┐
                 │                        ├──► G6 report
                 ├──► G4 figure ──────────┤
G3 Table R2 (needs our sim images) ───────┤
G5 learned row (BLOCKED on main B2) ──────┘
```

| Phase | What | Depends on | Who |
|---|---|---|---|
| G0a | Email GRADE authors about the dataset license | nothing | **Po-Lin** |
| G0b | List HF repo, report size; download one eval sequence; write `grade_bench/data.py` loader with per-frame IR reading and bin label; confirm the smoke-box setup from the data | DATA_ROOT from Po-Lin | Claude |
| G1 | Camera scores, distance-free: (a) **reuse `bev/camera_quality.py::quality()`** (brightness, near / far contrast) so R1 tests the code the fusion actually uses; it expects cylindrical images, so apply it to the whole pinhole frame or a documented crop, without editing that file; (b) dark-channel transmittance (He et al. 2009: 15×15 patch, airlight from the brightest 0.1% dark-channel pixels, ω = 0.95, report mean and median t), not in the repo yet: implement in `grade_bench/scores.py`, marked "to merge" (if the main session has added a transmittance module by then, import that instead); (c) RMS contrast; (d) photon-SNR proxy (state exactly how it is computed from 8-bit video) | G0b | Claude |
| G2 | Table R1: per-frame scores on clear + smoke frames of the downloaded split; Spearman ρ vs IR; AUROC heavy vs clear; mean score per bin with a 95% bootstrap CI resampled by sequence | G1 | Claude |
| G3 | Table R2: same statistics (dark-channel mean, RMS contrast, airlight color shift, edge density) on our simulated smoke S1–S4 camera images of trace fifth (read-only; find the path in the main repo docs) and on GRADE light/medium/heavy; nearest-level mapping | G1 functions + access to our sim images | Claude |
| G4 | Figure: transmittance maps for 2 frames per bin plus 1 clear frame, side by side with the RGB | G1 | Claude |
| G5 | Learned-reliability row of R1: run the main session's B2 camera-reliability head on GRADE frames without retraining | **BLOCKED** until the main session has a trained B2 checkpoint; check, do not build. Needs GPU approval. If not ready by 12/1, leave the row as [__] | Claude, after approval |
| G6 | Report: fill `docs/grade-benchmark.md` (Tables R1, R2, figure path, pass/fail, deviations from this plan) and draft an Experiments Log entry as text for Po-Lin to paste | G2–G4 (G5 optional) | Claude |

## 6. Pass bars (fixed in advance)

- R1 main: at least one distance-free score reaches Spearman ρ ≥ 0.8 against the IR reading on the evaluation frames, and its mean score is monotone clear > light > medium > heavy, with non-overlapping bootstrap CIs between adjacent bins.
- R1 learned row (G5): report only; the claim we hope for is "measured score keeps its ranking on real smoke, learned one degrades", but no threshold is set for it.
- R2: report only, plus the nearest-level mapping. No simulator changes.

## 7. Output format

`docs/grade-benchmark.md` must contain:
- Table R1 with columns: score, Spearman ρ, AUROC (heavy vs clear), mean per bin (clear / light / medium / heavy), n frames per bin.
- Table R2 with columns: statistic, our S1–S4, GRADE light / medium / heavy, nearest real level per sim level.
- Figure path(s).
- Pass / fail against section 6, in one line each.
- Everything that differed from section 2's facts.
- Exact data subset used (sequence names, frame counts), so results are reproducible.

## 8. Where this lands in the paper

- Experiments, "Real-data checks": Table R1 + the figure (½ page).
- Supplementary, "Degradation realism": Table R2.
- Limitations: "GRADE smoke is confined to the lens, so the radar-anchored transmittance, radar-in-smoke and LiDAR terms are not tested on it."
