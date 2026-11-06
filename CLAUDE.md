# CLAUDE.md — MSCV Capstone Part II (Fall 2026)

GRT radar fusion for adverse driving. Owner: Po-Lin Chen (3–6 h/week; coding is delegated to Claude Code).
Source of truth: this file + `docs/plan.md` (mirrors Notion "Fall 26 Plan"); for scope, `docs/plan.md` wins. `docs/handoff.md` is historical.
Cloud sessions (no GPU, no data, no SSH to the server): read `docs/cloud-handoff.md` first.
Po-Lin may write in Chinese; reply in his language, but write everything in the repo or Notion in English (exception: the Capstone home page stays in Chinese, as it is written today).

## Goal
Two-sentence claim, on GRT's I/Q-1M dataset (raw TI AWR1843 radar + LiDAR + fisheye camera; GT = clean single-frame LiDAR):
- **C+R is best**: camera + radar beats either alone when there is no LiDAR.
- **C+L+R is most robust**: best worst case when LiDAR fails.

Task: BEV occupancy, metric: Chamfer distance in metres (GRT's definitions), all models cropped to the common FOV and ≤ 22.4 m.
Deliverables: Tables 0–5 + Figure B (see `docs/plan.md`), progress oral 11/20, poster / video / website by 12/7.

## Non-goals
No own training dataset · no hand-labelled 3D box dataset (3D detection itself is in scope as Table 5, scored against
pseudo-GT; decided 9/29) · no in-vehicle mounting or radar config changes · no new SDG long-tail scenarios or VLM
filtering · no training GRT from scratch · no fusion architecture *search* (two heads only: BEV U-Net and the gated head
with explicit per-cell sensor weights, decided 9/30; no cross-attention, no uncertainty modelling; feature-level fusion is
stretch only) · no tuning the simulation to real measurements (severity is swept at 4 levels, decided 9/30) · no training
of single-sensor models on degraded data · no C+L+R clean numbers as a claim · no Tartan\* data anywhere (decided 10/1).

## Rules (do not break)
1. **LiDAR oracle rule.** L and C+L+R are near-oracle on clean and night rows → reference only. They count as claims only in rows where LiDAR is degraded: rain / snow / smoke / mud (sector occlusion) / full dropout.
2. **Split by sequence (trace), never by frame.** Use GRT's trace splits in `GRT/nrdk/grt/config/traces/*.yaml`.
3. **Metric definitions come from GRT's code** (`GRT/nrdk/src/nrdk/metrics/pointcloud.py`, `objectives/occupancy.py`). Note: nrdk Chamfer is in *grid units*; convert to metres explicitly and document how.
4. **Honest degradation.** Record degradation parameters + sources in `docs/experiments.md` and `configs/degradation.yaml`; mark every number as sourced or ASSUMED. Augmented-night R = clean by construction; label it so.
5. **CP boundary (academic integrity).** Do NOT write code for Po-Lin's 15-663 CP project (`cp-radar-imaging/`, or a classical radar FFT → 3D imaging chain meant for CP) unless he confirms the CP AI-tool policy allows it. Never copy GRT / red-rover / TI SDK processing code into the CP repo. Capstone code is fine.
6. **Notion safety.** Add rows, tick checkboxes, targeted edits: OK. Deleting pages/databases or rewriting whole pages: ask first.
7. **Compute / storage.** Before anything > ~1 GPU-hour or > ~100 GB download: state the estimate and wait for OK.
8. **Git.** A session may commit and push on the `eng/*` or `explore/*` branch it was given, and open a PR from `eng/*`. Landing on `master` needs Po-Lin's explicit OK for that PR, every time; no auto-merge. Everything else: commit / push only when Po-Lin asks.
9. **Long jobs run detached.** Po-Lin turns his computer off. Launch downloads / eval / training in a named tmux session on the server with a log file, make them resumable, and tell him the session name + log path. At the start of every session: `tmux ls` and check logs first.
10. **No Tartan\* / AOP data.** Tartan\* (AWR1843AOP) is not used anywhere in the capstone pipeline; AOP data must never enter it (loaders, caches, training, eval, figures). The only real-world source is **red-rover, recorded by Po-Lin himself** (same AWR1843 layout as I/Q-1M, so the GRT checkpoint, trained camera model and fusion heads run unchanged). Decided 10/1.
11. **Non-commercial third-party code stays out of the Oshkosh deliverable.** `third_party/LiDAR_fog_sim` (Hahner et al., CC BY-NC 4.0) is used for research evaluation only (the mismatched LiDAR fog simulator, P2.4). Every repo file that imports or derives from it starts with the header line `# NOT FOR THE OSHKOSH DELIVERABLE: uses CC BY-NC 4.0 code (third_party/LiDAR_fog_sim)` and is excluded when the work product is handed to Oshkosh (under the CMU Educational Project Agreement template, §5, students license their work product to the sponsor incl. commercial use, which we cannot do for NC code). Decided 10/08.

12. **Paths.** Never write an absolute root in code: use `iq1m_paths` (Python) or `scripts/lib/paths.sh` (drivers, sourced first); `tests/test_no_absolute_root.py` checks this. A driver runs its own checkout's code and honours a caller's `IQ1M_DATA`, so an Explore run must set its own; `calib/self_calibrate.py` (`data/results/calibration`) and the Hahner tables always use the full root, so give those runs their own names. Start the queue runner only from the main checkout: the queue is shared, and jobs run in the runner's checkout. `nrdk` is imported from the main checkout's editable install in every worktree. A submodule checkout in a worktree is not the "second copy" the Layout forbids.
13. **Drivers stop on a failed step.** A `run_*.sh` driver uses `set -euo pipefail`, exits non-zero and prints no done line after a failure; `tests/test_driver_failures.py` checks each one with stub interpreters. A driver another one waits on uses `chain_begin`, and the waiter uses `wait_for_chain` (`scripts/lib/chain.sh`), so a failure stops the waiter instead of hanging it. Do not put shell options in `scripts/lib/paths.sh`.
14. **OpenPCDet runs on GPUs 0–1 only.** Its custom CUDA ops (VoxelNeXt, every pcdet NMS / voxel op) are built for sm_86. On GPUs 2–3 the NMS silently fails: each call prints "Error!" and the boxes come through unsuppressed. A pcdet driver picks a compute-8.6 GPU and fails on any "Error!" line (`scripts/run_det_v1_vxn.sh`). Not checked yet on Blackwell: the OpenBox mmdet env and GRT / torch.

## Operating model (decided 2026-11-03)
One **main** session orchestrates; work runs in separate sessions, one lane each. A session's context does not return to main (main gets the start of its latest report), so results must land in the PR and Notion.

| Lane | For | Git | Delivers |
|---|---|---|---|
| **Eng** | Engineering changes | `eng/*` in its own worktree | PR to `master` |
| **Research** | Learning, research, next steps; reads the code and Notion | None; does not change the repo | Notion child page |
| **Explore** | Small exploratory development | `explore/*` in its own worktree | Conclusion + branch; no PR by default. To adopt it, main dispatches it to Eng |
| **Outreach** | Teammate task packages, the stakeholder log with Matt and Oshkosh, sync planning and asks | None; does not change the repo | Notion child pages and draft messages; Po-Lin sends everything himself |

- **Main** does not edit code. It dispatches, verifies, asks Po-Lin for approval and syncs Notion. Main runs in `/home/nas/Personal/Andy`, which is not a git repo.
- **Worktrees:** the app refuses to create worktrees under `/home/nas`, so main creates each one by hand with `git worktree add` next to the main checkout, runs `git submodule update --init GRT/nrdk` in it, sets `core.fileMode=false` with `git config --worktree` (plus the submodule), and starts the session with `cwd` at that folder and `use_worktree: false`. Main removes the worktree after merge.
- **Brief:** scope, what done looks like, what must not be touched.
- **Eng flow:** implement in the worktree → run tests and `/code-review` → push and open the PR → stop and report → main checks the diff and test output, not just the report → Po-Lin approves → merge → main syncs Notion → archive the session.
- **Report format:** start with the PR link and its status, then what changed, the verification results, and what is not done. The first 400 characters must be enough for main to judge it.
- **One writer** per set of files at a time.
- **Shared data:** all lanes share the same data. Explore writes under its own `IQ1M_DATA` or run-name prefix and never overwrites formal results. Rules 7 and 9 apply to every lane.
- **Notion:** only main writes the Capstone home page, Experiments Log and Fall 26 Plan, so only verified results reach them. Research and Outreach may add their own child pages; Outreach may also add Action Items rows.
- **Budgeted packages:** a package with a stated budget from Po-Lin may use fresh-context `egm:*` review agents in place of the typed commands and continue without stopping; merges, spending beyond budget, and rule changes still need him.
- **Design review:** official [elephant-goldfish](https://github.com/google/elephant-goldfish-model) plugin (`/egm:egm-*`). Eng work that needs design decisions goes through `egm-draft` → `egm-review` → `egm-resolve`, and Po-Lin approves the design before implementation; small, clear fixes skip it. EGM commands are user-invoked only: Po-Lin types them, and a session stops and tells him which one to type. Research uses `egm-brainstorm` and `egm-drift-report`; Explore uses `egm-brainstorm` when useful. The local `.claude/commands/eg-*` variant is retired once the plugin is installed. EGM reviews designs and does not replace tests, `/code-review` or Po-Lin's judgement.

## Layout
```
MSCV-Capstone/                      git@github.com:berlin0308/MSCV-Capstone.git — main checkout, on `master`; worktrees sit next to it
├── CLAUDE.md
├── iq1m_paths.py   project root, data root and frame stride (CAPSTONE_ROOT, IQ1M_DATA, IQ1M_STRIDE); raises if a root is missing
├── docs/        plan.md, experiments.md, implementation-plan.md, calibration.md, cloud-handoff.md, meetings/, handoff.md (historical)
├── configs/     paths.env (the project root, for runtime code), degradation.yaml, fov.yaml, det_teacher.yaml, calibration/, fusion/
├── augment/     camera_physics.py, lidar_weather.py, lidar_corrupt.py, radar_degrade.py (camera_cosmos.py: not written yet)
├── bev/         grt_to_bev, radar_degraded, camera_depth, camera_geometry, camera_to_bev, lidar_to_bev, export_lidar_bev, cfar_to_bev
├── calib/       self_calibrate.py (camera↔LiDAR extrinsics by edge alignment)
├── camnet/      trained camera → polar BEV model (data, extract_frames, model, train, predict)
├── fusion/      BEV U-Net + gated head (model.py), modality-dropout training
├── detect/      Table 5: LiDAR-detector pseudo-GT + occupancy → boxes
├── scoreboard/  occupancy measurement store on the development folds: no-sensor baselines, skill, per-frame records, stored logits, read-only loader (`docs/scoreboard-data.md`)
├── eval/        chamfer_eval, sweep_eval, make_tables, figures, weights_figure, video, replay_page/
├── scripts/     lib/paths.sh (sourced first by every driver), lib/chain.sh (a failed chain stops the drivers waiting on it), migrate_root.py, smoke_paths.sh, job_queue.py, sweep_jobs.py, make_subset_root.py, download_*.sh, setup_pcdet_env.sh
├── realworld/   capture_protocol.md, ingest.py (checks a red-rover capture vs I/Q-1M + runs the exports), score_static.py
├── tests/       stdlib unittest: run from a checkout with /home/nas/Personal/Andy/envs/grt/bin/python -m unittest discover tests
├── data -> ../data        (symlink in the main checkout only, gitignored; worktrees have none)
│     ├── iq1m/               I/Q-1M traces (roverd format)
│     └── iq1m-checkpoints/   OSN checkpoints on disk: base (3D occ), occ2d (BEV), vel (10/07); semseg not downloaded
├── GRT/nrdk/    submodule RadarML/nrdk @682b4fb — the GRT code (GRT/nrdk/grt = reference impl). Don't edit; don't add a second copy.
└── Spring (leave untouched): Cosmos-Drive-Dreams/, OpenPCDet/, GRT/{models,scripts,tools,experiments}, visualize/, carla-examples/
```
Outside the repo, under `/home/nas/Personal/Andy/`: `data/`, `data_s4/` (stride-4 data root of the sweep + job queue),
`envs/{grt,depth,cfar,pcdet,modal,openbox,openbox_mmdet,video,_python}`, `third_party/{OpenPCDet,OpenBox,mmdetection-openbox,LiDAR_fog_sim}`, `migrations/` (manifests of changes outside git, smoke runs). Real-world captures: raw under `data/iq1m/realworld/<name>`,
caches / results in `data_s4` at stride 1 (`realworld/ingest.py`, `configs/fusion/folds_realworld.yaml`).

## Environment
- Server: GPUs 0–1 RTX A6000 48 GB (sm_86), GPUs 2–3 RTX PRO 6000 Blackwell Max-Q (sm_120), indexed with `CUDA_DEVICE_ORDER=PCI_BUS_ID`; driver CUDA 13.2. NAS `/home/nas` (~33 TB free on 2026-09-30). System Python 3.12.3.
- `uv` at `/usr/local/bin/uv`. GRT venv lives **outside** the submodule: `/home/nas/Personal/Andy/envs/grt` (torch 2.9.1 from `GRT/nrdk/grt/uv.lock`).
- Verified 2026-09-23: torch 2.9.1+cu128 sees all 4 GPUs; `nrdk`, `roverd`, `xwr` import.
- `rclone` and the Modal token are **not installed** (lost with the old home directory, 2026-11-03; the download scripts and Cosmos on Modal cannot run until Po-Lin restores them). `rclone` config goes in `~/.config/rclone/rclone.conf`. `gh` is at `~/.local/bin/gh`.
- `envs/_python/` holds the Python 3.10.22 of the `openbox` environments, on the NAS because a home directory can go away. `envs/video` is stale and not repaired (see `docs/designs/path-migration.md`).
- I/Q-1M download needs OSN keys in an rclone remote `osn-ro` (endpoint `https://uri.osn.mghpcc.org`, bucket `cmu-wiselab-iq1m`). See https://radarml.github.io/red-rover/iq1m/osn/.

## Common commands
```bash
# Use the env's python. Never `uv run` or `uv sync` against a shared env: it can re-point the shared editable nrdk at your checkout
cd GRT/nrdk/grt && /home/nas/Personal/Andy/envs/grt/bin/python evaluate.py --help

# Download (always check size first; >100 GB needs Po-Lin's OK)
rclone size osn-ro:/cmu-wiselab-iq1m/data/outdoor/fifth
bash scripts/download_iq1m_outdoor_test.sh            # 3 outdoor test traces incl. camera (resumable)

# GRT official eval (writes data/results/grt_eval/<ckpt>/<trace>/metrics.npz)
eval/run_grt_eval.sh base 1 60 outdoor/fifth           # <ckpt> <gpu> <timeout_min> <trace...>
# BEV caches (frame-aligned with GRT eval; packed bool [N, 1024 az, 256 rng] + radar ts)
python bev/export_lidar_bev.py --variant clean --traces outdoor/fifth                       # GT (= clean L), CPU
python bev/export_lidar_bev.py --variant beam_dropout_x2 --corruption beam_dropout --keep-every 2 --traces ...
CUDA_VISIBLE_DEVICES=3 JAXTYPING_DISABLE=1 python bev/grt_to_bev.py --variant clean --traces ...  # R (logit > 0) + prob

# Chamfer for any modality vs GT cache, optional FOV (degrees); writes data/results/chamfer/<name>/
python eval/chamfer_eval.py --name R_clean_fullfov --pred bev:/home/nas/Personal/Andy/data/cache/radar_bev/clean --traces ...
python eval/chamfer_eval.py --name R_clean_fov --pred bev:... --az-min -42 --az-max 42 --traces ...
```
```bash
# Figures -> data/figures/ (orient | gt-pipeline | table0 | panel); BEV index 0 = left (verified)
python eval/figures.py panel --run pilot_rl --scenario sector60
# R_CFAR + video run in envs/cfar
/home/nas/Personal/Andy/envs/cfar/bin/python bev/cfar_to_bev.py --az-sign -1 --jobs 12 --traces outdoor/fifth
/home/nas/Personal/Andy/envs/cfar/bin/python eval/video.py --trace outdoor/fifth --sector 60 --speed 10 --jobs 8
```
Always use the GRT env python (`/home/nas/Personal/Andy/envs/grt/bin/python`). `data/...` in comments here means under the project root; `source configs/paths.env` gives a shell `$CAPSTONE_ROOT`. Never score R from `evaluate.py`'s uint8 `bev` render (quantisation flips cells; up to ~14 bins on a frame) — use `bev/grt_to_bev.py`.
Pass the data path with `evaluate.py --data-root /home/nas/Personal/Andy/data/iq1m` (or hydra `meta.dataset=...` for train.py) instead of symlinking inside the submodule.

## Known facts (from Session 1 inventory, 2026-09-23)
- I/Q-1M splits are `indoor`, `outdoor` (handheld, ~1.2 TB) and `bike` (~1.05 TB); full dataset 3.2 TB. Outdoor test traces: `fifth`, `shadyside.central`, `shadyside.west`.
- GRT ships an `occ2d` (BEV) checkpoint — no need to collapse 3D occupancy. Downloaded (weights + configs + official per-trace `eval/*/metrics.npz` + only the best `.ckpt` named in `checkpoints.yaml`) to `data/iq1m-checkpoints/{base,occ2d}/small`.
- **Chamfer units.** nrdk Chamfer = (mean d1 + mean d2)/2 in *grid units*; `on_empty=64`. 3D (`base`): unit = 3D range bin = 4 × radar range res (paper: 8.7 cm outdoor/bike, 4.4 cm indoor → 34.8 cm outdoor bin). 2D (`occ2d`): unit = native radar range bin (8.7 cm outdoor). Verify range res from each trace's `radar/radar.json`.
- **Official outdoor-test eval** (authors' metrics.npz, 132,187 frames): 3D chamfer mean 1.815 / median 1.772 bins (≈ 0.63 m); 2D chamfer mean 12.32 / median 8.92 bins (≈ 1.07 / 0.78 m), heavy-tailed (p99 62, max 315). Paper text: "3D chamfer 4.9 range bins ≈ 1.6 m outdoors" and Table 5 BEV 0.98 m (geometric mean) — the 3D paper number does NOT match the released eval files yet; unresolved.
- Outdoor test trace sizes: fifth 35.2 / 58.8 GiB, shadyside.central 40.4 / 65.7, shadyside.west 31.6 / 55.3 (radar+lidar-rng only / +camera video). Full outdoor split: 622 GiB without camera, 996 GiB with. `lidar/nir`, `lidar/rfl` are single files: exclude with `--exclude lidar/nir --exclude lidar/rfl --exclude lidar/nir_i --exclude lidar/rfl_i`; camera = `--exclude _camera/video.avi`.
- **Reproduction works (2026-09-24):** our `base` eval on outdoor/fifth matches the authors' metrics.npz exactly (mean 1.7013 bins). ~12 min/trace on one A6000.
- **nrdk bug:** `Occupancy2D.render` carries the 3D type hint, so `occ2d` eval crashes under jaxtyping. Workaround: run with `JAXTYPING_DISABLE=1` (don't edit the submodule).
- **Metric-definition fork:** pinned nrdk @682b4fb = 3D Chamfer on first-return depth map (matches released eval files); upstream `main` 992c384 (2026-09-14, 89 files changed) = Chamfer on full occupancy point cloud + swapped height/depth axes. Paper's "4.9 bins ≈ 1.6 m" probably uses the new definition. **Decided 2026-09-24 (Po-Lin): use the pinned definition for all tables; do not bump the submodule.**
- Spring GRT work (`GRT/experiments/results/`) is **BEV semantic segmentation mIoU on the bike split**, not Chamfer; its "R_GRT" runs did not load pretrained GRT weights (legacy `GRT/models/grt` is architecture-incompatible with nrdk checkpoints). Don't reuse those numbers for Fall tables.
- Spring's data / checkpoints / rclone config lived under `/home/nas/polin/...` (another machine); all links there are broken here.
- Reusable: `GRT/nrdk/src/nrdk/vis/voxels.py` (polar → BEV), Cosmos `Cosmos-Drive-Dreams/scripts/run_env_inference_from_manifest.py` (depth + edge conditioned, takes arbitrary mp4; untested on I/Q-1M).
- No fisheye undistortion or metric mono-depth code exists yet.

## Update protocol
- After each experiment: append to `docs/experiments.md` and add a row to Notion **Experiments Log** (data source `collection://1b06d95e-136d-4643-b003-89861ec565b9`; columns Experiment, Date, Table, Condition, Modality, BEV Chamfer (m), Commit, Takeaway).
- Real-world captures: Notion **Real-world Captures** (`collection://5b07abb3-a30a-4256-b4b7-ad64b7b9563a`).
- Plan changes: edit `docs/plan.md` (add a changelog line) + targeted edit of Notion Fall 26 Plan (https://app.notion.com/p/3e3503add8a68161a1a3cf75478cef08).
- Milestones: tick checkboxes under `## Milestones` on the Capstone page (https://app.notion.com/p/adb503add8a682ce940d8180d1563f00); after a milestone or a major decision also update its 🧭 現況 callout.
- Notebook deck (https://claude.ai/artifact/13WUqZpdFuxxUYN9Z5jCt1, Claude Slides): learning + report material, one `lab` slide per run (copy `exp-template`). Whenever the plan changes (Capstone page or Fall 26 Plan), ask Po-Lin once whether to sync the deck; touch it only on a yes.
- Research reports and Explore conclusions: a child page of the Capstone page, linked under `Side docs and proposals`; mark Explore results as exploratory.
- Reports to Po-Lin are short: what I found · what I changed · numbers · the one decision needed · next step.

## Current status
- 2026-09-24: **Table 0 done** (10/12 milestone ticked in Notion). GRT `base` + `occ2d` reproduce the authors' released eval exactly on all 3 outdoor test traces (132,187 frames). R clean BEV baseline = 1.076 m mean / 0.779 m median (full ±90° grid). Results in `data/results/grt_eval/`, details in `docs/experiments.md`.
- Data on disk: 3 outdoor test traces incl. camera (181 GB) + `base`/`occ2d` checkpoints. No train traces yet (needed for fusion training later; full outdoor ≈ 1 TB with camera — ask before downloading).
- Next (after 9/28 kick-off): define the common camera/radar FOV crop and recompute the R baseline; camera baseline (fisheye undistort → Depth Anything V2 metric → BEV); LiDAR → BEV; Cosmos trial on one I/Q-1M clip.
- 2026-09-24 (later): Plan in `docs/implementation-plan.md` (grilled). Step 1 done → `docs/calibration.md`: **no camera calibration in I/Q-1M**; ask Matt 9/28, else self-calibrate from `lidar/rfl`. Step 2 running in tmux: `iq1m-bike` (bike 4 test traces + rfl for all 7, `scripts/download_iq1m_bike_test.sh`), then `bike-base` / `bike-occ2d` evals (wait for download; GPU 1 / 2; logs in `data/logs/`). Compare bike results to authors' `eval/bike/*/metrics.npz` next session.
- 2026-09-24 (night): unified eval stack done and validated (R matches authors to <= 0.008%). New code: `augment/lidar_corrupt.py`, `bev/{lidar_to_bev,export_lidar_bev,grt_to_bev}.py`, `eval/chamfer_eval.py`. Caches in `data/cache/{lidar_bev,radar_bev}/`, results in `data/results/chamfer/`. Beam dropout ×2/×4 is too mild (L 0.03–0.12 m) → Po-Lin chose **sector occlusion** (30°/60°) for Table 3 (sector60 L = 1.54 m > R 0.99 m at ±42°). Notion Experiments Log rows for these (6) written 9/24; sector rows use Condition="beam dropout" until a 'sector occlusion' option exists (ask before changing the schema). Notion Fall 26 Plan updated for sector occlusion.
- 2026-09-25: fusion pipeline in `fusion/` (5-fold by location via `configs/fusion/folds.yaml`; training frames cached in RAM only, freed on exit; uint8 host→GPU). Pilot R+L, fold fifth (`data/results/fusion/pilot_rl/`): sector60 LR 0.698 m vs L 1.848 / R 1.145; full LiDAR dropout needed a **sensor health check** (no-return LiDAR frame → flagged absent; decided 9/25) → 1.179 (+3% vs R). ~1.5 GPU-h/fold at 20k steps; default now 8k steps (~0.9 GPU-h/fold). Remaining folds wait for C (camera) — rerunning R+L now would be redone anyway.
- 2026-09-25 (later): kick-off figures (`eval/figures.py`) + comparison video (`eval/video.py`, `data/figures/video_outdoor_fifth_10x{,_small}.mp4`). Sector occlusion is now **v2 persistent (10 s)**; v1 per-frame results renamed `*_perframe_v1` and superseded. Replay Artifact: https://claude.ai/artifact/16t4iSWxewRTMJZsr9KJoS (source `eval/replay_page/`; video ≤ 15 MB: `ffmpeg -vf scale=960:-2 -crf 35`). R_CFAR baseline via xwr CFAR-CASO (`bev/cfar_to_bev.py`, runs in `envs/cfar`: CPU jax + imageio-ffmpeg; `--jobs N` workers are thread-capped and low-priority — never oversubscribe the shared server).
- 2026-09-25 (evening): **FOV is now ±56° (−55.9…+56.3) from the official intrinsics**; everything re-scored as `*_fov56` (±42° results superseded). Camera↔LiDAR extrinsics still unknown → ask Matt 9/28. Agenda is on the Notion "9/28 Kick-off" page (source `docs/meetings/2026-09-28-kickoff-agenda.md`); ±56° rows added to the Experiments Log. Figures, video and replay Artifact (v2) are refreshed at ±56°.
- 2026-09-26: **all of I/Q-1M is on disk** (outdoor 1.1 TB, bike 935 GB, indoor 705 GB; 160 traces; no LiDAR NIR), verified 9/27 with `rclone check --size-only` (0 differences), via `scripts/download_iq1m_all.sh` (rclone **copy**, never sync — sync would delete our local camera/video.avi symlinks). Logs `data/logs/dl_all_*.log`. Fusion still trains only on the 7 held-out traces.
- 2026-09-27: C baseline pilot on 1 min of fifth. Raw monocular metric depth has the wrong scale (DA V2 C = 8.0 m) → **camera baseline is now Depth Pro + ground-plane scale** (Po-Lin, 9/27): H = camera height, one constant per platform from *training* traces (handheld ≈ 1.00 m, bike ≈ 1.12 m, from LiDAR ground height; own capture: measure the rig). Code `bev/camera_depth.py` (env `envs/depth`, `HF_HOME=data/hf`) + `bev/camera_to_bev.py`; extrinsics still assumed (`configs/calibration/camera_lidar.yaml`). roverd cannot read the last LiDAR frame of some traces (e.g. bike/edgewood.back) — not corruption; skip it.
- 2026-09-27 (later): **C clean on all of fifth = 1.777 / 1.534 m** at ±56° (R_GRT 0.999 / 0.535). Depth Pro cache `data/cache/camera_depth/depth_pro/` (4 GPUs ≈ 64 min per trace), BEV `data/cache/camera_bev/depth_pro/`, results `C_depthpro_ground_fov56`; run script `scripts/run_c_fifth.sh`. Other 6 test traces ≈ 25 GPU-h → ask first.
- 2026-09-29: **Occupancy → detection spike** on branch `research/occ-to-det` (kick-off ask from Matt / Oshkosh; `docs/plan.md` non-goal "no 3D bbox detection" unchanged until Po-Lin decides). No off-the-shelf converter exists. Built: pseudo-GT teacher = nuScenes-pretrained **VoxelNeXt** (OpenPCDet; CenterPoint weights are gone from Drive) on clean LiDAR, env `envs/pcdet` + `third_party/OpenPCDet` (`scripts/setup_pcdet_env.sh`), code in `detect/` (`run_lidar_detector.py`, `vis_lidar_detector.py`, `occ_to_boxes.py`), thresholds in `configs/det_teacher.yaml` (chosen by persistence: ped ≥ 0.4, car ≥ 0.5 with a 2 m radius; drop barrier / constr / trailer / bus / moto). Key facts: ground must be shifted to z = −1.84 m before inference; **GRT's BEV GT band (0.8–1.7 m above ground) slices cars to one beam** (teacher support: ped 0.41, car 0.08) → BEV occupancy → boxes is weak on vehicles by construction (input to the BEV-vs-3D decision). Clustering student on all of fifth (`detect/occ_to_boxes.py`, results `data/results/occ_to_boxes/`): pedestrian recall@1 m from clean L 0.66 (upper bound); inside the blocked sector R 0.34 ≈ LR fusion 0.33 (outside it LR 0.47 > R 0.33) → the fusion head's Chamfer gain comes from the unblocked part; precision ~10% (size rule ≠ classifier). Teacher cache for all of fifth: `data/cache/det/voxelnext_nusc_full/` (1 GPU-h). **Decided 9/29 (Po-Lin): 3D detection is in scope as Table 5** (`docs/plan.md`, Notion plan updated; 10/12 agenda page created). Details in `docs/experiments.md`.
- 2026-09-30: **Degradation sweep** on branch `degradation-sweep` (plan changelog 9/30; details in `docs/experiments.md`). Conditions night / rain / snow / smoke / mud × 4 severity levels (`configs/degradation.yaml`; fusion trains on S2–S3, S1 and S4 unseen). Degradation code: `augment/{radar_degrade,lidar_weather,camera_physics,lidar_corrupt}.py`; camera degradation is physics-based, Cosmos is untried (no Cosmos checkpoint or env on the server; Spring ran Cosmos-Transfer2.5 on Modal with A100-80GB). **Self-calibrated extrinsics** (`calib/self_calibrate.py` → `configs/calibration/camera_lidar.yaml`: pitch 1.0°, roll 0.2°, t = (0.10, 0, −0.08) m; ~1° / 3 cm). Camera models: zero-shot C (Depth Pro + ground scale) and **trained C** (`camnet/`, clean images, GRT's train traces). Fusion heads: U-Net and **gated** (`fusion/model.py::GatedFusion`). Sweep data root `data_s4/` (`IQ1M_DATA=/home/nas/Personal/Berlin/data_s4 IQ1M_STRIDE=4`, every 4th GT frame; test = outdoor/fifth, 10,907 frames). Running in tmux `sweep` via `scripts/job_queue.py` on GPUs 1–3 (255 jobs, ≈ 50 GPU-h, approved 9/30); status `data_s4/queue/STATUS.md`, logs `data_s4/logs/jobs/<id>.log`, tables land in `data_s4/results/sweep/tables_<run>.md`. GPU 0 is left free (until Phase 1: from "go Phase 1" the queue runs on GPU 0 only, Po-Lin 10/08, `docs/plan.md` changelog; every Chamfer goes through the chunked `eval/polar_chamfer.py`).
- 2026-09-30 (later): `docs/cloud-handoff.md` written for Claude Code cloud sessions (planning / code reading only; they have no GPU, no data and cannot reach the server). Their plans come back through Notion.
- 2026-10-01: **Cosmos Q3 on the server** (`docs/experiments.md` 10/01; branch `cloud/cosmos-modal-trial` merged at 868c31d). Church clip re-cut at data_s4 rows 9334–9486 from the raw AVI, config B clean + night generated on Modal (≈ \$3; Modal CLI in `envs/modal`, token = Po-Lin's `polinc` workspace), scored like the real camera: Cosmos clean B Chamfer **+14 % vs the input control** (2.88 vs 2.52 m, on the ASSUMED +15 % line), LiDAR-edge alignment **0.180 vs 0.275** (null 0.15 / 0.20) → coarse layout kept, fine geometry not; Cosmos night +45 % vs +7 % for physics night S1 on the same rows. **Provisional: no-go as a numeric degradation source, qualitative figure only** (Po-Lin decides by 10/26). Distilled edge model is not in this pipeline revision. Afternoon: **config sweep (≈ 20 configs on a one-chunk clip, three evaluators incl. the trained camera via `camnet/predict.py --frames-from`) found nothing that passes**: clean-prompt floor ≈ +10–15 % Chamfer, 0.6–0.86× edge alignment, seed noise ±10 points; `sigma_max` is a no-op; the trained camera puts Cosmos night at physics S3–S4 level. Table `data/cosmos/trial_hr1/summary_9334_9426.md`, `scripts/cosmos_q3_summary.py`. Cosmos caches live in `data_s4/cache/{cosmos_frames,camera_depth_cosmos,camera_bev_cosmos}` (kept out of the sweep's roots); driver `scripts/run_cosmos_q3.sh`.
- 2026-10-01 (Tianshu meeting, `docs/meetings/2026-10-01-tianshu-notes.md`; plan changelog 10/1): **real-world source = red-rover, self-recorded** (capstone demo and CP share the captures); **Tartan\* is out** (rule 10). **Rig day week of 10/19** at WiSE Lab (fix the rig with Tianshu, short test capture, measure the rig height for the camera model); same-route day + night capture in November; **all capture done by 11/20** (Po-Lin away 11/25–11/29, out of Pittsburgh Dec–Feb). The 10/19 hardware gate stays; real-world is still a demo-only stretch. Open: lab permission to use the captures in CP and on the public website (asked by email 10/1).
- 2026-10-02: **Sweep Result 2** (`docs/experiments.md` 9/30→10/02 entry). Both fusion heads done at logit > 0 (`data_s4/results/sweep/tables_sweep_tc_v1.md`); finding: the **decision threshold decides the tables** (C+R 1.045 vs camera alone 0.733; GRT's raw radar 1.04 → 0.40 m on validation at prob > 0.03). New rule (to confirm 10/12): every model's threshold is chosen on the validation frames of the training traces (`fusion/pick_threshold.py`, `eval/radar_threshold.py`; radar variants `t_*`, fusion runs `*_v1t` with `thresholds.json`; `eval/make_tables.py --radar t_`). Re-prediction of both heads (≈ 3.4 GPU-h) is queued behind `data_s4/queue/state/ok_repredict.done` (touch it after Po-Lin's OK). Other findings: rain / snow barely remove LiDAR BEV cells (Table 3 rests on smoke + occlusion); beyond trained severities both heads trust an empty LiDAR (smoke S4, 180° sector) → sensor-validity signal open for 10/12. `eval/sweep_eval.py boxes --jobs N` scores Table 5 chunks in parallel. Queue jobs added ad hoc with `job_queue.py add` (not in `sweep_jobs.py`; rerunning the generator drops them).
- 2026-10-02 (night): **thresholded sweep done** (`docs/experiments.md` Result 3: C+R below both single sensors in 16–17 of 25 rows, fails at night S3–S4 / smoke S2–S4; thresholded Table 5). **Class-aware Table 5, Stage A** (`docs/experiments.md` 10/02; plan `~/.claude/plans/branch-image-starry-cray.md`): `detect/camera_labels.py` + `detect/occ_to_boxes.py --classifier size|camera|size+camera` name clusters with I/Q-1M's shipped 2D labels `_camera/segment` (id 4 = person, 7 = vehicle, verified); position from GRT radar + camera naming: pedestrian precision@2 m 0.16 → 0.83, vehicle recall@2 m 0.04 → 0.34, at −30% pedestrian recall. Results `data_s4/results/sweep/boxes_outdoor_fifth_class.json` (`eval/sweep_eval.py boxes --classifier … --only <regex>`). Stage B (degraded camera, ≈ 1–2 GPU-h) waits for Po-Lin's OK.
- 2026-10-03: **Availability-aware fusion, Phase 1** (plan `~/.claude/plans/branch-image-starry-cray.md`, `docs/experiments.md` 10/03). New: `augment/lidar_filter.py`, `bev/lidar_observability.py` (filtered LiDAR variants `f_*` + `obs.npy` / `ground.npy`; reproduces GRT's BEV export bit for bit without the filter), `bev/camera_quality.py` (`quality.npy` next to `camera_bev/tc_*`), `fusion/` inputs `base | availability` (7 / 17 channels), azimuth-mixing augmentation, `--train-only`, trust-map statistics; `eval/avail_report.py` (pass / fail vs the plan's criteria), `eval/weights_figure.py` → `trust_<run>.png`. Jobs: `scripts/avail_jobs.py` (ids `av_*`, same queue; `scripts/sweep_jobs.py` leaves them alone). Runs `avail_gated_v1`, `avail_unet_v1`. Phase 2 (camera semantic channels) only after Po-Lin has seen Phase 1.
- 2026-11-06: the Explore detection-semantics VoxelNeXt cache for central and ptbreeze (`data_s4/explore/detection-semantics/cache/det/voxelnext`) was produced on GPU 3 and is invalid (rule 14; "Error!" 42,556 times in `detsem_prep.log`, in no formal run log). det-v1 uses `cache/det/voxelnext_detv1` instead.
- Milestones: 10/12 Table 0 ✅ · 10/19 hardware go / no-go (demo-only stretch) + red-rover rig day that week · 10/26 augmented split + Cosmos go/no-go · 11/9 baselines · 11/20 progress oral + all real-world capture done · 11/23 Tables 1–3 + 5 · 12/7 final.
