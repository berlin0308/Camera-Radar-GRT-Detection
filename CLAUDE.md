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
8. **Git.** A session may commit and push on the `eng/*` or `explore/*` branch it was given, and open a PR from `eng/*`. Only main merges to `master` (Po-Lin delegated merging to main on 2026-11-09): it merges a PR once tests pass, `/code-review` is done and main has read the diff and test output; no GitHub auto-merge, and side sessions never merge. Everything else: commit / push only when Po-Lin asks.
9. **Long jobs run detached.** Po-Lin turns his computer off. Launch downloads / eval / training in a named tmux session on the server with a log file, make them resumable, and tell him the session name + log path. At the start of every session: `tmux ls` and check logs first.
10. **No Tartan\* / AOP data.** Tartan\* (AWR1843AOP) is not used anywhere in the capstone pipeline; AOP data must never enter it (loaders, caches, training, eval, figures). The only real-world source is **red-rover, recorded by Po-Lin himself** (same AWR1843 layout as I/Q-1M, so the GRT checkpoint, trained camera model and fusion heads run unchanged). Decided 10/1.
11. **Non-commercial third-party code stays out of the Oshkosh deliverable.** `third_party/LiDAR_fog_sim` (Hahner et al., CC BY-NC 4.0) is used for research evaluation only (the mismatched LiDAR fog simulator, P2.4). Every repo file that imports or derives from it starts with the header line `# NOT FOR THE OSHKOSH DELIVERABLE: uses CC BY-NC 4.0 code (third_party/LiDAR_fog_sim)` and is excluded when the work product is handed to Oshkosh (under the CMU Educational Project Agreement template, §5, students license their work product to the sponsor incl. commercial use, which we cannot do for NC code). Decided 10/08.

12. **Paths.** Never write an absolute root in code: use `iq1m_paths` (Python) or `scripts/lib/paths.sh` (drivers, sourced first); `tests/test_no_absolute_root.py` checks this. A driver runs its own checkout's code and honours a caller's `IQ1M_DATA`, so an Explore run must set its own; `calib/self_calibrate.py` (`data/results/calibration`) and the Hahner tables always use the full root, so give those runs their own names. Start the queue runner only from the main checkout: the queue is shared, and jobs run in the runner's checkout. `nrdk` is imported from the main checkout's editable install in every worktree. A submodule checkout in a worktree is not the "second copy" the Layout forbids.
13. **Drivers stop on a failed step.** A `run_*.sh` driver uses `set -euo pipefail`, exits non-zero and prints no done line after a failure; `tests/test_driver_failures.py` checks each one with stub interpreters. A driver another one waits on uses `chain_begin`, and the waiter uses `wait_for_chain` (`scripts/lib/chain.sh`), so a failure stops the waiter instead of hanging it. Do not put shell options in `scripts/lib/paths.sh`.
14. **OpenPCDet runs on GPUs 0–1 only.** Its custom CUDA ops (VoxelNeXt, every pcdet NMS / voxel op) are built for sm_86. On GPUs 2–3 the NMS silently fails: each call prints "Error!" and the boxes come through unsuppressed. A pcdet driver picks a compute-8.6 GPU and fails on any "Error!" line (`scripts/run_det_v1_vxn.sh`). Not checked yet on Blackwell: the OpenBox mmdet env and GRT / torch.
15. **server5 is for CPU and Explore work only** (Po-Lin, 2026-11-12). The second workspace `berlin-berlin-2` (toolmen-server5, same NAS) has 4 TITAN RTX (sm_75, no native bf16): the Track A recipe trains about 10× slower than GPU 3 and fails in `pin_memory`. No formal GPU work (training or forwards for a table) runs there; every formal column trains and forwards on one GPU type here. CPU work for tables may run there (cache CFAR / RA / degradation, combine, scoring, bootstraps; Po-Lin 11/12). CPU jobs follow the same nice 19 / ≤ 8 threads / ≤ 8 GB limits; Explore GPU work there still books on the explore line. How to drive it: `docs/second-workspace.md`.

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
- **Eng flow:** implement in the worktree → run tests and `/code-review` → push and open the PR → stop and report → main checks the diff and test output, not just the report → main merges → main syncs Notion → archive the session.
- **Report format:** start with the PR link and its status, then what changed, the verification results, and what is not done. The first 400 characters must be enough for main to judge it.
- **One writer** per set of files at a time.
- **Shared data:** all lanes share the same data. Explore writes under its own `IQ1M_DATA` or run-name prefix and never overwrites formal results. Rules 7 and 9 apply to every lane.
- **Notion:** only main writes the Capstone home page, Experiments Log and Fall 26 Plan, so only verified results reach them. Research and Outreach may add their own child pages; Outreach may also add Action Items rows.
- **Budgeted packages:** a package with a stated budget from Po-Lin may use fresh-context `egm:*` review agents in place of the typed commands and continue without stopping; spending beyond budget and rule changes still need him; main merges.
- **Token use (2026-11-07):** a session ends its turn only when its deliverable is done, it is blocked, or Po-Lin must decide; never to report progress. Long jobs run in tmux and the session resumes when they finish. Research, Outreach and verification sessions run on Sonnet; bulk item work uses the Batches API. At most 2 sub-agents per session.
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
- Second workspace server5 (`berlin-berlin-2`, ssh from here): 4 × TITAN RTX 24 GB, 64 cores, 310 GB RAM; CPU and Explore only (rule 15).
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
- 2026-11-06: the Explore detection-semantics VoxelNeXt cache for central and ptbreeze (`data_s4/explore/detection-semantics/cache/det/voxelnext`) was produced on GPU 3 and is invalid (rule 14; "Error!" 42,556 times in `detsem_prep.log`, in no formal run log). det-v1 uses `cache/det/voxelnext_detv1` instead.
- Milestones: 10/12 Table 0 ✅ · 10/19 hardware go / no-go (demo-only stretch) + red-rover rig day that week · 10/26 augmented split + Cosmos go/no-go · 11/9 baselines · 11/20 progress oral + all real-world capture done · 11/23 Tables 1–3 + 5 · 12/7 final.
- Older entries: docs/status-history.md.
