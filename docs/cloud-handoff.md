# Cloud session handoff — MSCV Capstone Part II (Fall 2026)

Written 2026-09-30 on the GPU server ("toolmen") for a **new Claude Code cloud session**.
Snapshot of: Claude's persistent memory on the server, `CLAUDE.md`, `docs/plan.md`, the repo state and the
server state. Where this file and another file disagree, see §3 (which file wins).

`docs/handoff.md` is a different, older document (Spring → Fall handoff, historical).

---

## 0. Read this first: what you are and what you are not

You are running in an Anthropic-hosted cloud VM, not on the project's server.

| | Cloud session (you) | toolmen server |
|---|---|---|
| GPU | none | 4× RTX A6000, 48 GB each |
| CPU / RAM / disk | 4 vCPU / 16 GB / 30 GB | NAS `/home/nas`, ~33 TB free |
| Network | HTTP/HTTPS through a proxy; **no SSH**, cannot reach the server | normal |
| Files | a clone of the GitHub repo only | repo + data + envs + checkpoints |
| Paid by | promotional cloud credit (claim by 2026-10-07, expires 2026-11-04) | subscription usage |

**Your job: read code and plan. Do not change code.**
- Run in Plan mode. Read files, run read-only exploration, read public repos and papers.
- You cannot run any model, read any data, or verify anything that needs a GPU. Say so instead of guessing:
  mark every such statement `UNVERIFIED — check on the server`.
- Execution happens later in a separate Claude Code session on the server, which reads your plan.
- The only ways anything leaves your VM: Notion (connector), GitHub (branch / PR), the chat itself.

---

## 1. The person

- **Po-Lin Chen** (GitHub `berlin0308`), CMU MSCV, final semester. Capstone sponsor: Oshkosh (John, Monika).
  Advisor: Prof. Matthew (Matt), author group of GRT. GRT first author: **Tianshu** Huang (not "Tianchu").
- Time budget: **3–6 h/week**. Coding is delegated to Claude Code. Also taking 15-662 CG and 15-663 CP.
- **Language:** explain to him in **Chinese** (Traditional; English for technical terms, file names, Notion
  names). Everything written into the repo or Notion is **English**.
- **He only reads Notion.** A plan that exists only as a `.md` or only in chat counts as not delivered.
- Reports to him are short: what I found · what I changed · numbers · the one decision needed · next step.
- He turns his computer off. Anything long-running must be detached on the server (tmux + log file).

---

## 2. Claude's persistent memory on the server (verbatim)

The cloud VM does not have these files. They are copied here in full.

### 2.1 `long-jobs-detached` (type: feedback, 2026-09-23)

> Run any long job (downloads, GRT eval, training) detached on the server in a named tmux session (or setsid
> nohup), writing to a log file under the run's output dir, and make it resumable (rclone sync, checkpointed
> training). Don't rely on Claude Code's own background tasks for anything that must outlive the session.
>
> **Why:** Po-Lin (MSCV capstone, 3–6 h/week) said on 2026-09-23 he won't keep his computer on, so the Claude
> session may close mid-job.
>
> **How to apply:** when launching, tell him the tmux session name and log path; at the start of the next
> session, check `tmux ls` and the logs before doing anything else. Still respect the >1 GPU-hour / >100 GB
> confirmation rule in the repo's CLAUDE.md.

For you: you launch nothing. But every plan step that runs on the server must name a tmux session, a log path,
and how it resumes.

### 2.2 `plan-lives-in-notion` (type: feedback, 2026-09-28)

> Po-Lin only looks at Notion. When a plan `.md` mirrors a Notion page (e.g. `MSCV-Capstone/docs/plan.md` ↔
> Notion "Fall 26 Plan"), editing the file alone counts as not done: apply the same targeted edits to the
> Notion page in the same turn.
>
> Language: explain to him in Chinese (English for technical terms, filenames, Notion names); anything written
> into the repo or Notion stays in English.
>
> **Why:** He said "你要更新到notion上！我只看notion" after a plan update that only touched the local file, and
> asked for Chinese explanations with English documents.
>
> **How to apply:** For any plan/doc update, check for a Notion mirror link at the top of the file or in
> `CLAUDE.md`, then use `notion-update-page` with `update_content` search-and-replace (never
> `replace_content`). Report in Chinese.

### 2.3 Not available to you

- User-level skill `update-plan` (`~/.claude/skills/update-plan/` on the server): merges meeting notes / AI
  conversations into one master plan `.md`. It is not in the repo, so you do not have it. Follow §2.2 by hand.
- Server-side permission settings and earlier session transcripts.

---

## 3. Which file wins

1. `docs/plan.md` — **authoritative for scope and decisions.** Mirrors Notion "Fall 26 Plan". Changelog at the
   top; last entry 2026-09-30.
2. `docs/experiments.md` — authoritative for numbers and methods. Last entry 2026-09-30.
3. `CLAUDE.md` — authoritative for the **Rules**, environment, commands and "Known facts". Brought in line with
   `docs/plan.md` on 2026-09-30 (non-goals, layout, branch, status). If the two ever disagree on scope again,
   `docs/plan.md` wins.
4. `docs/implementation-plan.md` — written 2026-09-24 in Chinese, grilled. Useful for the Cosmos trial design
   (§9). Dates and scope partly superseded by `docs/plan.md`.
5. `docs/handoff.md` — historical.

---

## 4. Project in one screen

**GRT radar fusion for adverse driving**, on GRT's **I/Q-1M** dataset (raw TI AWR1843 radar + Ouster OS0-128
LiDAR + fisheye camera; no human labels; GT = clean single-frame LiDAR).

Two claims:
- **C+R is best**: camera + radar beats either alone when there is no LiDAR.
- **C+L+R is most robust**: best worst case when LiDAR fails.

Task: BEV occupancy. Metric: Chamfer distance in metres (GRT's definitions), all models cropped to the common
FOV (−55.9° … +56.3°) and ≤ 22.4 m.

Deliverables: Tables 0–5 + Figure B (`docs/plan.md`), progress oral 11/20, poster / video / website by 12/7.

Why it exists: Spring built synthetic data with Cosmos-Transfer2.5 and trained BEVFusion on nuScenes; synthetic
pretraining did not help on real val (66.8 vs 66.7) and radar was unused. Fall grounds the work in GRT.

### Key dates
| Date | What |
|---|---|
| 10/1 14:30 | Meeting with Tianshu, CIC 2313 |
| 10/7 | CP office hours with Yannis; also last day to claim the cloud credit |
| 10/12 | First biweekly meeting (Mondays 3:30 PM, every other week). Table 0 already done 9/24 |
| 10/19 | Hardware go / no-go (real-world capture is a demo-only stretch goal) |
| **10/26** | **Augmented split done + Cosmos go / no-go** |
| 11/9 | Baselines |
| 11/20 | Progress oral |
| 11/23 | Tables 1–3 + 5 |
| 11/30–12/7 | No new experiments |
| 12/7 | Final + poster |

---

## 5. Rules (from `CLAUDE.md`, do not break) and how they apply in the cloud

| # | Rule | In the cloud |
|---|---|---|
| 1 | **LiDAR oracle rule.** L and C+L+R are near-oracle on clean and night rows → reference only. Claims only in rows where LiDAR is degraded: rain / snow / smoke / mud (sector occlusion) / full dropout. | Applies to anything you write. |
| 2 | **Split by sequence (trace), never by frame.** GRT's trace splits: `GRT/nrdk/grt/config/traces/*.yaml`. | Applies. |
| 3 | **Metric definitions come from GRT's code** (`GRT/nrdk/src/nrdk/metrics/pointcloud.py`, `objectives/occupancy.py`). nrdk Chamfer is in grid units; convert to metres explicitly. | Applies. |
| 4 | **Honest degradation.** Parameters + sources in `docs/experiments.md` and `configs/degradation.yaml`; every number is `[source]` or `ASSUMED`. Augmented-night R = clean by construction; label it. | Applies. Any Cosmos-generated condition needs the same honesty: what was prompted, what is not physically controlled. |
| 5 | **CP boundary (academic integrity).** Do NOT write code for Po-Lin's 15-663 CP project (`cp-radar-imaging/`, classical radar FFT → 3D imaging) unless he confirms the CP AI-tool policy allows it. Never copy GRT / red-rover / TI SDK code into the CP repo. | Applies. Do not plan CP code either. |
| 6 | **Notion safety.** Add rows, tick checkboxes, targeted edits: OK. Deleting pages / databases or rewriting whole pages: ask first. | Applies. Use `update_content` search-and-replace, never `replace_content`. |
| 7 | **Compute / storage.** Before anything > ~1 GPU-hour or > ~100 GB download: state the estimate and wait for OK. | You run nothing. Every plan step must carry a GPU-hour and disk estimate so the server session can ask. |
| 8 | **Commit / push only when Po-Lin asks.** | Applies. Default output is Notion, not a branch. |
| 9 | **Long jobs run detached.** | See §2.1. |

Also: the server is **shared**. Never oversubscribe it (`--jobs N` workers are thread-capped and low
priority). Do not edit the `GRT/nrdk` submodule and do not add a second copy of it. Leave the Spring folders
untouched.

---

## 6. Repo

`git@github.com:berlin0308/MSCV-Capstone.git`

### Branches (all pushed; GitHub matches the server as of 2026-09-30)
| Branch | Head | What |
|---|---|---|
| **`degradation-sweep`** | `ac407d9` + this handoff commit | **Current work. Start here.** |
| `research/occ-to-det` | `4391afc` | Occupancy → detection spike (Table 5); merged into the line above |
| `fall26` | `7f91db9` | Fall work up to the camera baseline (9/27) |
| `master` | differs between server (`2a074cd`) and GitHub (`fd9b362`) | Spring. Do not touch. |

### Layout (Fall code)
```
CLAUDE.md
iq1m_paths.py        data root + frame stride from env: IQ1M_DATA, IQ1M_STRIDE
docs/                plan.md, experiments.md, implementation-plan.md, calibration.md, handoff.md, meetings/
configs/             degradation.yaml, fov.yaml, det_teacher.yaml, calibration/, fusion/
augment/             camera_physics.py, lidar_weather.py, lidar_corrupt.py, radar_degrade.py, preview.py
bev/                 camera_depth.py, camera_geometry.py, camera_to_bev.py, grt_to_bev.py, radar_degraded.py,
                     lidar_to_bev.py, export_lidar_bev.py, lidar_ground_height.py, cfar_to_bev.py
calib/               self_calibrate.py            camera↔LiDAR extrinsics by edge alignment
camnet/              data, extract_frames, model, train, predict     trained camera → polar BEV
fusion/              dataset.py, model.py (U-Net + GatedFusion), train.py
detect/              iq1m_lidar, run_lidar_detector, vis_lidar_detector, occ_to_boxes     Table 5
eval/                chamfer_eval, sweep_eval, make_tables, figures, weights_figure, video, run_grt_eval.sh,
                     replay_page/
scripts/             job_queue.py, sweep_jobs.py, make_subset_root.py, mark_done.sh, download_*.sh, run_c_fifth.sh,
                     setup_pcdet_env.sh
GRT/nrdk/            submodule https://github.com/RadarML/nrdk.git, pinned @682b4fb. Read-only.
```
`augment/camera_cosmos.py` is named in the approved file structure but **does not exist yet**.

### Spring code, leave untouched
`Cosmos-Drive-Dreams/`, `OpenPCDet/`, `GRT/{models,scripts,tools,experiments}`, `visualize/`, `carla-examples/`.
Reading them is fine and, for Cosmos, necessary.

### Submodule in the cloud
Your clone may not have `GRT/nrdk` checked out. It is a public repo:
`git submodule update --init GRT/nrdk` (must end up at `682b4fb`; do not bump it).

---

## 7. State on the server, 2026-09-30 08:46

### Running
- tmux `sweep`: `scripts/job_queue.py run --root /home/nas/Personal/Andy/data_s4 --gpus 1 2 3`.
  **255 jobs: 9 done, 6 running, 0 failed.** Status `data_s4/queue/STATUS.md`, logs `data_s4/logs/jobs/<id>.log`.
  Approved 9/30: GPUs 1–3 for the day, ≈ 50 GPU-h in total.
- GPUs 1–3: ~18 GB each in use by the sweep (Depth Pro). **GPU 0 is free** (slot for a Cosmos trial).

### Done since `CLAUDE.md` was last updated (details: `docs/experiments.md`, entry 2026-09-30)
- **Degradation sweep.** Conditions night / rain / snow / smoke / mud × 4 severity levels
  (S1 mild … S4 extreme). Fusion heads train on S2–S3 only; S1 and S4 are unseen. All parameters and sources
  in `configs/degradation.yaml`.
- **Camera degradation today is physics-based** (`augment/camera_physics.py`), applied to the undistorted
  pinhole image before the camera model. Night = exposure × 1/8 … 1/512 + shot / read noise; smoke / rain /
  snow = Koschmieder-type veil using the clean frame's depth, plus streaks / flakes / lens drops; mud = lens
  coverage. Rendering parameters are `ASSUMED`. Real night light sources are not simulated.
- **Self-calibrated camera↔LiDAR extrinsics** (`configs/calibration/camera_lidar.yaml`): yaw 0.0°, pitch 1.0°,
  roll 0.2°, t = (0.10, 0.0, −0.08) m. Accuracy about 1° / 3 cm. Camera time offset < 33 ms.
- **Two camera models**, recorded side by side: zero-shot C = Depth Pro (true focal) + ground-plane scale +
  extrinsics; trained C = `camnet/` (ResNet-34 FPN → polar BEV, 20 M params, LiDAR-supervised, GRT's train
  traces, clean images only).
- **Two fusion heads**: BEV U-Net and gated head (expert per sensor, per-cell weights that sum to 1).
  Modality dropout in training: LiDAR 0.5, camera 0.3, radar 0.15.
- Sweep data root is `data_s4/`: every 4th GT frame (5 Hz). Test = `outdoor/fifth` (10,907 frames); fusion
  training = the other 6 held-out traces.

### Numbers you may need (`outdoor/fifth`, ±56°, mean / median Chamfer in metres)
| Model | Value |
|---|---|
| R_GRT (occ2d), clean | 0.999 / 0.535 |
| R_CFAR (xwr CFAR-CASO) | 1.217 / 0.928 |
| C zero-shot (Depth Pro + ground plane, H = 1.00 m), clean | 1.777 / 1.534 |
| Pilot L+R fusion, LiDAR sector 60° | 0.698 (L 1.848, R 1.145) |

Sweep tables are not out yet: `data_s4/results/sweep/tables_<run>.md` once the queue finishes.

---

## 8. What you cannot see, and the facts that replace it

Everything below is outside the repo (gitignored or outside the repo directory).

| On the server | Size | What |
|---|---|---|
| `/home/nas/Personal/Andy/data/` (main checkout's symlink `data`) | 2.8 TB | `iq1m/` (160 traces, all of I/Q-1M, no LiDAR NIR), `iq1m-checkpoints/`, `cache/`, `results/`, `figures/`, `logs/`, `hf/`, `checkpoints/openpcdet` |
| `/home/nas/Personal/Andy/data_s4/` | 45 GB | Stride-4 subset root for the sweep + `queue/` |
| `/home/nas/Personal/Andy/envs/` | 23 GB | `grt`, `depth`, `cfar`, `pcdet` (uv venvs, outside the repo) |
| `/home/nas/Personal/Andy/third_party/OpenPCDet` | 360 MB | Clean clone @233f849 for the detection teacher |

**No Cosmos checkpoint is on the server.** `Cosmos-Drive-Dreams/cosmos-transfer1/checkpoints/` holds only a
README; `data/hf/` and `data/checkpoints/` contain no Cosmos weights. There is no Cosmos env in `envs/`.

### Server environment
- 4× RTX A6000 48 GB, driver CUDA 13.2. System Python 3.12.3. `uv` at `/usr/local/bin/uv`. `rclone` is not installed.
- GRT env: torch 2.9.1+cu128. Always use the env's python (`/home/nas/Personal/Andy/envs/grt/bin/python`). `iq1m_paths.py` raises at import when the data root is missing, so code that imports it does not run in a session with no data.
- `HF_HOME=data/hf` for Hugging Face downloads.

### Camera data (what a Cosmos trial would consume)
| Property | Value |
|---|---|
| File | `data/iq1m/<split>/<trace>/_camera/video.avi` (`camera/` holds metadata only) |
| Format | MJPG, **1920 × 1080**, RGB, ~30 fps |
| Lens | **Fisheye.** Intrinsics `configs/calibration/iq1m_camera.json`: fx 987.7, fy 985.3, cx 956.1, cy 534.5, k = [0.00605, 0.00806, −0.00187, −0.02294]. HFOV 112.2° |
| Size | `outdoor/fifth`: 25.4 GB video, 65,580 camera frames, ~36 min |
| Timestamps | `_camera/ts` (float64 seconds). Timing has known issues (Tianshu) |
| Mount | Handheld, camera ≈ 1.00 m above ground; bike ≈ 1.12 m. Low viewpoint, walking speed |
| Test traces | outdoor: `fifth`, `shadyside.central`, `shadyside.west`; bike: `ptbreeze.{out,back}`, `edgewood.{out,back}` |

Other grids: BEV cache = packed bool `[N, 1024 az, 256 rng]`, azimuth −90…90, index 0 = left, range bin
0.0874 m (outdoor). GT frames at 20 Hz; radar frame count of `fifth` = 43,628.

---

## 9. Task brief: Cosmos-Transfer for camera augmentation

This is the open work item the cloud credit is meant for. **Planning only.**

### Where it sits in the plan
- `docs/plan.md` Approach A, Camera: "reuse Spring's Cosmos pipeline first (depth / edge conditions → night /
  rain / snow). If I/Q-1M's camera resolution or timing makes Cosmos work poorly, fall back to physics-based 2D
  augmentation."
- The fallback is **already built and running** (`augment/camera_physics.py`). Cosmos is now the optional
  upgrade, not the critical path.
- Assumption A7 (unverified): Spring's Cosmos pipeline can be ported to I/Q-1M camera data.
- Risk: "Cosmos port fails or is too slow. If there's no usable augmented camera data by the 10/26 checkpoint,
  switch straight to the physics-based fallback."
- Non-goal: no expanding the SDG line (no new long-tail scenarios, no VLM filtering). Only reuse Spring's
  pipeline for camera augmentation.

### Trial design already agreed (`docs/implementation-plan.md`, 2026-09-24)
- Timeboxed, ≤ 1 week, **one I/Q-1M clip**, night and rain.
- Entry point: `Cosmos-Drive-Dreams/scripts/run_env_inference_from_manifest.py` (depth + edge ControlNet, takes
  an arbitrary mp4 through `manifest.json`; schema in `Cosmos-Drive-Dreams/docs/DATASET_SCHEMA.md`).
  **Untested on I/Q-1M.**
- Go / no-go on three things: (1) VRAM and speed, (2) image quality on fisheye frames, (3) **whether scene
  geometry is changed**. If Cosmos moves or invents geometry, the output cannot be paired with the clean LiDAR
  GT → immediate no-go.

### What exists in the repo
| Path | What |
|---|---|
| `Cosmos-Drive-Dreams/cosmos-transfer1/` | Vendored Cosmos-Transfer1 (7B). `README.md`, `INSTALL.md`, `examples/inference_cosmos_transfer1_7b*.md`, `checkpoints/README.md` |
| `Cosmos-Drive-Dreams/scripts/run_env_inference_from_manifest.py` | Transfer1 inference from a manifest (imports `cosmos_transfer1`, `BASE_7B_CHECKPOINT_PATH`) |
| `Cosmos-Drive-Dreams/scripts/run_pipeline_transfer1.sh`, `run_pipeline_transfer25.sh`, `generate_transfer25_specs.py` | Spring pipelines. The 2.5 script expects a checkout at `../cosmos-transfer2.5`, which is **not in the repo** |
| `Cosmos-Drive-Dreams/modal_app.py`, `modal_lidargen.py` | Spring ran **Cosmos-Transfer2.5 on Modal**: 1× A100-80GB for single view, 8× A100-80GB for multiview |
| `Cosmos-Drive-Dreams/environment.yaml`, `install_requirements.sh`, `requirements.txt` | Spring env definitions |
| `OpenPCDet/docs/COSMOS_SYNTHETIC_RGB_PIPELINE.md`, `COSMOS_BEV_ALIGN_TRAIN.md` | Spring notes on using Cosmos output for training |

### Questions the plan has to answer
1. **Which model.** Transfer1-7B (vendored, entry script exists) or Transfer2.5 (what Spring's results used,
   ran on 80 GB cards, not vendored). Decide from the official requirements, not from memory.
2. **Does it fit on one A6000 (48 GB)?** Spring used A100-80GB. Read the vendored README / INSTALL and the
   upstream repo for stated VRAM, offloading options and expected seconds per clip. `UNVERIFIED` until run.
3. **Resolution and clip length.** Native model resolution and frame count vs 1920 × 1080 at 30 fps. How a
   36-minute trace would be chunked, and whether chunk seams are consistent.
4. **Fisheye.** Generate on the undistorted pinhole image (the camera models consume that, via
   `bev/camera_geometry.py`) or on the raw fisheye frame? What FOV survives undistortion.
5. **Control inputs.** Depth: reuse the Depth Pro cache (`data/cache/camera_depth/depth_pro/`, ground-plane
   scaled) instead of recomputing. Edge: Canny on the clean frame. Format and normalisation each ControlNet
   expects.
6. **Geometry preservation test.** A concrete, numeric check that runs on the server: e.g. Depth Pro on the
   generated frame vs the clean frame, edge overlap with the LiDAR depth steps (the score in
   `calib/self_calibrate.py`), and C Chamfer on clean-prompted output vs the real clean frame.
7. **Severity levels.** The benchmark has 4 levels per condition with physical parameters. Cosmos is prompt
   driven. How, or whether, a prompt maps to S1–S4, and how that is labelled honestly (Rule 4).
8. **Cost.** GPU-hours for the one-clip trial and for the full test set (7 traces, or stride-4 `fifth` =
   10,907 frames). Disk for checkpoints. Both need Po-Lin's OK before running (Rule 7).
9. **Where it plugs in.** A new `augment/camera_cosmos.py` producing the same cache variant layout as
   `augment/camera_physics.py`, queued through `scripts/sweep_jobs.py`, so the rest of the sweep is unchanged.
10. **Licence and access.** Hugging Face gating for the checkpoints; the server has no token configured for
    Cosmos as far as is known (`Cosmos-Drive-Dreams/scripts/check_hf_cosmos_access.py` exists).

### What a good plan looks like
- A go / no-go recommendation Po-Lin can decide on in one read, with the evidence still needed listed.
- Server steps in order, each with: command, env, GPU index (GPU 0), tmux session name, log path, GPU-hour and
  disk estimate, how it resumes, and what output proves it worked.
- Every claim about VRAM, speed or quality tagged `UNVERIFIED` unless quoted from a source, with the source.
- If anything the server session needs to collect would sharpen the plan (e.g. `ffprobe` of a clip, a few
  frames), list it as "inputs wanted from the server" instead of assuming.

---

## 10. Notion

Connected through the Notion connector. Rule 6 applies.

| Page / database | Link or id | Use |
|---|---|---|
| Fall 26 Plan | https://app.notion.com/p/3e3503add8a68161a1a3cf75478cef08 | Mirror of `docs/plan.md` |
| Capstone page (Milestones checkboxes) | https://app.notion.com/p/adb503add8a682ce940d8180d1563f00 | Tick milestones |
| Experiments Log | `collection://1b06d95e-136d-4643-b003-89861ec565b9` | Columns: Experiment, Date, Table, Condition, Modality, BEV Chamfer (m), Commit, Takeaway |
| Real-world Captures | `collection://5b07abb3-a30a-4256-b4b7-ad64b7b9563a` | |
| Meeting pages | "9/28 Kick-off", "10/12 Meeting" | Sources in `docs/meetings/` |

Known schema gap: the Experiments Log has no "sector occlusion" option; sector rows use Condition = "beam
dropout". Ask before changing the schema.

Replay Artifact (comparison video page): https://claude.ai/artifact/16t4iSWxewRTMJZsr9KJoS, source
`eval/replay_page/`.

---

## 11. How to hand your work back

1. **Write the plan to Notion**, in English, as a new page under the Capstone page (or a clearly marked new
   section). Do not rewrite existing pages. Put the date and "written by a cloud session, not yet executed"
   at the top.
2. **Tell Po-Lin in Chinese**, short: what you found · the recommendation · the one decision needed · the
   Notion link.
3. **Do not commit or push** unless he asks. If he does ask for a `.md` mirror, put it in `docs/`, push a new
   branch off `degradation-sweep`, and never push to `degradation-sweep`, `fall26` or `master` directly.
4. If a decision changes scope, it also needs a changelog line in `docs/plan.md` and the matching targeted edit
   in Notion "Fall 26 Plan". Flag it; the server session can apply the `.md` side.
5. The server session picks the plan up from Notion and executes it there.

---

## 12. People and open items worth knowing

- **Matt:** wants first-order, literature-based degradation; "don't get lost in full light-transport or radar
  simulation". Agreed to the occupancy scope. Asked for an occupancy → 3D detection readout (now Table 5).
- **Oshkosh:** vehicles work in smoke / dust / rain, up to ARFF zero-visibility. Want to *see* adaptive sensor
  weights. Capstone fusion IP belongs to Oshkosh.
- **Tianshu:** I/Q-1M has no camera / LiDAR calibration and has timing issues; bike traces share the handheld
  extrinsics; red-rover URDF radar offset is 60 / 110 mm; the rig can be borrowed after minor maintenance.
- Open in `docs/plan.md`: BEV vs 3D voxel occupancy (proposal: BEV for Tables 1–3, 3D `base` for Table 5);
  Chamfer definition sign-off (pinned nrdk); CFAR defaults as a fair baseline; public sanity-check dataset
  (K-Radar or Coloradar); CP sharing approval.
- Poster caveats already agreed: rain / snow rows are labelled simulated; augmented-night R equals clean by
  construction; the sensor-weight plot is partly circular (radar degrades least by assumption), with the mud
  rows as the counter-example.
