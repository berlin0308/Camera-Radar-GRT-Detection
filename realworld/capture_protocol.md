# Rig-day capture protocol (red-rover, week of 10/19)

Written 2026-10-07 (P0.8 of `docs/paper-implementation-plan.md`); **updated 2026-10-08: no fog segment** (Po-Lin, preliminary, `docs/plan.md` changelog 10/08: no fogger, contrast charts or PM2.5 logger; the LiDAR / camera extinction estimators stay simulation-only). **Status:** infrastructure. The plan (`docs/plan.md`) still has hardware as a demo-only stretch, gated 10/19. The radome / sector / lens rows below are a **proposed short addition** that needs Matt's OK on 10/12 and a changelog line before it counts (plan section 8, P1.8). Wetting or smearing the radome of a borrowed rig needs Tianshu's OK.

## Shopping list (≈ 20–30 USD, Po-Lin)

| item | why | note |
|---|---|---|
| corner reflector or flat metal plate (≈ 20 × 20 cm) | radar echo margin, steady target at a known range | on a stand at 6 m, facing the radar |
| tape measure, gaffer tape, tripod | distances, sensor heights, taped LiDAR sector | |
| spray bottle (water), a little mud, a wet cloth | radome contamination | only with Tianshu's OK |

## Scene (static, tripod)
- Rig on the tripod, handheld config unchanged (same radar chirp as I/Q-1M outdoor; `realworld/ingest.py` refuses anything else).
- 2 people standing still, a parked car, cones at **3 / 6 / 10 m**, reflector at **6 m**.
- Tape-measure and write down: LiDAR height, camera height, radar height above ground; the cone / reflector distances and bearings.
- Camera: lock exposure if the driver allows it, else log it (whether the rig camera auto-exposes is UNVERIFIED; auto-exposure changes the brightness term of the camera availability).

## Passes (one recording = one capture folder; names fixed in advance)

| # | pass | length | capture name | needed for |
|---|---|---|---|---|
| 1 | clean | 2 min | `rigday1_clean_a` | static GT (LiDAR majority), reflector baseline |
| 2–4 | radome: water spray / mud smear / wet cloth over the radar, reflector in view | 2 min each | `rigday1_radome_wet`, `_mud`, `_cloth` | measured dB loss vs the assumed 6–60 dB two-way; GRT's silent failure |
| 5 | LiDAR window taped over a 60° sector | 2 min | `rigday1_lsector60` | real partial LiDAR failure row |
| 6 | camera lens covered | 1 min | `rigday1_lenscover` | real dead-camera row |
| 7 | clean again (radome dried / cleaned) | 1 min | `rigday1_clean_b` | drift check: reflector margin and LiDAR map vs pass 1 |
| 8 | handheld walk, day (same route as the November night run if possible) | 5 min | `rigday1_route_day` | pipeline + sync check on a moving rig |

Minimum if time or permission runs out: 1, 5, 6, 8; 2–4 only with Tianshu's OK.

Per pass, write in the Notion **Real-world Captures** table: name, start time, what changed, notes. Proposed extra columns (schema change, ask Po-Lin first): GRT confidence = mean prob and share of cells with prob > 0.5 over the pass.

## After the capture (server)
1. Copy each pass to `/home/nas/Personal/Berlin/data/iq1m/realworld/<capture name>` (roverd layout: `radar/`, `lidar/`, `camera/` or `_camera/`, `config.yaml`).
2. Add the measured LiDAR height as `realworld:` in `configs/calibration/camera_height.yaml` (only the zero-shot camera uses it).
3. Per pass: `python realworld/ingest.py --name <capture name> --intrinsics <rig camera json>` (checks, then the exports; GPU ≈ 0.05 GPU-h per 2 min pass). Queue it as one job per pass (`scripts/job_queue.py add ... --kind gpu`).
4. Static passes: `python realworld/score_static.py --clean rigday1_clean_a --traces rigday1_clean_b rigday1_radome_wet rigday1_radome_mud rigday1_radome_cloth rigday1_lsector60 rigday1_lenscover`. This writes `results/sweep/static_rigday1_clean_a.md` and per-frame `metrics.npz`, and makes the clean pass the GT of each static pass.
5. Fusion, prediction only: list the passes under `rigday1:` in `configs/fusion/folds_realworld.yaml`, then follow the commands at its top (checkpoint and thresholds of fold `fifth`, never re-picked on a capture).
6. Numbers to read off (criteria from `docs/paper-review.md` 4.4 item 6, the fog ones dropped 10/08):
   - radar reflector margin between passes 1 and 7 (baseline fluctuation);
   - radome loss (reflector margin drop, dB) vs the assumed 6–60 dB two-way, within a factor of 2;
   - GRT's Chamfer vs the static GT and its own confidence per pass (silent failure = worse than an empty map, 5.59 m, without a drop in confidence);
   - taped sector / covered lens: C+L+R and C+R vs the static GT, and the trust maps in the blocked sector / with the dark camera.
7. Results go to `docs/experiments.md` and the Notion Experiments Log, labelled **real**.
