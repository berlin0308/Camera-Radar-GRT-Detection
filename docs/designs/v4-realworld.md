# Protocol v4 on real night: pre-registration for the red-rover captures

Status: **pre-registration, written before any score.** Main reviews it as a PR; nothing is scored before it is merged. Constants: `configs/realworld_v4.yaml` (its sha256 goes into every logit shard and the report). Checks and calibration: `docs/realworld-v4-checks.md`.

## 0. State of knowledge when this was written
Seen: the raw captures' metadata, timestamps, IMU, LiDAR covariates, camera brightness, one contact-sheet thumbnail per 10 s window, LiDAR-on-camera overlays, radar range-azimuth maps (no learning) against LiDAR, the KISS-ICP pose validation on fifth, and every Track A / Amendment A number already in `docs/v4-trackA-results.md`. **Not seen:** any GT cache, GRT map, CFAR detection, camera image of the cylinder cache, model output or score on a capture. The window labels and every rule below were fixed from the covariates and thumbnails alone.

## 1. Question
Every degradation in Track A is simulated. The rain result rests on an ASSUMED radome film, so real night is the only real degraded data we have. Matt wants real night results. Main question: **does Po-Lin's real night capture reproduce the simulated night pattern of Track A?** In simulation (fold fifth, `docs/v4-trackA-results.md`), as the night level rises the camera-only model degrades a lot, R-GRT is unchanged (night radar = clean by construction), and C+R-GRT degrades less than C+R-CFAR:

| fifth, Chamfer (m) | C | R-GRT | C+R-CFAR | C+R-GRT | C - R-GRT | C+R-GRT - C+R-CFAR |
|---|---:|---:|---:|---:|---:|---:|
| clean | 0.694 | 0.514 | 0.418 | 0.418 | +0.180 | 0.000 |
| night S3 | 1.537 | 0.514 | 0.786 | 0.586 | +1.023 | -0.200 |
| night S4 | 2.080 | 0.514 | 1.101 | 0.726 | +1.566 | -0.375 |

Secondary: the day domain gap (day captures against Table 1's fifth clean row), the dusk capture, and whether C+R follows the failing camera (Amendment A's phi).

## 2. Captures and condition labels
Five captures, all on the CMU campus, all from the I/Q-1M rig (same Ouster serial) with I/Q-1M's radar config. **Day and night are not the same route** (Po-Lin, 2026-11-11): there is no same-route pair, so night is compared with the day captures as conditions, never frame to frame or place to place. Condition from the solar elevation at Pittsburgh (`realworld/segments.py`): **day** above +6 deg, **night** below -6 deg (end of civil twilight), **dusk** in between; checked on camera brightness (mean grey level of the central crop, primary windows). Simulated night for comparison: mean grey level of the v4 test images of fifth is 99.1 clean, 98.4 / 97.9 / 51.6 / 27.2 at S1-S4 (central and ptbreeze alike).

| capture | local start | length | sun elevation | condition | grey level (primary) | windows: all / indoor / tilted / static / **primary** |
|---|---|---:|---|---|---:|---|
| 2026-10-29.15-49-40 | 15:49 EDT | 1,232 s | +23.6 ... +20.8 | day | 117 | 124 / 23 / 39 / 40 / **38** |
| 2026-10-29.16-12-38 | 16:12 EDT | 593 s | +20.4 ... +19.0 | day | 84 | 60 / 0 / 34 / 15 / **19** |
| 2026-10-29.16-27-55 | 16:28 EDT | 256 s | +18.1 ... +17.5 | day | 67 | 26 / 0 / 18 / 4 / **7** |
| 2026-11-03.17-11-37 | 17:11 EST | 407 s | -0.4 ... -1.6 | dusk | 63 | 41 / 21 / 13 / 0 / **12** |
| 2026-11-05.19-11-08 | 19:11 EST | 1,292 s | -23.0 ... -27.1 | night | 15 | 130 / 38 / 62 / 18 / **47** |

The real night is darker on average than simulated S4 (grey level 15 against day ~90, a ratio of ~0.17, S4 0.27), but lit by street lamps and headlights in places; the camera's auto-exposure is not logged.

**Windows** (10 s of radar time from the capture's first radar frame, the bootstrap block length). A window is excluded when it is:
- **indoor**: by visual audit of the contact sheet (`indoor_windows`; Po-Lin to confirm). No LiDAR cue tried separated hallways from tree canopy (`docs/realworld-v4-checks.md` section 2), so the audit is the rule;
- **tilted**: window-mean IMU pitch outside -5.0 ... 8.0 deg or roll outside -6.9 ... 6.8 deg (I/Q-1M's p0.5-p99.5 on fifth and central, widened by 3 deg). Reason: the GT is a fixed z band in the LiDAR frame, and every model was trained on I/Q-1M's attitudes;
- **static**: median KISS-ICP speed below 0.2 m/s (the rig set down on a desk or bench).

Everything else is **primary**: day 64 windows (640 s, ~800 test rows), dusk 12 (120 s), night 47 (470 s, ~590 test rows). Windows overlap the labels (a window can be indoor and static). Labels are in `data/results/realworld_v4/segments/captures/<capture>.json` (sha256 written into the report), contact sheets beside them. **Sensitivity set**: every window that is not indoor (tilted and static kept). The verdict is read on the primary set; the sensitivity set is reported beside it and a disagreement is reported as "attitude-sensitive".

## 3. What is scored
**Checkpoints:** fold `fifth`, seed 0 (`data_s4/scoreboard_v4/runs/<column>_fifth_s0/final.pt`, its sha256 written into every shard). Fold fifth's models never trained on the fifth location, which is the CMU campus, where all captures were recorded. **Thresholds:** each column's `cd_min` of fold fifth seed 0 in the formal `data_s4/scoreboard_v4/opoints.json` (clean I/Q-1M validation frames), never re-picked on a capture: C -3.5, C+R-CFAR -3.5, C+R-GRT -3.5, MetaBEV -3.5, R-GRT -4.0 (logit; R-GRT on its probability levels).

| column | role | trained by (code root for the forward) |
|---|---|---|
| C (Simple-BEV, camera only) | main | Track A |
| R-GRT (GRT occ2d probability, thresholded; no network) | main | none |
| C+R-CFAR (radar meta path, 5 sweeps) | main | Track A |
| C+R-GRT (GRT map, 1 frame) | main | Track A |
| C+R-GRT MetaBEV (switched-modality training) | secondary | Track A |
| C+R-RA, C+R-CFAR 1 sweep | secondary (Amendment A controls) | master; scored only if their fifth run is trained and has an operating point when scoring starts, else "not run" |
| C+R-GRT and R-GRT, CP calibration | secondary (section 3b) | as their main column; one extra shard each (radar variant `cpcal`) |
| C+R-GRT and R-GRT, 10/29 yaw-matched | sensitivity (section 7) | as their main column; one extra shard on each 10/29 capture (radar variant `yawfix`) |

**Calibration (primary): the one the v4 models were trained with, unchanged** (Po-Lin: deliberately not recalibrating): the official fisheye intrinsics, Simple-BEV's camera extrinsics ASSUMED identity, LiDAR frame = radar frame; nothing is fitted on the captures.

**3b. CP calibration: independent check, and one secondary column.** Po-Lin's CP project calibrated this rig (github.com/berlin0308/radar-camera-3d, `calib/extrinsics_joint.json`: 11/03 board shots, "OS-0-128, from 2026-10-29 on"). Tolerances were fixed in `configs/realworld_v4.yaml` and committed (`0445ab6`) before that file was read: camera-LiDAR 1.0 deg / 0.03 m, radar-LiDAR 2.0 deg / 0.087 m (one range bin). Differences found, in our LiDAR frame: camera-LiDAR **1.22 deg** (roll 1.20, pitch 0.19, yaw 0.12) and **0.142 m** (CP puts the camera 2.8 cm behind the LiDAR; our self-calibration 10 cm in front, a translation edge alignment pins down poorly); radar-LiDAR **2.75 deg** of yaw (boresight to the left), radar origin **0.133 m** ahead, and a radar range offset of 0.183 m. All four exceed the tolerance, so, as fixed before reading, a secondary column is added and labelled: **C+R-GRT (CP calibration)** and **R-GRT (CP calibration)**: GRT's map resampled from the CP radar frame into the LiDAR frame (`realworld/cp_calib.py`; range - 0.183 m, yaw 2.75 deg, origin (0.133, -0.012) m), camera input unchanged. The camera part of the CP calibration cannot be given to Simple-BEV without changing the hashed model code, so it is reported only. Caveat for reading it: GRT was trained to output occupancy in the LiDAR frame of I/Q-1M, so any fixed radar-LiDAR offset of that rig is already inside GRT; an absolute calibration applied on top double-counts it if the mount did not change. Only a *change* between I/Q-1M and the captures would need correcting, which the relative RA-vs-LiDAR check measures (`docs/realworld-v4-checks.md` section 3). The secondary columns change no verdict.

**Inputs**: exactly the Protocol v4 paths (camnet's 240 x 448 cylinder; GRT's probability map; CFAR detections with meta of the row's radar frame and the 4 before it; the frozen RA chain), on the capture's own sensors with no synthetic degradation (shard key `clean`). One change, disclosed: the 5-sweep CFAR compensation uses KISS-ICP LiDAR odometry (`realworld/kiss_pose.py`) instead of I/Q-1M's SLAM pose, validated on fifth (`docs/realworld-v4-checks.md` section 4). Secondary rows for the C+R columns: camera absent, radar absent (as Track A's sensor-failure table).

**GT and frames**: clean single-frame LiDAR of the capture, exported as the development traces (`bev/export_lidar_bev.py`, `IQ1M_STRIDE=4`, GRT's z band and elevation crop); test rows = every 4th GT row (1.25 Hz), as on the development traces; only rows in primary (or sensitivity) windows enter the statistics.

**Metric**: `scoreboard.metrics` (pinned nrdk Chamfer in metres, F@0.5), FOV -55.9 ... +56.3 deg, <= 22.4 m: the same code and records layout as Track A (`scoreboard.offline.record_task`).

**Statistics**: per condition, mean over frames; 95 % CIs from the 10 s block bootstrap of `scripts/protocol_v3_report.py` (2,000 resamples, seed 0). Day pools the three day captures (blocks per capture). Paired statistics (two columns on the same frames) resample blocks jointly; a night - day contrast resamples the two conditions independently and takes the difference of the resampled values.

## 4. Statistics read
- **A. Camera loses ground at night (difference in differences):** [C - R-GRT]_night - [C - R-GRT]_day. R-GRT on the same frames is the scene control: the radar does not see light, so it absorbs most of the difference between the day and night scenes. Simulated: +0.84 (S3), +1.39 (S4).
- **B. GRT better than CFAR as the fusion input at night:** [C+R-GRT - C+R-CFAR]_night, paired. Simulated: -0.20 (S3), -0.38 (S4).
- **C. ... and by more than in the day:** B_night - [C+R-GRT - C+R-CFAR]_day. Simulated: -0.20 / -0.38 (clean 0.000).

## 5. Verdict rules (fixed now)
- **reproduce**: the CI of A is above 0, the CI of B is below 0 and the CI of C is below 0.
- **not reproduce**: any of A, B, C has its CI entirely on the opposite side (A below 0, B or C above 0).
- **unresolved**: anything else. "CI includes 0" is never read as "equal".
The verdict is about this one night capture; it is not a claim about night in general. No pass bar is set for anything in section 6.

## 6. Reported without a bar
- **Radar holds**: R-GRT night vs day (independent contrast) with the mean GT cell count of each condition beside it. Different scenes, so this mixes scene and light; descriptive.
- **C+R follows the failing camera**: Amendment A's phi (`sbev/controls.py`: gap 0.2 m, phi = 0 follows the better single sensor, 1 the worse) for C+R-GRT and C+R-CFAR per condition, with the share of frames above both; the C2 row-mean gap mean(C+R) - min(mean C, mean R-GRT) per condition.
- **Day domain gap**: each column's day-capture mean minus Table 1's fifth clean row (0.694 / 0.514 / 0.418 / 0.418 m for C / R-GRT / C+R-CFAR / C+R-GRT); whether the column order on the day captures matches fifth's. The CI is the capture side's only.
- Dusk (one capture, 120 s primary: too short for a contrast; means and CIs only), MetaBEV, C+R-RA, CFAR 1 sweep, the camera-absent / radar-absent rows, the sensitivity set.

## 7. Threats and disclosures
- One night and one dusk capture; day and night are different routes (Po-Lin), so different scenes (statistic A's R-GRT control only partly removes this).
- Rig held differently from I/Q-1M: LiDAR 1.05-1.36 m above ground against 1.09 on the development test traces; attitude outside I/Q-1M's range in 166 of 381 windows, and standing still in 77 (I/Q-1M fifth: 3 % of windows static, median 1.4 m/s); both excluded from primary.
- Pose for the CFAR sweeps from KISS-ICP, not I/Q-1M's SLAM (validated on fifth).
- Camera intrinsics not measured on this camera; camera-LiDAR extrinsics confirmed to ~1 deg in yaw and visually in pitch (`docs/realworld-v4-checks.md` section 3).
- **Radar mount on 10/29**: the relative RA-vs-LiDAR check puts the dusk and night captures at I/Q-1M's radar-LiDAR azimuth and the three 10/29 day captures ~3.5 deg off. The day captures are the reference of statistics A and C, so a radar handicap on the day side would inflate A (towards "reproduce"). Pre-registered sensitivity: A recomputed with the 10/29 R-GRT map rotated back 3.5 deg (`yawfix`, `configs/realworld_v4.yaml mount_check`); if A's verdict differs, the main verdict is reported as "mount-sensitive". The rotation was set from the raw-data check, before any score, and is never tuned on a score.
- LiDAR frame loss 1.5-4.4 % (fifth 1.1 %); GT can be up to ~0.25 s old on those rows.
- Indoor windows by visual audit (Claude), to be confirmed by Po-Lin before scoring.
- Every Simple-BEV column starts from the nuScenes camera encoder (non-commercial terms): not for the Oshkosh deliverable.

## 8. Code path and the code-hash guard
`realworld/v4_prepare.py` builds a capture root (`data_s4/realworld_v4`: symlinks to the raw captures, which stay read only, plus the pose, GT and caches); `realworld/v4_forward.py` writes logit shards into the capture store only (it refuses the formal v4 store); `realworld/v4_score.py` makes the records at the formal thresholds and the report with the verdict of section 5.

Since PR #18 master's `code_hashes()` covers `bev/ra_to_bev.py` and `configs/ra_freeze.yaml` and has a changed `sbev/data.py` and `sbev/train.py`, so it refuses the Track A runs. `realworld/v4_forward.py` keeps the guard unchanged: it imports `sbev` and `scoreboard` from `--code-root`, proves the modules came from there, and refuses unless that checkout's `code_hashes()` equals the run's `run_config.json["code"]` (same comparison as `sbev/forward.py`). Track A columns run with `--code-root` = a checkout of `eng/simple-bev-pilot`; Amendment A columns with master. Checked on 2026-11-11: the Track A worktree passes for all four Track A runs, this branch refuses them. **Caveat:** the Track A runs were trained with `configs/degradation.yaml` = master's version (sha256 `6ac80c00...`), which the Track A worktree has as an *uncommitted* edit; a clean checkout of `98b19dc` (`4f58e336...`) would be refused. Proposed: main makes a detached worktree at `98b19dc`, checks out `configs/degradation.yaml` from `4395e53`, and uses it read-only as the Track A code root (the guard proves the match either way).

## 9. Cost (ESTIMATE; nothing run)
| step | where | estimate |
|---|---|---|
| capture root, rows | CPU | seconds |
| GT export, stride 4 (18.9 k scans) | CPU, 8 workers | ~30 min |
| KISS-ICP pose (37.6 k scans) | CPU, 8 threads | ~55 min (already run for the checks; the raw odometry can be copied in) |
| camera cylinder images (4.7 k test rows) | CPU | ~10 min |
| CFAR meta, 5 sweeps (4.7 k rows x 5 frames) | CPU, envs/cfar, 8 jobs | ~30 min |
| RA maps (4.7 k rows) | CPU, envs/cfar | ~10 min |
| GRT probability maps (18.9 k frames at stride 4) | GPU 0 or 1 (A6000) | ~0.4 GPU-h (10/07 dry run: 0.05 GPU-h per 2 min at stride 1, GRT + camnet) |
| forwards: 4 main + 1-3 secondary columns, clean + 2 failure shards, 4.7 k rows | GPU 0 or 1 | ~0.5 GPU-h (smoke-timed with `--limit` first) |
| records and report | CPU | ~15 min |
Total ~0.9 GPU-h (the CP-calibration shards add ~0.05), ask for **2 GPU-h** (margin x2) and ~3 h of CPU. Booked on its own ledger line, `data_s4/scoreboard_v4/ledger/realworld.jsonl` (`realworld/ledger.py` calls `sbev.budget --file realworld` with the formal store as `V4_ROOT`): every GPU step checks the line plus its estimate against a 2 GPU-h stop before it starts and books its wall time after it, failed steps included. Po-Lin said "Eng go" (via main, 2026-11-11): the GPU steps run once this PR is merged, without stopping again while the line stays under 2 GPU-h. **Stride proposed:** GT at stride 4 and every 4th GT row scored (1.25 Hz), exactly as the development test traces; scoring all stride-4 rows (5 Hz) would cost ~4x the forward time for little extra information under a 10 s block bootstrap.

## 10. Not in this step: object-level evaluation
Would need: teacher boxes on the captures' LiDAR (OpenBox / VoxelNeXt as det-v1, GPUs 0-1 only, ~0.5 GPU-h), the Claude labelling pass on the label rows (Batches API) and Po-Lin's audit (hours, his time), then the R / C+R box heads of Amendment A run on the capture maps. Not planned, not estimated further here.

## 11. Frozen inputs of the readout
Window labels, `data/results/realworld_v4/segments/captures/` (sha256; `realworld/v4_score.py` writes the hashes it read into its report, and a mismatch with this list means the labels changed after this design):
```
d553d30bbabe6b8a414d1cef01db1297d4f72b3605086dba081e2baae9829e3f  2026-10-29.15-49-40.json
33ea8567c97526ebf9028aadfdffc4c1b2b485b7c4ddd9fb097e51251b520994  2026-10-29.16-12-38.json
9bb45b25d446d8b90dfbbbaa09d604522381db7add629cf4896ad3223033d316  2026-10-29.16-27-55.json
f91eee410cfe36b4d42ad8fc83b209a226d979b88554740c3a27b4699d0ede20  2026-11-03.17-11-37.json
629a91ad9baa217761dc55b9a06d5d91c322dc3d67de204e69b7f628be68538e  2026-11-05.19-11-08.json
```
If Po-Lin's audit changes an indoor range, the labels are regenerated (`realworld/segments.py`), this list is updated in a reviewed commit, and that happens before any score.
