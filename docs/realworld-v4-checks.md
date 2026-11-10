# Red-rover captures: checks and calibration (2026-11-11)

Eng lane, branch `eng/realworld`, for `docs/designs/v4-realworld.md`. Raw captures under `data/iq1m/realworld/` (read only, 88 GB). No cache for scoring was built, no model was run on a capture, no score exists. Outputs of the checks: `data/results/realworld_v4/` (full data root) and `data/results/calibration/rw_selfcal_*`.

## 1. `realworld/ingest.py --check-only` (unchanged checks)

Run on each capture with `--intrinsics configs/calibration/iq1m_camera.json`. **All five pass, exit 0.** The intrinsics check is therefore tautological: the rig camera's intrinsics were not measured separately (see section 3).

| capture (Pittsburgh local) | radar frames | complete | LiDAR | camera | overlap |
|---|---:|---:|---|---|---:|
| 2026-10-29 15:49:40 | 24,630 | 100.0 % | 9.8 Hz | 30.0 Hz | 1,231.5 s |
| 2026-10-29 16:12:38 | 11,858 | 99.9 % | 9.8 Hz | 30.0 Hz | 592.9 s |
| 2026-10-29 16:27:55 | 5,119 | 100.0 % | 9.8 Hz | 30.0 Hz | 255.9 s |
| 2026-11-03 17:11:37 | 8,144 | 100.0 % | 9.6 Hz | 30.0 Hz | 407.2 s |
| 2026-11-05 19:11:08 | 25,836 | 100.0 % | 9.8 Hz | 30.0 Hz | 1,291.8 s |

- **Radar chirp config** (`config.yaml` radar args) equals I/Q-1M `outdoor/fifth` on every key: 3 TX, 64 chirps, 256 ADC samples at 5,000 ksps, 77 GHz start, slope 33.506 MHz/us, idle 120 us, ramp end 59 us, ADC start 5.7 us, TX start 1 us, frame period 50 ms. Only `addr` and the network `interface` lines differ. All five `config.yaml` files are identical.
- **`radar/radar.json`**: shape [64, 3, 4, 256], range resolution 0.087377 m, Doppler resolution 0.055882 m/s, identical to fifth. `radar/meta.json` identical (iq i2 [64, 3, 4, 512]).
- **LiDAR**: OS-0-128, 128 x 2048, mode 2048x10, firmware v2.5.3, **serial 992112000195, the same unit as every I/Q-1M trace checked** (fifth, shadyside.central, ptbreeze.out); beam altitude / azimuth tables identical. This is the I/Q-1M rig.
- **Camera**: 1920 x 1080 mjpg at 30.0 Hz.
- **Clock**: folder names are Pittsburgh local time; the first radar timestamp is 2-3 s after the folder name (EDT on 10/29, EST from 11/1).

**Frame drops and sync** (`timing.py`, all frames; I/Q-1M fifth for reference):

| capture | radar gaps > 1.5 frames | LiDAR lost | camera lost | radar invalid | radar -> nearest LiDAR, median / p95 / max | radar -> nearest camera, median / p95 |
|---|---:|---:|---:|---:|---|---|
| fifth (I/Q-1M) | 0 | 1.11 % (max gap 0.50 s) | 0.01 % | 2 | 25 / 48 / 247 ms | 8 / 16 ms |
| 15-49-40 | 0 | 1.84 % (0.69 s) | 0.02 % | 5 | 25 / 48 / 339 ms | 9 / 15 ms |
| 16-12-38 | 0 | 1.53 % (0.59 s) | 0.04 % (one 175 ms gap at 1.7 s) | 8 | 31 / 48 / 296 ms | 9 / 17 ms |
| 16-27-55 | 0 | 1.67 % (0.50 s) | 0 | 1 | 37 / 50 / 245 ms | 9 / 15 ms |
| 17-11-37 | 0 | **4.36 %** (0.50 s) | 0.01 % | 4 | 26 / 46 / 245 ms | 8 / 10 ms |
| 19-11-08 | 0 | 2.23 % (0.69 s) | 0.02 % | 6 | 26 / 48 / 322 ms | 9 / 16 ms |

LiDAR starts ~1 s and the camera ~2.3 s before the radar on every capture, as on fifth. LiDAR loss is 1.4-4x fifth's; the dusk capture's 4.4 % is the worst (85 gaps, most 0.3-0.5 s). The GT exporter pairs each radar frame with the nearest LiDAR frame, so a lost LiDAR frame means a GT up to ~0.25 s old for that row; the share of radar frames whose nearest LiDAR frame is > 50 ms away is 1.8-4.4 % (fifth 1.6 %). Not a reason to drop a capture; disclosed.

## 2. What the captures contain (contact sheets)

One thumbnail per 10 s window: `data/results/realworld_v4/segments/captures/<capture>.jpg` (`realworld/segments.py`). The captures are not all outdoor driving-like scenes:
- **Indoor** segments: 15-49-40 starts at a desk and walks through hallways (windows 0-22); the dusk capture walks into buildings (21-40); the night capture starts at a desk and lab (0-20) and ends in a building (113-129).
- **Rig attitude**: the rig is often held off level. 16-12-38 points up at a pole and the sky for ~3 min (IMU pitch -25 to -56 deg); 16-27-55 is held tilted (roll -9 to -12 deg); the night capture is held ~10 deg nose-off for windows 60-100. The GT is a fixed z band (-0.3 ... 0.6 m) in the LiDAR frame, so a tilt moves the band into the ground or over the obstacles; every model was trained on I/Q-1M's attitudes (10 s window-mean pitch -2.0 ... 5.0 deg, roll -3.9 ... 3.8 deg, p0.5-p99.5 of fifth and central).
- **Rig height** (LiDAR above ground, `bev/lidar_ground_height.py`'s rule, primary windows): 15-49-40 1.21 m, 16-12-38 1.23, 16-27-55 1.37, dusk 1.29, night 1.05 (pooled median 1.19); I/Q-1M handheld training traces 1.00, dev test traces 1.09.
- Scenes: CMU campus (parking lot, campus streets, plazas); the fifth trace is also on campus ("Carnegie" sign in frame). Whether day and night follow the same route was not checked.

## 3. Calibration

What Protocol v4 uses: camera **intrinsics** `configs/calibration/iq1m_camera.json` (official red-rover fisheye) through camnet's cylinder image; camera **extrinsics ASSUMED identity** in Simple-BEV (`sbev/model.py`), so the models learned whatever the true camera-LiDAR offset is on I/Q-1M; the GT and every radar input treat the **LiDAR frame as the radar frame** (no LiDAR-radar extrinsics, as GRT). So the question is not "what are this rig's extrinsics" but "is this rig's sensor geometry the one the models were trained on". Same LiDAR serial says it is the same rig; the checks below test the camera and radar mounts.

**Camera <-> LiDAR.** LiDAR points (all beams, 1-40 m) projected with `configs/calibration/camera_lidar.yaml` (I/Q-1M self-calibration) and the official intrinsics onto camera frames: `data/results/realworld_v4/camera_lidar/overlay_A.jpg` (fifth, 15-49-40, 16-12-38) and `overlay_B.jpg` (16-27-55, dusk, night). On every lit capture the projected pedestrian, poles, tree trunks, traffic lights and car outlines sit on their image edges as on fifth; no offset is visible at 1920 px. Edge-score profiles (`calib/self_calibrate.py`'s cost, 27-63 frames per trace, one angle varied, the rest at the yaml):
- **yaw**: sharp maximum at 0 deg on fifth, central, 15-49-40, 16-27-55 and dusk (as the yaml), flat 0-2 deg on 16-12-38; no maximum at night (dark images, edge score below its mismatched-pair null).
- **pitch**: maximum at 1.0 deg on fifth and central (bootstrap 0.5-1.5); on the captures the profile rises monotonically to the grid edge (12 deg) on 15-49-40 and 16-12-38 and is bimodal (0 and 12) on 16-27-55. The overlays at the yaml pitch are right where the ramp says 8-12 deg would be better, so the ramp is scene content (static set-up frames on a ledge, people next to the rig, grass texture), not a mount change. The full optimiser (`calib/self_calibrate.py`, 30 frames per trace) is unusable here: on fifth it lands on yaw 4.3 / pitch -6.0, scoring *below* the yaml.
- **Finding:** the I/Q-1M camera-LiDAR extrinsics apply to this rig; yaw is confirmed to about 1 deg, pitch only visually (no visible error, i.e. well under ~1 deg at the pedestrian). Nothing to fix. Intrinsics were not measured on this camera (no checkerboard); the overlays would show a focal error of a few percent at the image edges and do not.

**Radar <-> LiDAR.** Range-azimuth magnitude maps (`bev/ra_to_bev.py`'s frozen chain, no learning, no CFAR) against the LiDAR GT band (beams 51-76, z -0.3 ... 0.6 m) of the nearest scan; score = mean per-range z-scored RA intensity at the LiDAR cells, over azimuth sign, azimuth shift and range shift. 60 frames per trace, all windows: `data/results/realworld_v4/radar_lidar/`.
- Azimuth sign -1 on every trace (the sign of the CFAR and RA paths); the other sign scores near 0.
- First pass (60 frames, all windows, incl. indoor ones): azimuth curves flat within +-2 deg, range best +1 bin on four captures. Superseded by:
- **Primary windows only, 300 frames per trace, 0.5 deg grid, 10 s block bootstrap** (`data/results/realworld_v4/radar_lidar_az/`; dev traces over all windows):

| trace | blocks | best range shift (bins) [95 % CI] | best azimuth shift (deg) [95 % CI] |
|---|---:|---|---|
| fifth (I/Q-1M) | 216 | 0 [0, 1] | -2.5 [-4.0, -2.5] |
| shadyside.central (I/Q-1M) | 246 | 0 [0, 0] | -3.5 [-5.0, -3.5] |
| ptbreeze.out (I/Q-1M, bike) | 174 | 0 [-1, 0] | -4.5 [-5.5, -4.0] |
| 10/29 15-49-40 | 60 | 0 [0, 1] | **+0.5 [-1.0, 1.0]** |
| 10/29 16-12-38 | 27 | 1 [0, 1] | **-1.5 [-3.0, 0.0]** |
| 10/29 16-27-55 | 8 | 1 [1, 2] | **+1.0 [0.5, 2.0]** |
| 11/03 dusk | 11 | 0 [0, 1] | -3.0 [-5.5, -2.0] |
| 11/05 night | 47 | 0 [0, 0] | -3.0 [-4.5, -2.5] |

  The absolute value (-3 deg on I/Q-1M) is a property of this RA chain and the rig, and GRT, trained on I/Q-1M, has it built in. What matters is the change: **the dusk and night captures match I/Q-1M; the three 10/29 day captures are ~3.5 deg off** (radar azimuth turned right relative to the LiDAR; block-weighted 10/29 mean ~0 vs dev mean -3.5). Range: no offset beyond +1 bin (8.7 cm) anywhere. This fits the CP repository's notes of a LiDAR swap on 10/29 and a new board solve on 11/03 (the rig may have been touched in between); Po-Lin to confirm.
- **Proposed handling (pre-registered, no score involved):** no correction in the primary analysis (the models see what the rig delivered). Sensitivity: the 10/29 GRT maps rotated back by 3.5 deg (`realworld/cp_calib.py --variant yawfix`) for R-GRT and C+R-GRT, and statistic A recomputed with them; a verdict that changes is reported as "mount-sensitive". C+R-CFAR and RA are not rotated (their inputs are point sets / native RA bins; not worth the code for a sensitivity).
- Overlays: `data/results/realworld_v4/radar_lidar/<trace>.png`.

**Independent check: Po-Lin's CP calibration** (github.com/berlin0308/radar-camera-3d, cloned read-only to a scratch folder, not vendored; tolerance committed first in `0445ab6`). Its LiDAR frame is Ouster's lidar frame (-x forward) = Rz(180 deg) of ours; radar axes x right, y forward. `calib/extrinsics_joint.json` (11/03 board shots, the rig from 10/29 on) against ours, in our LiDAR frame:

| transform | CP | ours | difference | tolerance |
|---|---|---|---|---|
| camera <-> LiDAR, rotation | roll 1.20, pitch 0.19, yaw 0.12 deg from ours | yaw 0, pitch 1.0, roll 0.2 deg (self-cal) | **1.22 deg** | 1.0 deg |
| camera position in the LiDAR frame | (-0.028, 0.024, -0.136) m | (0.10, 0, -0.08) m | **0.142 m** | 0.03 m |
| radar <-> LiDAR yaw | 2.75 deg (boresight left) | 0 (identity) | **2.75 deg** | 2.0 deg |
| radar origin in the LiDAR frame | (0.133, -0.012, -0.269) m, range offset 0.183 m | 0 | **0.133 m** planar | 0.087 m |

The older pre-swap solve (`extrinsics_lidar_camera.json`, 10/21, a different LiDAR) is 9 deg / 0.44 m away and is not this rig. Consequence (pre-registered rule): a secondary "CP calibration" column for C+R-GRT and R-GRT (`docs/designs/v4-realworld.md` section 3b). The camera translation is the least trustworthy of our numbers (edge alignment pins translation poorly; the per-trace self-calibrations agreed on 0.10-0.12 m, which only says they are consistent).

**Camera height** (`configs/calibration/camera_height.yaml`, `realworld:`): filled with the LiDAR height measured by `bev/lidar_ground_height.py`'s rule on the captures' primary windows (the yaml's own comment allows this in place of a tape). Only the zero-shot camera (`bev/camera_to_bev.py`) reads it; no protocol v4 column does.

## 4. Pose for the 5-sweep CFAR input

C+R-CFAR ego-compensates 5 sweeps with `_radar/pose.npz`, which I/Q-1M makes with its SLAM pipeline and a capture does not have. `realworld/kiss_pose.py` (KISS-ICP LiDAR odometry, `kiss_icp` 1.2.2 already in `envs/grt`; deskewed scans 1-50 m, 8 threads, ~11 scans/s) writes the same file. Validation on fifth (21,604 scans, 43,607 radar frames) against the official pose: relative planar motion over 0.2 s (radar frame j-4 in frame j), i.e. exactly what `bev/cfar_sweeps.to_reference` applies. Output: `data/results/realworld_v4/pose/fifth/pose.json`.

| pose | translation error, median / p90 | yaw error, median / p90 | point error at 10 m, median / p90 |
|---|---|---|---|
| none (sweeps not compensated) | 0.286 / 0.313 m (= the motion) | 1.56 / 3.63 deg (= the motion) | 0.559 / 0.922 m |
| KISS-ICP, raw | 0.145 / 0.362 m | 1.29 / 3.52 deg | 0.380 / 0.921 m |
| **KISS-ICP, Savitzky-Golay 3 s on (x, y), 1 s on yaw** | **0.019 / 0.044 m** | **0.72 / 1.89 deg** | **0.148 / 0.357 m** |

The raw odometry jitters against the official pose (which is itself smoothed, `smoothing` 500 in its file). The two windows were picked on fifth only, by the median point error at 10 m over a grid of 1-4 s x 0.5-1.2 s (`pose_grid_samewindow.json` and the table in the PR); never on a capture. Translation is now well under a 0.1 m BEV cell (1.8 % of frames above it); yaw is the limit (0.7 deg = 12 cm at 10 m). The CFAR input of the captures is therefore compensated about as well as, not identically to, its training input: disclosed in the design.
