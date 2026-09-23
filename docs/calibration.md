# Camera calibration notes (I/Q-1M / red-rover)

Step 1 of `docs/implementation-plan.md`. Last updated: 2026-09-24.

## Finding: I/Q-1M ships no camera calibration
Checked all three places; none has camera intrinsics or camera↔lidar/radar extrinsics:
- **Trace files** (`outdoor/fifth`): `camera/meta.json`, `_camera/meta.json` and `config.yaml` only give 1920×1080 @ 30 fps MJPEG. `lidar/lidar.json` is the Ouster intrinsics file (beam angles), and `radar/radar.json` gives range/Doppler resolution. That's all.
- **Code** (nrdk @682b4fb, roverd): the only "intrinsics" are Ouster lidar intrinsics. GRT's semseg objective predicts labels in **camera image space** (160×160, `_camera/segment`), so GRT never projects camera ↔ radar and never needed a calibration.
- **red-rover docs** (search index of radarml.github.io/red-rover): hardware description only, no calibration file or procedure.

## What the hardware tells us
- "red-rover is built around a **laterally aligned** lidar, radar, and camera on a handheld platform" (roverc mechanical design).
- Camera: Blackmagic Micro Studio Camera (BOM: BMMSC, 1080p over SDI) + **Olympus Fisheye Body Cap Lens** (9 mm, f/8, fixed focus).
- Lidar: Ouster OS0 (128 beams in I/Q-1M, 2048×10 mode). Its effective outdoor range is ~20–25 m, which is why the radar range is capped at 22 m.
- Radar: TI AWR1843Boost, ~180° azimuth FOV.
- Time sync: nearest camera frame to a lidar frame differs by ~14 ms (outdoor/fifth, one sample) → nearest-timestamp matching is fine.

## How GRT relates lidar and radar
GRT uses **no lidar↔radar extrinsics**. It treats the lidar frame as the radar frame (they're co-located and aligned), keeps the forward 180° (`crop_az: 0.25` on each side of the 360° scan), and for BEV GT keeps the middle 20% of beams (`crop_el: 0.4`, 28 beams) and heights z ∈ [−0.3, 0.6] m (`grt/config/transforms/lidar2d.yaml`). The camera baseline must mimic the same elevation / height band.

## Estimated camera horizontal FOV: ~80–90° (to verify)
If the 1080p image uses the full 13.06 mm sensor width (BMMSC 4K), the half-width is 6.53 mm:
- equidistant fisheye (r = fθ): θ = 6.53 / 9 = 0.725 rad → **HFOV ≈ 83°**
- equisolid fisheye (r = 2f sin(θ/2)): **HFOV ≈ 85°**

So the camera sees roughly the central ±42° of the radar's ±90°, i.e. **less than half** of the radar BEV azimuth. The FOV mask will therefore change the R baseline substantially. Treat this as an estimate until it's measured from data.

## Visual check (outdoor/fifth, 30% into the trace)
Camera frame over the lidar front-180° range panorama. The two appear **left-right mirrored**: the near building on the camera's right shows up at −90…−55° in the naive panorama. The Ouster column direction (azimuth sign) must be pinned down before any projection. Script: scratch `fov_check.py`, to be moved into `bev/` when calibration code starts.

## Calibration plan
1. **Ask first (cheapest):** at the 9/28 kick-off, ask Matt / the GRT authors (Tianshu Huang) whether they have camera intrinsics + camera↔lidar extrinsics for red-rover. The red-rover rig we borrow for Table 4 is the same hardware, so one calibration may cover both.
2. **If not, self-calibrate from the data (~1 week):**
   - Intrinsics: fit a fisheye model (Kannala–Brandt, 4 distortion params) + camera↔lidar rotation/translation by aligning **lidar reflectance images** (`lidar/rfl`, being downloaded) with camera frames: detect corresponding points on high-contrast static structure across many frames, then minimise reprojection error. Initialise from the laterally aligned layout (identity rotation, small lateral offset) and the 9 mm fisheye estimate above.
   - Validate by overlaying projected lidar points on camera frames from several traces, including bike (check whether bike uses the same camera mount / calibration).
3. **Output:** `configs/calibration/red_rover.yaml` (intrinsics, distortion, T_cam←lidar) + the measured HFOV → `configs/fov.yaml`.

## Open
- Exact sensor crop / lens projection model (only measurable from data).
- Whether bike traces share the same calibration.
- Ouster azimuth direction vs camera x-axis.
