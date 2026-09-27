# Experiments Log

One entry per experiment, newest last. Mirror each entry as a row in the Notion
[Experiments Log](https://app.notion.com/p/7c8175d802084843a663731c519b0fee).

All Chamfer numbers are in **metres**, against clean single-frame LiDAR GT, cropped to the common FOV and ≤ 22.4 m,
unless an entry says otherwise. nrdk's Chamfer returns grid units; every entry states how it was converted.

Entry template:
```
### YYYY-MM-DD — <name>
- Table / Condition / Modality:
- Command:
- Commit:
- Data: traces, #frames
- Result: BEV Chamfer (m) = …
- Takeaway:
```

## Radar degradation parameters (Rule 4)
Parameters and sources for the rain / snow radar model go here; they go on the poster. Night = no-op (radar is
unaffected by lighting), so augmented-night R equals clean **by construction**.

| Condition | Parameter | Value | Source |
|---|---|---|---|
| Night | — | no-op | Physical: active RF sensor, lighting-independent |
| Rain | TBD (decide after 9/28 kick-off) | | |
| Snow | TBD | | |

## Entries

### 2026-09-23 — Official GRT eval files, outdoor test (reference, not our run)
- Table / Condition / Modality: Table 0 reference / clean / R
- Source: `data/iq1m-checkpoints/{base,occ2d}/small/eval/outdoor/{fifth,shadyside.central,shadyside.west}/metrics.npz` (authors' eval shipped with the OSN checkpoints)
- Data: 3 outdoor test traces, 132,187 frames
- Result:
  - 3D (`base`, `occupancy3d/chamfer`): mean 1.815, median 1.772 range bins (3D bin = 4 × 8.7 cm = 34.8 cm) → ≈ 0.63 m mean
  - BEV (`occ2d`, `occupancy2d/chamfer`): mean 12.32, median 8.92 native range bins (8.7 cm) → ≈ 1.07 m mean / 0.78 m median; p99 62 bins, max 315 (heavy tail; frames with an empty map score `on_empty=64`)
- Takeaway: this is the reproduction target for Table 0 (match the authors' files frame-by-frame). The paper text says "4.9 range bins ≈ 1.6 m outdoors" for 3D, which does not match these files by ~2.7×; to be explained before quoting either number. BEV is roughly consistent with paper Table 5 (0.98 m, geometric mean across settings). Mean vs median matters for BEV — report both.

### 2026-09-24 — Table 0 smoke test: GRT `base` (3D occ) on outdoor/fifth
- Table / Condition / Modality: Table 0 / clean / R
- Command: `eval/run_grt_eval.sh base 1 60 outdoor/fifth` (GPU 1, 12 min for 43,628 frames at batch 32)
- Commit: 96dd43a (nrdk submodule @682b4fb)
- Data: outdoor/fifth, 43,628 frames; radar range resolution 0.08738 m (`radar/radar.json`) → 3D range bin = 4 × 0.08738 = 0.3495 m
- Result: 3D chamfer mean **1.7013 bins (0.595 m)**, median 1.6700 bins — identical to the authors' `metrics.npz` (mean diff 0.000%; same 43,628 timestamps; per-frame corr 0.99998, max per-frame |Δ| 0.37 bins, which we attribute to GPU nondeterminism). depth / height / bce also match.
- Takeaway: pipeline reproduces the released eval exactly. Remaining gap is only definitional: the pinned nrdk computes 3D Chamfer on the first-return **depth map**, while upstream nrdk `main` (992c384, 2026-09-14) computes it on the **full occupancy point cloud** — likely the source of the paper's "4.9 bins ≈ 1.6 m". Decision (Po-Lin, 2026-09-24): all tables use the pinned definition.

### 2026-09-24 — Table 0: GRT `base` (3D) + `occ2d` (BEV), all outdoor test traces ✅
- Table / Condition / Modality: Table 0 / clean / R
- Command: `eval/run_grt_eval.sh base 1 60 outdoor/{fifth,shadyside.central,shadyside.west}`; `JAXTYPING_DISABLE=1 eval/run_grt_eval.sh occ2d 2 90 ...` (env var works around the nrdk `Occupancy2D.render` type-hint bug; metrics unaffected). ~12 min/trace (base), ~10 min/trace (occ2d) on one A6000.
- Commit: 96dd43a (nrdk @682b4fb, pinned Chamfer definition — see decision above)
- Data: 3 outdoor test traces, 132,187 frames; range resolution 0.08738 m on all three. Units: 3D bin = 0.3495 m, BEV bin = 0.0874 m. BEV grid = 256 range bins (22.4 m) × 1024 azimuth over ±90°.
- Result (ours; authors' released files agree to ≤ 0.012% per trace, same timestamps, per-frame corr ≥ 0.9996):

  | Checkpoint | Trace | Frames | Chamfer bins (mean) | Mean (m) | Median (m) |
  |---|---|---|---|---|---|
  | base (3D) | fifth | 43,628 | 1.7013 | 0.595 | 0.584 |
  | base (3D) | shadyside.central | 49,574 | 1.8287 | 0.639 | 0.618 |
  | base (3D) | shadyside.west | 38,985 | 1.9250 | 0.673 | 0.658 |
  | **base (3D)** | **pooled** | **132,187** | **1.8150** | **0.634** | **0.619** |
  | occ2d (BEV) | fifth | 43,628 | 15.045 | 1.315 | 0.862 |
  | occ2d (BEV) | shadyside.central | 49,574 | 9.607 | 0.839 | 0.661 |
  | occ2d (BEV) | shadyside.west | 38,985 | 12.714 | 1.111 | 0.891 |
  | **occ2d (BEV)** | **pooled** | **132,187** | **12.318** | **1.076** | **0.779** |

- Takeaway: Table 0 done. GRT reproduces exactly; **R clean BEV baseline = 1.076 m mean / 0.779 m median** (full 22.4 m × ±90° radar grid). BEV Chamfer is heavy-tailed (frames with an empty prediction or GT score `on_empty=64` bins = 5.6 m), so report mean and median. This baseline will be re-computed once the common camera/radar FOV crop is defined (camera FOV is narrower than ±90°).

### 2026-09-24 — Unified BEV eval validated; R with provisional FOV; L corruptions (outdoor test)
- Table / Condition / Modality: Table 1 (R clean) and Table 3 (L beam dropout / full dropout)
- Code: `bev/export_lidar_bev.py` (GT + corrupted L through GRT's own `Occupancy2D`), `bev/grt_to_bev.py` (R = `occ2d` logit > 0), `eval/chamfer_eval.py` (nrdk `PolarChamfer2D` + azimuth FOV mask). Uncommitted at time of run (on top of f7cc644).
- Validation: exported GT == GRT's in-pipeline GT on 100% of checked frames. R via `eval/chamfer_eval.py` matches the authors' files per trace to ≤ 0.008% (fifth 15.0455 vs 15.0455, central 9.6063 vs 9.6065, west 12.7144 vs 12.7154 bins) — same level as GRT's own rerun. Scoring GRT's uint8 `bev` render instead gave +0.19% with per-frame errors up to ~14 bins (quantisation), so never use it for metrics.
- Data: 3 outdoor test traces, 132,187 frames. FOV ±42° (478 of 1024 azimuth columns) is **provisional**, from the lens-spec estimate in `docs/calibration.md`.
- Result (pooled, metres):

  | Modality / condition | FOV | Mean | Median |
  |---|---|---|---|
  | R clean | full ±90° | 1.076 | 0.779 |
  | R clean | ±42° (provisional) | 0.992 | 0.586 |
  | L beam dropout ×2 (64 of 128 beams) | full | 0.026 | 0.017 |
  | L beam dropout ×2 | ±42° | 0.037 | 0.016 |
  | L beam dropout ×4 (32 of 128 beams) | full | 0.092 | 0.059 |
  | L beam dropout ×4 | ±42° | 0.120 | 0.060 |
  | L full dropout | any | 5.592 | 5.592 (= `on_empty` 64 bins, by construction) |

- Takeaway: (1) the eval stack reproduces GRT exactly, so all modalities can now be scored with one tool. (2) Restricting to the camera FOV helps R (median 0.78 → 0.59 m): the edge azimuths are the worst. (3) **Beam dropout is far too mild as designed**: GT uses only the middle 20% of beams (26 of 128) and collapses elevation, so even keeping 1 in 4 beams leaves L at ~0.1 m, ~10× better than R. With this corruption the beam-dropout row can't show anything; needs a stronger or different LiDAR failure model (decision pending).

### 2026-09-24 — GRT reproduction on bike test traces (held-out pool for fusion)
- Table / Condition / Modality: Table 0 (extension) / clean / R
- Command: `eval/run_grt_eval.sh {base,occ2d} ... bike/{edgewood,ptbreeze}.{back,out}` (occ2d with `JAXTYPING_DISABLE=1`)
- Commit: f7cc644
- Data: 4 bike test traces, 109,390 frames; range resolution 0.0874 m
- Result: matches authors' files to ≤ 0.011% on every trace. 3D (`base`): 0.568–0.677 m. BEV (`occ2d`): 1.742–1.828 m mean per trace (19.9–20.9 bins).
- Takeaway: all 7 held-out traces (outdoor 3 + bike 4) reproduce, so the 5-fold fusion pool is valid. R's BEV error on bike is ~1.7× outdoor (1.8 vs 1.08 m) — bike is the harder, faster setting; report outdoor and bike separately as planned.

### 2026-09-24 — L sector occlusion (replaces beam dropout as Table 3's partial-failure row)
- Table / Condition / Modality: Table 3 / sector occlusion (Notion condition: "beam dropout" until a new option is added) / L
- Command: `bev/export_lidar_bev.py --corruption sector_occlusion --sector-deg {30,60}` then `eval/chamfer_eval.py` (full FOV and provisional ±42°)
- Commit: 1e4739a + uncommitted sector-occlusion code
- Corruption: one azimuth sector with no LiDAR returns (mud / dust on the window). Centre uniform in the provisional camera FOV [−42°, 42°], drawn per frame and seeded by the frame timestamp (reproducible). Implemented by clearing BEV azimuth columns after projection, which equals removing those returns.
- Data: 3 outdoor test traces, 132,187 frames
- Result (pooled, metres; R clean at ±42° for reference: 0.992 mean / 0.586 median):

  | L condition | FOV | Mean | Median |
  |---|---|---|---|
  | sector 30° | full ±90° | 0.103 | 0.071 |
  | sector 30° | ±42° | 0.374 | 0.205 |
  | sector 60° | full ±90° | 0.360 | 0.268 |
  | sector 60° | ±42° | **1.542** | **0.799** |

- Takeaway: unlike beam dropout, sector occlusion makes L genuinely fail in the scored region: at 60° L is worse than R (1.54 vs 0.99 m mean), so this row can show C+L+R filling the gap. Use sector 60° as the main partial-failure row and 30° as the mild row. Numbers change once the real FOV is calibrated.

### 2026-09-25 — Fusion pilot: R+L head, fold = fifth (no camera yet)
- Table / Condition / Modality: Table 3 pilot / clean, sector 30°, sector 60°, LiDAR dropout / L+R (C absent until calibration)
- Command: `fusion/train.py --run pilot_rl --fold fifth` (20k steps, batch 16, GPU 0)
- Commit: 9ea01d7
- Data: trained on shadyside.central, shadyside.west, edgewood (×2), ptbreeze (×2): 41,767 frames (stride 4, last 15% of each trace = validation). Tested on every frame of outdoor/fifth (43,628). FOV ±42° provisional. Training scenarios: clean, sector30, sector60, lidar_dropout; LiDAR modality dropout p = 0.5.
- Cost: 92.5 min wall on one A6000 (RAM load 5 min, 20k steps ≈ 57 min at 5.9 it/s, test ≈ 30 min). 16.6 GiB RAM for the training frames, freed on exit. Validation loss plateaued by ~8k steps (0.0298 at 8k, 0.0293 at 20k) → default cut to 8k.
- Result (fifth, metres, mean / median; single-sensor refs from `eval/chamfer_eval.py` on the same frames):

  | Scenario | L alone | R alone | LR fusion | LR vs best single |
  |---|---|---|---|---|
  | clean (oracle, reference only) | 0 | 1.145 / 0.555 | 0.022 / 0.000 | — |
  | sector 30° | 0.433 / 0.174 | 1.145 / 0.555 | **0.309 / 0.099** | −29% vs L |
  | sector 60° | 1.848 / 0.771 | 1.145 / 0.555 | **0.698 / 0.285** | −39% vs R, −62% vs L |
  | LiDAR dropout, L flagged present | 5.592 | 1.145 / 0.555 | 1.423 / 0.707 | +24% vs R ✗ |
  | LiDAR dropout, L flagged absent (= health-check rule) | — | 1.145 / 0.555 | **1.179 / 0.572** | +3% vs R |

- Takeaway: partial LiDAR failure works as hoped (fusion fills the occluded sector from radar). Full dropout failed the "fall back to R" check while the empty LiDAR was still flagged present. Fix decided 2026-09-25: **sensor health check** — a LiDAR frame with no returns is flagged absent (in `fusion/dataset.py`, training and inference). The pilot model was trained before that rule; its flagged-absent number (1.179, +3% vs R) is what the rule gives at inference. Future runs also train with the rule. All numbers are without camera and with the provisional FOV; the real Table 3 needs C and the calibrated FOV.

### 2026-09-25 — Kick-off figures + pilot sector-60 breakdown
- Figures (`eval/figures.py`, output `data/figures/`, not in git): `gt_pipeline.png`, `table0_reproduction.png`, `bev_panel_sector60_{fan,polar}.png`, `orient_outdoor_fifth.png` (orientation check: BEV index 0 = left, camera not mirrored).
- Panel frame rule (fixed before looking, Po-Lin 9/25): among frames whose blocked sector holds ≥ 10% of the frame's GT points, the one with LR error closest to their median → outdoor/fifth frame 7713 (R 0.374, L 5.592, LR 0.421 m). The all-frame median frame (2479) had an almost empty sector, so it showed nothing.
- New number from the same pilot (fifth, sector 60°, FOV ±42° provisional): on the **29,671 of 43,628 frames** where the blocked sector holds ≥ 10% of GT, median Chamfer is **L 1.538 / R 0.548 / LR 0.421 m** — fusion beats both single sensors when the occlusion actually hides something. (Frame 7713 itself has LR slightly worse than R; the subset median is the claim, not the single frame.)

### 2026-09-25 — Sector occlusion v2 (persistent), R_CFAR baseline, comparison video
- **Benchmark change (Po-Lin, 9/25):** sector occlusion now persists for 10 s per position (`augment/lidar_corrupt.sector_mask`, seed = floor(t / 10 s)) instead of a new random centre every frame (v1). Reason: mud / dust stays on the window for a while (v1 was physically implausible) and v1 flickered in videos. Decided after seeing the pilot, so both versions are kept: v1 caches / results renamed `*_perframe_v1`; **all v1 sector numbers above are superseded.**
- **R_CFAR:** `bev/cfar_to_bev.py` — xwr (RadarML's TI library) CFARCASO with library defaults + argmax angle FFT (arcsin mapping), no tuning, no height filter; azimuth sign fixed empirically (−1: 21.7% of CFAR cells within 3 cells of GT vs 6.5% for +1, 300 frames). The Spring video's "CFAR" was an ad-hoc approximation (`GRT/models/grt/video_compat.py`, linear bin→angle), not comparable. fifth: 43,628 frames in 41 min (12 low-priority CPU workers), median 401 detections/frame.
- Commit: e88fc3a + uncommitted (`augment/lidar_corrupt.py`, `bev/cfar_to_bev.py`, `eval/video.py`, `fusion/train.py --predict-only`)
- Result (outdoor/fifth, FOV ±42° provisional, metres mean / median; LR = pilot model re-predicted with `--predict-only`, not retrained):

  | Modality / condition | v2 (persistent 10 s) | v1 (per-frame, superseded) |
  |---|---|---|
  | R_GRT clean | 1.145 / 0.555 | — |
  | **R_CFAR clean** | **1.170 / 0.879** | — |
  | L sector 30° | 0.376 / 0.140 | 0.433 / 0.174 |
  | L sector 60° | 1.760 / 0.667 | 1.848 / 0.771 |
  | LR sector 30° | **0.242 / 0.080** | 0.309 / 0.099 |
  | LR sector 60° | **0.678 / 0.266** | 0.698 / 0.285 |

  Pooled over the 3 outdoor traces (v2 L only): sector 30° 0.346 / 0.193, sector 60° 1.485 / 0.750 (±42°); full FOV 0.099 / 0.066 and 0.342 / 0.254.
- Takeaway: v2 changes L and LR by < 20%; the story holds (sector 60°: LR 0.68 vs L 1.76 vs R 1.15). R_CFAR's mean is close to R_GRT's (both heavy-tailed) but its median is 58% worse (0.88 vs 0.56 m): GRT is much better on the typical frame.
- Panel figure re-rendered on v2 (rule unchanged): 28,541 of 43,628 fifth frames hold ≥ 10% of GT in the blocked sector; on those, median **L 1.433 / R 0.519 / LR 0.394 m** (v1: 1.538 / 0.548 / 0.421). Panel frame now 16569.
- Video: `data/figures/video_outdoor_fifth_10x.mp4` (1920×1224, 3:38, 353 MB) and `..._small.mp4` (1280 wide, 61 MB). All of fifth at 10×, no frame picking; tiles camera | GT | R_CFAR | R_GRT | L sector 60° | LR | C and CLR placeholders. Rendered by `eval/video.py` with 8 low-priority workers in ~3 min.
- Shareable replay (private Artifact, owner only until shared): https://claude.ai/artifact/16t4iSWxewRTMJZsr9KJoS — page source `eval/replay_page/index.html` + a 960 px, crf 35 re-encode (< 15 MB Artifact file limit) published as `video.mp4` next to it. Republish to the same URL after C / CLR land.

### 2026-09-25 — Re-score everything with the measured FOV ±56° (−55.9° … +56.3°)
- Why: the official I/Q-1M fisheye intrinsics (red-rover `iq1m/camera.json`) give HFOV 112.2°; the earlier ±42° was a wrong lens-spec guess. `configs/fov.yaml` updated; camera yaw still assumed 0 (extrinsics unknown). **All ±42° numbers above are superseded** (kept on disk as `*_fov42_provisional`).
- Metric only, no model reruns (`eval/chamfer_eval.py --az-min -55.9 --az-max 56.3`; outputs `*_fov56`). Sector-occlusion centres stay drawn in [−42°, 42°] (a benchmark parameter; the sector still falls inside the scored FOV). The pilot fusion model was trained with a ±42° FOV input channel; its predictions are only re-scored here.
- Commit: fbc2fc3 + uncommitted (`configs/fov.yaml`, figures / video read it)
- Result (metres, mean / median):

  | | outdoor (3 traces) | bike (4 traces) | fifth |
  |---|---|---|---|
  | R_GRT clean | 0.890 / 0.585 | 2.021 / 1.298 | 0.999 / 0.535 |
  | R_CFAR clean | — | — | 1.217 / 0.928 |
  | L sector 30° | 0.200 / 0.128 | 0.322 / 0.125 | 0.217 / 0.091 |
  | L sector 60° | 0.940 / 0.535 | 1.494 / 0.653 | 1.065 / 0.453 |
  | L full dropout | 5.592 | 5.592 | 5.592 |
  | LR pilot, sector 30° | | | **0.153 / 0.055** |
  | LR pilot, sector 60° | | | **0.403 / 0.206** |
  | LR pilot, LiDAR dropout (health check → L absent) | | | 1.027 / 0.554 |
  | LR pilot, LiDAR dropout (empty L flagged present) | | | 1.181 / 0.656 |

- Takeaway: conclusions unchanged — on fifth, LR beats both single sensors under sector occlusion (60°: −60% vs R, −62% vs L on the mean) and falls back to R (+3%) under full dropout. With the wider FOV a 60° sector hides a smaller share of the scored region, so pooled outdoor L-sector60 (0.940) is now close to R (0.890); the "sector holds ≥ 10% of GT" subset stays the fair view of the occlusion effect. R_CFAR vs R_GRT median gap: 0.93 vs 0.54 m (+73%). Bike R error is ~2.3× outdoor.

### 2026-09-27 — C baseline pilot: monocular metric depth gets the scale wrong; ground-plane scale fixes most of it
- Setup: outdoor/fifth, radar frames 24000–25199 (1 min); nearest camera frame (median |dt| 9.5 ms); official fisheye intrinsics → pinhole; depth → 3D → LiDAR frame with **assumed** extrinsics (`configs/calibration/camera_lidar.yaml`: axis swap only, t = 0) → GT height/elevation band → polar BEV. Code: `bev/camera_depth.py` (env `envs/depth`: torch 2.9.1 + transformers; weights in `data/hf`), `bev/camera_to_bev.py`. Chamfer inside ±56°. Bake-off on every 20th frame (60 frames); scratch scripts, not committed.
- Result (metres, mean / median; R_GRT on the same 60 frames 0.336 / 0.267):

  | Depth | raw | ground-scaled, H = 0.8 | H = 1.0 | H = 1.2 | implied camera height (raw) |
  |---|---|---|---|---|---|
  | DA V2 Metric-Outdoor-L, one 113° pinhole | 8.12 / 7.80 | 1.35 / 1.29 | 1.35 / 1.15 | 1.53 / 1.45 | 5.10 m |
  | DA V2 Metric-Outdoor-L, 3 × 60° virtual views | 3.45 / 3.08 | 1.52 / 1.35 | 1.59 / 1.54 | 1.69 / 1.53 | 1.84 m |
  | Depth Pro, 113° pinhole, true focal | 1.98 / 1.80 | 1.13 / 1.02 | **1.03 / 1.03** | 1.28 / 1.11 | 0.21 m |

  (Depth Pro with its own focal estimate: 1.88 / 1.73; it guesses f = 292 px vs the true 212 px. On all 1200 frames, raw DA V2 wide scores 8.01 / 7.78.)
- Ground-scaled = per frame, take the median height of pixels 12–35° below the horizon within ±25° azimuth (mostly road / sidewalk) and rescale depth so that height equals H. H is one physical constant (camera height above ground), not per-frame LiDAR; the sweep here is on test frames and only shows sensitivity. H must come from the rig / Matt, or from the LiDAR ground height on training traces.
- Takeaway: raw monocular metric depth is unusable on this low, 113° fisheye camera: DA V2 (trained on KITTI-like cameras) overestimates ~5×, Depth Pro underestimates ~4×. The error is almost all global scale: ground-plane rescaling brings every model to 1.0–1.5 m. Extrinsic sensitivity with raw DA V2 (every 5th frame): yaw / pitch / roll ±2–4° move the mean by ~1 m, but that is noise next to the scale error; re-check sensitivity after scaling. Next: pick Depth Pro + ground scale (H from calibration), run 1 min again with the H estimate, then all of fifth.
- Decision (Po-Lin, 9/27): camera baseline = Depth Pro + ground-plane scale. He asked to make sure it holds for handheld, bike and our own capture, whose heights differ → measured the LiDAR height above ground on every outdoor and bike trace (60 frames each; mode of z over forward points 1.5–6 m away and > 12° below the horizon; scratch script):
  - Handheld (outdoor, 22 traces): per-trace medians 0.93–1.17 m; the 19 train traces' median = 1.00 m. The 3 test traces sit higher: fifth 1.09, shadyside.central 1.10, shadyside.west 1.17. Within a trace, p10–p90 ≈ ±15%.
  - Bike (20 traces): 1.07–1.16 m; train median 1.12 m (test edgewood 1.11 / 1.15, ptbreeze 1.10 / 1.15). Within a trace ±10%.
  - Rule: H = the platform's train-trace median; own capture = measured rig height. Expected bias on the outdoor test traces: C too near by 9–17%. The H sweep above says ±20% in H costs ~0.1–0.25 m. Still to do: fit a ground *plane* (handheld tilt), and hold the last good scale when no ground is visible.
- Ground *plane* version (same 1200 frames, all of them; Depth Pro raw depth cached by `bev/camera_depth.py` on 4 GPUs, then `bev/camera_to_bev.py`): per frame RANSAC plane on pixels 12–35° below the axis within ±25° azimuth (normal within 25° of camera-down, ≥ 40% inliers, threshold 2% of median distance), scale = H / fitted height, 21-frame rolling median, gaps take the nearest valid scale. Ground fit succeeded on 100% of these frames; median scale ×4.27.

  | 1 min of fifth (radar frames 24000–25199), ±56° | mean / median (m) | near-range ratio C / GT |
  |---|---|---|
  | C, Depth Pro raw scale | 2.008 / 1.809 | 0.25 |
  | **C, Depth Pro + ground plane, H = 1.00 m (handheld train median)** | **1.060 / 0.896** | 1.21 |
  | C, same with H = 1.09 m (fifth's own LiDAR height; reference only, not allowed) | 1.068 / 0.916 | 1.33 |
  | R_GRT | 0.355 / 0.275 | 1.02 |
  | R_CFAR | 0.779 / 0.681 | 0.82 |

- Takeaway: using the train-median H instead of the trace's true height costs nothing here (1.060 vs 1.068), so one H per platform is enough. C is ~3× worse than R_GRT on this (easy for radar) minute and slightly worse than R_CFAR; objects still come out ~20% too far at near range (Depth Pro's error is not a pure scale). Speed: Depth Pro ≈ 2.5 frames/s per A6000 (1536² input), so one full trace (~44k frames) ≈ 5 GPU-hours; projection ≈ 20 ms/frame on one CPU core after vectorising the RANSAC (was 250 ms).

Pre-Fall context: Spring GRT results in `GRT/experiments/results/` are BEV segmentation mIoU on the bike
split and are not comparable to these tables.
