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
| Rain 5 / 25 / 50 / 150 mm/h | path attenuation γ = k R^α | k 1.130, α 0.7125 → 3.6 / 11.2 / 18.3 / 40.1 dB/km, i.e. 0.16–1.8 dB two-way over 22 m | ITU-R P.838-3 Table 5, 77 GHz (mean of H and V) |
| Rain | volume clutter η = π⁵\|K\|²Z/λ⁴, Z = 130 R^0.65 | η = 1.6e-4 R^0.65 m²/m³; clutter-to-noise from the radar equation (Pt 12 dBm, G 10.5 dBi, NF 15 dB, beam 56° × 28°): +12 / +17 / +19 / +22 dB at 2 m, falling as 1/r² | Bertoldo et al. 2018 (Mie, 77 GHz); \|K\|² = 0.93 assumed; system values from the TI AWR1843 / AWR1843BOOST documents |
| Rain | water film on the radome, two-way | 3 / 10 / 18 / 26 dB | Arage et al. 2006: films of 0.06–0.23 mm cut detection range to 56–22% (= 10–26 dB). Which rain rate gives which film is **assumed** |
| Snow 1 / 2.5 / 5 / 10 mm/h | path attenuation | 0.6 dB/km per mm/h (≤ 0.26 dB over 22 m) | Zhang et al. survey (arXiv 2112.08936); Norouzian et al. 2019 measured < 15 dB/km |
| Snow | clutter | rain's relation × 0.18 / 0.93 (ice vs water \|K\|²) | **assumed** (no 77 GHz snow reflectivity found) |
| Snow | slush on the radome, two-way | 0 / 3 / 10 / 18 dB | **assumed**; dry snow / ice is negligible (Arage 2006, Ehrnsperger 2019) |
| Smoke, visibility 200 / 50 / 20 / 5 m | path attenuation only | 5 / 20 / 45 / 90 dB/km (≤ 4 dB over 22 m) | Sensors 21(2):439 (2021), 79 GHz in fire environments: 0.09 dB/m, used as the level-4 value; lower levels scaled, **assumed** |
| Mud / dirt on the radome | cover loss, two-way | 6 / 12 / 30 / 60 dB, plus a phase error per virtual channel (5 / 15 / 30 / 60°, **assumed**) | Kang et al. 2025 (76 GHz, one way): dry dust ≤ 3 dB, drying mud 1.4–5.6 dB, wet mud 11–16.5 dB; Ehrnsperger et al. 2019: 0.4 mm water 14.8 dB |
| All | receiver noise | not attenuated: after scaling the echoes the noise floor (measured per frame from the quietest 10% of range bins) is restored | model choice |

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
- **All of fifth** (tmux `c-fifth`, `scripts/run_c_fifth.sh`, log `data/logs/c_fifth.log`; commit 7f91db9): Depth Pro 43,628 frames in 64 min on 4 A6000s (≈ 4.2 GPU-h); ground fit on 99% of frames; per-frame scale p5 / p50 / p95 = 1.83 / 3.73 / 7.02 (Depth Pro's raw scale drifts a lot between scenes). Results `data/results/chamfer/C_depthpro_ground_fov56/`.

  | outdoor/fifth, ±56°, 43,628 frames | mean / median (m) |
  |---|---|
  | **C, Depth Pro + ground plane (H = 1.00 m)** | **1.777 / 1.534** |
  | R_GRT | 0.999 / 0.535 |
  | R_CFAR | 1.217 / 0.928 |

  In 20 equal blocks (~1.8 min each), C's mean ranges 1.10–2.88 m and is worse than R_GRT in every block; blocks with a larger raw-scale correction (median scale 4.5–5.5) are worse (1.8–2.1 m) than those near 3 (1.3–1.5 m). p90 / p99 = 3.18 / 5.51 m; no empty C frames.
- Takeaway: the provisional clean camera baseline on fifth is **1.78 m**, 1.8× R_GRT's mean and 2.9× its median. The 1-min pilot (1.06 m) was an easy stretch. Still provisional (extrinsics assumed). Next levers, cheapest first: (1) extrinsics from Matt / self-calibration; (2) check whether the error is scale (C vs GT near-range ratio per block) or shape; (3) then run the other 6 test traces (~25 GPU-h; ask first).


### 2026-09-30 (night) — Cosmos-Transfer2.5-2B camera trial on Modal: control config decides whether the scene survives (cloud session; qualitative, no Chamfer yet)
- Setup: Spring's Modal workspace (`polinc`, $122 credit; `cosmos-hf-cache` already holds Transfer2.5-2B, Predict2.5-2B, Reason1-7B, SAM2, GroundingDINO; `huggingface-secret` exists). App `augment/modal_cosmos.py` (image = cosmos-transfer2.5 + `uv sync --extra=cu128 --python 3.10`; Spring's cache mounted read-only and `cp -rs`-copied into a writable per-container HF cache so the pipeline can add Cosmos-Guardrail1 and a newer Predict2.5 `tokenizer.pth`; guardrails on). Inputs (`augment/cosmos_prep.py`): the only fifth footage reachable from the cloud, the 960 px replay preview (`eval/replay_page` video, camera tile 480x270, 1 frame per 1/3 s of walk) -> raw fisheye centre-cropped to 16:9, upscaled to 1280x704, 16 fps; clips `church` (preview frames 5600-5692, 93 frames = one chunk) and `seams` (1700-1885, two chunks). Volume `capstone-cosmos-io:/inputs/trial`, outputs `/outputs/trial/<clip>_<prompt>_<config>/` (+ the edge / depth / seg / mask control videos the pipeline computed from the RGB).
- Cost / speed (measured): one 93-frame chunk at 1280x704, 35 steps = **~17 min on A100-80GB (28 s/step) = ~$0.7**; three chunks run in parallel on three containers. Two launches failed in < 1 min (read-only cache) and cost cents. Stride-4 fifth (118 chunks) => ~33 A100-h => ~$85 per condition with the full model; distilled edge ~$12.
- Control configs (weights ASSUMED, from Spring's smoke/snow specs and the Cosmos cookbook): **A** depth 1.0 with `mask_prompt` "road . sidewalk . cars . buildings . pedestrians . trees" + edge 0.3, guidance 5; **B** edge 1.0 + depth 0.9 + seg 0.9, guidance 7; **C** edge 1.0 + depth 0.9 + vis 0.3, guidance 3. Prompts: clean-prompt control, night, rain, snow (`augment/modal_cosmos.py::PROMPTS`).
- Result (contact sheets `data/cosmos/trial/sheet_*.png` once copied to the server; frames 0 / 45 / 90):
  - **A fails**: the depth control is applied only inside the SAM2 mask (the road), edge 0.3 is too weak, so Cosmos generates a different, plausible street (church, red bus, brick wall gone). Fails the geometry criterion by inspection. The night / rain *looks* are excellent (lamps, wet reflections).
  - **C is an identity map**: the blurred-RGB (`vis`) control dominates; the night output is still daytime. Useless for weather.
  - **B keeps the scene** for all four prompts: church, traffic lights, crosswalk, bus, the walker's shadow stay in place; night = blue hour with lit signals; rain = wet road + haze; snow = white haze, snow on the ground. Defects: the red bus is rendered dark in every B run (seg control gives class, not colour), frame 0 of every B run is under-exposed (first-frame artefact; the `seams` clip checks chunk boundaries), everything is soft because the input is a 480x270 preview.
- Seams (`seams` clip, 186 frames = two chunks, night, B): no visible jump at the chunk boundary (mean brightness 18.5 / 17.3 / 17.5 at frames 92-94, median 17.5); only frame 0 of every run is off (27.1 here = too bright; too dark in the church runs): first-frame artefact of the autoregressive chunking -> prepend a duplicate frame and drop it in production.
- **Q3-lite** (`augment/modal_q3lite.py`, Modal L4, ≈ $0.2): Depth Pro on the same 31 frames (every 3rd, frame 0 skipped) of the input clip and of each output; monocular scale aligned by the median; median relative depth error, and Canny-edge overlap (dilated 3 px): "output edges precise" = fraction of output edges lying on input edges (structure kept?), "input edges recalled" = fraction of input edges present in the output (texture kept?). Reference: consecutive sampled frames of the input (1 s of walk apart) differ by **0.086** median relative depth.

  | output | median rel. depth err | p90 | output edges precise | input edges recalled |
  |---|---|---|---|---|
  | clean B | **0.100** | 0.22 | **0.97** | 0.37 |
  | night B | 0.262 | 0.45 | 0.96 | 0.08 |
  | rain B | 0.380 | 0.50 | 0.98 | 0.19 |
  | snow B | 0.277 | 0.45 | 0.97 | 0.19 |
  | clean A (negative control) | 0.351 | 0.63 | **0.44** | 0.43 |
  | night A | 0.289 | 0.62 | 0.51 | 0.08 |
  | clean C (identity) | 0.058 | 0.11 | 0.96 | 0.77 |

  Reading: with the clean prompt, config B reproduces the input's depth to within the frame-to-frame noise floor (0.10 vs 0.086) and 97 % of its edges lie on input edges → geometry kept; config A is a different scene (0.35, precision 0.44). For night / rain / snow the depth error rises to 0.26–0.38 while edge precision stays ≥ 0.96: the structure is still in place, and the depth error is Depth Pro degrading on dark / hazy images — which is the effect the benchmark is supposed to measure, not a scene change. Low "input edges recalled" for B = the outputs are smoother than the (already soft) input; expected to improve with 1920x1080 frames. This is a proxy: the real Q3 scores against the LiDAR GT on the server (`docs/cosmos-server-runbook.md`).
- Takeaway: the model is usable, the recipe is what matters; **B is the base config for the trial**, A and C are dropped. The decisive Q3 test (Depth Pro on `church_clean_B` vs the real frames -> C Chamfer vs LiDAR GT on the same rows; `calib/self_calibrate.py` edge score) still has to run on the server, on the 1920x1080 frames. Honest label if it ever reaches a table: "Cosmos-Transfer2.5, prompt-based, severity not parameterised, geometry checked by Q3". Spent ~$10 of $122. Notion: "Cosmos trial on Modal - status 9/30 night".

### 2026-09-30 → 10-02 — Degradation sweep: first-order sensor models at 4 severity levels; gated fusion; trained camera model; the decision threshold
- Why: Po-Lin (9/30): evaluation should not wait for anyone; simulate every condition at several severities, up to extreme (Oshkosh's fire apparatus work in very harsh environments). Oshkosh also wants to *see* adaptive weights. Plan changes are in `docs/plan.md` (changelog 9/30).
- Conditions × levels (S1 mild … S4 extreme; the fusion heads train on S2–S3 only, S1 and S4 are unseen): night, rain 5 / 25 / 50 / 150 mm/h, snow 1 / 2.5 / 5 / 10 mm/h, smoke with visibility 200 / 50 / 20 / 5 m, mud / dirt on the sensors. All parameters and sources: `configs/degradation.yaml`; radar rows in the Rule 4 table above. Level 4 is justified by FAA AC 150/5210-19A (ARFF vision systems "useful in 0-ceiling / 0-mile visibility") and NIST (Amon et al. 2008: structure-fire smoke with optical density 5 1/m).
  - **Radar** (`augment/radar_degrade.py`, applied to raw I/Q before GRT via `bev/radar_degraded.py`): path attenuation, cover loss + phase error, rain / snow volume clutter relative to the measured noise floor. Night = clean by construction. The dominant effect is the wet / dirty radome, not the atmosphere.
  - **LiDAR** (`augment/lidar_weather.py`, on the range image before GRT's BEV transform): a return survives if ρ e^(−2αr) / r² ≥ ρ₀ / r₀² (OS0: 35 m on 10%); ρ log-normal (median 0.3, **assumed**); false returns with probability 1 − exp(−g α r), range drawn from e^(−2αr) / r². α: rain 0.334 R^0.64 1/km (LISA, Kilic et al. 2021; Goodin et al. 2019's fit is 30× more pessimistic and was not used), dry snow (15 R + 1) dB/km (Rasshofer et al. 2011), smoke 3.912 / V (Koschmieder; Kim et al. 2001: no wavelength dependence below 500 m). Scatter gains g are **assumed** (3 / 2 / 0.5). Mud = persistent sector occlusion of 30 / 60 / 120 / 180°.
  - **Camera** (`augment/camera_physics.py`, on the pinhole image before the camera model): night = light × 1/8 … 1/512 with shot + read noise (Brooks et al. 2019) and a 30 dB gain limit (**assumed**); smoke = Koschmieder veil with the clean frame's depth; rain = veil exp(−0.312 R^0.67 d) (Halder 2019 / Tremblay 2021) + streaks + drops on the lens; snow = veil (Rasshofer) + flakes; mud = 10 / 30 / 60 / 90% of the lens covered. Rendering parameters are **assumed**. Preview: `data_s4/figures/degradation/camera_outdoor_fifth_10450.png`.
- Data: every 4th GT frame (5 Hz) in a separate data root `data_s4/` (`IQ1M_DATA`, `IQ1M_STRIDE=4`; clean caches are slices of the full ones, `scripts/make_subset_root.py`). Test = outdoor/fifth (10,907 frames); fusion training = the other 6 held-out traces at 2.5 Hz. Other folds and full frame rate: later.
- **Self-calibrated extrinsics** (`calib/self_calibrate.py`, edge alignment of LiDAR depth steps and image edges): handheld, 81 frames of the 3 outdoor test traces: yaw −0.1°, pitch 1.1°, roll 0.2°, t = (0.10, −0.01, −0.08) m; per-trace optima agree (pitch 0.8–1.1°, tx 0.10–0.12 m); the two halves of the frames differ by up to 1° in pitch. Edge score 0.296 vs 0.275 with the all-zero assumption vs 0.245 for mismatched image / LiDAR pairs. Bike (32 frames, 2 traces): all angles within 1.5° of zero, optima scatter by about 1°, consistent with the handheld values (Tianshu: same extrinsics). Camera time offset: the score peaks between 0 and −1 camera frames (< 33 ms). Written to `configs/calibration/camera_lidar.yaml` (yaw 0, pitch 1.0, roll 0.2, t = (0.10, 0, −0.08), status self-calibrated). So the all-zero assumption was nearly right; zero-shot C numbers change little.
- Models recorded side by side (decide the headline from the numbers):
  - Camera: **zero-shot C** = Depth Pro + ground scale + extrinsics; **trained C** = `camnet/` (ResNet-34 FPN → height collapsed to range → polar BEV, 20 M parameters), LiDAR-supervised, trained on GRT's 35 train traces minus 4 for validation, clean images only, 2.5 Hz. BEV caches `camera_bev/tc_*`.
  - Fusion: **U-Net** (run `sweep_v1`, `sweep_tc_v1`) and **gated** head (`sweep_gated_v1`, `sweep_tc_gated_v1`; `fusion/model.py::GatedFusion`: expert per sensor, gate with per-cell weights that sum to 1, absent sensors get weight 0 by construction; expert auxiliary loss 0.3). Modality dropout in training: LiDAR 0.5, camera 0.3, radar 0.15 (never all). Prediction modes CLR, CR, LR, CL, R = a modality ablation of both heads.
- Compute: job queue `scripts/job_queue.py` (tmux `sweep`, GPUs 1–3, 3 CPU jobs; status `data_s4/queue/STATUS.md`, logs `data_s4/logs/jobs/`); estimate ≈ 50 GPU-h in total (approved 9/30: GPUs 1–3 for the day).
- **Result 1, single sensors on fifth (every 4th frame, ±56°, mean Chamfer m; clean R = 1.005, matching the full-rate 0.999):**

  | sensor | condition | clean | S1 | S2 | S3 | S4 |
  |---|---|---|---|---|---|---|
  | R (GRT) | rain | 1.005 | 1.336 | 1.713 | 2.220 | 3.840 |
  | R | snow | 1.005 | 1.091 | 1.133 | 1.280 | 1.742 |
  | R | smoke | 1.005 | 1.003 | 1.010 | 1.043 | 1.119 |
  | R | mud (radome) | 1.005 | 1.389 | 2.191 | 5.526 | 5.592 |
  | L | rain | 0 | 0.576 | 0.871 | 0.991 | 1.154 |
  | L | snow | 0 | 0.853 | 1.082 | 1.219 | 1.319 |
  | L | smoke | 0 | 0.934 | 1.295 | 1.976 | 3.290 |
  | L | mud (sector 30 / 60 / 120 / 180°) | 0 | 0.216 | 1.067 | 3.805 | 5.322 |
  | C trained | night | 0.733 | 0.802 | 0.979 | 1.628 | 1.880 |
  | C trained | rain | 0.733 | 0.742 | 0.875 | 1.072 | 1.574 |
  | C trained | snow | 0.733 | 0.768 | 0.868 | 1.102 | 1.650 |
  | C trained | smoke | 0.733 | 0.956 | 1.515 | 2.422 | 3.875 |
  | C trained | mud (lens) | 0.733 | 1.005 | 1.335 | 1.943 | 3.106 |
  | C zero-shot | night | 1.722 | 1.796 | 1.844 | 1.901 | 2.021 |
  | C zero-shot | rain | 1.722 | 1.903 | 1.988 | 2.120 | 3.242 |
  | C zero-shot | snow | 1.722 | 1.804 | 1.761 | 1.834 | 2.219 |
  | C zero-shot | smoke | 1.722 | 2.034 | 2.015 | 2.150 | 3.819 |
  | C zero-shot | mud (lens) | 1.722 | 2.047 | 2.868 | 4.392 | 4.918 |

  C zero-shot clean = 1.777 with the all-zero extrinsics; its training-trace variants and fusion runs were dropped on 9/30 (Po-Lin), so it only appears here, as the "off-the-shelf model" comparison: 2.3× the trained model on clean and flatter under degradation because it is bad everywhere.

  5.59 m = the metric's value for an empty prediction. L clean = 0 by construction (it is the GT's sensor).
- **Trained camera model** (`camnet`, run `tc_v1`): validation Chamfer 1.13 m (4 GRT train traces kept out, threshold logit > −3.5 chosen there); on fifth **0.733 m mean / 0.523 m median**, i.e. 57% below the zero-shot Depth Pro pipeline (1.722) and below R_GRT (1.005) in clean daylight. Getting there took four training runs: GRT's occ2d objective as is (positive weight 1, 90% BCE, cylindrical range weighting) makes an image model collapse to "nothing occupied" (val Chamfer 2.9 → 6.8 m while the loss falls); weight 8 and weight 16 with half Dice give a geometry-free prior that over-predicts 2.5×. What worked: positive weight 4, 70% BCE, no range weighting, and **the logit threshold and the checkpoint chosen by validation Chamfer** instead of logit > 0 / validation loss. The threshold is a hyper-parameter of the camera model (set on validation traces, never on the 7 held-out traces); R keeps GRT's logit > 0.
- **Radar rain calibration (ablation on 2,727 frames of fifth, clean R 1.004 m):** path attenuation alone 1.008 (5 mm/h) / 1.051 (150 mm/h); clutter alone 1.338 / 2.978; radome film alone 1.145 (3 dB) / 5.293 (26 dB, no output). The first radome values (3 / 10 / 18 / 26 dB two-way, from Arage 2006's 0.06–0.23 mm films) made radar worse than LiDAR in rain, against the reported ~45% detection-range loss at 150 mm/h (≈ 10 dB total). Now 0.5 / 2 / 4 / 8 dB (rain) and 0 / 1 / 3 / 6 dB (snow), marked ASSUMED in `configs/degradation.yaml`; the radar rain / snow variants were recomputed.
- Operations: the machine is a pod with a 60 GiB memory limit; two fusion runs with 50 GB training caches were OOM-killed, and a 50 GB cache on `/tmp` got the pod restarted at 15:56 (tmux and the queue were dead until 22:59). Fusion now trains on every 16th frame of the full data (10,444 frames, 30 GiB) and the four fusion runs go one after the other.
- **Result 2 (10/02), fusion heads on fifth at GRT's decision rule logit > 0 (runs `sweep_tc_v1` U-Net, `sweep_tc_gated_v1` gated; trained C; mean Chamfer m; full tables `data_s4/results/sweep/tables_sweep_tc_v1.md`, curves `data_s4/figures/sweep/{chamfer,recall}_sweep_tc_v1.png`):**

  | scenario | C | R (GRT) | L | U-Net C+R | U-Net L+R | U-Net C+L+R | gated C+R | gated C+L+R | head R-only (U-Net / gated) |
  |---|---|---|---|---|---|---|---|---|---|
  | clean | 0.733 | 1.005 | 0 | 1.045 | 0.005 | 0.002 | 1.078 | 0.002 | 1.139 / 1.059 |
  | night S4 | 1.880 | 1.005 | 0 | 1.134 | 0.005 | 0.008 | 1.104 | 0.006 | 1.139 / 1.059 |
  | rain S4 | 1.574 | 3.840 | 1.154 | 2.203 | 0.005 | 0.004 | 2.990 | 0.005 | 2.628 / 2.927 |
  | snow S4 | 1.650 | 1.742 | 1.319 | 1.594 | 0.015 | 0.015 | 1.761 | 0.020 | 1.768 / 1.729 |
### 2026-10-03 — Availability-aware fusion, Phase 1: filter, observability, quality maps (caches built; training queued)
- Why: Result 3 (10/02) has one consistent failure: the heads do not know when a sensor cannot see (night S4 C+R 0.70 vs radar 0.52; smoke S4 C+L+R 1.45 vs C+R 0.67; 180° LiDAR sector 0.548 vs 0.483). Each sensor hands the head one channel, and an *empty* LiDAR cell looks the same as an *unobserved* one. Plan (Po-Lin, 10/03): Phase 1 = availability evidence computed from the measurements as extra inputs to the existing two heads (no new architecture; S4 stays unseen; radar quality = cheap proxy), Phase 2 = camera semantic channels; learned feature-level fusion is a 10/12 question for Matt. Literature this follows: visibility as an input (Hu et al. 2020, "What You See is What You Get"), quality-steered fusion (Bijelic et al. 2020), availability-aware fusion (Paek & Kong 2025), DROR (Charron et al. 2018).
- **LiDAR filter** (`augment/lidar_filter.py`): DROR's idea in the range image: a return is kept if ≥ k of its 20 angular neighbours (±3 columns, ±1 beam) lie within 0.05 m + 3% of its range; k = 3 below 5 m, 2 below 10 m, 1 beyond. Chosen on three **training** traces (180 frames; never fifth):

  | k rule | clean cells kept | rain S3 false cells removed | snow S3 | smoke S2 | smoke S3 |
  |---|---|---|---|---|---|
  | 3 everywhere | 97.9% | 99.5% | 95.2% | 92.3% | 70.5% |
  | **3 / 2 / 1 (chosen)** | **98.6%** | **99.5%** | **95.2%** | **92.3%** | **70.5%** |
  | 2 everywhere, ±2 beams | 99.1% | 92.5% | 71.7% | 65.0% | — |

  The plan asked for ≥ 99% of the clean cells; that is only reached by a filter that leaves a third of the snow / smoke returns, so 98.6% is accepted and reported (the lost cells are single-return cells at every range, 1.7–4.2%). Dense smoke passes the filter (S3: 30% of the false cells stay): a medium that returns on most beams at one range is a surface to the sensor; observability handles it. All parameters ASSUMED (`configs/degradation.yaml`, `lidar.filter`). Limit: the false returns are our own model's isolated points, so this says nothing about real rain.
- **Observability** (`bev/lidar_observability.py`): re-implements GRT's `Occupancy2D` (beams 51–76, z ∈ [−0.3, 0.6] m, range bin = r cos(alt) // 0.0874) and, **without the filter, reproduces the cached exports bit for bit** (300 rows of fifth: clean, rain S3, smoke S4, mud S2: 0 of 4.7 M cells differ), so occupancy and observability come from the same degraded range image. Per row: `traversed` [256 az × 64 rng] = share of the band's beams whose return lies beyond the cell; per azimuth `ground_ok` (downward beams < −12° return at 0.6–1.5× the expected ground range), `ground_drop` (median of the last 2 s minus now), `reach` (horizontal range still exceeded by 2% of the column's beams). Training trace shadyside.central, FOV columns, 400 rows:

  | LiDAR variant (filtered) | traversed at 2 / 5 / 10 / 15 m | ground_ok | reach, median (m) |
  |---|---|---|---|
  | clean | 0.48 / 0.24 / 0.08 / 0.03 | 0.86 | 9.5 |
  | rain S3 | 0.45 / 0.22 / 0.07 / 0.02 | 0.83 | 9.1 |
  | smoke S2 / S3 / S4 | 0.37 / 0.16 / 0.04 / 0.00 · 0.23 / 0.07 / 0 / 0 · 0.03 / 0 / 0 / 0 | 0.78 / 0.68 / 0.32 | 7.7 / 5.4 / 2.4 |
  | mud S3 (120° sector) | 0.05 / 0.02 / 0.01 / 0.00 | 0.11 | 0.0 |

  Caveat found while building it: in clean air most near-horizontal beams of the OS0 return nothing (open street), so `traversed` is low at long range even when the space is free (0.03 at 15 m); a beam without a return is ambiguous by itself. The per-azimuth cues (`ground_ok`, `reach`) are what separates "clear but empty" from "blocked", which is why they were added to the plan's single map.
- **Camera quality** (`bev/camera_quality.py`): per azimuth, from the degraded cylindrical frame the camera model sees: brightness, mean |gradient| in the lower image (near) and in the horizon band (far). 256 rows of fifth: clean 117 / 109 / 124; night S1 / S3 / S4 brightness 117 / 61 / 32; smoke S2 / S4 far contrast 32 / 2 (near 66 / 13); rain S4 135 / 76 / 67; mud S3 95 / 54 / 62.
- **Heads** (`fusion/dataset.py`, `fusion/model.py`): inputs 7 → 17 channels (LiDAR traversed, ground_ok, ground_drop, reach; camera brightness, contrast near / far; radar proxy = share of FOV cells with prob > 0.5 and mean prob; range coordinate); each expert reads only its own sensor's channels, the gate reads all. Training adds **azimuth mixing**: with probability 0.3 the LiDAR and camera of a second training scenario replace the first inside a random 20–150° sector (local failures from real degraded outputs). New held-out scenarios: `smokeplume_s4` (smoke S4 in a 60° sector, clear elsewhere) and `night4_lsector3` (camera dark and LiDAR blocked 120° at once). Runs `avail_gated_v1`, `avail_unet_v1` (`configs/fusion/avail_*.yaml`, `scripts/avail_jobs.py`: train → validation thresholds → predict).
- Regression check: with `inputs: base` the changed code reproduces `sweep_tc_gated_v1t` per-frame Chamfer exactly (1,000 frames of fifth, clean and sector 120°). Baseline for the trust-map criterion from the same run: in the 120° blocked sector the *old* gated head still gives the LiDAR a weight of 0.111 (outside 0.508); the criterion for the new head is ≤ 0.05.
- Pass criteria (fixed before training, plan 1.6): night S3 / S4 C+R ≤ 1.10 × R; smoke S4 C+L+R ≤ 1.10 × C+R; sector 180° C+L+R ≤ C+R; no regression > 3% on the rows that hold today; LiDAR weight inside the blocked sector ≤ 0.05, inside the smoke plume beyond 2× visibility ≤ 0.2, camera weight at night S4 ≤ 0.05. Evaluated by `eval/avail_report.py`.
- **Result, gated head (`avail_gated_v1`, 10/03 14:42; 12,000 steps at 1.1 it/s, validation thresholds CLR −3, LR −3, CL −4, CR −4, R −4; `data_s4/results/sweep/avail_report_avail_gated_v1.md`, `data_s4/figures/sweep/trust_avail_gated_v1.png`). 10 of 19 criterion rows pass; the three headline failures move but do not close:**

  | criterion (fifth, mean Chamfer m) | old gated (10/02) | **new** | limit | pass |
  |---|---|---|---|---|
  | night S3 / S4: C+R ≤ 1.10 × R (0.518) | 0.637 / 0.703 | **0.575 / 0.645** | 0.569 | no (S3 by 0.006) |
  | smoke S4: C+L+R ≤ 1.10 × C+R | 1.452 (C+R 0.674) | **1.698** (C+R 0.553) | 0.608 | **no, worse** |
  | LiDAR sector 180°: C+L+R ≤ C+R | 0.548 (C+R 0.483) | **0.508** (C+R 0.468) | 0.468 | no |
  | no regression (10 rows) | — | 9 of 10 (rain S2 C+R 0.702 vs limit 0.692) | +3% | mostly |
  | LiDAR weight inside the blocked sector, 60° / 120° / 180° | — / 0.111 / — | 0.086 / 0.054 / 0.041 | ≤ 0.05 | 180° only |
  | LiDAR weight inside the smoke plume beyond 2× visibility | — | 0.279 | ≤ 0.20 | no |
  | camera weight at night S4, C+R | — | 0.267 | ≤ 0.05 | no |

  Other rows (old → new): smoke S3 C+L+R 0.473 → **0.381**, sector 60° 0.271 → **0.220**, sector 120° 0.450 → **0.403**, mud S3 / S4 C+L+R 3.00 / 4.77 → **2.03 / 3.20**, rain S4 C+R 1.703 → 1.527, clean C+L+R 0.085 → 0.005, clean C+R 0.483 → 0.468; snow S4 C+R 0.756 → 0.770. Held-out local / double failures: smoke plume (60°, S4) C+L+R 1.051 vs C+R 0.510; night S4 + 120° blocked LiDAR: C+L+R 0.519, C+R 0.645, L+R 0.437, R 0.552.
- **Filtered LiDAR alone** (`L/f_*`, fifth): rain S3 0.991 → **0.033**, rain S4 1.154 → **0.225**, snow S4 1.319 → 0.970, smoke S2 1.295 → 0.751, but smoke S3 / S4 1.976 / 3.290 → 2.134 / 3.880 (the filter leaves the dense near shell and removes what little lay beyond), mud unchanged, clean 0.003. So with a 20-line filter the LiDAR's rain damage in our model is gone (Table 3's rain / snow rows are LiDAR-oracle rows again); its smoke damage is not.
- Reading:
  1. **The trust maps now show *where* each sensor is believed, and the geometry is right**: inside a blocked sector the LiDAR weight is 0.04–0.09 and the radar takes over (the sector is visible as a wedge in the map); in smoke S3 the LiDAR weight falls with range and the radar rises beyond ~10 m; in smoke S4 the LiDAR keeps ~0.9 only within 5 m; in the plume the wedge is visible but the LiDAR still holds 0.28–0.49 inside it. This is the figure Oshkosh asked for, and it did not exist before.
  2. **Why the Chamfer criteria still fail: the fused logit is a convex combination of expert logits.** Where the LiDAR expert is confidently empty and keeps a weight of 0.3–0.5 (smoke S4 beyond 5 m, the plume), half of a very negative logit cancels the radar's detections and the fused map goes empty. The weight has to be near 0, not merely low; the learned gate gets there for the blocked sector (reach = 0, trained via mud S2 / S3) but only half-way for smoke S4 (reach 2.4 m is between the trained smoke S3, 5.4 m, and the blocked sector, 0). At night S4 the camera keeps 0.27 of the weight for the same reason (brightness 32 is beyond the trained S3's 61). The availability inputs are used, the mapping from them to weights is not sharp enough beyond the training range.
  3. Smoke S4 is also worse in absolute terms because the filtered cache is a worse LiDAR there (L alone 3.29 → 3.88): the filter removed sparse true returns beyond the shell. Not a fusion effect.
  4. Candidates, in order (all keep the two heads): **(a) gate supervision** — a loss that pushes each cell's weight toward the expert that is right there (Tier 1 of the plan, ≈ 4 GPU-h): targets exactly "weight near 0 where the expert is wrong", including beyond the trained severities; **(b) a hard availability mask** — LiDAR weight := 0 beyond the column's `reach` when `ground_ok` is low, camera := 0 below a brightness floor (no training; two thresholds that would have to be chosen on validation); (c) train on S4 (gives the numbers up, loses the beyond-training claim). Po-Lin decides; (a) is the plan's stated next lever.
- **Gate supervision, first attempt (`avail_gated_gs_v1`, 10/04; approved by Po-Lin 10/03; 4.2 GPU-h): failed, 0 of 19 criteria.** Loss: per FOV cell, cross-entropy between the gate's weights and softmax(−BCE of each present expert / 0.5), occupied cells weighted 10×, weight 0.5 (`fusion/train.py::gate_loss`). Result: the mean weights are 0.33 / 0.33 / 0.33 in every scenario, including inside a blocked sector (0.34 / 0.32 / 0.33, was 0.054 LiDAR before) — yet the per-cell maps are sharp (std 0.23, cells at 0 and 1): the gate learned a scattered per-cell choice unrelated to availability. Cause: in the ~98% of cells that are empty every expert is equally right, so the target is a near-tie decided by noise, and the fused loss cannot correct a choice between experts that agree. Chamfer: mostly worse than `avail_gated_v1` (sector 60° / 120° / 180° 0.397 / 0.560 / 0.621 vs 0.220 / 0.403 / 0.508; night S3 / S4 0.625 / 0.712), better only where every sensor is bad (mud S3 / S4 1.85 / 2.50, smoke plume 0.98). The Table 5 scoring of this run was stopped. A second attempt would supervise only cells where the experts *disagree* (error spread above a margin); not run.
- **U-Net reference with the same inputs (`avail_unet_v1`, 10/04; `avail_report_avail_unet_v1.md`), old → new:** night S3 / S4 C+R 0.778 / 1.054 → **0.671 / 0.720**, LiDAR sector 180° C+L+R 0.538 → **0.468 ≤ C+R 0.518 (criterion 3 passes)**, sector 60° / 120° 0.261 / 0.450 → 0.210 / 0.377, smoke S3 0.529 → 0.411, mud S3 / S4 2.28 / 4.14 → 1.88 / 3.25, rain S4 C+R 1.499 → 1.331; but smoke S4 C+L+R 1.432 → 1.753 and the no-LiDAR rows regress (clean C+R 0.480 → 0.518, snow S1–S3 +5%): 7 of 14 rows pass. Both heads tell the same story: the availability inputs fix the *blocked sector* (where the training contained the failure) and help at night, and neither closes smoke S4 or night S4 beyond the trained severity.
- **Hard availability mask on the gated head (`avail_gated_v1m`, 10/05; approved by Po-Lin 10/04; ≈ 2.6 GPU-h; `fusion/pick_mask.py`, `fusion/model.py::GatedFusion.parts`): 15 of 19 criteria (was 10).** Same checkpoint as `avail_gated_v1`, no training. At prediction time an expert is marked absent per cell where the measurement says it cannot see: LiDAR in cells beyond the column's `reach` + margin when the column's `ground_ok` < floor; camera in columns darker than a brightness floor. Chosen on the validation frames of the training traces (500 frames, at the run's thresholds): LiDAR floor / margin by the mean C+L+R Chamfer over clean, smoke S3, sector S3, mud S2 → **ground_ok < 0.3, margin 3 m** (mean 0.307 → 0.306; sector S3 0.415 → 0.381 bought with clean 0.007 → 0.015 and mud S2 0.429 → 0.446); camera floor by the mean C+R over clean, night S2, night S3 → **brightness < 0.15** (0.458 → 0.457). Decision thresholds re-chosen with the mask active: unchanged (CLR −3, LR −3, CL / CR / R −4). The validation gain was nearly nil, so the held-out result below was not expected (the S4 levels where it acts are absent from validation by design). `data_s4/results/sweep/avail_report_avail_gated_v1m.md`, `data_s4/figures/sweep/trust_avail_gated_v1m.png`.

  | criterion (fifth, mean Chamfer m) | `avail_gated_v1` | **+ mask** | limit | pass |
  |---|---|---|---|---|
  | night S3 / S4: C+R ≤ 1.10 × R (0.518) | 0.575 / 0.645 | **0.568 / 0.588** | 0.569 | S3 yes, S4 no |
  | smoke S4: C+L+R ≤ 1.10 × C+R | 1.698 | **1.450** (C+R 0.553) | 0.608 | no |
  | LiDAR sector 180°: C+L+R ≤ C+R | 0.508 | **0.469** (C+R 0.471) | 0.471 | **yes** |
  | no regression vs 10/02 (10 rows) | 9 of 10 | 9 of 10 (rain S2 C+R 0.702 vs 0.692, unchanged) | +3% | mostly |
  | LiDAR weight inside the blocked sector, 60° / 120° / 180° | 0.086 / 0.054 / 0.041 | **0.013 / 0.007 / 0.005** | ≤ 0.05 | **yes** |
  | LiDAR weight inside the smoke plume beyond 2× visibility | 0.279 | **0.179** | ≤ 0.20 | **yes** |
  | camera weight at night S4, C+R | 0.267 | **0.061** | ≤ 0.05 | no (by 0.011) |

  Against `avail_gated_v1` instead of the 10/02 run (the report the queue writes, `--ref avail_gated_v1`) the count is also 15: rain S2 passes and sector 60° fails (0.220 → 0.254). Other rows: smoke plume S4 C+L+R 1.051 → **0.940** (C+R 0.512), night S4 + 120° sector C+L+R 0.519 → **0.455**, C+R 0.645 → 0.588, smoke S4 L+R 2.242 → 1.522, mud S3 / S4 C+L+R −4%; **costs at mild partial failures**: sector 60° (S1) C+L+R 0.111 → 0.165, sector 120° (S2) 0.220 → 0.254, mud S1 0.113 → 0.162, mud S2 0.418 → 0.451, and every clean-LiDAR row +1–2 mm (0.005 → 0.007; CL 0.015 → 0.030). Rows without LiDAR or camera change are identical.
- Reading:
  1. The mechanism of 10/03 reading 2 is confirmed: the learned gate already *knew* where the LiDAR was blind (the trust map had the wedge) but left it 0.04–0.28 of the weight, and a confidently empty expert at that weight cancels the radar. Forcing that weight to 0 closes the 180° sector and the smoke plume weight, and moves night S4 from 0.645 to 0.588 — without training on S4.
  2. The mask is blunt: it also cuts LiDAR cells that were fine at S1 / S2 (a 60° sector, light mud), where the learned gate alone was better. A softer rule (mask only when the gate already gives the expert < 0.3) or a per-level margin are the obvious next steps, chosen on validation like this one.
  3. Smoke S4 remains the failure (1.45 vs 0.61 allowed): the mask only removes *unobserved* cells; the false smoke returns that survive the filter are within `reach`, so the LiDAR is observed and confidently wrong there. Night S4 misses by 0.019 m because at S4 (mean brightness 32 / 255 ≈ 0.13) part of the columns stay above the 0.15 floor chosen on S2 / S3 (camera weight 0.061 left).
- **Error split of smoke S4 (`eval/fp_diagnosis.py`, every 4th row of fifth; `data_s4/results/sweep/fp_smoke_s4.md`, `fp_smokeplume_s4.md`).** Chamfer = (pred→GT + GT→pred) / 2; "spurious" = predicted cell > 1 m from any GT cell.

  | smoke S4 | Chamfer | pred→GT | GT→pred | spurious share 0–5 / 5–10 / 10–23 m | spurious cells also in the LiDAR input |
  |---|---|---|---|---|---|
  | C+L+R, no mask | 1.691 | 2.182 | 1.199 | 0.66 / 0.10 / 0.18 | 0.92 |
  | C+L+R, hard mask | 1.442 | 2.001 | 0.883 | 0.65 / 0.15 / 0.22 | 0.87 |
  | C+R, hard mask | 0.560 | 0.820 | 0.299 | 0.05 / 0.20 / 0.38 | — |
  | L filtered / unfiltered | 3.883 / 3.292 | 2.977 / 2.918 | 4.790 / 3.666 | 0.75 / 0.00 / 0.00 · 0.75 / 0.80 / 0.00 | — |

  The fused C+L+R error under smoke S4 is mostly **false positives within 5 m that come from the LiDAR input**: the dense near shell of smoke returns (median reach 2.4 m) survives the filter (which removes the sparse 5–10 m returns) and the gate gives the LiDAR ~0.9 there. The mask's gain is on the other term (misses 1.20 → 0.88 m: far radar detections no longer cancelled). Same in the smoke plume (C+L+R pred→GT 1.58 m, 84% of the spurious cells in the LiDAR input). So no gate or mask rule can close smoke S4: the shell is observed, not unobserved. The lever is the LiDAR side (e.g. treat returns at the reach edge of a column whose ground beams are gone as the medium), not tried.
- **Soft mask (`avail_gated_v1s`, 10/05; Po-Lin: run the prediction if validation prefers it; ≈ 4.5 h on one GPU for 20 scenarios): an expert is marked absent only where the measurement says so *and* the gate's own weight for it is below τ** (`mask.json: gate_below`). Validation grid ground floor {0, .3, .5} × margin {0, 3} × τ {0.2, 0.35, 0.5, 1.0}, LiDAR scenarios now including sector S2 (mild failures): mean C+L+R 0.296 without mask (the best τ = 1.0 entry, i.e. the hard masks lose to no mask once sector S2 is in) vs **0.285 at ground_ok < 0.3, margin 3 m, τ = 0.2** (sector S2 0.252 → 0.248, S3 0.415 → 0.382, mud S2 0.429 → 0.412, clean 0.007 → 0.008); camera floor 0.25 (C+R 0.458 → 0.456). Thresholds unchanged. **12 of 19 criteria** (`avail_report_avail_gated_v1s.md`):

  | fifth, mean Chamfer m | no mask (`v1`) | hard (`v1m`) | **soft (`v1s`)** |
  |---|---|---|---|
  | sector 60° / 120° / 180° (S1 / S2 / S4) C+L+R | **0.111** / 0.220 / 0.508 | 0.165 / 0.254 / **0.469** | 0.128 / 0.224 / **0.470** (C+R 0.468: misses by 0.002) |
  | sector S3, mud S1 / S2 C+L+R | 0.403 · 0.113 / 0.418 | 0.390 · 0.162 / 0.451 | **0.382 · 0.116 / 0.405** |
  | smoke S4 / smoke plume C+L+R | 1.698 / 1.051 | **1.450 / 0.940** | 1.644 / 1.030 |
  | night S3 / S4 C+R | 0.575 / 0.645 | **0.568 / 0.588** | 0.571 / 0.640 |
  | night S4 + sector S3 C+L+R | 0.519 | **0.455** | 0.475 |
  | weights: LiDAR in sector S2 / S3 / S4; plume; camera night S4 | 0.086 / 0.054 / 0.041; 0.279; 0.267 | 0.013 / 0.007 / 0.005; 0.179; 0.061 | 0.050 / 0.020 / 0.008; 0.266; 0.245 |
  | criteria passed | 10 | **15** | 12 |

  Reading: the two masks split the rows. The soft mask is best of the three wherever the failure is within the trained range (sector S2 / S3, mud S1 / S2) and nearly recovers the mild unseen sector S1, while keeping the 180° gain; it loses the hard mask's gains beyond the trained range (smoke S4, plume, night S4), because there the gate still gives the failed sensor 0.25–0.3 on average, above τ. Validation prefers the soft mask because it contains no S4 by design; the held-out S4 rows prefer the hard one. Which to report as *the* method is a choice about the claim (worst case vs no harm on mild failures), not a validation result; both are reported as ablations of the same checkpoint.
- **LiDAR filter v2: near-range coherence test (10/05; `augment/lidar_filter.py` `near`, `augment/filter_check.py`; caches `g_*`).** Po-Lin: keep both masks as ablations and fix smoke S4 at the source. The dense smoke shell passes DROR because it is numerous; its ranges are incoherent. Below `r_m` a return now also needs `k` agreeing neighbours in a ±`cols` × ±1-beam window. Chosen on the three training traces (180 frames) by a rule fixed beforehand, the lowest mean BEV Chamfer vs clean over clean, rain S3, snow S3, smoke S2, smoke S3 (`data_s4/results/sweep/filter_check.md`, `filter_check2.md`; the first grid's best was at its edge, so a second grid followed):

  | setting | mean | clean: Chamfer, cells kept (all / < 5 m) | rain S3 | snow S3 | smoke S2 | smoke S3 (Chamfer, false cells removed) |
  |---|---|---|---|---|---|---|
  | old (k 3 / 2 / 1) | 0.881 | 0.003, 0.985 / 0.977 | 0.066 | 0.633 | 0.996 | 2.708, 0.707 |
  | **< 3 m: ≥ 20 of 38 neighbours (±6 col)** | **0.254** | 0.006, 0.929 / 0.857 | 0.010 | 0.015 | 0.120 | 1.118, 1.000 |

  After the choice, S4 on the same training traces (information only): smoke S4 false cells removed 0.448 → 0.938 (L-alone Chamfer 4.86 → 5.09: almost no true returns left either way), rain S4 0.354 → 0.013, snow S4 1.245 → 0.034. **Sensitivity test** (`--corr-block`, `filter_check_corr_*.md`): our smoke model draws every false range independently, which is exactly what the test exploits, so the false returns were redrawn once per block of beams (±5 cm jitter), i.e. clumpy smoke. Smoke S3 false cells removed, old → new: independent 0.71 → 1.00; 2×1 blocks 0.64 → 1.00; 4×2 0.44 → 0.99; 8×4 (1.4° × 2.8°) 0.29 → 0.98. Most of the gain survives moderate clumping; a coherent smoke "wall" wider than the window would pass, as it is a surface to the sensor. Cost stays on clean near cells (−14% within 5 m, Chamfer +3 mm).
- **Plan 10/06 (Po-Lin): residual-on-radar head first, then the filter; feature-level fusion only as a 10/12 question.** Reason found in the numbers: in clean + S1–S3, C+R beats both single sensors in 12 of 16 rows; the four misses are trained levels (night S3 +11%, smoke S2 +2%, S3 +4%, mud S3 +3%), and the head's own radar path (R mode 0.552) is already worse than GRT radar alone at its validation threshold (0.518), so no gate can reach "C+R ≤ R" where the camera is useless. `GatedFusion(residual=True)`: every expert is anchored on radar's own logit, base = logit(p_R) − logit(τ_R), z_m = base + δ_m with δ_m zero-initialised, and the gate has a 4th option "keep radar". τ_R = 3.5 / 255: `eval/radar_threshold.py export` keeps uint8 > round(0.01 × 255) = 3, so the radar's effective threshold sits between 3/255 and 4/255 (with 0.01 the identity check was off by 4.5%). **Identity check:** the untrained head in R mode at logit 0 scores 0.5217 m on 500 frames of fifth, radar alone (`t_clean`) 0.5217 m. Runs: A `avail_resid_v1` (f_ caches, vs `avail_gated_v1`: the residual), B `avail_resid_g1` (g_ caches, vs A: the filter); thresholds on validation with the grid {+2 … −6}. Criteria fixed now: C+R ≤ min(R, C) in ≥ 15 of the 16 clean + S1–S3 rows (now 12); C+L+R rows of the 10/03 criterion 4 within +3% of `avail_gated_v1`; B vs A lower smoke S2 / S3 C+L+R, clean / rain / snow within +3%; S4 rows and the 19-row report are reported, not targets (Po-Lin: S4, never trained on, may be worse).
- **Run A `avail_resid_v1` (10/06; train 0.6 it/s on a GPU shared with another pod, ≈ 16 h wall; thresholds on validation: CR −4, CLR / LR / R −3, CL −6; `eval/claim_report.py` → `data_s4/results/sweep/claim_report_avail_resid_v1.md`, `avail_report_avail_resid_v1.md`). Criterion 1 not met: 13 of 16 (was 12); criterion 2 not met.**

  | C+R, fifth (m) | R alone | C alone | `avail_gated_v1` | **`avail_resid_v1`** |
  |---|---|---|---|---|
  | clean | 0.518 | 0.733 | 0.468 | **0.453** |
  | night S1 / S2 / S3 | 0.518 | 0.80 / 0.98 / 1.63 | 0.474 / 0.499 / 0.575 | **0.458 / 0.487** / 0.638 ✗ |
  | rain S1 / S2 / S3 | 0.81 / 1.25 / 1.52 | 0.74 / 0.88 / 1.07 | 0.574 / 0.702 / 0.859 | **0.539 / 0.659 / 0.792** |
  | snow S1 / S2 / S3 | 0.64 / 0.61 / 0.63 | 0.77 / 0.87 / 1.10 | 0.512 / 0.522 / 0.572 | **0.500 / 0.508 / 0.551** |
  | smoke S1 / S2 / S3 | 0.51 / 0.51 / 0.51 | 0.96 / 1.52 / 2.42 | 0.480 / 0.516 / 0.528 | 0.489 / 0.534 ✗ / 0.573 ✗ |
  | mud S1 / S2 / S3 | 0.61 / 1.02 / 6.94 | 1.01 / 1.34 / 1.94 | 0.590 / 0.973 / 1.993 | **0.563 / 0.894 / 1.852** |
  | mean over the 21 condition × level rows (best single sensor per row: 0.869) | | | 0.801 | **0.778** |

  C+L+R regresses where the LiDAR is clean or in rain: clean 0.005 → 0.011, rain S2 / S3 / S4 0.006 / 0.007 / 0.010 → 0.039 / 0.077 / 0.139 (radar rain clutter now leaks into the fused map at the shared CLR threshold −3); sector S3 0.403 → 0.365, sector 180° 0.508 → 0.448 (≤ its C+R 0.453, criterion 3 of 10/03 now passes), full dropout 0.462 → 0.440. S4 C+R: rain 1.527 → 1.360, snow 0.770 → 0.736, night 0.645 → 0.688, smoke 0.553 → 0.605. The weight read-out (radar = R + "keep") is not comparable with the old head's (LiDAR weight in a blocked sector 0.14–0.19, but each expert is now radar + a correction).
- **Diagnosis on validation (500 frames of the training traces; `eval/resid_threshold_check.py`):** the gate gives the "keep radar" option only 0.01–0.07 of the weight in every scenario, so the fallback the design relies on is almost unused. Reason: the head is trained with BCE (positive weight 1), under which radar's own operating point (logit 0 = prob > 3.5/255, chosen for Chamfer) is far too positive; the experts learn corrections that push everything down (R mode at logit 0: 1.27 m on validation, at −3: 0.45 m) and the per-mode threshold compensates. My first explanation, that the global threshold breaks the fallback, was wrong: a weight-aware threshold (occupied ⇔ fused > t (1 − w_keep)) is worse on validation (C+R mean 0.602 vs 0.583; better only at night S3 0.448 vs 0.486). On validation the camera already hurts at the *trained* night S3 (C+R 0.486 vs R mode 0.448; radar alone 0.434 on its 1,000 validation frames), so the night / smoke misses are a gate problem, not only extrapolation. Open: make the training objective agree with the decision rule (e.g. calibrate the radar anchor inside the loss, or penalise corrections so the head deviates from radar only where it pays), or combine the residual head with the camera mask of `v1m`; for Po-Lin to choose.
- **Run B `avail_resid_g1` (10/07; same head on the filter-v2 caches `g_*`; thresholds CR −4, CLR −3; `claim_report_avail_resid_g1.md`).** Criterion 1: 13 of 16, the same three misses (night S3 0.656, smoke S2 0.537, smoke S3 0.576); mean C+R over the 21 rows **0.763** (A 0.778, old head 0.801, best single sensor per row 0.869). Criterion 3 (filter, B vs A), C+L+R:

  | C+L+R, fifth (m) | `avail_gated_v1` | A `avail_resid_v1` | **B `avail_resid_g1`** |
  |---|---|---|---|
  | smoke S2 / S3 | 0.118 / 0.381 | 0.118 / 0.374 | 0.117 / **0.354** |
  | **smoke S4** | 1.698 | 1.703 | **0.919** |
  | **smoke plume S4** | 1.051 | 1.111 | **0.672** |
  | rain S1 / S2 / S3 / S4 | 0.005 / 0.006 / 0.007 / 0.010 | 0.012 / 0.039 / 0.077 / 0.139 | 0.021 / 0.065 / 0.105 / 0.121 |
  | clean, snow S1–S3 | 0.005, 0.007–0.014 | 0.011, 0.014–0.021 | 0.013, 0.016–0.024 |
  | sector 180° / full dropout | 0.508 / 0.462 | 0.448 / 0.440 | 0.448 / 0.430 |

  Smoke rows meet the criterion (lower), and the filter roughly halves the smoke S4 error that no mask could touch (1.70 → 0.92; the S4 smoke shell is gone). Clean / rain / snow do not (rain S1–S3 +26–75% on top of A's regression; clean and snow move by < 5 mm): the filter drops ~14% of the near clean returns, which leaves more room for the radar clutter that the residual head already lets through in rain. Reading of A + B: the filter is worth keeping for the C+L+R robustness claim (smoke); the residual head as trained does not deliver claim 1 and costs C+L+R in rain — its training objective is the next thing to fix (see the diagnosis above).

### 2026-10-02 — Class-aware Table 5, Stage A: occupancy localizes, the camera names (clean camera, shipped labels)
- Why: Po-Lin (10/02): the camera looks only moderately useful for occupancy but should be very useful for detection because it carries semantics; can we show it? Chamfer is class-agnostic and Table 5's student names clusters by footprint size, so nothing measured it. Plan `Class-aware Table 5` (approved 10/02); segmentation itself cannot be the test because GRT's semseg labels come from the camera.
- Method (`detect/camera_labels.py`, `detect/occ_to_boxes.py --classifier`): clusters as before (occupancy → connected components); each cluster's occupied cells are lifted to GRT's BEV band (0.8–1.7 m above ground, 5 heights), projected into the fisheye image with the self-calibrated extrinsics and read in I/Q-1M's shipped 2D labels `_camera/segment` (160×160, 30 Hz, nearest camera frame). Near clusters claim their label cells first (occlusion). Classifiers: `size` (footprint rule, unchanged; reproduces the stored numbers exactly), `camera` (most frequent label of the cluster; < 5 free label cells → size rule; that happens for 0.5% of the clusters), `size+camera` (both agree). Nothing was tuned on fifth. Extra metric `located@r`: a teacher box has *any* cluster within r, i.e. the localization ceiling of a student.
- **Label verification (A1):** the id → class mapping is not in roverd / nrdk. Teacher boxes (< 15 m) projected into the label grid: id 4 covers 44% of the cells inside 400 pedestrian boxes vs 0.2% in the same box moved 3 m sideways; id 7 covers 87% of car boxes (78% of trucks) vs 17% aside. By eye on the overlays (`data_s4/figures/table5_class/overlay_outdoor_fifth_*.jpg`): 1 flat, 2 nature, 3 object, 4 person, 5 sky, 6 structure, 7 vehicle. So person → VRU, vehicle → vehicle; the projection and the "1920×1080 squashed to 640×640, then /4" geometry hold. Bicycles (71 boxes) are labelled structure / vehicle / person about equally, so the VRU numbers are pedestrians in practice.
- **Result on fifth (3,391 frames, 2,530 VRU + 2,365 vehicle teacher boxes, whole ±56° FOV; `data_s4/results/sweep/boxes_outdoor_fifth_class.json`, 34 students × 3 classifiers):**

  | student (position from) | located@1 m VRU / veh | VRU R@1 m: size → camera | VRU P@2 m: size → camera | vehicle R@2 m: size → camera | vehicle P@2 m: size → camera |
  |---|---|---|---|---|---|
  | R, GRT logit > 0 | 0.39 / 0.12 | 0.33 → 0.23 | 0.16 → **0.83** | 0.04 → **0.34** | 0.07 → **0.72** |
  | R, prob > 0.01 | 0.43 / 0.31 | 0.16 → 0.14 | 0.07 → 0.25 | 0.53 → 0.45 | 0.24 → 0.49 |
  | L clean | 0.80 / 0.40 | 0.66 → 0.36 | 0.10 → 0.31 | 0.26 → **0.68** | 0.19 → 0.53 |
  | C trained | 0.20 / 0.17 | 0.02 → 0.10 | 0.02 → 0.06 | 0.28 → 0.30 | 0.22 → 0.40 |
  | C+R, U-Net logit > 0 | 0.39 / 0.12 | 0.34 → 0.24 | 0.15 → **0.86** | 0.03 → 0.38 | 0.07 → 0.72 |
  | C+R, U-Net thresholded | 0.46 / 0.35 | 0.16 → 0.16 | 0.06 → 0.12 | 0.58 → 0.52 | 0.25 → 0.52 |
  | C+R, gated thresholded | 0.45 / 0.34 | 0.13 → 0.16 | 0.06 → 0.27 | 0.57 → 0.51 | 0.25 → 0.48 |
  | C+L+R clean, U-Net thresholded | 0.82 / 0.40 | 0.68 → 0.36 | 0.09 → 0.27 | 0.27 → 0.68 | 0.19 → 0.52 |
  | C+L+R, LiDAR sector 60°, U-Net thr. | 0.63 / 0.34 | 0.46 → 0.28 | 0.10 → 0.31 | 0.28 → **0.61** | 0.19 → 0.56 |
  | C+L+R, LiDAR sector 120°, U-Net thr. | 0.49 / 0.27 | 0.30 → 0.22 | 0.10 → 0.42 | 0.31 → 0.53 | 0.21 → 0.62 |
  | C+L+R, full LiDAR dropout, U-Net thr. | 0.50 / 0.30 | 0.23 → 0.19 | 0.09 → 0.30 | 0.46 → 0.53 | 0.24 → 0.59 |

  `size+camera` raises precision further (vehicles 0.67–0.94) at a large recall cost (R logit > 0: vehicle R@2 m 0.03) and is not the useful variant.
- **Against the criteria fixed before the run:** (1) *VRU precision@2 m ≥ 2× the size rule*: **met by every student** (2.0× … 5.7×; position from GRT radar: 0.16 → 0.83). (2) *≤ 20% relative VRU recall loss*: met only by the thresholded no-LiDAR students (R prob > 0.01 −12%, C+R U-Net 0%, gated +23%); **not met** for R logit > 0 (−30%), L (−45%) and C+L+R under sector occlusion (−39% / −27%). (3) *Vehicle recall@2 m above the size rule's*: met where the size rule was weak (R logit > 0 0.04 → 0.34, L 0.26 → 0.68, C+L+R sector 60° 0.28 → 0.61), not for the thresholded radar-type students where the size rule already worked (0.53–0.58 → 0.45–0.52). So Po-Lin's intuition holds for *naming*: the camera turns a 6–16% precise pedestrian list into a 25–86% precise one and finds 2.5–9× more vehicles from LiDAR / logit > 0 occupancy; it costs a quarter to a half of the pedestrians, which is reported, not tuned away.
- Checks: **null test** (camera yawed by 10°): VRU precision falls back to the size rule's (R logit > 0: 0.16, = size 0.16; L 0.07) and recall to 0.05 / 0.09, so the gain is the image content, not the selection of fewer clusters; for vehicles the null is weak (R logit > 0 precision 0.66 vs 0.72: parked cars line the street, a 10° shift still lands on a vehicle). **Near range (< 12 m):** R logit > 0 VRU 0.55 → 0.39 recall, 0.23 → 0.89 precision; L 0.68 → 0.53, 0.18 → 0.59; R prob > 0.01 0.18 → 0.22, 0.14 → 0.54: the recall loss shrinks (L −45% → −22%) but does not vanish.
- Reading: (a) **Localization and naming are different jobs with different best sensors**: the trained camera alone localizes 20% of the pedestrians within 1 m (L 80%, R 39–43%) and stays at 0.10 recall even when it names its own clusters, while as a *namer* of radar clusters it is 83% precise. (b) Where the recall goes: inside 0.6-shrunk teacher pedestrian boxes only 44% of the label cells are `person` (160×160 labels: 0.69° per cell, a pedestrian at 15 m is 2–3 cells wide; ~1° extrinsics; ≤ 33 ms camera / LiDAR offset on moving people), so the most-frequent-label rule often votes for the background. (c) L + camera is *less* precise than R + camera (0.31 vs 0.83), against the expectation written in the plan: the LiDAR BEV yields 4× more small clusters (2,287 camera-VRU clusters vs 516), and clusters behind or next to a person inherit `person` cells the thin person cluster did not claim; candidate fix (each label segment names only the nearest cluster on its rays) is a method change and must be developed on another trace, not on fifth. (d) Pseudo-GT caveat as before: precision is a lower bound (real pedestrians the teacher missed count as false positives).
- **Label-fraction sweep (curve only, swept on the test trace, not a headline; `boxes_outdoor_fifth_class_pr.json`):** class = person / vehicle if that label covers ≥ τ of the cluster's cells, instead of the most frequent label.

  | student | VRU R@1 m / P@2 m: size | most frequent | τ = 0.1 | τ = 0.2 | τ = 0.3 | τ = 0.5 | vehicle R@2 m / P@2 m at τ = 0.2 (size) |
  |---|---|---|---|---|---|---|---|
  | R, GRT logit > 0 | 0.33 / 0.16 | 0.23 / 0.83 | 0.34 / 0.80 | 0.32 / 0.82 | 0.30 / 0.83 | 0.19 / 0.82 | 0.39 / 0.65 (0.04 / 0.07) |
  | R, prob > 0.01 | 0.16 / 0.07 | 0.14 / 0.25 | 0.28 / 0.34 | 0.25 / 0.32 | 0.20 / 0.29 | 0.08 / 0.16 | 0.61 / 0.44 (0.53 / 0.24) |
  | L clean | 0.66 / 0.10 | 0.36 / 0.31 | 0.53 / 0.37 | 0.50 / 0.37 | 0.45 / 0.35 | 0.31 / 0.28 | 0.77 / 0.47 (0.26 / 0.19) |
  | C+R, U-Net thresholded | 0.16 / 0.06 | 0.16 / 0.12 | 0.32 / 0.18 | 0.28 / 0.16 | 0.22 / 0.14 | 0.09 / 0.08 | 0.68 / 0.46 (0.58 / 0.25) |
  | C+R, gated thresholded | 0.13 / 0.06 | 0.16 / 0.27 | 0.31 / 0.36 | 0.27 / 0.35 | 0.22 / 0.32 | 0.10 / 0.20 | 0.67 / 0.44 (0.57 / 0.25) |
  | C+L+R, sector 60°, U-Net thr. | 0.46 / 0.10 | 0.28 / 0.31 | 0.44 / 0.39 | 0.41 / 0.37 | 0.36 / 0.35 | 0.22 / 0.26 | 0.71 / 0.50 (0.28 / 0.19) |
  | C+L+R, sector 120°, U-Net thr. | 0.30 / 0.10 | 0.22 / 0.42 | 0.36 / 0.50 | 0.33 / 0.50 | 0.28 / 0.47 | 0.14 / 0.32 | 0.64 / 0.56 (0.31 / 0.21) |

  A label-fraction rule dominates the most-frequent-label rule for every student and is flat for τ between 0.05 and 0.3: with τ = 0.1–0.2 the radar student keeps its recall (0.33 → 0.32–0.34) at 0.80–0.82 precision, the thresholded C+R students *double* their pedestrian recall (0.13–0.16 → 0.27–0.32: a merged blob that contains a person is named person, which the size rule cannot do), and C+L+R under a 60° / 120° blocked sector reaches 0.41–0.44 / 0.33–0.36 recall at 0.37–0.50 precision. This confirms reading (b): the recall lost by the headline rule is the background out-voting the person, not the camera failing to see it. τ may not be chosen on fifth; fixing it (and the nearest-cluster rule) needs teacher boxes on a second trace.
- Not done / next: inside-the-sector scoring; Stage B (degraded camera: 2D model on night / rain / snow / smoke / mud frames, ≈ 1–2 GPU-h, needs Po-Lin's OK); teacher boxes on a second trace (≈ 1 GPU-h) to develop the nearest-cluster rule off the test trace.

### 2026-10-02 — Class-aware Table 5, Stage A: occupancy localizes, the camera names (clean camera, shipped labels)
- Why: Po-Lin (10/02): the camera looks only moderately useful for occupancy but should be very useful for detection because it carries semantics; can we show it? Chamfer is class-agnostic and Table 5's student names clusters by footprint size, so nothing measured it. Plan `Class-aware Table 5` (approved 10/02); segmentation itself cannot be the test because GRT's semseg labels come from the camera.
- Method (`detect/camera_labels.py`, `detect/occ_to_boxes.py --classifier`): clusters as before (occupancy → connected components); each cluster's occupied cells are lifted to GRT's BEV band (0.8–1.7 m above ground, 5 heights), projected into the fisheye image with the self-calibrated extrinsics and read in I/Q-1M's shipped 2D labels `_camera/segment` (160×160, 30 Hz, nearest camera frame). Near clusters claim their label cells first (occlusion). Classifiers: `size` (footprint rule, unchanged; reproduces the stored numbers exactly), `camera` (most frequent label of the cluster; < 5 free label cells → size rule; that happens for 0.5% of the clusters), `size+camera` (both agree). Nothing was tuned on fifth. Extra metric `located@r`: a teacher box has *any* cluster within r, i.e. the localization ceiling of a student.
- **Label verification (A1):** the id → class mapping is not in roverd / nrdk. Teacher boxes (< 15 m) projected into the label grid: id 4 covers 44% of the cells inside 400 pedestrian boxes vs 0.2% in the same box moved 3 m sideways; id 7 covers 87% of car boxes (78% of trucks) vs 17% aside. By eye on the overlays (`data_s4/figures/table5_class/overlay_outdoor_fifth_*.jpg`): 1 flat, 2 nature, 3 object, 4 person, 5 sky, 6 structure, 7 vehicle. So person → VRU, vehicle → vehicle; the projection and the "1920×1080 squashed to 640×640, then /4" geometry hold. Bicycles (71 boxes) are labelled structure / vehicle / person about equally, so the VRU numbers are pedestrians in practice.
- **Result on fifth (3,391 frames, 2,530 VRU + 2,365 vehicle teacher boxes, whole ±56° FOV; `data_s4/results/sweep/boxes_outdoor_fifth_class.json`, 34 students × 3 classifiers):**

  | student (position from) | located@1 m VRU / veh | VRU R@1 m: size → camera | VRU P@2 m: size → camera | vehicle R@2 m: size → camera | vehicle P@2 m: size → camera |
  |---|---|---|---|---|---|
  | R, GRT logit > 0 | 0.39 / 0.12 | 0.33 → 0.23 | 0.16 → **0.83** | 0.04 → **0.34** | 0.07 → **0.72** |
  | R, prob > 0.01 | 0.43 / 0.31 | 0.16 → 0.14 | 0.07 → 0.25 | 0.53 → 0.45 | 0.24 → 0.49 |
  | L clean | 0.80 / 0.40 | 0.66 → 0.36 | 0.10 → 0.31 | 0.26 → **0.68** | 0.19 → 0.53 |
  | C trained | 0.20 / 0.17 | 0.02 → 0.10 | 0.02 → 0.06 | 0.28 → 0.30 | 0.22 → 0.40 |
  | C+R, U-Net logit > 0 | 0.39 / 0.12 | 0.34 → 0.24 | 0.15 → **0.86** | 0.03 → 0.38 | 0.07 → 0.72 |
  | C+R, U-Net thresholded | 0.46 / 0.35 | 0.16 → 0.16 | 0.06 → 0.12 | 0.58 → 0.52 | 0.25 → 0.52 |
  | C+R, gated thresholded | 0.45 / 0.34 | 0.13 → 0.16 | 0.06 → 0.27 | 0.57 → 0.51 | 0.25 → 0.48 |
  | C+L+R clean, U-Net thresholded | 0.82 / 0.40 | 0.68 → 0.36 | 0.09 → 0.27 | 0.27 → 0.68 | 0.19 → 0.52 |
  | C+L+R, LiDAR sector 60°, U-Net thr. | 0.63 / 0.34 | 0.46 → 0.28 | 0.10 → 0.31 | 0.28 → **0.61** | 0.19 → 0.56 |
  | C+L+R, LiDAR sector 120°, U-Net thr. | 0.49 / 0.27 | 0.30 → 0.22 | 0.10 → 0.42 | 0.31 → 0.53 | 0.21 → 0.62 |
  | C+L+R, full LiDAR dropout, U-Net thr. | 0.50 / 0.30 | 0.23 → 0.19 | 0.09 → 0.30 | 0.46 → 0.53 | 0.24 → 0.59 |

  `size+camera` raises precision further (vehicles 0.67–0.94) at a large recall cost (R logit > 0: vehicle R@2 m 0.03) and is not the useful variant.
- **Against the criteria fixed before the run:** (1) *VRU precision@2 m ≥ 2× the size rule*: **met by every student** (2.0× … 5.7×; position from GRT radar: 0.16 → 0.83). (2) *≤ 20% relative VRU recall loss*: met only by the thresholded no-LiDAR students (R prob > 0.01 −12%, C+R U-Net 0%, gated +23%); **not met** for R logit > 0 (−30%), L (−45%) and C+L+R under sector occlusion (−39% / −27%). (3) *Vehicle recall@2 m above the size rule's*: met where the size rule was weak (R logit > 0 0.04 → 0.34, L 0.26 → 0.68, C+L+R sector 60° 0.28 → 0.61), not for the thresholded radar-type students where the size rule already worked (0.53–0.58 → 0.45–0.52). So Po-Lin's intuition holds for *naming*: the camera turns a 6–16% precise pedestrian list into a 25–86% precise one and finds 2.5–9× more vehicles from LiDAR / logit > 0 occupancy; it costs a quarter to a half of the pedestrians, which is reported, not tuned away.
- Checks: **null test** (camera yawed by 10°): VRU precision falls back to the size rule's (R logit > 0: 0.16, = size 0.16; L 0.07) and recall to 0.05 / 0.09, so the gain is the image content, not the selection of fewer clusters; for vehicles the null is weak (R logit > 0 precision 0.66 vs 0.72: parked cars line the street, a 10° shift still lands on a vehicle). **Near range (< 12 m):** R logit > 0 VRU 0.55 → 0.39 recall, 0.23 → 0.89 precision; L 0.68 → 0.53, 0.18 → 0.59; R prob > 0.01 0.18 → 0.22, 0.14 → 0.54: the recall loss shrinks (L −45% → −22%) but does not vanish.
- Reading: (a) **Localization and naming are different jobs with different best sensors**: the trained camera alone localizes 20% of the pedestrians within 1 m (L 80%, R 39–43%) and stays at 0.10 recall even when it names its own clusters, while as a *namer* of radar clusters it is 83% precise. (b) Where the recall goes: inside 0.6-shrunk teacher pedestrian boxes only 44% of the label cells are `person` (160×160 labels: 0.69° per cell, a pedestrian at 15 m is 2–3 cells wide; ~1° extrinsics; ≤ 33 ms camera / LiDAR offset on moving people), so the most-frequent-label rule often votes for the background. (c) L + camera is *less* precise than R + camera (0.31 vs 0.83), against the expectation written in the plan: the LiDAR BEV yields 4× more small clusters (2,287 camera-VRU clusters vs 516), and clusters behind or next to a person inherit `person` cells the thin person cluster did not claim; candidate fix (each label segment names only the nearest cluster on its rays) is a method change and must be developed on another trace, not on fifth. (d) Pseudo-GT caveat as before: precision is a lower bound (real pedestrians the teacher missed count as false positives).
- Not done / next: label-fraction precision–recall sweep (running, curve only); inside-the-sector scoring; Stage B (degraded camera: 2D model on night / rain / snow / smoke / mud frames, ≈ 1–2 GPU-h, needs Po-Lin's OK); teacher boxes on a second trace (≈ 1 GPU-h) to develop the nearest-cluster rule off the test trace.

  | smoke S3 (trained) | 2.422 | 1.043 | 1.976 | 1.212 | 0.738 | 0.736 | 1.239 | 0.759 | 1.184 / 1.100 |
  | smoke S4 | 3.875 | 1.119 | 3.290 | 1.276 | 2.702 | 2.781 | 1.382 | 3.418 | 1.242 / 1.175 |
  | mud S1 | 1.005 | 1.389 | 0.216 | 1.309 | 0.177 | 0.167 | 1.451 | 0.167 | 1.466 / 1.411 |
  | LiDAR sector 60° (S2, trained) | 0.733 | 1.005 | 1.067 | 1.045 | 0.582 | 0.531 | 1.078 | 0.520 | 1.139 / 1.059 |
  | LiDAR sector 180° (S4) | 0.733 | 1.005 | 5.322 | 1.045 | 1.929 | 1.699 | 1.078 | 1.649 | 1.139 / 1.059 |
  | full LiDAR dropout | 0.733 | 1.005 | — | 1.045 | 1.139 | 1.045 | 1.078 | 1.078 | 1.139 / 1.059 |

  What the numbers say, in order of importance:
  1. **The decision threshold, not the fusion, decides these tables.** The trained camera alone (0.733) beats C+R (1.045 / 1.078) and R (1.005) on clean: the heads are trained with GRT's occ2d objective (positive weight 1) and, like the camera model before its threshold was tuned, under-predict without LiDAR. Validation sweep (1,000 frames of the training traces, `fusion/pick_threshold.py`, `data_s4/results/fusion/<run>/fold_fifth/threshold_val.json`), U-Net, mean m at logit > 0 / −3 / −4: clean C+R 1.040 / 0.384 / 0.395, head R-only 1.179 / 0.409 / 0.446, rain S3 C+R 1.667 / 0.744 / 0.683, smoke S3 C+L+R 0.718 / 0.443 / 0.338, sector S3 C+L+R 1.286 / 0.388 / 0.373, sector S3 C+L 3.217 / 1.244 / 0.697; the gated head behaves the same. **GRT's own probability map has the same property** (`eval/radar_threshold.py`, same validation frames): clean R 1.038 at prob > 0.5 (GRT's logit > 0) → 0.401 at prob > 0.03, and the mean over the clean + S2/S3 variants where the radar still works falls from 1.494 to 0.712 at prob > 0.01 (mud S3 is excluded from the choice: the radar is dead there at every threshold, 5.3–8.0 m). So the 1.0 m "GRT clean radar" of Table 0 is GRT's convention, not the sensor's limit under this metric, and a fusion head compared against it would be credited for its threshold. Decision (mine, 10/02): every model gets its decision threshold from the validation frames of the training traces, one value per model / mode for all conditions (the weather is unknown at inference), never from the held-out location: camera −3.5 (9/30), radar prob > 0.01 (variants `t_<variant>`, column R in the tables), fusion heads per mode (`thresholds.json` in run dirs `sweep_tc_v1t`, `sweep_tc_gated_v1t`). The logit > 0 results above stay as the record of this run; Tables 1–3 are rebuilt from the thresholded runs (queued, see below).
  2. **Rain and snow do not hurt the LiDAR BEV within 22.4 m; smoke and occlusion do.** On fifth (2,730 occupied GT cells per frame on average) rain S4 removes 8% of the cells and adds 3,833 false cells, all within 10 m; snow S4 removes 20% and adds 7,515; smoke S4 removes 72% (visibility 5 m) and adds 8,373; the 180° sector removes 85% and adds none. The single-sensor L rain / snow numbers (1.15 / 1.32 m) are therefore the Chamfer cost of isolated near-range false returns, which any learned head (or a neighbourhood filter) removes: L+R under rain S4 = 0.005 m. Those rows are *not* evidence for fusion; the LiDAR-failure claim (Table 3) rests on smoke and on occlusion, where the GT really disappears. The scatter gains are ASSUMED parameters (Rule 4) and this sensitivity is recorded.
  3. **Beyond the training severities, both heads trust a LiDAR that is present but empty.** Smoke S4: U-Net C+L+R 2.78 and gated 3.42 vs head R-only 1.24 / 1.18; sector 180°: 1.70 / 1.65 vs 1.14 / 1.06. Smoke S3 and sector 120° (trained levels) are fine (0.74 vs 1.18; 1.40 vs 1.14). The gate's mean weight on predicted cells is 0.97 on LiDAR in smoke S4; in the 180° sector it does move to radar (R 0.76, L 0.14, C 0.10) but C+L+R is still worse than radar alone, and C+L (no radar) predicts nothing (4.98). The 9/25 health check (LiDAR absent only when the whole frame is empty) does not fire in either case. Candidates for 10/12: (a) health check on the FOV only, (b) train on S4 as well (then nothing is held out), (c) report it as the finding it is: worst case needs an explicit sensor-validity signal.
  4. **Gated vs U-Net at logit > 0:** the gated head's radar-only output is 7% better (1.059 vs 1.139) and it uses the camera less (C+R 1.078 > R 1.059 on clean; weight on camera 0.06 of predicted cells in C+R mode); the U-Net gains 8–16% from the camera without LiDAR (clean −8%, rain S4 −16%, snow S4 −10%, mud S1 −11%, night S4 0% as it should). Which one is the headline is decided again after the threshold fix (Po-Lin, 9/30: the better Chamfer). Per-cell weight maps: `data_s4/results/fusion/sweep_tc_gated_v1/fold_fifth/weights/`, figure after `tables_sweep_tc_gated_v1`.
  5. **Table 5 at logit > 0** (`data_s4/results/sweep/boxes_outdoor_fifth.json`, pseudo-GT VoxelNeXt on 3,391 frames, 2,530 VRU + 2,365 vehicle boxes; recall @ 1 m over the whole ±56° FOV): VRU — L 0.66, R 0.33, C 0.02, C+R 0.34, **sector 60°: C+L+R 0.44 vs L 0.33 and R 0.33** (sector 120°: 0.28 vs 0.08 / 0.33), smoke S3: C+L+R 0.39 vs L 0.25 / R 0.35, smoke S4: 0.14 vs 0.02 / 0.35. Vehicles — L 0.14 (R@2 m 0.26), **trained C 0.10 (0.28)**, R 0.01 (0.04), C+R 0.01: the camera is the vehicle sensor in BEV (the GT band slices cars; the camera model was trained on that band but keeps the car's extent), and the fusion head loses it, which is finding 1 again. The 9/29 inside-the-sector scoring is not part of this sweep yet.
  6. Trained C alone degrades gracefully (night S4 1.88, rain S4 1.57, snow S4 1.65) and is the best single sensor on clean, rain, snow and mud S1–S2 rows; it loses to radar from smoke S2 (1.52 vs 1.01) and mud S3 on.
- Operations (10/01–02): `eval/sweep_eval.py boxes` is single-threaded per student (≈ 1 h per 12 students) and ran 17.6 h for 204 students; now `--jobs` chunks in parallel (6–8, ≈ 1.2 GB each). Validation threshold sweeps: 4 scenarios × 5 modes × 1,000 frames ≈ 8 min per run on one GPU.
- **Chosen thresholds (10/02 00:48, validation of the 6 training traces, mean over the 14 training scenarios excluding dead rows):** U-Net CLR −3, LR −3, CL −3, CR −4, R −4 (mean validation Chamfer CR 1.470 → 0.598, R 1.606 → 0.710, CLR 0.536 → 0.289); gated CLR −3, LR −3, CL −4, CR −4, R −3 (CR 1.646 → 0.631). GRT radar prob > 0.01 on **fifth** (variants `R/t_*`, `data_s4/results/sweep/single_outdoor_fifth.json`): clean **0.518** (was 1.005), rain S1–S4 0.81 / 1.25 / 1.52 / 2.64 (was 1.34 / 1.71 / 2.22 / 3.84), snow S4 0.79 (1.74), smoke S3 / S4 0.51 / 0.53 (1.04 / 1.12), mud S1 / S2 0.61 / 1.02 (1.39 / 2.19); mud S3 gets worse (6.94 vs 5.53: a dead radar at a low threshold outputs noise, the price of one threshold for all conditions). This is the R column the thresholded fusion runs have to beat.
- **Result 3 (10/02), both heads re-predicted at the validation thresholds (runs `sweep_tc_v1t`, `sweep_tc_gated_v1t`; approved by Po-Lin 10/02 02:25, ≈ 3.4 GPU-h; R = GRT at prob > 0.01; fifth, mean Chamfer m; full tables `data_s4/results/sweep/tables_sweep_tc_{v1t,gated_v1t}.md`, curves `data_s4/figures/sweep/chamfer_sweep_tc_{v1t,gated_v1t}.png`):**

  | scenario | C | R | L | U-Net C+R | gated C+R | U-Net C+L+R | gated C+L+R |
  |---|---|---|---|---|---|---|---|
  | clean | 0.733 | 0.518 | 0 | **0.480** | **0.483** | 0.071 | 0.085 |
  | night S1 / S2 | 0.802 / 0.979 | 0.518 | 0 | 0.486 / 0.511 | 0.489 / 0.508 | 0.077 / 0.098 | 0.088 / 0.106 |
  | night S3 / S4 | 1.628 / 1.880 | 0.518 | 0 | 0.778 / 1.054 ✗ | 0.637 / 0.703 ✗ | 0.199 / 0.204 | 0.181 / 0.186 |
  | rain S1 / S2 | 0.742 / 0.875 | 0.812 / 1.246 | 0.576 / 0.871 | **0.588 / 0.719** | **0.564 / 0.672** | 0.045 / 0.022 | 0.048 / 0.021 |
  | rain S3 / S4 | 1.072 / 1.574 | 1.519 / 2.640 | 0.991 / 1.154 | **0.863 / 1.499** | **0.842** / 1.703 ✗ | 0.015 / 0.014 | 0.013 / 0.011 |
  | snow S1 / S2 | 0.768 / 0.868 | 0.635 / 0.609 | 0.853 / 1.082 | **0.525 / 0.531** | **0.526 / 0.527** | 0.039 / 0.025 | 0.037 / 0.029 |
  | snow S3 / S4 | 1.102 / 1.650 | 0.632 / 0.790 | 1.219 / 1.319 | **0.586** / 0.885 ✗ | **0.562 / 0.756** | 0.024 / 0.035 | 0.027 / 0.048 |
  | smoke S1 / S2 | 0.956 / 1.515 | 0.511 / 0.505 | 0.934 / 1.295 | **0.481** / 0.640 ✗ | **0.485** / 0.546 ✗ | 0.039 / 0.087 | 0.043 / 0.097 |
  | smoke S3 / S4 | 2.422 / 3.875 | 0.510 / 0.533 | 1.976 / 3.290 | 0.728 / 0.586 ✗ | 0.613 / 0.674 ✗ | 0.529 / 1.432 | 0.473 / 1.452 |
  | mud S1 / S2 | 1.005 / 1.335 | 0.609 / 1.017 | 0.216 / 1.067 | 0.633 / 1.072 ✗ | **0.552 / 0.935** | 0.153 / 0.464 | 0.146 / 0.442 |
  | mud S3 / S4 | 1.943 / 3.106 | 6.938 / 6.326 | 3.805 / 5.322 | 2.147 ✗ / **2.759** | 2.927 / 3.467 ✗ | 2.280 / 4.138 | 3.000 / 4.772 |
  | LiDAR sector 60° / 120° / 180° | 0.733 | 0.518 | 1.067 / 3.805 / 5.322 | 0.480 | 0.483 | 0.261 / 0.450 / 0.538 | 0.271 / 0.450 / 0.548 |
  | full LiDAR dropout | 0.733 | 0.518 | — | 0.480 | 0.483 | 0.467 | 0.475 |

  Bold = C+R below both single sensors; ✗ = above the better one. Reading:
  1. **Claim 1 (C+R best without LiDAR) holds in 16 (U-Net) / 17 (gated) of the 25 condition × level rows**, and on average C+R matches an oracle that picks the right single sensor per row without being told the weather: mean over the 25 rows U-Net 0.819, gated 0.844, per-row best single sensor 0.813, radar always 1.220, camera always 1.350. Gains where both sensors still carry information: clean −7% vs radar, rain S1–S3 −21 … −43% vs the better sensor, snow S1–S3 −7 … −17%.
  2. **It fails when one sensor is useless and the other untouched:** night S3–S4 (dark camera: U-Net 0.78 / 1.05, gated 0.64 / 0.70 vs radar 0.518) and smoke S2–S4 (0.59–0.73 vs 0.51–0.53). The plan's sanity check "C+R ≈ R at night" is met at S1–S2 only. The gated head limits the damage (its gate moves weight off the camera) but does not remove it; both heads saw night S2–S3 and smoke S2–S3 in training, so this is not only a beyond-training effect. Same family as the present-but-empty LiDAR: the heads lack an explicit sensor-validity input.
  3. **Claim 2 (C+L+R most robust), on the rows that count (Rule 1):** sector occlusion: C+L+R 0.26 / 0.45 / 0.54 vs L 1.07 / 3.81 / 5.32 and C+R 0.48: better than both up to 120°, and at 180° (unseen) 12% worse than C+R instead of 60% as at logit > 0. Smoke: S2 0.087, S3 0.53 vs L 1.30 / 1.98, R 0.51; at S3 it only ties radar, and at S4 (unseen, 72% of LiDAR cells gone) it is 1.43 vs C+R 0.59: still trusts the LiDAR. Full dropout: 0.467 ≈ C+R 0.480 (falls back as required). Worst case over all rows: U-Net C+L+R 4.14, C+R 2.76, C 3.88, R 6.94, L 5.32 (all at mud S3–S4, where every sensor is degraded at once); without the two mud rows the worst C+L+R row is smoke S4, 1.43.
  4. **U-Net vs gated:** mean C+R 0.819 vs 0.844 and mean C+L+R 0.456 vs 0.510 over all 25 rows (U-Net better, decided by mud S3–S4 where everything is dead); without those two rows C+R 0.677 vs **0.639** (gated better, and better in the failure rows night / snow S4 / smoke S2–S3). Head radar-only at the chosen thresholds: U-Net 0.624, gated 0.503, GRT's own map 0.518: neither head improves on GRT's radar by itself, the gain is the camera. Headline head: Po-Lin's call (9/30 rule "the better Chamfer" gives U-Net with, gated without the all-dead rows).
  5. **Table 5 at the validation thresholds** (pseudo-GT recall @ 1 m, whole FOV, size-rule classes; `data_s4/results/sweep/boxes_outdoor_fifth.json`, 618 students; recall curves `data_s4/figures/sweep/recall_sweep_tc_{v1t,gated_v1t}.png`):

     | student | VRU R@1 m | VRU P@2 m | vehicle R@1 m (R@2 m) |
     |---|---|---|---|
     | L clean | 0.66 | 0.10 | 0.14 (0.26) |
     | R, GRT logit > 0 / prob > 0.01 | 0.33 / 0.16 | 0.16 / 0.07 | 0.01 (0.04) / **0.27 (0.53)** |
     | C trained | 0.02 | 0.02 | 0.10 (0.28) |
     | C+R clean, U-Net logit > 0 / thresholded / gated thresholded | 0.34 / 0.16 / 0.13 | 0.15 / 0.06 / 0.06 | 0.01 (0.03) / **0.30 (0.58)** / 0.30 (0.57) |
     | C+L+R, LiDAR sector 60° / 120° / 180° (U-Net) | **0.46 / 0.30 / 0.24** (L 0.33 / 0.08 / 0.00) | 0.10 / 0.10 / 0.12 | 0.13 / 0.14 / 0.16 (L 0.05 / 0.01 / 0.00) |
     | C+L+R, smoke S3 / S4 (U-Net) | 0.33 / 0.23 (L 0.25 / 0.02) | 0.11 / 0.08 | 0.14 / 0.02 |
     | C+L+R, full LiDAR dropout (U-Net) | 0.23 | 0.09 | 0.23 (0.46) |

     (a) **The Chamfer-optimal threshold trades pedestrians for vehicles**: lowering it merges small objects (C+R VRU 0.34 → 0.16, radar 0.33 → 0.16) and keeps the extent of large ones (vehicles 0.01 → 0.30). One threshold cannot serve both object sizes with a size-rule classifier. (b) **The Oshkosh row holds for pedestrians at every sector width**: C+L+R 0.46 / 0.30 / 0.24 vs LiDAR alone 0.33 / 0.08 / 0.00 and thresholded radar 0.16; in smoke S4 0.23 vs 0.02. For vehicles C+L+R (0.13–0.16) beats the blocked LiDAR but not the thresholded radar alone (0.27): with a LiDAR present the head uses threshold −3 and LiDAR-like sparse output. (c) Precision stays at 0.06–0.12 everywhere: the size rule cannot tell a pedestrian from a pole. That is what the class-aware student (plan `Class-aware Table 5`, approved 10/02) addresses.
- Operations (10/02): the two Table 5 re-scoring jobs ran at the same time and shared part-file names (`boxes_<trace>.part<N>.json`), so 6 finished chunks (72 students) of `sweep_tc_v1t` were overwritten by the gated run's; fixed (`eval/sweep_eval.py`: part names carry run + pid, results are merged under a lock as chunks finish), finished part files rescued into `boxes_outdoor_fifth.salvage.json` (`data_s4/queue/salvage_boxes.py`), the lost students re-scored in tmux `t5lost`, the slow thresholded-radar chunk (≈ 45 min per variant, serial) split over tmux `t5radar`, `t5radar2`. Scoring thresholded occupancies is 2–3× slower than at logit > 0 (more cells to cluster).

Pre-Fall context: Spring GRT results in `GRT/experiments/results/` are BEV segmentation mIoU on the bike
split and are not comparable to these tables.

### 2026-09-29 — Occupancy → 3D detection: no off-the-shelf converter; LiDAR-detector pseudo-GT + clustering baseline (research spike, branch `research/occ-to-det`)
- Ask (9/28 kick-off, Matt / Oshkosh): can the occupancy output be turned into 3D detections without labelling a box dataset? Survey: nothing exists that consumes an occupancy grid and emits boxes. Learned "panoptic occupancy" models (SparseOcc, PanoOcc) are whole networks trained on nuScenes/Occ3D instance labels from multi-camera input, not post-processors; occupancy-completion papers go the other way (occupancy helps a detector). Two reusable pieces instead: (a) a **pretrained LiDAR 3D detector on the clean LiDAR as a pseudo-GT teacher**, (b) **training-free clustering + box fitting** on any occupancy grid as the student. Notes: `teach_me.md` (repo root of Berlin, disposable).
- Teacher: OpenPCDet nuScenes model zoo. The CenterPoint `.pth` files are gone from Google Drive (404 on 2026-09-29); **VoxelNeXt** (voxel 0.075, mAP 60.5 / NDS 66.7, CenterPoint's fully-sparse successor) is used; TransFusion-L (NDS 69.4) also runs but scores the same objects lower (max 0.45 vs 0.84 on the same frames), kept as `--model transfusion`. Env `envs/pcdet` (torch 2.9.1+cu128, spconv-cu126, OpenPCDet 233f849 clone in `third_party/`, built in 23 min; `scripts/setup_pcdet_env.sh`). Code `detect/iq1m_lidar.py` (roverd range image → xyz + reflectivity), `detect/run_lidar_detector.py`, `detect/vis_lidar_detector.py`, `configs/det_teacher.yaml`. Domain shift handled: points shifted so the ground sits at z = −1.84 m (nuScenes LIDAR_TOP; LiDAR height per trace from the ground-height rule, fifth 1.09 m → −0.75 m; the first run had the sign wrong and car scores dropped from ~0.65 to ~0.35), intensity = Ouster reflectivity 0–255, single sweep (nuScenes uses 10, so the velocity head is meaningless: |v| = 0). Speed 6 fps on one A6000 (voxelisation on CPU).
- Threshold choice (no labels): **persistence** = a kept box has a same-class box of any score within a match radius in one of the previous 3 frames, on a dense segment (fifth LiDAR frames 20000–21200, every frame; chance level for a random point 0.14). Pedestrian 0.88 / 0.95 / 0.97 at score ≥ 0.3 / 0.4 / 0.5 (n 719 / 386 / 266) → **ped ≥ 0.4**. Car plateaus at 0.65 with a 1 m radius because cars move ~1 m per 10 Hz frame; with 2 m it is 0.96 / 0.99 / 0.99 at 0.3 / 0.5 / 0.7, and the score histogram has a real bump at 0.6–0.9 → **car / truck ≥ 0.5 (2 m)**. Cone ≥ 0.5 (0.71, n 21), bicycle ≥ 0.5 (rare). **Dropped classes**: barrier (walls / hedges), construction_vehicle, trailer, bus, motorcycle. Box sizes match nuScenes priors (car 1.9 × 4.5 m, ped 0.6 × 0.7 m), so the regression head is fine. Figures: `data/figures/det/voxelnext_nusc{,_dense}/outdoor/fifth/{frames,summary}.png`; caches `data/cache/det/<name>/outdoor/fifth/det.npz` (boxes [M, 9] = x y z dx dy dz yaw vx vy in the LiDAR sensor frame, scores, labels, LiDAR frame index, ts). Pilot every 100th frame (217 frames): 6.1 kept boxes / frame at ≥ 0.3, 1.4 inside ±56° / 22.4 m. **Full fifth** (21,604 frames, tmux `det-full`, log `data/logs/det_full_fifth.log`, 60 min on one A6000 = 1.0 GPU-h; `data/cache/det/voxelnext_nusc_full/`): 1.42 M raw boxes → **34,850 kept** by the per-class thresholds (1.6 / frame; 11,257 inside ±56° / 22.4 m): pedestrian 16,930, car 11,429, cone 5,674, truck 664, bicycle 153. Persistence (any-score same-class box within the match radius in the previous 3 frames): car 0.98, truck 0.96, ped 0.84, cone 0.84, bicycle 0.74. Support in the BEV GT: ped 0.35, car 0.09 (see the GT finding below). The car score histogram has its real-object bump at 0.8–0.9 over the whole trace, so car ≥ 0.5 is conservative; ped has no bump (scores decay), so ped ≥ 0.4 is a persistence choice, not a histogram one. Figures `data/figures/det/voxelnext_nusc_full/outdoor/fifth/`.
- **Finding about the GT itself**: GRT's BEV GT keeps only z ∈ [−0.3, 0.6] m around the LiDAR (26 middle beams), i.e. 0.8–1.7 m above ground on the handheld rig. That slice catches a pedestrian's torso but misses most of a car body: for the SUV at 7 m in frame 21155, 22 of its 1261 LiDAR points fall in the band (one beam). Teacher-box *support* (fraction of the box footprint occupied in GT, dilated 1 cell): ped 0.41, cone 0.27, car 0.08. Frame alignment det ↔ cache was checked (Δt = 0, support peaks at offset 0), so this is the definition, not a bug. Consequence: any BEV-occupancy → box conversion is weak on vehicles by construction; the 3D occupancy (`base`, 64 × 128 × 64 with elevation) would contain the car body. Input to the open BEV-vs-3D decision.
- Student (`detect/occ_to_boxes.py`): occupied cells inside ±56° → sensor-frame points → connected components within 0.5 m (KD-tree) → `cv2.minAreaRect` → class by footprint: vru if l ≤ 1.4 and w ≤ 1.0 m, vehicle if 2–8 × 0.8–3.2 m, else dropped. Score = recall of teacher boxes (same group, centre within 1 / 2 m) and precision of student boxes. **Full fifth**: 9,801 teacher boxes (4,724 vehicle, 5,077 vru) over 6,830 frames; 5,014 of them inside the 60° blocked sector. Results `data/results/occ_to_boxes/voxelnext_nusc_full/` (dense-segment pilot in `.../voxelnext_nusc_dense/`, 728 boxes, same ranking except that LR looked worse than R inside the sector — 0.22 vs 0.40 — which the full trace does not confirm):

  | student (all of fifth) | vru R@1 m, whole ±56° | vru R@1 m, inside the 60° blocked sector (2,842 boxes) | vehicle R@1 m, whole | vru precision@2 m |
  |---|---|---|---|---|
  | L clean (upper bound) | **0.66** | 0.67 | 0.14 | 0.10 |
  | L sector60 | 0.33 | 0.07 | 0.05 | 0.09 |
  | R (GRT occ2d) | 0.33 | 0.34 | 0.01 | 0.15 |
  | LR fusion, sector60 (pilot_rl) | **0.47** | 0.33 | 0.06 | 0.10 |
  | R through the fusion head | 0.37 | **0.39** | 0.00 | 0.14 |
  | C (Depth Pro + ground) | 0.03 | 0.02 | 0.15 | 0.02 |

- Takeaway: (1) pseudo-GT from a pretrained LiDAR detector is usable for pedestrians / cones / cars at the thresholds above, without any labelling (1.0 GPU-h per trace); (2) the clustering student finds at most 66% of teacher pedestrians even from clean LiDAR (GT band + 0.5 m clusters), and its precision is ~10% because every trunk / pole / hedge piece is pedestrian-sized — a size rule is not a classifier; (3) object recall for pedestrians: outside the blocked sector fusion helps (LR 0.47 vs R 0.33, L-sector 0.33), **inside the sector LR ≈ R (0.33 vs 0.34)**, i.e. the fusion head adds nothing where LiDAR is blind — consistent with Chamfer (LR 0.70 m < R 1.15 m comes from the unblocked part) but a weaker claim than the Chamfer table suggests; R through the fusion head (0.39) is even slightly better inside the sector. The dense-segment reversal (LR 0.22 < R 0.40) was sample noise (254 boxes). (4) Vehicles are ~0 for every BEV student because of the GT band → Table 5 needs the 3D occupancy. (5) Decided (Po-Lin, 9/29): 3D detection is in scope as Table 5 (`docs/plan.md`); the planned student is a shape-independent classifier (GRT semantic seg, or a small head trained on the pseudo-GT), not a size rule.
