# Simple-BEV as an external baseline: design

**Superseded for training and scoring (2026-11-07):** the pilot was retargeted to protocol v4 before any training (see `docs/simple-bev-pilot-results.md`). The adapter, geometry, radar paths and caches below are reused; the loss, sampler, steps and init choice change under v4.

Status: Eng lane, branch `eng/simple-bev-pilot`. Po-Lin accepted the Research recommendation on 2026-11-07: a Simple-BEV pilot on fold fifth, seed 0, GRT radar and CFAR inputs, budget 30 GPU-h. This note changes no claim and no protocol rule. Two fresh-context `egm:*` reviewers read it before any score; "Review" at the end lists what changed.

## Question

Our tables compare CAPRA only against heads we wrote. Simple-BEV (Harley et al., ICRA 2023, MIT) is a published camera + radar BEV network from another group. What does it score on the same frames, rows, metric and threshold rule as every v3.1 method, run from its official code with as little change as possible?

The same network gets two radar inputs: **A**, GRT's occupancy probability map; **B**, CFAR points.
- **A − B:** what GRT's output map is worth inside a standard architecture.
- **CAPRA − A:** our fusion **plus** access to GRT's decoder tokens. CAPRA reads the tokens (`fusion/token_adapter_scale.py`), not the map, so this difference does not isolate the fusion method. A tokens-fed Simple-BEV would isolate it; it is a follow-up, not in this pilot.

## What runs

`third_party/simple_bev` holds `aharley/simple_bev` at commit `be46f0e` (2022-10-11), with its MIT licence, unmodified. The adapter is `sbev/` (new). **`nets/segnet.py::Segnet` runs as released:**
- the ResNet-101 encoder at stride 8, with 128 features;
- lifting by bilinear sampling of each voxel centre in the image;
- the radar map concatenated before `bev_compressor`;
- the ResNet-18 BEV decoder.

Every change is in the adapter:

| Part | Simple-BEV (nuScenes) | Here | Why |
|---|---|---|---|
| Cameras | 6 pinhole, `pix_T_cam` | 1 fisheye as camnet's cylindrical image | the only camera |
| Projection | pinhole, in `Vox_util.unproject_image_to_mem` | cylindrical, in a stand-in with the same method, `grid_sample` call, half-pixel validity mask and zero fill (`sbev/model.py::CylVox`) | the one geometric change |
| Image | 448 × 800 (`res_scale=2`) | camnet's 240 × 448 cylinder, upsampled ×2 to 480 × 896 | the pixels camnet sees; ×2 gives stride-8 features at 1.0° per cell (2° without it) |
| BEV grid | 200 × 8 × 200, ±50 m, 0.5 m | X −19.2…19.2 m, Z 0…22.4 m, 0.1 m: 384 × 224; Y 8 bins, 1.2 m above to 1.2 m below the LiDAR | covers the scored crop (±56°, ≤ 22.4 m); 0.5 m is far coarser than the 8.7 cm range bin. Y spans the GT band (z −0.3…0.6 m, `GRT/nrdk/grt/config/transforms/lidar2d.yaml`) down to the ground |
| Radar | points + 16 meta features (`use_metaradar`) | 1 channel, released non-metaradar path | no RCS or velocity here |
| Output, loss | 200 × 200 vehicle mask; BCE (pos 2.13) + centre + offset | logits resampled bilinearly to the polar FOV columns (638 × 256); the v3.1 heads' loss (below) | v3.1's target and metric |
| Flips | image, BEV left-right, BEV front-back, global `np.random` | image and BEV left-right as theirs, from a generator seeded per batch; **front-back off**; off at evaluation | on a 0–22.4 m forward grid a front-back flip swaps near and far range; it is a symmetry only on their ±50 m grid |
| Crop / resize aug | in their nuScenes loader | not used | their loader is replaced |
| Precision | fp32, grad-norm clip 5.0 | **bf16 autocast (our change, for speed)**, clip 5.0 kept | |

**Axes.** The grid sits at the LiDAR origin with Simple-BEV's camera-convention axes: x right, y down, z forward. The LiDAR's own frame is forward-left-up. A voxel centre samples the cylinder at az = atan2(x, z) (negative = left, as BEV column 0 and image column 0) and el = atan2(−y, √(x² + z²)). The cylinder is camnet's (`camnet/data.py`, `bev/camera_geometry.cylinder_maps`):
- official fisheye intrinsics → 640 × 360 pinhole → columns uniform in azimuth over `configs/fov.yaml` (−55.9…56.3°);
- rows uniform in elevation over ±30°.

A test lifts an image with one column band lit and checks that only the matching BEV azimuths light up.

**Extrinsics, ASSUMED: identity rotation, camera at the LiDAR origin.** Why not the self-calibrated values:
- `configs/calibration/camera_lidar.yaml` was self-calibrated on 81 frames of the three handheld test traces, `shadyside.west` among them.
- Using it would bring a final-trace frame into a development run (v3.1 item 1). camnet uses no extrinsics, so v3.1 recorded this only as a finding.

The assumption follows red-rover's "laterally aligned" rig and the yaw-0 already in `configs/fov.yaml`. It differs from the self-calibrated values by 1.0° pitch (one feature cell), 0.2° roll, 10 cm forward and 8 cm down. A self-calibration on fold fifth's training traces only (`calib/self_calibrate.py`, own run name, rule 12) is a follow-up sensitivity, not run here.

**Radar.** Both variants put a [0, 1] map into one Y slice of `rad_occ_mem0`. Segnet sums the slices and clamps the sum, so the map passes unchanged.
- **A, GRT:** `cache/radar_bev/<variant>/<trace>/prob.npy` (uint8 / 255), the map behind R (GRT), resampled bilinearly from polar to the Cartesian grid.
- **B, CFAR:** R (CFAR)'s detector (`bev/cfar_to_bev.py`: xwr CFAR-CASO defaults, `--az-sign -1`, the same degradation path). Each detected polar cell is a point at its centre, voxelised into its Cartesian cell, which is Simple-BEV's own radar voxelisation.
  - Test rows reuse the v3.1 store's `cache/rcfar` (read only).
  - Training and validation rows come from `sbev/cfar_rows.py`, which imports the detector functions. A test requires it to equal `cache/rcfar` bit for bit on shared rows.

## Target, loss, data, budget

- **Target and loss:** the v3.1 GT (`lidar_bev/clean`) on the FOV columns, with `Occupancy2D(range_weighted=True, positive_weight=1, bce_weight=0.9)`, the objective of GRLF and the v3.1 ports. Simple-BEV's BCE was written for vehicle masks. Holding the loss fixed keeps the comparison about the architecture. The centre and offset heads are computed and ignored.
- **Frames and sampler:**
  - `fusion.token_adapter_scale.fold_items("fifth")`: 43,680 training frames and 1,113 validation frames, no final trace.
  - `scenario_sampler(items, draws, seed=0)`, as every v3.1 head.
- **Inputs per draw:** each draw uses its own scenario's camera image and radar map. The camera follows camnet's path exactly: `camnet.data.CamBevSet` with `degrade="night:2"`-style arguments (`None` for clean), so `augment/camera_physics.Degrader` runs on the pinhole image before the cylinder warp.
- **Precomputed images:** the degraded or uncached images of training and validation items are written once to `$SB/cache/frames`. That is about 30,000 frames (10 GB): the 44,793 items, minus 14,904 clean GRT-trace items that camnet's cylinder cache already holds, plus the clean validation view. Test frames are made on the fly through the same class, and a test checks on shared rows that on-the-fly equals precomputed.
- **Missing cameras:** none on these traces. `camera_bev/tc_*` has no `valid.npy` on fifth, central or ptbreeze, and training items on GRT's traces are rows that camnet predicted.
- **Not added:** modality dropout and the sector-mix augmentation. They are our heads' recipes, not Simple-BEV's.
- **Optimisation:** AdamW, lr 5e-4, weight decay 1e-7, OneCycle (linear, 5 % warm-up, total steps + 100), grad-norm clip 5.0, batch 8 × accumulation 5 = 40.
  - The lr is inferred from the released checkpoint's name `8x5_5e-4_…`; the code default is 3e-4.
  - **Draws: 320,000 = 8,000 steps × 40**, the same as CAPRA (R+C). GRLF-type heads get at most 192,000.
- **Weights:** final, as Simple-BEV recommends ("pick max_iters and report the final number") and as CAPRA does. Validation loss on 256 fixed frames is logged every 1,000 steps and selects nothing. A run resumes from its last 500-step checkpoint, and batch order is fixed by the draw list.
- **Init, two per variant, chosen on validation:**
  1. **ImageNet** (Simple-BEV's own training start: `resnet101(pretrained=True)`, the rest at PyTorch's init). Licence-clean.
  2. **Their released camera + radar checkpoint** (`8x5_5e-4_rad25_18:55:34/model-000025000.pth`, sha256 `a08475da…`). Every same-shape tensor is loaded; `bev_compressor` keeps its 1,024 camera input channels and drops its 128 meta-radar ones; the radar channel is new. It was trained on **nuScenes (CC BY-NC-SA 4.0)**, so its runs are marked `nc_derived` and `sbev/released_init.py` carries the rule-11-style header. They stay out of the Oshkosh deliverable, which extends rule 11 by analogy (Research decision 4 is pending). The camera-only checkpoint link is dead: Dropbox returns HTML.

  **Selection, written before any score:** per variant, the init with the lower mean validation Chamfer at its own `cd_min` (`opoints.json`, `mean_cd_by_thr`) is the headline Simple-BEV; the other is reported as a sensitivity row. If the nuScenes init wins, the headline is `nc_derived`.
- **Fair budget against CAPRA:** the same frames, sampler, scenario mix, rows, metric, threshold rule and draws. GPU-hours are reported, not equalised. **Asymmetries for the caption:**
  - CAPRA's camera input is camnet's map, from a separately trained camera model. camnet trained on clean images only (`camnet/train.py`, `degradation_in_training: none`). Simple-BEV learns its lifting inside the 320,000 draws, and its encoder sees degraded images.
  - CAPRA reads GRT's decoder tokens; Simple-BEV A reads GRT's output map.
  - CAPRA has modality dropout; Simple-BEV has no camera-absent training.
  - CAPRA's and GRLF's recipes were iterated on these folds; Simple-BEV's recipe was not tuned here.

## Scoring

The same definitions as the store (`sb1`). One mode, **CR**.
- **No R1:** R1 needs a camera-absent mode, which a model without camera dropout lacks. `threshold.json` holds `{"chosen": null, "reason": ...}`, which `scoreboard.v31.r1_of` returns as None. C+L reaches None another way: `NO_RADAR`, with no file.
- **Operating points:** **F-max and `cd_min`** on `val_assigned` (grid −8…+3, step 0.5), one per model, held across rows.
- **Validation:** all 1,113 frames. Shards are keyed by view (`assigned`, `clean`), with `trace` and a per-frame `scen` list in `meta.json`, as `scoreboard/forward.py` writes them.
- **Test:** every 4th GT row of `outdoor/fifth` (2,727 frames), all 31 rows, one map per `input_key(row, "CR")`.
  - `smokeplume_s4` takes the smoke image in the image columns whose azimuth falls in `sector_mask(t, 60)`: the image-space version of the BEV camera mix.
  - The encoder's receptive field carries smoke features a little past the sector edge, which a BEV-level mix does not.
- **Store: a separate root `$IQ1M_DATA/scoreboard_v31_sbev`.**
  - `SCOREBOARD_PROFILE=v31` and `SCOREBOARD_ROOT=<that root>` are set for every step: the forwards (`scoreboard.store.LogitWriter`, the store's quantiser) and `scoreboard.v31 curves / opoints / records`. The driver creates `reports/` first.
  - opoints and records read GRT from the old v3 store (`scoreboard/`), as they do for v3.1, and write GRT `cd_min` records into this root.
  - Nothing is written to the formal stores, `results/` or `cache/`.
  - Its `plan.json` holds stride 4, `store.code_hashes()`, the sha256 of every `sbev/*.py`, the vendored commit and the checkpoint sha256. Each run writes `run_config.json` (`fusion.dev_split.write_run_config`) with init, draws and GPU.
  - The vendored tree and `sbev/` are checked against `plan.json` before every training and forward.
- **Columns and runs:** `sbev_grt`, `sbev_cfar` (ImageNet init) and `sbev_grt_nus`, `sbev_cfar_nus` (nuScenes init), run names `<column>_fifth_s0`. Registration lives in `sbev/`. `scoreboard/defs.py` is not edited: it is in `store.CODE_FILES`, and after a merge an edit would invalidate the formal store's `plan.json` for every lane.
- **Report** (`sbev/report.py` → `docs/simple-bev-pilot-results.md`):
  - Per tier, row mean and worst row of Chamfer (and F@0.5) at `cd_min`, beside CAPRA, GRLF, U-Net and R (GRT). Those are read only from the formal store's `reports/long.csv`, and one formal cell is recomputed from its records to show the two reads agree.
  - Paired block-bootstrap CIs (10 s blocks, 2,000 resamples, v3.1 item 7) of A − B, CAPRA − A and GRLF − A per tier, on the same frames, with records read by `root=`.
  - A completeness check: 31 rows × 2,727 frames per column, and each record's threshold equals `opoints.json`.
  - Rows whose radar is degraded by rain, snow or mud are marked **"pre-v3.2 radar"**.

## Boundaries

- No final-trace read: every trace passes `fusion.dev_split.refuse_final`.
- Untouched: `augment/`, `configs/degradation.yaml`, `GRT/nrdk`, the formal stores, `results/`, `cache/` (all only read), Tartan\* / AOP.
- Code is MIT. Only the nuScenes-init runs are `nc_derived`.

## GPU check (step 2, 2026-11-07)

torch 2.9.1+cu128, TF32 off, the same inputs on each GPU. Max relative error against GPU 0:

| GPU | fp32 matmul | fp32 ResNet-18 | bf16 ResNet-18 | `grid_sample` | backward, train mode |
|---|---|---|---|---|---|
| GPU 1 (A6000) | 0 | 0 | 0 | 0 | 1.2e-6 |
| GPUs 2–3 (Blackwell) | 3.1e-7 | 3.6e-7 | 4.7e-3 | 0 | 2.6e-2 |
| CPU | 4.5e-7 | 5.8e-7 | n/a | 1.7e-6 | 2.5e-2 |

The Blackwell GPUs agree with GPU 0 as closely as the CPU does, so they are usable. bf16 differs at kernel rounding. Each model's validation and test forwards run on one GPU type.

## Cost

Measured on a Blackwell GPU: 0.30 s per batch of 8 in training (23 GB), 0.11 s per 8 frames in evaluation.

| Stage | GPU-h |
|---|---|
| Smoke | 0.5 |
| Training, 4 runs × 8,000 steps of 40 (40,000 batches × 0.30 s) | 4 × 3.4 |
| Forwards: validation 2 views + test ≈ 25 inputs × 2,727 frames | 4 × 0.4 |
| **Total** | **≈ 16 of 30** |

CPU: about 30,000 degraded frames (about 1 h), and CFAR on about 46,000 training and validation item-rows (about 0.5–1 h). Disk: frames 10 GB, CFAR 2 GB, logits about 4 × 9 GB.

**Stop rule:** ImageNet runs first. If the ledger plus the projection for the next run passes 27 GPU-h, the nuScenes runs are cut as a whole and stated.

## What could mislead

- One fold, one seed. CAPRA's seed noise on fifth is about 0.02 m mean |s1 − s0|. A gap under about twice that needs seed 1.
- camnet's 0.25°/px cylinder is coarser per degree than Simple-BEV's nuScenes input; ×2 upsampling adds no information.
- Assumed extrinsics: about 1° of pitch, against features at 1.0° per cell.
- The nuScenes init is pinhole and surround-view, and its Y bins mean other heights.
- No camera-absent training, so rows with mud on the lens test only what the image still shows.
- Rain, snow and mud radar rows use the pre-v3.2 radar degradation.

## Review

Two fresh-context reviewers, `egm-design` and `egm-codebase-details`, given the note and the code, not my conclusions.

**Adopted:**
- CAPRA reads tokens, so CAPRA − A is worded as fusion plus tokens.
- Front-back flip off; flips seeded; evaluation deterministic, with a test.
- nuScenes weights treated as non-commercial, and ImageNet init added and chosen on validation.
- Paired CIs.
- `plan.json` hashes of `sbev/`, the vendored commit and the checkpoint, plus a completeness check.
- camnet's clean-only training added to the caption.
- Missing-camera count stated (0).
- Geometry and input-scaling tests; smoke-plume receptive field noted.
- fp32 / bf16 labelled as our change; grad clip kept; lr marked as inferred; OneCycle +100.
- Y band narrowed to ±1.2 m and cited.
- Frame count reconciled; on-the-fly vs precomputed test.
- Feature resolution corrected to 1.0° per cell.
- `reports/` created first; `SCOREBOARD_ROOT` set for the forwards too.
- Shard key, `trace` and `scen` requirements stated.
- `degrade` format corrected; axes wording corrected; the C+L null-threshold wording corrected; the dropped meta-radar channels stated.

**Not adopted, and why:**
- A tokens-fed variant is a new architecture input, beyond "as little adaptation", and outside the brief's two variants. Follow-up.
- Self-calibrating extrinsics on fold-fifth training traces is a separate CPU job with rule-12 naming. Follow-up sensitivity.
- 0.2 m cells: 0.1 m measured at 0.30 s per batch of 8, which fits the budget.
