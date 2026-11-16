# AP sanity: are the v5 detection numbers (~0.85–0.99 AP) plausible next to nuScenes?

**EXPLORATORY** (Explore lane, branch `explore/ap-sanity`, 2026-11-16). Descriptive: development fold `fifth`, seed 0, clean row, stored detections rescored on CPU (server5, nice 19, 4 threads, 5 min). No final fold opened, no formal result under `data_s4/scoreboard_v5` touched, 0 GPU-h. Raw output: [ap-sanity-rescore.json](ap-sanity-rescore.json); code: [explore/ap_sanity/rescore.py](../../explore/ap_sanity/rescore.py). Single AP intervals on fifth are about ±0.13 (v5 design §2: 167–184 near VRU boxes in 40 of 219 blocks), so every number below is a point estimate.

## 0. Verdict (read this first)

**Not a bug; a protocol property, with one unmeasured coupling that deserves a caveat.** The ~0.9 numbers are real outputs of the det-v1 scorer, and the scorer reads the frame (shifting detections by 5 rows, 4 s, collapses VRU-near AP from 0.79 to 0.001). They are high because the task we score is easier than nuScenes' task, not because the scorer is lenient in one hidden place:

1. **The biggest factor is the vehicle match rule** (2.5 m to the *footprint* of a visible-surface box). Near vehicle AP of the camera column is 0.88 at 2.5 m footprint, 0.69 at a 2 m *centre* rule, and **0.39** under the nuScenes-style average (centre distance 0.5/1/2/4 m, recall and precision clipped at 0.1). The loose rule is deliberate (GT vehicle boxes are surfaces whose centres are up to half a car length off), but it is the one place a ~0.9 does not mean "~0.9 on nuScenes' scale".
2. **Class and range selection** (2 easy classes, ≤ 22.4 m, headline bucket 0–10 m). On nuScenes, car and pedestrian are the two easiest classes (published ~0.85–0.90 AP for LiDAR+camera, against mAP ~0.68 over 10 classes) and the 0–18 m band is ~0.10 mAP above the whole range. For VRU the near-vs-all gap is 0.79 → 0.58 (C) and 0.85 → 0.70 (C+R-GRT).
3. **For VRU the match radius is not the problem.** The nuScenes-style average over four thresholds gives near VRU 0.72 (C), 0.81 (C+R-GRT), 0.79 (C+R-CFAR), against 0.79 / 0.85 / 0.85 at our 1.0 m: a −0.04 to −0.07 shift. Over the whole 0–22.4 m region, with both classes averaged, nuScenes-style AP is **C 0.40, C+R-GRT 0.47, C+R-CFAR 0.45**, inside the 0.4–0.75 range Po-Lin quoted.
4. **The pseudo-GT is camera-confirmed, and C is a camera model** (unmeasured coupling, §3 factor F). Evidence it matters: the camera-free radar head reaches only 0.20 near VRU AP, and C scores 0.82 on OpenBox-origin boxes but ~0 on the 4 boxes only VoxelNeXt found. This cannot be sized without a human-labelled set, so it is a disclosure, not a number.
5. **The 0.93–1.00 prior AP in the 0–2.5 m bin is geometry**, not a leak (§4).

Nothing found inflates by a bug. Several things *deflate* (missed GT, dedup of real neighbours, 2.5 m ignore rules) and were measured to be small.

**Which numbers carry a caveat.** Every absolute AP in the 0–10 m bucket and every 2.5 m range-bin AP (do not put them next to nuScenes mAP); all vehicle AP; the 0–2.5 m bin (use only with the prior beside it). **Paired differences (C+R − C, GRT − CFAR) are not affected** by the factors above: same GT, same matcher, same frames.

**One-line disclosure (slide footnote / paper):**
> AP is BEV centre-localisation AP for two coarse classes (VRU: centre within 1 m; vehicle: centre within 2.5 m of the pseudo-GT box footprint) within 22.4 m, scored against LiDAR-detector pseudo-labels audited with the camera; it is not comparable to nuScenes mAP (10 classes, 0.5/1/2/4 m centre distance, up to 50 m).

Suggested second line for the paper's limitations: "Under a nuScenes-style average (0.5/1/2/4 m centre distance, 0.1 clipping) the same detections score 0.40 (C) to 0.47 (C+R-GRT) AP, mean over the two classes within 22.4 m."

## 1. Our protocol, exactly (from code and docs)

| Item | det-v1 / v5 | Source |
|---|---|---|
| Task / output | BEV detection of centres: `(class, score, x, y)`. No size, yaw or height AP | `docs/designs/v5-detection-first.md` §2, §3.1 |
| Classes | 2: **VRU** (pedestrian, rider, cyclist+bike) and **vehicle** (car, van, truck, bus). No static objects | det-v1 §2.1 |
| GT source | OpenBox teacher boxes (Grounding DINO + SAM2 on the camera, lifted onto clean LiDAR) + VoxelNeXt (LiDAR-only) boxes the teacher lacks, each labelled blind by Claude (`high` accepted), Po-Lin reviews uncertain near VRU; set `det-gt-v1-dev` frozen 11/14. Fifth near counted boxes: VRU 184, vehicle 458 (OpenBox-origin 180 / 453) | det-v1 §3; `data_s4/labels/det_gt/det-gt-v1-dev/boxes.json` |
| GT geometry | Visible-surface boxes (median vehicle 1.66 × 0.49 m; VRU box height = visible extent) | det-v1 §1.1 |
| Region | az in (−55.9°, 56.3°), r < 22.37 m (`configs/det_protocol.yaml` `region`) | `eval/det_score.py` |
| Buckets | near [0, 10) m = primary; far [10, 22.37); all; by GT centre range | same |
| Matching | Greedy, detections by score; **VRU: centre distance < 1.0 m. Vehicle: distance from detection centre to the GT footprint < 2.5 m** (0 inside). Each GT used once; a second hit on a used box is a FP (duplicate). Strict `<`. Centre/footprint, not IoU | det-v1 §4.1; `match_frame` |
| Ignore | People in vehicles, occluded people (< 0.5 m visible extent), `unclear`/unresolved teacher boxes, long boxes. Each region absorbs **one** detection (group regions: `ceil(L/4.5)−1` more). Edge band at the region boundary: neither right nor wrong | det-v1 §2.3, §4.1 |
| NMS | Greedy distance NMS per class, radius chosen per column on **validation rows of other locations** by AP (grid VRU {0, 0.5, 1.0}, vehicle {0, 1.0, 2.0}); chosen 1.0 / 2.0 for C, C+R-GRT, C+R-CFAR, R-GRT | `sbev/gate_v5.choose_nms`; log in JSON `nms` |
| Score threshold | **None for AP.** Decode: 3×3 peaks, floor 0.01, top 60 per frame | v5 §3.1 |
| AP | 101-point interpolated, monotone precision envelope, recall levels 0..1, **no clipping** of low recall or low precision; per class; ties by (score, x, y) | `det_score.ap` |
| Frames | Every 4th row of the fold's trace: fifth 2,725 rows (219 ten-second blocks), 5 Hz stride-4 root, rows ~0.8 s apart | v5 interim doc |
| Statistics | Paired 10 s block bootstrap, 2,000 resamples (not used in this note) | det-v1 §4.8 |
| Networks | Simple-BEV (nuScenes-initialised camera encoder), end-to-end object heads trained on **VoxelNeXt boxes** of the training frames; train = GRT's 35 traces + the other dev folds; test = the fold's trace | v5 §3.1 |

## 2. Side by side with nuScenes and KITTI (official definitions)

| | **Ours (det-v1)** | **nuScenes detection** | **KITTI 3D / BEV** |
|---|---|---|---|
| Match | VRU centre < 1 m; vehicle centre-to-footprint < 2.5 m | Centre distance on the ground plane, greedy by score, threshold from **{0.5, 1, 2, 4} m**; AP averaged over the 4 thresholds and over classes (`dist_fcn: center_distance`, `dist_ths`) | 3D (or BEV) **IoU ≥ 0.7 (car), ≥ 0.5 (pedestrian, cyclist)** |
| Classes | 2 | **10** (car, truck, bus, trailer, construction vehicle, pedestrian, motorcycle, bicycle, traffic cone, barrier); mAP = unweighted mean | 3 (car, pedestrian, cyclist), reported separately |
| Range | 22.4 m, headline 0–10 m | `class_range`: 50 m for the five vehicle classes, **40 m** pedestrian/motorcycle/bicycle, 30 m cone/barrier | camera FOV; no range cap in the benchmark text |
| AP integration | 101-point, monotone envelope, recall 0..1 | `calc_ap`: 101 recall points via `np.interp(..., right=0)`, **drops recall ≤ 0.1, subtracts 0.1 from precision, clips at 0, divides by 0.9** | **40 recall positions** since 2019-10-08 (11 before) |
| Difficulty strata | None | None (GT with 0 lidar/radar points removed; ≤ 500 boxes/sample) | Easy / moderate / hard by box height (40/25/25 px), occlusion, truncation; ranked on moderate |
| GT | Pseudo-labels: camera-lifted + LiDAR-detector boxes, partly Claude-audited; surface boxes | Human-annotated 3D boxes, full size/yaw, every visible object with ≥ 1 point | Human-annotated 3D boxes |
| Output scored | Centre only | Centre for AP; size, yaw, velocity, attributes enter NDS via TP errors | Full 3D box (IoU) |
| Headline metric | AP per class (VRU near primary) | mAP, NDS | AP_R40 per class, moderate |

Sources (fetched 2026-11-16): nuScenes devkit `python-sdk/nuscenes/eval/detection/algo.py` (`accumulate`, `calc_ap`), `configs/detection_cvpr_2019.json`, `nuscenes/eval/common/loaders.py` (`filter_eval_boxes`), github.com/nutonomy/nuscenes-devkit; nuScenes paper, Caesar et al., CVPR 2020; KITTI object benchmark page, cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d (overlaps 70 % / 50 %, difficulty definitions, 40 recall positions note citing Simonelli et al., ICCV 2019).

**Published reference numbers** (arXiv HTML, read 2026-11-16 by a fetch sub-agent; the car/pedestrian per-class cells and CenterPoint's per-class test row are table text relayed by the agent, **not re-verified by me**, hence "~"):

| Source | Setting | Number |
|---|---|---|
| BEVFusion, arXiv 2205.13542, Table I | nuScenes val / test mAP | C+L 68.5 / 70.2; BEVFormer (camera) 41.6 / 44.5; CenterPoint (L) 59.6 (val) |
| BEVDet4D, arXiv 2203.17054, Table 2 | nuScenes test, camera | mAP 0.451, NDS 0.569 |
| CRN, arXiv 2304.00670, Tables 1–2 | camera+radar, val / test | mAP 44.8–52.5 (val), 57.5 (test) |
| SemanticBEVFusion, arXiv 2212.04675, Table 2 | val mAP by distance, LiDAR-only / BEVFusion / SemanticBEV | whole 64.2 / 68.5 / 69.5; **near 0–18 m 77.4 / 78.4 / 79.9**; mid 59.9 / 65.4 / 66.1; far 36–54 m 29.7 / 35.5 / 37.0 |
| SemanticBEVFusion, Table 1 (val block) | per class, L+C | car ~89, pedestrian ~88–90 (vs mAP 68.5–69.5) |
| Group Equivariant BEV, arXiv 2304.13390, Table I | per class, val, L+C | car ~85.6, pedestrian ~85.3 (mAP 62.2) |

Not found (so not claimed): per-class car/pedestrian AP for camera-only or camera+radar models, and any published AP by distance for camera-only models. So there is no like-for-like published number for *our* settings (camera or camera+radar, VRU/vehicle, ≤ 22 m); the closest are the LiDAR-containing near-range mAPs above.

## 3. Factors that can make our AP higher than nuScenes' (measured where cheap)

All numbers: fold fifth, seed 0, clean, det-v1 NMS radii, S0 labels, the same stored detections (`explore/ap_sanity/rescore.py`; table `e*` keys in the JSON). C = camera, GRT = C+R-GRT, CFAR = C+R-CFAR.

| # | Factor | Measurement | Size | Direction |
|---|---|---|---|---|
| A | **Vehicle match rule** (footprint 2.5 m vs centre) | Near vehicle AP, C / GRT / CFAR: footprint 0.5 m 0.07/0.05/0.07; 1 m 0.41/0.41/0.42; **2.5 m (ours) 0.88/0.91/0.91**; 4 m 0.92/0.94/0.92. Centre-only: 1 m 0.06/0.05/0.06; **2 m 0.69/0.73/0.75**; 2.5 m 0.87/0.88/0.88 | 2.5 m footprint vs 2 m centre: **+0.19 to +0.20**; vs nuScenes-style (§ row C): **+0.35 to +0.49** | Inflates vs nuScenes. Partly forced by GT: surface boxes have unreliable centres, so a strict centre rule would score the teacher, not the model (det-v1 §1.4) |
| B | **VRU match radius** (1 m vs 0.5/1/2/4) | Near VRU AP, C / GRT / CFAR: 0.25 m 0.13/0.45/0.27; 0.5 m 0.43/0.67/0.61; **1 m 0.79/0.85/0.85**; 2 m 0.88/0.90/0.89; 4 m 0.93/0.94/0.93. IoU 0.5 on a 0.5 m object ≈ centre within 0.17 m, so ≤ 0.25 m is the nearest proxy for KITTI's pedestrian rule (we cannot compute IoU: detections carry no size) | nuScenes-style average (row C) is only 0.04–0.07 below ours at 1 m | Small vs nuScenes; large vs KITTI-style IoU |
| C | **nuScenes-style AP** (centre distance, mean of 0.5/1/2/4 m, recall and precision < 0.1 clipped; `calc_ap` re-implemented, differs from the repo's envelope-based `nuscenes_ap_of` by ≤ 0.006) | Near, centre: VRU **0.72 / 0.81 / 0.79**; vehicle 0.39 / 0.40 / 0.41 (footprint for vehicle: 0.53 / 0.54 / 0.54). All 0–22.4 m: VRU **0.52 / 0.64 / 0.61**, vehicle 0.29 / 0.29 / 0.30. Far 10–22.4: VRU 0.30 / 0.46 / 0.41, vehicle 0.16 / 0.16 / 0.17. Mean of the two classes, all range: **0.40 / 0.47 / 0.45** | The 0.1 clipping alone costs 0.02–0.09 per threshold (e.g. C VRU near 1 m: 0.792 plain → 0.752 devkit; at 0.5 m 0.43 → 0.34) | Under nuScenes' own recipe we land in the nuScenes range |
| D | **Short range** (≤ 22.4 m; near ≤ 10 m) | AP near vs all, ours: VRU C 0.79 vs 0.58, GRT 0.85 vs 0.70, CFAR 0.85 vs 0.68; vehicle C 0.88 vs 0.71. Far (10–22.4 m): VRU 0.33 / 0.55 / 0.50; vehicle 0.48 / 0.48 / 0.49. Range bins (oral-1120 `v5_range_ap.json`, 2.5 m bins, n per bin 21–71 VRU): C VRU 0.99, 0.85, 0.76, 0.64, 0.57, 0.31, 0.19, 0.14, 0.01. Published: nuScenes L+C near 0–18 m mAP 0.78–0.80 vs whole 0.68 and far 0.30–0.37 | Near-vs-all +0.15–0.21 (VRU), +0.17–0.19 (vehicle); published near-vs-whole ≈ +0.10 | Inflates the headline bucket; by construction the same effect nuScenes shows |
| E | **2 coarse classes vs 10** | Not computable. Published car and pedestrian are the easiest classes (~0.85–0.90 for L+C vs mAP ~0.68; ~0.85 vs ~0.62 in a second table) | +~0.2 on a LiDAR-containing nuScenes model | Inflates vs mAP; the fair comparison is per class |
| F | **Pseudo-GT is camera-confirmed and C is a camera model** | AP by GT origin (near / all): OpenBox-origin boxes (180 VRU, 453 vehicle near): VRU C 0.82/0.59, GRT 0.87/0.72, CFAR 0.87/0.70; vehicle C 0.89/0.72. **VoxelNeXt-only boxes (LiDAR found, teacher did not; 4 VRU, 5 vehicle near; 15 / 29 all): VRU C 0.00/0.03, GRT 0.09/0.05; vehicle C 0.26/0.12, GRT 0.32/0.13.** The camera-free radar head R-GRT: VRU near 0.20, all 0.15; vehicle near 0.60. Frame audit (Po-Lin, 60 frames, dev set): GT recall pedestrian 0.83 [0.64, 0.93], vehicle 0.96 [0.87, 0.99] | Unsized: the VoxelNeXt-only subset is tiny, and radar differs from camera in many ways | Plausibly inflates camera-based columns relative to a human-annotated GT; deflating pieces (missed GT, dedup of real neighbours) push the other way |
| G | **Ignore regions and scoring variants** | Removing every ignore region (absorbed detections become FPs): near VRU 0.790 / 0.849 / 0.847 (vs 0.792 / 0.854 / 0.854), near vehicle 0.880 / 0.913 / 0.906 (vs 0.881 / 0.914 / 0.910). S1 (occluded counted): near VRU 0.780 / 0.856, all VRU 0.542 / 0.675 (vs 0.578 / 0.702). S2, S3: ≤ 0.001 change. Fifth has 172 VRU and 199 vehicle ignore regions | ≤ 0.007 near; ≤ 0.036 (S1, all range) | Not an inflator |
| H | **Scene simplicity / sparse handheld traces** | 94 % of the 2,725 label frames have no near VRU; the 184 near VRU boxes fall in 40 of 219 blocks (max 3 per frame, 0.07 per frame). Vehicles: 84 % of frames empty near, 128 blocks. Counting only frames that have ≥ 1 GT in the bucket changes near AP by +0.01 to +0.04 (VRU C 0.792 → 0.807, GRT 0.854 → 0.886) | Not an inflator of AP itself; it makes the AP noisy and tied to a few encounters (nuScenes keyframes average dozens of annotated objects) | Variance, not bias |
| I | **No-sensor prior** | VRU near 0.003, vehicle near 0.077 (K chosen on validation). At a 4 m footprint radius the prior's near vehicle AP is 0.74, VRU at 4 m 0.38: parked cars and curbs sit at fixed places | Context for A: the loose vehicle rule is partly satisfiable without any sensor at 4 m, not at 2.5 m (0.077) | Shows vehicle matching cannot be relaxed beyond ~2.5 m |
| J | **Leakage** | See §5 | None found | n/a |

## 4. Why the no-sensor prior scores 0.93 (VRU) and 1.00 (vehicle) in the 0–2.5 m bin

Not a leak. In that bin (`v5_range_ap.json`, fifth) there are **33 VRU boxes in 20 blocks and 22 vehicle boxes in 9 blocks**. The bin is a wedge of area ½·2.5²·(112.2° in rad) ≈ **6.1 m²**, and a 1 m VRU match disc has area 3.1 m², i.e. **half the bin**; the GT sits at x ≈ 0.7–2.2 m, y ≈ −1.8…+1.5 m (people and parked cars right next to a handheld rig). The prior emits about 4 detections per frame inside the bin, two of them at (1.34, 0.75) and (0.73, −0.69) with score 6.0 (the highest counts), so ranking puts almost all hits first and the few FPs after. A constant guess covers half the bin; AP in so small a bin says little. C (0.99) and GRT (0.94) are barely above it. Use bins ≥ 5 m, or print the prior beside every bin. Prior AP in the other bins: VRU 0.047 (2.5–5), 0.002 (5–7.5), 0.002 (7.5–10); vehicle 0.09, 0.57, 0.12 (the 0.57 at 5–7.5 m is again a curb-parked row).

## 5. Leakage and tuning on test: checked

| Check | Result |
|---|---|
| Split by trace (rule 2) | `sbev.data.items_of("fifth")`: test = `outdoor/fifth`; train = 38 traces (43,680 frames), validation = 3 traces (1,113 frames); `fifth` is in neither (asserted in my run: `test in train []`). Train = GRT's 35 training traces + `shadyside.central`, `ptbreeze.back`, `ptbreeze.out`; final folds are refused (`fold_items` skips `FINAL_TRACES`) |
| NMS radius, K of the prior | Chosen on validation rows of the three other locations (`val_rows_v5`), not on fifth |
| Score threshold | None in AP; no threshold tuned on test |
| Frozen GRT | Trained on its own train split; `fifth` is one of I/Q-1M's outdoor test traces. v5 design §3.3 item 8 notes the opposite bias: most fusion training frames are frames GRT trained on, so GRT maps are cleaner in training than at test (deflates) |
| Scorer reads the frame | Time-shift control (detections of the row k rows away, same trace, wrapped): k = 5 → VRU near 0.001–0.003, vehicle near 0.12–0.15 (cars persist across 4 s); k = 25 → 0.002 / 0.015–0.030; k = 100 → 0.001–0.002 / 0.03–0.05, for C, GRT, CFAR (JSON `e5`) |
| Detector identity | Detection files carry only `(group, score, x, y)`; the box size handed to the matcher is a dummy 0.5 × 0.5 (`v5_score.with_box`) and ignored for detections |
| Open (not auditable here) | (i) Fifth is the v5 "pilot" fold; the Track A recipe and v5 hyper-parameters were fixed from earlier work that included fifth results, so a design choice informed by fifth cannot be excluded from the docs I read. (ii) Training folds include the other dev folds' test traces by design (leave-one-location-out), so dev folds are not independent samples of one population. (iii) Whether any training trace shows the same street as `fifth` on another day was not checked |

## 6. What to put on slides and in the paper

- **Do not** place our AP next to nuScenes mAP. Place it next to a per-class, range-matched figure or give our nuScenes-style number: "0.40 (C) → 0.47 (C+R-GRT) AP, mean over VRU and vehicle, 0–22.4 m".
- **Slides that show a bar at VRU near ~0.85–0.99:** footnote with the one-line disclosure in §0.
- **Vehicle AP:** always state "2.5 m to footprint". Under a 2 m centre rule the near numbers are 0.69 / 0.73 / 0.75.
- **Range-bin figures:** annotate n per bin and the prior curve; drop or grey the 0–2.5 m bin.
- **Claims stay paired.** C+R-GRT − C, GRT − CFAR and the degraded-row contrasts are differences on one GT and one matcher; the factors above shift both arms together. (Not retested here: whether the *sign* of every contrast survives the nuScenes-style scoring. Fifth VRU near: GRT − C = +0.06 at 1 m and +0.09 nuScenes-style; GRT − CFAR = 0.000 and +0.02. Same ordering.)
- **Suggested limitation sentence (paper):** "Pseudo-labels derive from a camera-prompted segmenter lifted onto LiDAR plus a LiDAR detector; camera-based columns may therefore score higher than against human annotation. A 60-frame human audit found GT recall 0.83 (pedestrians) and 0.96 (vehicles)."

## 7. Not done, and what would size factor F

- Factor F needs a human-labelled set that is independent of the camera labeller (e.g. LiDAR-only VoxelNeXt boxes as the sole GT for a subset, or Po-Lin boxing 30–60 frames from the raw LiDAR). Not scheduled; no budget used.
- Only fifth, seed 0 was rescored; central, ptbreeze and the other seeds were not.
- The published per-class and by-distance nuScenes values were relayed from arXiv HTML by a fetch sub-agent; verify the table cells before quoting them as exact.

## Reproduce

```bash
ssh berlin-berlin-2 'tmux new -d -s apsan_rescore "cd /home/nas/Personal/Andy/MSCV-Capstone-ap-sanity && OMP_NUM_THREADS=4 JAXTYPING_DISABLE=1 IQ1M_DATA=/home/nas/Personal/Andy/data_s4 nice -n 19 /home/nas/Personal/Andy/envs/grt/bin/python explore/ap_sanity/rescore.py > rescore.log 2>&1"'
```
Output: `data_s4/explore/ap-sanity/rescore_fifth_s0.json` (copied to `docs/explore/ap-sanity-rescore.json`).
