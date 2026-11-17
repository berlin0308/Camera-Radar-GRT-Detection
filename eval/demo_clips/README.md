# Demo clips from the real captures (batch A, plus 2 batch B extras)

Video material for the 11/20 progress oral and the 12/7 final, from Po-Lin's own red-rover captures (real capture batch A).
Every view is its own mp4 (H.264 High, yuv420p, 1920 x 1080, 30 fps), so slides can place, stack or cross-fade them.
The videos are not in git. They are written to `$CAPSTONE_ROOT/demo_clips/<NN_condition_slug>/`, and `demo_clips/README.md` there indexes them.

- `segments.yaml`: the segments, each with a one-line reason.
  - 01-05: batch A, one curated, kept, moving 10 s window each.
  - 06-07: batch B night-rain clips, raw views only (see below).
- `demo_clips.py`: three stages.
  - `radar` (envs/cfar, CPU): CFAR and RA for each 20 Hz radar frame.
  - `render` (envs/grt): every view, labelled and `_bare`, plus a PNG still of the middle frame.
  - `readme`: the index.
- `../run_demo_clips.sh`: the driver. It runs on server5, CPU only: nice 19, `JOBS` workers with 1 ffmpeg thread each.

```bash
ssh berlin-berlin-2 'tmux new -d -s demo_clips "cd <checkout> && bash eval/run_demo_clips.sh > $CAPSTONE_ROOT/demo_clips/_logs/render_all.log 2>&1"'
```

Finished files are skipped on a re-run. Delete an mp4 to re-render it. `ONLY="04"` and `VIEWS="bev_grt"` select a subset.

## Sources (stored data only, no model forward)

| view | source | rate |
|---|---|---|
| `camera`, `camera_boxes` | raw fisheye video | 30 Hz |
| `camera_lifted*` | Same as above, with the display gamma of the night label pages | 30 Hz |
| `bev_lidar` | `cache/lidar_bev/clean` (GT) of `data_s4/realworld_v4` | 5 Hz |
| `bev_grt` | `cache/radar_bev/clean/prob.npy` (GRT occ2d), above the R-GRT cd_min (logit -4.0) | 5 Hz |
| `bev_cfar` | Single-frame CFAR-CASO computed here: `bev/cfar_to_bev.py` functions, az sign -1 | 20 Hz |
| `bev_camera`, `bev_fusion_grt`, `bev_fusion_cfar` | Protocol v4 real-capture logit shards (`scoreboard_v4/logits/realworld/fifth/s0`: sbev_c, sbev_grt, sbev_cfar), above each column's cd_min (logit -3.5) | 1.25 Hz (scored rows) |
| `ra_spectrum` | Frozen RA chain computed here: `bev/ra_to_bev.py`, `configs/ra_freeze.yaml` | 20 Hz |
| `ra_spectrum_contrast` | `ra_spectrum` with each range bin's median over azimuth removed (display only) | 20 Hz |
| `*_boxes` | `det-gt-rw-A-v1` counted boxes, deduplicated as `detect/gt_build.py` does | 1.25 Hz |

How sources are put on the 30 fps timeline:
- A source slower than 30 Hz holds its latest frame at or before each output time. The labelled version states the source rate.
- Boxes come from the label row nearest in time. They are moved into the shown frame with the KISS-ICP ego pose (`_radar/pose.npz`).
- Object motion between label rows is not compensated: a walking person can be up to about 0.5 m off.
- Camera boxes use `detect/camera_labels.LabelCamera`: the official fisheye intrinsics with the self-calibrated extrinsics.

Batch B extras (06, 07), labelled "batch B, raw sensors, no detections yet":
- The 2026-11-15 night-rain clips have no labels and no stored model output, and no model was run on them.
- Views: `camera`, `camera_lifted`, `bev_lidar` and the two RA spectrum views.
- `camera_lifted` uses a display gamma set by `realworld/det_stage.gamma_for` on 5 frames of the segment.
- `bev_lidar` here is built from raw points: every LiDAR return with z -0.3 to 0.6 m in the LiDAR frame, at 10 Hz. Batch B has no GT cache.
  - On three batch-A frames the same recipe covers 85-89 % of the GT cache on two and about 50 % on the third.

Model detections (segments 01-05), `camera_det_<col>` and `bev_v5_<col>_det` for `c`, `cr_grt` and `cr_cfar`:
- `v5_demo_det.py` (driver `../run_demo_v5det.sh`, server5) runs three stages, all demo-only:
  - `opoints` (CPU): the operating points from fifth validation.
  - `prep` (CPU): camera cylinder images and 5-sweep CFAR meta at every stride-4 row (5 Hz) of the windows.
  - `forward` (GPU): the fold fifth seed 0 v5 checkpoints, weight hashes checked, batch 4, half the card's memory, 0.25 GPU-h cap logged in `gpu_log.jsonl`.
- Output goes to `data_s4/realworld_v4/explore/demo_v5det`. Not a formal result. No hashed file is edited.
- Drawn as dashed magenta (pedestrian) and dashed yellow (vehicle) with scores, next to the solid labels.
- Threshold: 0.1 FP/frame on fifth validation (det-v1 §4.3). NMS: 1.0 / 2.0 m, chosen on validation.
- **Box sizes are nominal**: the model predicts centre and class.
- 2026-11-17 run: one TITAN RTX on server5, 0.042 GPU-h.

Slide composites (`slides.py`, server5 CPU), written to `$CAPSTONE_ROOT/demo_clips/slides/<segment>/beat{1,2,3,3_bev}.mp4` with stills and a cue sheet:
- Segments 04 (night) and 01 (day).
- Each beat is one 1920 x 1080 mp4 of exactly 300 frames, with the panels frame-synced.
- The top 140 px are left free for the slide title. The only text is a small clock.
- `beat1` is `camera_bare` copied unchanged.
- Night segments also get `camera_lifted_det_<col>` views: the brightened camera with the detections.

Promo grid (`promo.py`, `promo_prep.py`, `promo_sheet.py`, `promo.yaml`, driver `../run_promo.sh`; all on server5):
- Output: 3x3 and 3x4 tiled 1920 x 1080 mp4s in the GRT-video style, written to `$CAPSTONE_ROOT/demo_clips/promo/`, with a candidate contact sheet.
- Batch B gets an explore data root (`promo_prep.py`): GT export (CPU), plus GRT maps and decoder tokens (GPU, demo-only).
- `v5_demo_det.py` now also forwards C+R-tok (`cr_tok`, named "C+R-GRT" since 2026-11-17) and C+R-CFAR-1, set by `DEMO_SET=promo`.
- The promo's README in that folder lists tiles, sources, rates and what is demo-only.

Not rendered:
- **Gate map**: no gated-head forward exists on the captures. Gate maps are stored only for the development folds.

Licence note:
- The Simple-BEV columns start from the nuScenes camera encoder, which is under non-commercial terms. Their maps are not for the Oshkosh deliverable (`docs/designs/v4-realworld.md` §7).
