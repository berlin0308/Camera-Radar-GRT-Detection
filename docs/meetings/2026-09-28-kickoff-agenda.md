# 9/28 Kick-off — agenda draft

Source of the Agenda section on the Notion page "9/28 Kick-off" (Meeting Notes (Fall)); pasted 2026-09-25.

## Before the meeting (Po-Lin)
- [ ] Share the replay page with Matt (Share menu on https://claude.ai/artifact/16t4iSWxewRTMJZsr9KJoS), or play the 1920 px video from the laptop (`data/figures/video_outdoor_fifth_10x.mp4`)
- [ ] Put 3 figures into the kick-off slides (`data/figures/`): `table0_reproduction.png`, `gt_pipeline.png`, `bev_panel_sector60_fan.png`
- [ ] Know the one-line answer to "what's blocking you": camera↔LiDAR extrinsics (question 1)

## Agenda (~30 min)
### 1. Spring recap (2 min)
- Cosmos SDG pipeline + BEVFusion (mono camera + LiDAR) on NuScenes. Synthetic pretraining did not help on real NuScenes val (66.8 vs 66.7); the fire result was synthetic-val only.
- Spring GRT runs were BEV **segmentation** (mIoU) on the bike split with non-pretrained encoders, so Fall restarts from the released GRT checkpoints.

### 2. Status (8 min) — show the 3 figures + replay video
- **Table 0 done (9/24):** GRT `base` / `occ2d` reproduce the authors' released eval exactly on all 7 held-out test traces (outdoor 3: 3D 0.634 m, BEV 1.076 m mean; bike 4 also ≤ 0.011%).
- **One eval stack for every sensor:** GT from GRT's own LiDAR transform, nrdk Chamfer, a camera-FOV mask, mean + median.
- **Camera FOV measured:** the official fisheye intrinsics (red-rover `iq1m/camera.json`) give HFOV 112° → all numbers are now scored inside −56°…+56°.
- **Pilot fusion (radar + LiDAR, no camera yet, fold = fifth):** LiDAR with a 60° sector blocked 1.065 m, GRT radar 0.999 m, **fusion 0.403 m** (mean). On frames where the blocked sector hides something (65%), medians are LiDAR 0.79 / radar 0.52 / **fusion 0.29 m**. With LiDAR fully gone, fusion falls back to radar (1.027 m, +3%).
- **Classical radar baseline (xwr CFAR-CASO, defaults):** median 0.93 m vs GRT 0.54 m on fifth.

### 3. Fall scope to confirm (5 min)
- Claims: **C+R is best** (no LiDAR) and **C+L+R is most robust** (best worst case when LiDAR fails). Metric: BEV occupancy Chamfer vs clean LiDAR.
- Changes since the plan: fusion trains only on GRT held-out traces (outdoor 3 + bike 4), 5-fold by location; clean-row claim is "C+R not worse than R"; rain / snow rows are labelled simulated; LiDAR failure = **persistent sector occlusion** (30° / 60°, moves every 10 s; beam dropout was too mild) + full dropout with a sensor health check.
- Real-world: red-rover handheld, same route by day and by night; stop rule 11/9.

### 4. Questions for Matt (priority order)
1. **Camera↔LiDAR extrinsics for red-rover / I/Q-1M?** We found the camera intrinsics in the red-rover repo, but no extrinsics anywhere public. This blocks the camera baseline. If you don't have them, is self-calibration OK (hand-picked LiDAR-reflectance ↔ camera points + solvePnP, ~half a day, verified by overlays)? Did the bike traces use the same camera mount?
2. **Radar degradation for rain / snow:** is two-way attenuation (ITU-R P.838 at 77 GHz, only ~0.5 dB within 22 m) plus rain clutter a fair model? Literature parameters, or does the lab have real rain captures to calibrate against?
3. **Chamfer definition:** the released eval files use the depth-map Chamfer (pinned nrdk); upstream nrdk `main` uses full-occupancy Chamfer, which likely explains the paper's "4.9 bins ≈ 1.6 m". OK to report the pinned definition?
4. **Borrowing the red-rover rig:** when, who can help with DCA1000 bring-up, known quirks?
5. **CP final project:** OK to share the rig and captures with Po-Lin's 15-663 project (classical radar imaging, self-written)? Can you mention it to Yannis?
6. Smaller: is xwr CFAR-CASO with default settings a fair classical baseline? The red-rover URDF says the radar is "60 mm in front and 110 mm below" but the values are 6 mm / 11 mm — which is right?

### 5. Oshkosh heads-up (3 min)
- Scope moved from 3D detection to BEV occupancy + fusion (no labels in I/Q-1M; LiDAR is the ground truth).
- Motivation stays their scenarios: sector occlusion stands in for mud / dust on the LiDAR; night / rain / snow for camera failure.
