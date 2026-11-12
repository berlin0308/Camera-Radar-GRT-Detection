# Paper pitch as it stands on 2026-11-12 (written by the reviewer from the project's own documents; neutral wording)

Target: an 8-page CVPR 2027 workshop paper, "modest contribution", analysis style. Author: one master's student, advisor is the senior author of the radar model under test.

## One-sentence claim
In a standard camera+radar BEV fusion network (Simple-BEV, official recipe), does the radar input need a learned radar foundation model (GRT: raw I/Q from a single-chip TI AWR1843 → dense occupancy, LiDAR-supervised, ICCV 2025), or is a classical CFAR point cloud good enough? Answered per condition, with detection AP of near-range vulnerable road users (VRU) as the primary measure.

## Setting
- Data: I/Q-1M (handheld and bike traces in one city, fair-weather daylight; radar + Ouster LiDAR + one fisheye camera; no human labels). Three development folds = three locations (36 / 41 / 58 minutes; 2,725 / 3,080 / 4,310 scored frames). Two final folds are held back and have never been scored.
- Models: one Simple-BEV network per column and fold, nuScenes-initialised camera encoder, trained on clean data only (about 43.7k frames, about 86 % of them on traces GRT itself was trained on), 25,000 steps, one seed (two seeds on one fold). Columns: C; C+R-CFAR (points with power and Doppler, 5 ego-compensated sweeps); C+R-GRT (1-channel occupancy probability, 1 frame); controls C+R-CFAR-1, C+R-GRT-5, C+R-RA (dense range-azimuth FFT map).
- Ground truth for detection ("det-v1"): boxes proposed by two LiDAR-based teachers (camera-segmentation lifted to LiDAR; a nuScenes-pretrained VoxelNeXt), class judged by a VLM from camera crops, accepted at `high` confidence, with human gold-gated audits; not frozen yet. The fusion networks' detection heads are trained end to end on VoxelNeXt boxes (one of the two GT sources). BEV centres only (VRU within 1 m, vehicle within 2.5 m of the footprint), near = 0–10 m. Counted near-VRU boxes per fold: 167 / 569 / 688 (in about 28 / 64 / 103 separate encounters).
- Conditions: clean plus 5 simulated families × 4 severities (night, rain, snow, smoke, mud on the radome), applied at image / raw-I/Q level; tested zero-shot. One real night capture and three real day captures on the same rig (no labels; occupancy scored against the rig's LiDAR).

## Pre-registered claims (protocol v5, adopted 2026-11-12, provisional)
- D1 (primary, clean): delta = AP(C+R-GRT) − AP(C+R-CFAR), VRU near, paired 10 s block bootstrap per fold, margin 0.05 AP. "GRT needed" if the 95 % CI lower bound ≥ 0.05; "CFAR good enough" if the upper bound < 0.05; else unresolved. PASS/KILL require the same outcome on all three folds (and both seeds on one fold), under four scoring variants; a KILL also needs the equal-frame controls to agree.
- D2 (degraded): the same delta per weather family; PASS if "GRT needed" in ≥ 3 of 5 families on all folds.
- D3: fusion at least matches its better single sensor in ≥ 19 of 21 rows.
- Descriptive: motion (moving / stopped), in-box map response, radar-only heads, occupancy Chamfer.

## Evidence that exists today (all on development folds)
- Occupancy Chamfer (the previous protocol, v4; all three of its pre-registered claims were KILL): clean C+R-GRT minus C+R-CFAR = −0.001 / +0.004 / −0.095 m per fold; GRT better when the camera is degraded (night, smoke, snow), CFAR better when the radar is degraded (rain, mud); fusion is worse than its best single sensor in 8–12 of 21 rows (it "follows the failing sensor"); with equal frames (CFAR 1 sweep) GRT wins clean on the one fold tested by 0.05 m; seed-to-seed shift of the CFAR column 0.026 m.
- Real night (one capture): C+R-GRT 0.58 m better than C+R-CFAR [0.46, 0.70]; but fusion is 0.13 m worse than radar alone; in real daylight CFAR beat GRT by 0.20 m.
- Probe: a linear probe on frozen GRT decoder tokens finds pedestrians at 0.47 TPR (1 % FPR) vs 0.21 from GRT's occupancy output.
- No detection AP for any fusion column exists yet. Proxy power estimate: CI half-widths 0.061 / 0.035 / 0.033 AP.

## What the paper would say
A controlled answer to "when is a learned radar front end worth it in camera-radar fusion", on one radar, with signal-level simulated degradation, equal-context controls, a dense non-learned control, one real night capture, and pre-registered outcome rules reported with their sign.
