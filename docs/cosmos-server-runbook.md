# Cosmos-Transfer2.5 trial: server runbook (written by the cloud session, 2026-09-30/10-01)

> **Done 2026-10-01 (server session).** §1–4 ran as written with small deviations: rows 9334–9486 (153, two
> chunks) instead of 93; frames picked from `cam_idx.npy` (`--clip-rows`, the step is 5/6/7, not 6); one
> duplicated frame + padding to 186; scoring via `augment/cosmos_frames.py` → `camera_depth.py --frames-from`
> → `chamfer_eval.py --rows`; edge score with `--min-pts 5` (this clip has few LiDAR depth steps) and an
> **input-control** variant. Driver: `scripts/run_cosmos_q3.sh`. Results and verdict: `docs/experiments.md`
> (2026-10-01). §5's distilled figure is void: `inference.py --model` only accepts depth / edge / seg / vis.

Status and results so far: Notion "Cosmos trial on Modal — status 9/30 night". Cloud results are on the
480×270 replay preview; this runbook redoes the decisive part on the 1920×1080 frames and scores it
against the LiDAR GT (Q3). Branch: `cloud/cosmos-modal-trial` (merge into `degradation-sweep` first).

## 0. One-time
```bash
pip install 'modal[api-proxy-support]'            # or plain modal
modal token set --token-id <polinc workspace token>  # the $122 workspace; card is on file
git fetch origin cloud/cosmos-modal-trial && git merge origin/cloud/cosmos-modal-trial
```
Modal state: app `capstone-cosmos-transfer25` deployed; volume `capstone-cosmos-io` holds
`/inputs/trial/*` (preview clips) and `/outputs/trial/<clip>_<prompt>_<config>/` (cloud outputs);
Spring's `cosmos-hf-cache` (read-only mount) holds the checkpoints.

## 1. Which frames
The preview clip `church` = preview frames 5600–5692 of `data/figures/video_outdoor_fifth_10x*.mp4`,
i.e. trace time t = k / 3 s → **t ∈ [1866.7, 1897.3] s of outdoor/fifth** (the replay shows the radar frame
nearest to t0 + k·10/30 s, `eval/video.py`). Use the stride-4 root rows in that window
(`IQ1M_DATA=/home/nas/Personal/Berlin/data_s4`, 5 Hz → ≈ 153 GT rows = 2 chunks; take the first 93 for
a one-chunk run). Clip name: `church_hr`.

## 2. Cut the clip from the raw camera (CPU, minutes)
`augment/cosmos_prep.py` reads a video and a frame range; on the server point it at the raw AVI and use
the camera frames nearest to the chosen GT rows (`cam_idx.npy` of the clean depth cache gives GT row →
camera frame):
```bash
# rows: GT rows of data_s4 in the window; cam frames from data_s4/cache/camera_depth/clean/outdoor/fifth/cam_idx.npy
python augment/cosmos_prep.py --video data/iq1m/outdoor/fifth/_camera/video.avi --mode fisheye \
    --scale 1 --crop-top 0 --tile 0,0,1920,1080 --out data/cosmos/trial_hr --clip church_hr:<cam_frame_start>:93
```
(`--clip name:start:n` takes consecutive camera frames; for 5 Hz GT rows add a `--every 6` step — small
edit — or write the frames from `cam_idx` directly. Record the GT rows used in `meta.json`.)
Also write a depth-control video from the Depth Pro cache for these rows (1/depth, min-max per clip,
0–255, 3-channel) — optional: config B lets the pipeline compute its own depth; keep it for a later
"our depth" variant.

## 3. Generate (Modal, ≈ 17 min and $0.7 per chunk, three prompts in parallel)
```bash
modal volume put capstone-cosmos-io data/cosmos/trial_hr /inputs/trial_hr
modal run augment/modal_cosmos.py::run_trial --clips church_hr --prompts clean,night --configs B   # inputs_dir default is /outputs/inputs/trial: pass inputs_dir=/outputs/inputs/trial_hr (edit run_trial or add a flag)
modal volume get capstone-cosmos-io /outputs/trial ./data/cosmos/out
```
Prepend one duplicated frame to each clip and drop frame 0 of the output (first-frame artefact).

## 4. Q3 (server)
1. Generated frames → per-GT-row pinhole frames: undistort the generated fisheye-crop frames with the
   same K as `bev/camera_depth.py` (the crop is the central 455/480 of the width; scale K accordingly).
2. `bev/camera_depth.py --name cosmos_clean_B_trial --frames-from <frames dir>` (add the `--frames-from`
   option: read pre-rendered pinhole frames by GT row, skip the AVI/undistortion) → `bev/camera_to_bev.py`
   → `eval/chamfer_eval.py --name C_cosmos_clean_B_trial --pred bev:... --az-min -55.9 --az-max 56.3`
   restricted to the trial rows; compare with real C on the same rows (`C_depthpro_ground_fov56`).
   Go if within +15 % (ASSUMED threshold).
3. `calib/self_calibrate.py --video <generated mp4>` (add `--video`): edge score ≥ 0.28 (real 0.296, null
   0.245), optimum within 1° / 5 cm of `configs/calibration/camera_lidar.yaml`.
4. Same for `church_night_B` (score ≥ 0.27).
5. Write `docs/experiments.md` + Experiments Log row (BEV Chamfer (m) filled), Notion status page.

## 5. If go
Cost per condition on stride-4 fifth (118 chunks): ≈ $85 full model, ≈ $12 distilled edge (check the
cloud distilled result first). `run_trial` is resumable (skips existing outputs); batch 8 chunks per
call; download; `--frames-from` → `camera_bev/cosmos_<cond>` → `eval/sweep_eval.py single`.
