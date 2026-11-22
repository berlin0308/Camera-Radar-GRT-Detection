# Pre-registration: C+R-GRT robust finetune on fifth (EXPLORATORY)

Written 2026-11-22 (CST) before any training output exists. Exploratory: not a registered column, no claim, not in any table.
Approval: Po-Lin via main, 2026-11-22, "批准 3.5" (cap 3.5 GPU-h, hard stop 4.0, on the `explore` ledger line, stage prefix `cr-grt-robust-ft`).
Nothing else is approved (no C+R-CFAR finetune, no CFAR build, no registered v5r pair, no ptbreeze).

## Question

On fifth and ptbreeze, swapping clean radar for simulated rain / snow / mud radar costs the clean-trained C+R-GRT much VRU near AP and C+R-CFAR
almost nothing. Every Phase 2 column trained on clean frames only. Did GRT's frozen features lose the information, or did the head never see degraded
GRT maps? If a short finetune on degraded maps brings held-out rain S3 / S4 back, the information is still in the frozen GRT output.

## Recipe (fixed now)

- Start: `$V5_ROOT/runs/cr_grt_fifth_s0/final.pt` (the clean-trained C+R-GRT's final weights; its `last.pt` was removed when it finished).
- Network and loss: sbev/model_v5.py `SimpleBEVDet("grt")` and sbev/loss_v5.py, unchanged. GRT is frozen as in every column: its maps are
  precomputed inputs. Every weight of the detection network trains (as in v5r option C).
- Data: fold fifth's 43,680 clean training frames. v5r option C mixture, unchanged (sbev/v5r.py, imported, not edited): each frame keeps its
  assigned seen condition `assign(n, 0)` (rain S1, rain S2, snow S1, snow S2, balanced); per draw, clean with p 0.25 (`schedule`), else that
  condition for camera and radar together (frames and GRT maps from `$V5_ROOT/v5r/cache`, stamp checked); then modality dropout p 0.5, one of
  camera / radar, uniform. Held out: rain and snow S3-S4, smoke, mud, night.
- Steps: 5,000 (one fifth of the 25,000-step schedule). Micro-batch 8 x accumulation 5 = 40, as train_v5. Draws: `default_rng((0, 201))`;
  the v5r schedule's first 200,000 entries.
- Optimiser: AdamW, weight decay and eps as sbev/train.py; LR 1e-4 peak (a fifth of the 5e-4 training peak, since the start is a converged
  model), OneCycle linear, 5 % warm-up, to near 0 at the end. Grad clip 5, bf16 autocast, flips seeded by (0, micro-batch index).
- Final weights are used; nothing is selected on validation.
- Outputs: `$IQ1M_DATA/explore/cr-grt-robust-ft/` (run, detections, results). Column name `cr_grt_rft`. Nothing under the formal runs, det,
  logits or caches is written.
- Forwards: sbev/forward_v5.py's `run_pass` and decoding on fifth's det-v1 validation label rows (`val_clean`, for the NMS radius) and on the
  test label rows of every row C+R-GRT has (21 rows, camera_absent, radar_absent, the 16 `_rc` rows). Same inputs as the formal test caches.
- Budget: the stages are booked on `explore` with prefix `cr-grt-robust-ft`. Before each GPU stage the prefix's booked GPU-h plus the stage's
  estimate must stay under 4.0; a watcher stops training if booked + elapsed + 0.7 h of forwards passes 4.0. If the rate measured after 250
  steps projects the whole test above 3.5 GPU-h, the run stops and is reported; it is not shortened.
- Cards: a Blackwell (GPU 2 or 3), only after cr_cfar central no longer needs it, under the quiet rule (15 min: >= 50 GB free, <= 10 % util,
  foreign memory <= 4 GB and flat), memory cap 35 GB (training) / 45 GB (forwards), and the neighbour guard. If no card is quiet, it waits.

## Scoring (fixed now)

eval/v5_score.py's `Fold` for fifth, unchanged: det-v1 matching, 101-point AP, each column's NMS radius chosen on its validation rows, paired 10 s
block bootstrap. VRU near, scoring S0. Columns: clean-trained C, C+R-GRT, C+R-CFAR (5-sweep) and the finetuned C+R-GRT (`cr_grt_rft`).
Per row: AP of each, and the paired difference finetuned minus clean-trained C+R-GRT with its 95 % interval.
Rows are grouped as seen (rain / snow S1-S2), held-out severity (rain / snow S3-S4), smoke, mud, and clean / night (reference), each in
radar-degraded and radar-clean (`_rc`) form.

## Reading rule

On each of `rain_s3` and `rain_s4` (camera and radar degraded):
- **recovered**: the gain (finetuned minus clean-trained C+R-GRT) has its interval above 0, and the finetuned AP is at least C+R-CFAR's
  point AP minus 0.05;
- **not recovered**: the gain's interval includes 0, or lies below 0;
- **partial**: otherwise (gain interval above 0, but finetuned AP more than 0.05 under C+R-CFAR's).

Verdict: **recovered** if both rows read recovered; **not recovered** if both read not recovered; otherwise **partial**.
Reported beside it, not part of the verdict: the same reading on snow S3 / S4 and mud S3, and whether clean and night got worse (gain interval
below 0 on `clean` or any `night_s*` row).

A null is weak: 5,000 steps may be too short for the head to learn degraded maps, so "not recovered" does not show that GRT lost the information.
A "recovered" reading is on one fold and one seed, from a different schedule than the registered columns, and is not a comparable column.

## Amendment 1 (2026-11-22 13:40 CST / 00:40 EST): the rate check, before any detection or score exists

The first training process (GPU 2, 13:13-13:23 CST) stopped at its step-250 rate check: 0.452 steps/s, projected 3.77 GPU-h. That rate was
measured from the process start and included the loader warm-up (0.21 steps/s at step 50, rising every 50 steps); over steps 200-250 the run
made 0.63 steps/s, which projects about 3.0 GPU-h. The check is changed to measure the rate over steps 150-250 of a process (the same 250-step
check, the same 3.5 cap, the same stop and report if it projects past it). Nothing else changes: recipe, steps, schedule, draws, reading rule
and the 4.0 hard stop are as above. Training resumes from the step-250 `last.pt` that the stop saved (0.17 GPU-h booked on `explore`); the
amendment changes only the budget check, so `run_config.json` keeps the first process's code hashes under `code_history` and records the new
ones as `code`. The loss values logged up to step 250 were seen when this was written; no detection, AP or score exists.
