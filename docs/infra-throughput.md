# Infra item 2: training throughput of the Simple-BEV recipe (Eng, 2026-11-12)

Po-Lin picked "Throughput first". Scope: make the Track A / v5 training recipe faster without changing what it computes; profile first, rank proposals, land only what passes an equivalence test. Track A's `sbev.common.code_hashes()` digest stays `c37e0a77cc5f`: every file of the training path (`sbev/{train,data,model,...}.py`) is hashed, so nothing here edits them, and the one code change is opt-in in a new module.

GPU: 0.65 GPU-h on GPU 1 (A6000; the Blackwells were busy), booked on the `explore` line (budget.py has no infra line). Estimate stated beforehand: 0.3, then raised within the 1 GPU-h limit for the two equivalence runs. Raw outputs: `$IQ1M_DATA/explore/throughput/` (`prof_grt_a6000.json`, `prof2_grt_a6000.json`, `ops_grt_a6000.txt`, `equiv_grt_a6000.json`, `equiv2_grt_a6000.json`). Tool: `scripts/profile_train_step.py` (column `sbev_grt`, fold fifth, the recipe's micro-batch 8 x 5, bf16 autocast).

## Profile (A6000, one optimiser step = 5 micro-batches of 8)

| Part | Time | Share | Note |
|---|---|---|---|
| Data loading (8 workers, prefetch 4, NAS + page cache) | 184 samples/s = 4.6 steps/s possible | wait 0.06 % of wall time | 7x more than the GPU uses. Single process per sample: image 23 ms, radar 30 ms, GT 5 ms |
| Forward | 1.15 s | 34 % | |
| Backward | 2.22 s | 66 % | of which the camera lift's backward (`grid_sampler_3d_backward`) 0.64 s = 19 % of the step |
| Clip + AdamW | 0.013 s | 0.4 % | |
| Logging, `.item()` per micro-batch | negligible | | the step is GPU-bound |
| Full loop | 0.295 steps/s | | Blackwell (GPU 2/3, past run logs): 0.56-0.68 steps/s, so about 2.1x an A6000 |

Op profile (`ops_grt_a6000.txt`): after the lift's backward, time is spread out. Conv kernels and cuDNN's NCHW <-> NHWC layout copies take about 7 %, BatchNorm about 6 %, and many elementwise passes run over the 704 M-cell voxel volume (B x 128 x 224 x 8 x 384): masks, masked mean, flips, permute and cat.

**Why the lift's backward is slow:** under bf16 autocast, `CylVox.unproject_image_to_mem` samples bf16 features with a bf16 grid. Its backward sums about 1.9 M bilinear taps per channel (688 k voxels) into 6,720 feature pixels (60 x 112) with bf16 atomic adds. In isolation (scratch benchmark, random upstream gradient, A6000) that path takes 157 ms forward + backward. The same input gradient accumulated in fp32 takes 29 ms. Against fp64 at the same sample positions, the bf16 path's input gradient has a mean relative error of 0.19 (max 0.31), and two identical runs differ by 0.02 mean. The fp32-accumulated gradient's error is 0.0014. Track A trained with this gradient; it is part of the frozen recipe and is reported here, not changed.

## Equivalence (`--equiv 20`): one init, the same 100 batches and flip seeds, 20 optimiser steps, real schedule

The old path is not deterministic run-to-run, so the tolerance is its own spread: two old-path runs (`old_a`, `old_b`). Weight difference = ||w_a - w_b|| / ||w_a - w_init|| after 20 steps.

| Run vs old path | weight diff / update | max per-step loss diff | old vs old (same file) |
|---|---|---|---|
| `fast_lift` | 0.256 / 0.254 | 0.025 / 0.030 | 0.145 / 0.015 |
| `torch.compile(model.net)` | 0.176 / 0.177 | 0.011 / 0.015 | 0.142 / 0.011 |
| `fast_lift` + compile | 0.268 / 0.269 | 0.011 / 0.020 | 0.142 / 0.011 |

## Proposals, ranked by gain and risk

| # | Change | Speed-up (A6000, step) | Numerically equivalent? | Status |
|---|---|---|---|---|
| 1 | `sbev.fast_lift`: the lift's input gradient in fp32 (forward bitwise equal) | 1.18x (0.348 vs 0.295 steps/s) | **No.** Precision change in one backward op: weights drift 1.8x the old path's own spread. The gradient is closer to exact | landed opt-in, OFF; enabling it in a recipe needs Po-Lin |
| 2 | `torch.compile(model.net)` (graph breaks at Segnet's boolean-index flips; about 1 min to compile) | 1.15x (0.341) | Close, not proven: drift 1.2x the old path's spread, loss inside it. Fused kernels change bf16 rounding | not landed: needs a flag in the hashed `sbev/train.py`; the v5 trainer can add it as a recorded setting once Po-Lin approves |
| 1+2 | both | 1.41x (0.416) | No (as 1) | as 1 and 2 |
| 3 | DDP on both Blackwells: the 5 micro-batches split 3 / 2 | at most 1.67x | BN batch stays 8 per micro-batch without SyncBN (SyncBN would make it 16, a recipe change). BN running statistics would follow rank 0's 3 micro-batches instead of 5 sequential updates, which is a recipe change. Needs both Blackwells free | not built |
| 4 | Two runs on one Blackwell (98 GB; a run reserves about 38 GB) | unknown: two runs do not fit on an A6000 (out of memory), and both Blackwells were busy | **Yes:** same code and numbers, scheduling only | to measure when GPU 2 is free (a few minutes) |
| 5 | Local SSD / RAM cache of inputs, more workers or prefetch | 0 | yes | not worth it: the loader already has 7x headroom (the local disk is an HDD; the 248 GB of RAM holds the page cache) |
| 6 | `cudnn.benchmark`, TF32 matmul | 0 % | benchmark yes; TF32 no | no gain |
| 7 | `channels_last` | -11 % | yes | slower |
| 8 | Larger micro-batch (e.g. 40 x 1) | not measured | No (BN batch) | recipe change |

No change is both bitwise-equivalent (or within the old path's own spread) and faster in the GPU step. The equivalent levers are scheduling: item 4, and running more runs at once on idle GPUs of the column's GPU type.

## What landed
- `scripts/profile_train_step.py`: loader / step / op profiles, timing variants, `--equiv` runs (read-only; imports the training code unchanged).
- `sbev/fast_lift.py`: `FastCylVox` and `enable(model)`. Off by default; no hashed file imports it.
- `tests/test_fast_lift.py`: the forward is bitwise equal to `CylVox` (fp32 and bf16), the fp32 gradient matches fp64, the bf16 gradient is no worse than the old path's against fp64 at the same sample positions, and no file in `code_hashes()` mentions it.
