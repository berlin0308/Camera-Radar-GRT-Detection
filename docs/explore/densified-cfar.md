# Densified CFAR vs GRT on I/Q-1M (EXPLORATORY)

Explore lane, branch `explore/densified-cfar`, 2026-11-21. Pre-registration: `docs/explore/densified-cfar-prereg.md`, committed (`be79e9e7`) before any densifier output existed; the frame selection for the figures was committed (`8d3bd3fe`) before any densifier output existed too. Development folds only; the final folds (edgewood, shadyside.west) were never opened. No Tartan / AOP data. Nothing here changes a formal claim; main decides about adoption.

## Verdicts

1. **Gap closed on fold fifth: 66 % [61 %, 73 %]** for the primary variant (5 ego-compensated CFAR sweeps, chosen on validation). By the pre-registered reading (at least 50 %), **a fair CFAR baseline needs the densifier, and "GRT beats CFAR" must be restated.** The interval does not reach either bar (25 % or 50 %). The single-frame variant gives the same reading: 64 % [59 %, 69 %].
2. **GRT still wins, by a smaller and well-resolved margin.** CFAR + densifier minus GRT = **+0.21 m [+0.16, +0.25]** (5 sweeps; 1 frame +0.26 [+0.20, +0.31]); F@0.5 is 0.12 lower than GRT's. A learned prior on CFAR points recovers about two thirds of the distance to GRT, not all of it. Raw CFAR minus GRT was +0.61 m.
3. **The densifier is not just a prior.** With no radar at all, the training-mean map scores 1.79 m, worse than raw CFAR (1.12 m), so the 0.40 m gain comes from the points.
4. **Fewer points hurt the densifier more than they hurt raw CFAR.** At a nuScenes-like cap (top 100 by SNR) gap closed falls to 43 % [38 %, 48 %], the "in between" band; at 200 it is 53 % [49 %, 58 %], straddling the 50 % bar. On a sparse automotive radar the gap to a cube-based model would read as real.
5. **Under simulated rain (v3.2), CFAR + densifier beats GRT alone.** Rain S2 to S4: -0.13, -0.35 and -0.70 m (5 sweeps; intervals exclude 0). In snow and smoke GRT stays ahead (+0.10 to +0.21 m). This matches protocol v4's C+R rain rows, where C+R-CFAR beat C+R-GRT, and weakens "GRT is the robust radar" in rain. Every weather row is simulated.
6. **Objects (descriptive):** every map, including the prior-only map, has an occupied cell in almost every near box, so the pre-registered hit rate does not separate them. In the post-hoc fill-to-background contrast, GRT (pedestrians 4.9x, vehicles 3.5x) is sharper than CFAR + densifier (3.2x, 2.4x), and the densifier misses more near vehicles (hit 0.92 [0.89, 0.95] vs GRT 0.985 [0.97, 1.00]). The densifier closes the wall-level gap better than the object-level one.
7. **The reading holds on all three development folds.** Gap closed (5 sweeps): fifth 66 % [61, 73], central 62 % [59, 64], ptbreeze 59 % [55, 63]; densifier minus GRT +0.21, +0.17 and +0.42 m, every interval above 0. Primary variant = 5 sweeps on every fold (lowest validation Chamfer).
8. **Latency (post hoc, desktop TITAN RTX, batch 1): once CFAR points exist, CFAR + densifier takes 12.6 ms per frame; GRT takes 37 ms from the raw cube.** Both fit the 50 ms radar frame period. Our own host CFAR is the slow step (291 ms on 8 CPU cores), because it runs a dense angle FFT; the densifier is not. See "Latency".

What this means for the poster: the headline "camera + GRT beats camera + CFAR" holds against **raw** CFAR points; against a densified CFAR baseline the radar-only gap is about a third as large on clean data (0.21 m) and reverses in simulated rain. Our fusion C+R-CFAR column already puts a learned radar encoder on top of CFAR points (Simple-BEV meta path), which is a densifier of its own, so the poster can say: "GRT's advantage over CFAR is partly density: a LiDAR-supervised densifier closes about two thirds of the radar-only gap, but GRT stays 0.2 m better on clean data and is sharper around people."

## Setup (as pre-registered)
- Data: `data_s4` (stride 4). Fold fifth: densifier trained on protocol v4's fold-fifth items (43,680 rows, 38 traces), validated on 1,113 rows (shadyside.central, ptbreeze), scored on 2,727 fifth test rows (every 4th GT row), 219 blocks of 10 s.
- CFAR points: protocol v4's CFAR meta cache (xwr CFARCASO defaults + argmax angle FFT, with power, Doppler and SNR). The single-frame raster equals the formal `cache/radar_bev/cfar` R_CFAR cache cell for cell on the 10 frames checked. 5 sweeps: `bev.cfar_sweeps.accumulate`, as the v4 C+R-CFAR input. Caps keep the N highest-SNR detections (median count is about 400 per frame on fifth).
- Densifier: 2D U-Net (32 to 256 channels, 4 levels) on a 7-channel polar raster (count, max power, max SNR, mean Doppler, recency, range, azimuth) to clean single-frame LiDAR occupancy; BCE (pos_weight 2), AdamW 1e-3, cosine, batch 16, 8,000 steps, fp16, left-right flips, seed 0, final weights; threshold = validation `cd_min` on the repo's logit grid (-3.5 for every variant; none at the grid edge).
- GRT: occ2d-small probability at its fold `cd_min` (-4.0 on fifth): the stored protocol v4 R-GRT records. Recomputing 100 of them from the GRT cache gives a maximum difference of 0.0 m.
- Metric: `scoreboard.metrics.frame_record` (pinned nrdk PolarChamfer2D, metres, `on_empty` 64 bins), common FOV (-55.9 to +56.3 deg), up to 22.4 m. Intervals: paired 10 s block bootstrap, 2,000 resamples (`scripts/protocol_v3_report.py`), percentile; gap closed recomputed per resample.

## Fold fifth, clean (2,727 frames)

Chamfer (m), lower is better. Validation column = the densifier's validation Chamfer that selects the primary variant.

| Input | CFAR | CFAR + densifier | GRT | Gap closed [95 % CI] | Densifier minus GRT [95 % CI] | Validation |
|---|---:|---:|---:|---:|---:|---:|
| 5 sweeps, all points (**primary**) | 1.123 | **0.721** | 0.514 | **66 % [61, 73]** | +0.207 [+0.155, +0.252] | 0.760 |
| 1 frame, all points | 1.221 | 0.770 | 0.514 | 64 % [59, 69] | +0.256 [+0.204, +0.307] | 0.787 |
| 1 frame, 300 points | 1.228 | 0.799 | 0.514 | 60 % [56, 65] | +0.285 [+0.231, +0.335] | 0.821 |
| 1 frame, 200 points | 1.263 | 0.864 | 0.514 | 53 % [49, 58] | +0.350 [+0.292, +0.406] | 0.886 |
| 1 frame, 100 points | 1.373 | 1.005 | 0.514 | 43 % [38, 48] | +0.492 [+0.421, +0.570] | 1.008 |
| No radar (training-mean map) | | 1.792 [1.71, 1.89] | | | | |

GRT 0.514 m [0.44, 0.60]. F@0.5 (higher is better): CFAR 0.478, CFAR + densifier 0.665, GRT 0.781 (5 sweeps); gap closed on F@0.5 62 % [59, 64]. Predicted cells per frame: CFAR 1,444, CFAR + densifier 15,925, GRT 11,795, LiDAR 1,483. Both learned maps are far denser than the LiDAR at their Chamfer-optimal threshold.

By range (5 sweeps): 0 to 10 m, gap closed 66 % [63, 69], densifier minus GRT +0.20 m; 10 to 22 m, gap closed -2 % [-24, 16]: beyond 10 m the densifier adds nothing over 5-sweep points, and GRT is 0.32 m better there. Single frame beyond 10 m: 40 % [32, 48].

## Fold fifth, radar degradation (zero-shot, 5 sweeps)

Chamfer (m). The densifier and GRT never saw a degraded frame. Gap closed only where CFAR minus GRT is at least 0.10 m; "n/a" means GRT is not ahead of CFAR there.

| Row | CFAR | CFAR + densifier | GRT | Densifier minus GRT [95 % CI] | Gap closed |
|---|---:|---:|---:|---:|---:|
| rain S1 | 1.030 | 0.802 | 0.692 | +0.110 [+0.054, +0.161] | 67 % [57, 81] |
| rain S2 | 0.975 | 0.809 | 0.935 | -0.126 [-0.202, -0.067] | n/a |
| rain S3 | 0.958 | 0.806 | 1.153 | -0.347 [-0.490, -0.234] | n/a |
| rain S4 | 0.980 | 1.134 | 1.834 | -0.700 [-0.898, -0.523] | n/a |
| snow S1 | 1.113 | 0.755 | 0.594 | +0.161 [+0.104, +0.214] | 69 % [63, 78] |
| snow S2 | 1.102 | 0.738 | 0.603 | +0.135 [+0.077, +0.187] | 73 % [66, 83] |
| snow S3 | 1.094 | 0.713 | 0.616 | +0.098 [+0.038, +0.160] | 80 % [70, 91] |
| snow S4 | 1.101 | 0.820 | 0.718 | +0.102 [+0.044, +0.152] | 73 % [63, 87] |
| smoke S1 to S4 | 1.122 to 1.131 | 0.719 to 0.739 | 0.510 to 0.533 | +0.206 to +0.211 | 66 % |
| mud S1 | 1.114 | 0.672 | 0.487 | +0.186 [+0.141, +0.231] | 70 % [65, 76] |
| mud S2 | 1.203 | 1.502 | 0.835 | +0.667 [+0.542, +0.790] | -81 % [-115, -51] |
| mud S3 | 2.358 | 5.226 | 6.212 | -0.986 [-1.211, -0.771] | n/a |
| mud S4 | 5.563 | 5.592 | 6.857 | -1.265 [-1.458, -1.097] | n/a |

Night: radar is unchanged at night (by construction), so the clean row applies. Mud S3 and S4 leave almost no returns (median 25 and 0 points over 5 sweeps): every map is near empty and Chamfer sits near the empty-map value of 5.6 m, so those rows say nothing about method. In mud S2 the densifier is worse than its own input: it was trained on dense clean point clouds, and thin inputs make it over-suppress. The single-frame variant gives the same pattern (rain S3 -0.21 m, rain S4 -0.61 m; snow and smoke +0.17 to +0.27 m).

## Objects (fifth, near 10 m, det-v1 dev labels, descriptive)

287 near pedestrian boxes (38 blocks) and 482 near vehicle boxes (126 blocks) on 575 test rows. Hit = an occupied cell in the footprint grown by 0.25 m (pre-registered). Fill = share of the grown footprint that is occupied, and fill / background (post hoc, not pre-registered, added because the hit rate saturates).

| Source | Pedestrian hit | Pedestrian fill / background | Vehicle hit | Vehicle fill / background |
|---|---:|---:|---:|---:|
| LiDAR (ceiling) | 0.997 | 0.146 / 0.011 (12.9x) | 0.942 | 0.094 / 0.017 (5.6x) |
| CFAR, 1 frame | 0.906 [0.86, 0.94] | 0.022 / 0.005 (4.9x) | 0.917 [0.89, 0.94] | 0.013 / 0.003 (4.2x) |
| CFAR, 5 sweeps | 0.993 [0.98, 1.00] | 0.097 / 0.020 (4.8x) | 0.979 [0.96, 0.99] | 0.053 / 0.014 (3.8x) |
| CFAR + densifier, 1 frame | 0.976 [0.94, 1.00] | 0.771 / 0.264 (2.9x) | 0.907 [0.88, 0.93] | 0.541 / 0.256 (2.1x) |
| CFAR + densifier, 5 sweeps | 0.986 [0.97, 1.00] | 0.787 / 0.246 (3.2x) | 0.923 [0.89, 0.95] | 0.625 / 0.262 (2.4x) |
| GRT | 0.993 [0.98, 1.00] | 0.662 / 0.134 (4.9x) | 0.985 [0.97, 1.00] | 0.579 / 0.164 (3.5x) |
| No radar (prior map) | 1.000 | 0.956 / 0.948 (1.0x) | 1.000 | 0.935 / 0.990 (0.9x) |

Reading: near people and cars, GRT puts more occupancy inside the box relative to the surrounding range band than the densifier does (4.9x vs 3.2x for pedestrians), so its map is sharper where objects are. The densifier spreads occupancy (background 0.25 vs 0.13). This is a map-level proxy, not detection AP; no detector was trained.

## Other folds

Same recipe, densifier retrained on each fold's own protocol v4 items (central: 43,364 training / 1,057 validation rows; ptbreeze: 42,341 / 874), only the two uncapped variants (budget). Test: every 4th GT row of the fold's traces. GRT at its fold `cd_min` (central -4.0, ptbreeze -3.5). Densifier threshold: -3.5 on central, -3.0 on ptbreeze.

| Fold (frames, 10 s blocks) | Input | CFAR | CFAR + densifier | GRT | Gap closed [95 % CI] | Densifier minus GRT [95 % CI] | No radar |
|---|---|---:|---:|---:|---:|---:|---:|
| fifth (2,727, 219) | 5 sweeps | 1.123 | 0.721 | 0.514 | 66 % [61, 73] | +0.207 [+0.155, +0.252] | 1.792 |
| fifth | 1 frame | 1.221 | 0.770 | 0.514 | 64 % [59, 69] | +0.256 [+0.204, +0.307] | |
| central (3,099, 248) | 5 sweeps | 0.761 | 0.493 | 0.325 | 62 % [59, 64] | +0.167 [+0.155, +0.181] | 1.298 |
| central | 1 frame | 0.831 | 0.502 | 0.325 | 65 % [63, 67] | +0.177 [+0.164, +0.193] | |
| ptbreeze (4,317, 346) | 5 sweeps | 1.765 | 1.158 | 0.739 | 59 % [55, 63] | +0.419 [+0.371, +0.475] | 2.034 |
| ptbreeze | 1 frame | 1.925 | 1.224 | 0.739 | 59 % [56, 63] | +0.485 [+0.433, +0.538] | |

Every fold lands in the same pre-registered band (at least 50 %, interval clear of both bars), and every fold leaves a resolved residual in GRT's favour. The residual is largest on the bike fold ptbreeze (+0.42 m), where raw CFAR is also weakest.

## Latency (post hoc, 2026-11-21; desktop GPU, relative comparison only)
Main asked on 11/21 (Po-Lin: "实测延迟"): is CFAR + densifier practical in real time, and what does it cost next to GRT? The protocol is `explore/densified_cfar/latency.py`, with raw numbers in `docs/explore/densified-cfar-assets/latency_*.json`. All runs were on server5: one idle TITAN RTX, nothing else of ours on the card; CPU steps were pinned with `taskset`. Each measurement uses 100 real fifth test frames, spread evenly over the trace and cycled. GPU forwards use batch 1 with the input already on the GPU: 50 warm-up and 500 timed calls, each wrapped in `torch.cuda.synchronize`. fp16 means `torch.autocast(float16)`; the TITAN RTX has no native bf16, so bf16 was not used. The densifier was scored in fp16 and GRT in fp32, so the end-to-end rows use those precisions.

| Model | precision | median ms | p99 ms | params | peak GPU memory | preprocessing ms (median) |
|---|---|---|---|---|---|---|
| Densifier, 1 frame (d1_all) | fp16 | 5.72 | 7.14 | 4.90 M | 192 MB | raster 5.71 (CPU, 1 core) + host to GPU 0.76 |
| Densifier, 1 frame (d1_all) | fp32 | 7.77 | 9.06 | 4.90 M | 202 MB | same |
| Densifier, 5 sweeps (d5_all) | fp16 | 5.66 | 6.58 | 4.90 M | 192 MB | 5-sweep accumulation 0.35 + raster 5.58 (CPU, 1 core) + host to GPU 0.78 |
| Densifier, 5 sweeps (d5_all) | fp32 | 7.81 | 8.25 | 4.90 M | 202 MB | same |
| GRT occ2d-small | fp32 | 19.03 | 19.93 | 29.7 M | 151 MB | FFT spectrum 17.17 (numpy on the CPU, 1 core, p99 22.0) + host to GPU 0.60 |
| GRT occ2d-small | fp16 | 14.45 | 19.54 | 29.7 M | 191 MB | same |

- Forward cost: 64.1 GFLOP for the densifier and 48.0 GFLOP for GRT, both counted by `torch.utils.flop_counter`. That counter only sees convolutions, matmuls and attention. GRT does fewer FLOPs but runs 2.5x slower, because a transformer at batch 1 is bound by kernel launches and memory traffic.
- Peak memory = weights + one input + the largest extra allocation during one forward (torch allocator). Weights: densifier 18.7 MB, GRT 113 MB.
- fp16 against fp32 changes 1e-4 of the cells of the thresholded map (GRT 1.5e-4), so fp16 is safe for both models.
- The GRT model input is a [64 Doppler, 2 el, 8 az, 256 range, 2] spectrum. GRT's pipeline computes it in the dataloader's sample transform (`nrdk.roverd.Spectrum`: `xwr.rsp.numpy.AWR1843Boost` + `PhaseAngle`), on the CPU with numpy. That FFT is the preprocessing timed above. A threshold plus copy back of the mask adds 0.15 to 0.20 ms per method.
- **CFAR + angle FFT from the raw cube** (`bev/cfar_to_bev.py:make_detector(meta=True)`, JAX on the CPU; the JAX builds here have no GPU backend) takes **1,288 ms on 1 core and 291 ms on 8 cores**. The range-Doppler FFT plus CFARCASO alone takes 6.3 ms on 1 core. Almost all of the time goes to the dense elevation-azimuth FFT: it runs on all 16,384 range-Doppler cells, but the angle is used only at the median 386 detections. Reading the raw cube from disk (3.7 ms) is left out of every row.
- CPU-only forwards (8 threads, 5 warm-up + 30 timed): densifier 206 ms (1 frame) and 184 ms (5 sweeps), GRT 520 ms.

End to end per frame (median ms, sums of the stage medians). The radar frame period is 50 ms (20 Hz).

| Method | Chamfer on fifth (m) | after CFAR points exist | plus our CFAR on the host, 8 cores |
|---|---|---|---|
| CFAR, 1 frame | 1.22 | 0.1 | 291 |
| CFAR, 5 sweeps | 1.12 | 0.5 | 291 |
| CFAR + densifier, 1 frame | 0.77 | 12.4 | 303 |
| CFAR + densifier, 5 sweeps | 0.72 | 12.6 | 303 |
| GRT (raw cube in, FFT included) | 0.51 | 36.9 (fp32; 32.4 in fp16) | n/a |

**Reading.** Once CFAR points exist, the densifier is cheap: 12.6 ms, well inside the 50 ms frame period, and about a third of GRT's 37 ms. GRT is also real time here. With our own host CFAR the CFAR-based rows are not real time (291 ms on 8 cores). The densifier is not the cause: the scored detector runs a dense angle FFT. Poster line: "Given CFAR points, CFAR + densifier recovers about two thirds of the gap in 13 ms; GRT gets all of it in 37 ms (desktop GPU, batch 1)."

**Not measured.**
- CFAR on a GPU: no JAX GPU build exists here.
- An angle FFT at the detected cells only.
- The AWR1843's on-chip CFAR: TI's firmware can output points, but I/Q-1M stores raw I/Q, and whether those points match ours was not checked. This matters because the "CFAR points given" column assumes the points come for free.
- `torch.compile` or TensorRT for either model.
- Batch sizes above 1.
- Any automotive or embedded hardware.

The CPU timings ran on shared server5 cores (load about 5 of 64 cores). The run used 66 s of GPU time, booked on the explore line.

## Figures (`docs/explore/densified-cfar-assets/`, copies in `slide_figs/densified_cfar/`)
- `summary_chamfer_gap.png`: Chamfer per input, CFAR vs CFAR + densifier, GRT line, no-radar line, gap closed with interval.
- `conditions_chamfer.png`: Chamfer by condition and severity on fifth.
- `latency_vs_chamfer.png` (post hoc): Chamfer on fifth against latency per frame, with CFAR points given and with our host CFAR, plus the latency by stage.
- `iq1m_1..7_*.png`: one frame each, camera | CFAR | CFAR + densifier | GRT | LiDAR, frames chosen by the pre-registered rule (`selection.json`): most near pedestrians, most near vehicles, 25 / 50 / 75 % test rows, a night row (camera night S3, radar clean) and a rain S3 row. Per-frame Chamfer under each radar tile. They include frames where raw CFAR beats the densifier (frame 1: 0.45 vs 0.49 m).
- `realworld_1..3_*.png`: Po-Lin's night captures (batch A 2026-11-05.19-11-08; batch B 2026-11-15.19-05-04 and 19-02-00), zero-shot, labelled "no ground-truth score". The densifier ran on CPU.

## Caveats
- One seed, one recipe, one architecture (a 4-level U-Net, 8,000 steps). A stronger densifier (diffusion, Cartesian grid, longer training, more sweeps) could close more of the gap; this is a lower bound on what densification can do, so the "needs densifier" reading is safe in that direction.
- The densifier is trained on 38 I/Q-1M traces with LiDAR supervision, a much smaller training set than GRT's (I/Q-1M train split). Some of those traces are in GRT's training set too.
- Thresholds are Chamfer-optimal (`cd_min`), which favours dense maps for both learned models (about 8 to 11x the LiDAR's cell count); at that point Chamfer rewards coverage. F@0.5 gives the same ordering.
- Polar grid: shape priors (straight walls, box-shaped cars) are harder to learn in polar coordinates; GRT also works in polar.
- Weather is simulated (protocol v3.2 radar); night radar is clean by construction.
- The object table is a map-level proxy; the fill ratio was added after seeing the hit rate saturate (post hoc).
- Process note: four driver tails failed after `drive.sh` was edited while they ran (bash reads scripts incrementally). The models and validation outputs had already been written; those four GPU bookings were added by hand from wall time, rounded up. No result depends on it.

## Not checked
- No fusion column with a densified CFAR input (not in scope; the brief forbids a new fusion column).
- No detection AP; no box head.
- No real-world score (zero-shot figures only).
- No second seed, no recipe sweep, no aggregation beyond 5 sweeps (the v4 cache holds 5).
- Folds central and ptbreeze: only the two uncapped variants (budget); no degraded rows there.

## GPU
3.88 GPU-h on the `explore` ledger line (3.86 for the probe plus 66 s for the latency run) (`data_s4/scoreboard_v4/ledger/explore.jsonl`, 19 rows with stage prefix `densified-cfar`), against Po-Lin's 8 GPU-h cap (11/21, via main). All on server5 TITAN RTX (fp16); the cards were idle, and each run was capped at half a card's memory. Breakdown: 9 trainings (5 on fifth, 2 each on central and ptbreeze) at 1,370 to 1,500 s each, forwards 0.2 GPU-h, smokes 120 s. Real-world forwards ran on CPU.

## Reproduce
```bash
cd /home/nas/Personal/Andy/MSCV-Capstone-densified-cfar
export IQ1M_DATA=/home/nas/Personal/Andy/data_s4
P=/home/nas/Personal/Andy/envs/grt/bin/python
nice -n 19 $P -m explore.densified_cfar.prep --sets train_fifth val_fifth test_fifth test_fifth_deg
nice -n 19 $P -m explore.densified_cfar.score raw --sets test_fifth
nice -n 19 $P -m explore.densified_cfar.score prior --sets test_fifth
bash explore/densified_cfar/drive.sh train d5_all 0
bash explore/densified_cfar/post.sh d5_all 0 test_fifth
FOLD=central bash explore/densified_cfar/drive.sh train d5_all 0
nice -n 19 $P -m explore.densified_cfar.report
nice -n 19 $P -m explore.densified_cfar.objects
nice -n 19 $P -m explore.densified_cfar.figures frames --variant d5_all
# latency (server5, one idle GPU; CPU steps pinned)
CUDA_VISIBLE_DEVICES=0 nice -n 19 $P -m explore.densified_cfar.latency gpu
CUDA_VISIBLE_DEVICES= nice -n 19 taskset -c 0-7 $P -m explore.densified_cfar.latency cpu
nice -n 19 taskset -c 8 /home/nas/Personal/Andy/envs/cfar/bin/python -m explore.densified_cfar.latency cfar --threads 1
nice -n 19 taskset -c 0-7 /home/nas/Personal/Andy/envs/cfar/bin/python -m explore.densified_cfar.latency cfar --threads 8
nice -n 19 $P -m explore.densified_cfar.figures latency
```
Outputs: `data_s4/explore/densified-cfar/` (`points/`, `runs/`, `records/`, `report.json`, `objects.json`, `figures/`, `logs/`). GPU training ran on server5 (TITAN RTX, fp16).
