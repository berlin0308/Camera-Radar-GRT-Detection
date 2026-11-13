# Simple-BEV pilot: status (no results)

**Retargeted to protocol v4 before any training (main, relaying Po-Lin, 2026-11-07).** The pilot's config does not match Protocol v4, which Po-Lin is finalising (https://app.notion.com/p/410503add8a681049146c527c4b21c6a). The mismatches are:
- the v3.1 S2–S3 sampler;
- the range-weighted `Occupancy2D` loss;
- 8,000 × 40 steps.

So no model was trained and no number exists. Main will brief the v4 Track A runs. Kept for v4: the vendored code (`third_party/simple_bev`, `be46f0e`, MIT), the adapter (`sbev/`, including the cylindrical projection `CylVox`), the driver, the tests and the caches below. The design as reviewed is `docs/designs/simple-bev-baseline.md`; its scoring and training sections describe the v3.1 pilot and are superseded by v4.

## What was done

- **GPU check.** All four GPUs give correct torch results. Blackwell GPUs 2–3 agree with GPU 0 as closely as the CPU does: fp32 to 4e-7, bf16 at kernel rounding. Table in the design note.
- **Adapter checks.**
  - Geometry overlay: LiDAR GT cells drawn on camnet's cylinder with the adapter's own projection land on pillars, walls, a parked car and a fence. Left and right are correct, and the height band is ordered.
  - Unit tests: ray to pixel, a lit column band lifting to its azimuths, radar resampling, seeded flips with front-back off, Segnet's input scaling and deterministic evaluation.
- **Smoke run (code path only; numbers not read).** `sbev_grt`, ImageNet init, 10 steps of 40, then validation (6 shards × 64 frames) and test (22 inputs × 64 frames) logit shards, under the throwaway root `scoreboard_v31_sbev/smoke`. Everything ran.
  - Training: 0.42 steps/s at step 10, still warming up. A single-GPU micro-benchmark gave 0.30 s per batch of 8, about 1.5 s per step of 40.
  - Test forward with on-the-fly degradation: about 23 frames/s, limited by the CPU degradation.
- **GPU-h used: about 0.1.** The ledger holds 48 s for the smoke training. The smoke forwards (about 2 min), the speed test, the GPU check and the GPU tests add about 4 min.
- **Tests:** `python -m unittest discover tests`, 296 OK before the last test edit, plus `tests.test_sbev`, 16 OK, after it.

## Caches (under `$IQ1M_DATA` = `data_s4`)

| What | Path | Size | Contents |
|---|---|---|---|
| Camera frames, training + validation items of fold fifth | `scoreboard_v31_sbev/cache/frames/<variant>/<trace>/{rgb.npy, rows.npy}` | 9.3 GB | 30,799 cylindrical images (uint8 240 × 448 × 3) in 173 (variant, trace) groups, from `camnet.data.CamBevSet` with the item's camera degradation. These are all v3.1 training items (S2–S3 weather) except the 14,904 clean GRT-trace items, which camnet's own cylinder cache holds. **For v4's clean-only training only the clean groups matter: 2,398 frames of clean dev-trace items**, and every clean GRT-trace frame is in `cache/camera_frames/cyl` |
| CFAR, training + validation rows of fold fifth | `scoreboard_v31_sbev/cache/cfar/<variant>/<trace>/{occ.npy, rows.npy, meta.json}` | 1.4 GB | 45,539 rows in 132 groups: clean 29,460, mud S2/S3 12,566, smoke, snow and rain S2/S3 3,513. Binary polar occupancy (packbits [n, 1024, 32]) from `bev/cfar_to_bev.py`'s detector, imported. Bit-identical to v3.1's `cache/rcfar` on shared rows (test). Degraded rows use the **pre-v3.2** radar degradation |
| CFAR row list | `scoreboard_v31_sbev/cache/cfar/todo.npz` | 0.4 MB | the (variant, trace) → rows the export used |
| Released checkpoint | `checkpoints/simple_bev/rad25_model-000025000.pth` | 0.5 GB | Simple-BEV camera + radar, sha256 `a08475da…`. Trained on nuScenes (CC BY-NC-SA 4.0), so loading it makes a run `nc_derived` (`sbev/released_init.py`) |
| Smoke root | `scoreboard_v31_sbev/smoke` | 0.2 GB | throwaway; can be deleted |

**CFAR meta channels: none stored.** The cache holds occupancy only. Per detection, `xwr.rsp.jax.PointCloud` returns x, y, z and Doppler velocity, and `to_bev` keeps only the polar cell. Power is not in the point cloud at all: it would have to be read from the range-Doppler magnitude at the detection mask. v4's meta path (power and Doppler) therefore needs a re-export:
- an extension of `sbev/cfar_rows.py` that keeps (cell, power, Doppler) per detection;
- about 40 min of CPU for these rows at 16 workers;
- test rows rebuilt on v3.2 radar.

## Finding outside this lane: rain, snow and smoke camera degradations depend on call order

`augment/camera_physics.Degrader.distance` scales depth with `bev/camera_to_bev.Projector.ground_height`. Its RANSAC draws from one generator per `Projector` instance (`self.rng = np.random.default_rng(0)`, `camera_to_bev.py:62`). So a row's ground-plane scale, and with it the veil, depends on how many frames that instance processed before it, which in turn depends on DataLoader worker splits and order.

Measured on `outdoor/shadyside.central`, the same row degraded twice in a row by one `CamBevSet`:

| variant | pixels that differ | largest difference (levels) |
|---|---:|---:|
| snow S3 | up to 88 % | 3 |
| rain S2 | up to 80 % | 5 |
| smoke S3 | up to 66 % | 3 |
| night, mud, clean | 0 | 0 |

This affects every method's camera input. The existing `tc_*` caches are reproducible only in their original call order, and on-the-fly test images differ slightly from any cached ones. A per-row seed (for example `default_rng((trace key, row))`) would fix it. `augment/` and `bev/` are outside this lane, so nothing was changed. `tests/test_sbev.py` checks precomputed-vs-on-the-fly equality on night and mud only.

## Not done

Training, forwards, scoring, the report and the PR. The v3.1 report code (`sbev/report.py`) is written but has never run on real records.
