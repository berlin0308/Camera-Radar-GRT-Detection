# Experiments Log

One entry per experiment, newest last. Mirror each entry as a row in the Notion
[Experiments Log](https://app.notion.com/p/7c8175d802084843a663731c519b0fee).

All Chamfer numbers are in **metres**, against clean single-frame LiDAR GT, cropped to the common FOV and ≤ 22.4 m,
unless an entry says otherwise. nrdk's Chamfer returns grid units; every entry states how it was converted.

Entry template:
```
### YYYY-MM-DD — <name>
- Table / Condition / Modality:
- Command:
- Commit:
- Data: traces, #frames
- Result: BEV Chamfer (m) = …
- Takeaway:
```

## Radar degradation parameters (Rule 4)
Parameters and sources for the rain / snow radar model go here; they go on the poster. Night = no-op (radar is
unaffected by lighting), so augmented-night R equals clean **by construction**.

| Condition | Parameter | Value | Source |
|---|---|---|---|
| Night | — | no-op | Physical: active RF sensor, lighting-independent |
| Rain | TBD (decide after 9/28 kick-off) | | |
| Snow | TBD | | |

## Entries

### 2026-09-23 — Official GRT eval files, outdoor test (reference, not our run)
- Table / Condition / Modality: Table 0 reference / clean / R
- Source: `data/iq1m-checkpoints/{base,occ2d}/small/eval/outdoor/{fifth,shadyside.central,shadyside.west}/metrics.npz` (authors' eval shipped with the OSN checkpoints)
- Data: 3 outdoor test traces, 132,187 frames
- Result:
  - 3D (`base`, `occupancy3d/chamfer`): mean 1.815, median 1.772 range bins (3D bin = 4 × 8.7 cm = 34.8 cm) → ≈ 0.63 m mean
  - BEV (`occ2d`, `occupancy2d/chamfer`): mean 12.32, median 8.92 native range bins (8.7 cm) → ≈ 1.07 m mean / 0.78 m median; p99 62 bins, max 315 (heavy tail; frames with an empty map score `on_empty=64`)
- Takeaway: this is the reproduction target for Table 0 (match the authors' files frame-by-frame). The paper text says "4.9 range bins ≈ 1.6 m outdoors" for 3D, which does not match these files by ~2.7×; to be explained before quoting either number. BEV is roughly consistent with paper Table 5 (0.98 m, geometric mean across settings). Mean vs median matters for BEV — report both.

### 2026-09-24 — Table 0 smoke test: GRT `base` (3D occ) on outdoor/fifth
- Table / Condition / Modality: Table 0 / clean / R
- Command: `eval/run_grt_eval.sh base 1 60 outdoor/fifth` (GPU 1, 12 min for 43,628 frames at batch 32)
- Commit: 96dd43a (nrdk submodule @682b4fb)
- Data: outdoor/fifth, 43,628 frames; radar range resolution 0.08738 m (`radar/radar.json`) → 3D range bin = 4 × 0.08738 = 0.3495 m
- Result: 3D chamfer mean **1.7013 bins (0.595 m)**, median 1.6700 bins — identical to the authors' `metrics.npz` (mean diff 0.000%; same 43,628 timestamps; per-frame corr 0.99998, max per-frame |Δ| 0.37 bins, which we attribute to GPU nondeterminism). depth / height / bce also match.
- Takeaway: pipeline reproduces the released eval exactly. Remaining gap is only definitional: the pinned nrdk computes 3D Chamfer on the first-return **depth map**, while upstream nrdk `main` (992c384, 2026-09-14) computes it on the **full occupancy point cloud** — likely the source of the paper's "4.9 bins ≈ 1.6 m". Decision (Po-Lin, 2026-09-24): all tables use the pinned definition.

### 2026-09-24 — Table 0: GRT `base` (3D) + `occ2d` (BEV), all outdoor test traces ✅
- Table / Condition / Modality: Table 0 / clean / R
- Command: `eval/run_grt_eval.sh base 1 60 outdoor/{fifth,shadyside.central,shadyside.west}`; `JAXTYPING_DISABLE=1 eval/run_grt_eval.sh occ2d 2 90 ...` (env var works around the nrdk `Occupancy2D.render` type-hint bug; metrics unaffected). ~12 min/trace (base), ~10 min/trace (occ2d) on one A6000.
- Commit: 96dd43a (nrdk @682b4fb, pinned Chamfer definition — see decision above)
- Data: 3 outdoor test traces, 132,187 frames; range resolution 0.08738 m on all three. Units: 3D bin = 0.3495 m, BEV bin = 0.0874 m. BEV grid = 256 range bins (22.4 m) × 1024 azimuth over ±90°.
- Result (ours; authors' released files agree to ≤ 0.012% per trace, same timestamps, per-frame corr ≥ 0.9996):

  | Checkpoint | Trace | Frames | Chamfer bins (mean) | Mean (m) | Median (m) |
  |---|---|---|---|---|---|
  | base (3D) | fifth | 43,628 | 1.7013 | 0.595 | 0.584 |
  | base (3D) | shadyside.central | 49,574 | 1.8287 | 0.639 | 0.618 |
  | base (3D) | shadyside.west | 38,985 | 1.9250 | 0.673 | 0.658 |
  | **base (3D)** | **pooled** | **132,187** | **1.8150** | **0.634** | **0.619** |
  | occ2d (BEV) | fifth | 43,628 | 15.045 | 1.315 | 0.862 |
  | occ2d (BEV) | shadyside.central | 49,574 | 9.607 | 0.839 | 0.661 |
  | occ2d (BEV) | shadyside.west | 38,985 | 12.714 | 1.111 | 0.891 |
  | **occ2d (BEV)** | **pooled** | **132,187** | **12.318** | **1.076** | **0.779** |

- Takeaway: Table 0 done. GRT reproduces exactly; **R clean BEV baseline = 1.076 m mean / 0.779 m median** (full 22.4 m × ±90° radar grid). BEV Chamfer is heavy-tailed (frames with an empty prediction or GT score `on_empty=64` bins = 5.6 m), so report mean and median. This baseline will be re-computed once the common camera/radar FOV crop is defined (camera FOV is narrower than ±90°).

Pre-Fall context: Spring GRT results in `GRT/experiments/results/` are BEV segmentation mIoU on the bike
split and are not comparable to these tables.
