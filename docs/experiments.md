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

Pre-Fall context: Spring GRT results in `GRT/experiments/results/` are BEV segmentation mIoU on the bike
split and are not comparable to these tables.
