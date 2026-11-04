# Scoreboard data: dictionary and how to read it

The store is `data_s4/scoreboard/`. Read `STATUS.md` there first: it says what is done, what is running and what is known to be wrong. Everything is exploratory until Po-Lin adopts a rule, and the gate is `PROPOSED`. Definitions: `docs/experiments.md` "Scoreboard". Design: `docs/designs/scoreboard-data.md`. Names: `raa_*` = CAPRA, `ralf` = GRLF.

Development folds only: `fifth`, `central` (shadyside.central), `ptbreeze`; seeds 0, 1. Final-fold traces never enter, and the loader refuses them.

## Read it

Use the GRT env python from a checkout of the repo; no environment variables are needed. The loader is read-only and needs no GPU. Reading validation frames imports torch through the trace lists; test frames do not.

```python
from scoreboard.load import records, skill, logits, residual, selection, manifest, verify
from scoreboard.defs import threshold_level, to_full, input_key, gt_frame, GRID
```

**One row of the report, per frame:**

```python
df = records("raa_rc", "CR", "mud_s3", "ptbreeze", seed=0)                # at R1, every 2nd GT row, every column
df = records("raa_rc", "CR", "mud_s3", "ptbreeze", seed=0, op="fmax", columns=["chamfer_m", "f05"])
df = records("raa_rc", "CR", "mud_s3", "ptbreeze", seed=0, op="stored")   # existing metrics.npz, every GT row, Chamfer and P / R / F at 0.5 m only
df = records("R", "R", "mud_s3", "ptbreeze")                              # R, C, L: every GT row; no seed
df = records("grt", None, "mud_s3", "ptbreeze", op="fmax")                 # raw GRT at its F-max
df = records("baseline", "fixed_f", None, "ptbreeze")                      # a no-sensor baseline; the same on every row
```

**Skill against the selected fixed maps:**

```python
skill("raa_rc", "CR", "mud_s3", "ptbreeze", seed=0, op="stored")   # {"ss_cd", "ss_cd_ci", "ss_f", "ss_f_ci", "cd", "cd_fixed", "f", "f_fixed", "n", ...}
skill("raa_rc", "CR", "mud_s3", "ptbreeze", seed=0, op="r1", baseline="ring")   # another baseline: labelled exploratory
selection("ptbreeze")["fixed"]                                     # which n, the validation curve behind it
```

**A new threshold, offline:**

```python
from scoreboard.metrics import frame_record, COL
t = -3.0
for row, ts, lv in logits("raa_rc", "CR", "mud_s3", "ptbreeze", 0, "bike/ptbreeze.back", decode=False):
    pred = to_full(lv >= threshold_level(t))          # exact for t on the 0.1 grid
    rec = frame_record(pred, gt_frame("bike/ptbreeze.back", row))
    print(row, rec[COL["chamfer_m"]], rec[COL["f05"]])
```

**A post-hoc rule (evidence against a prior).** `logits(...)` yields `[638 FOV columns, 256 range bins]` logits at the level mid-point; `baselines/<fold>/trace_sums.npz` holds per-trace occupied counts over training rows. So `logit - beta * logit(pi)` needs no GPU, and neither does the same on validation:

```python
for row, ts, lg in logits("raa_rc", "CR", None, "ptbreeze", 0, "outdoor/fifth", split="val_assigned"): ...   # validation first: select here; `scen` per frame is in the shard's meta.json
```

**CAPRA minus GRT:**

```python
for row, diff, ok in residual("raa_rc", "mud_s3", "ptbreeze", 0, "bike/ptbreeze.back"): ...   # ok: neither side clips; error <= 0.1 inside it
```

**CLI:**

```bash
/home/nas/Personal/Andy/envs/grt/bin/python -m scoreboard.load records --method raa_rc --mode CR --row mud_s3 --fold ptbreeze --seed 0 --columns chamfer_m f05 --head 5
```

```bash
/home/nas/Personal/Andy/envs/grt/bin/python -m scoreboard.load skill --method raa_rc --mode CR --row mud_s3 --fold ptbreeze --seed 0 --op stored
```

```bash
/home/nas/Personal/Andy/envs/grt/bin/python -m scoreboard.load verify --kind logits
```

## Files

| Path | Holds |
|---|---|
| `STATUS.md`, `status.json` | Progress, cost, known problems |
| `manifest/*.jsonl` | One line per finished output: path, kind, commit, definition, config, frames, bytes, sha256 |
| `ledger/*.jsonl` | GPU seconds per forward pass |
| `plan.json` | What the pilot let the full passes store |
| `opoints.json` | R1 and F-max, per fold, seed and column, with mean F by threshold on `val_assigned` and `val_clean` |
| `baselines/<fold>/selection.json` | Chosen n per variant, chosen on validation; written before any test frame is opened |
| `baselines/<fold>/orders/*.npy` | The maps: FOV cell indices, best first. Top n of an order is the map (`baselines.map_of`). Also leave-one-trace-out (`loto__*`) and single-trace (`trace__*`) orders |
| `baselines/<fold>/trace_sums.npz` | Per-trace occupied counts and frames over training rows |
| `baselines/<fold>/{val,test}/<variant>.npz` | n-to-score curves: `curves [frames, n, vars]`, `n_grid`, `vars`. Kept apart. Do not select from `test/` |
| `records/test/<fold>/{R,C,L}__<key>__<trace>.npz` | Per-frame records from stored maps, every GT row |
| `records/{test,val}/<fold>/baseline__<variant>.npz` | Baselines at the chosen n: `fixed_{cd,f}`, `ring_*`, `platform_*`, `onetrace_*` |
| `records/<split>/<fold>/s<seed>/<method>_<mode>__<op>/<key>__<trace>.npz` | Records from logits; `<op>`: `r1`, `fmax`, `swap` (every 8th GT row) |
| `records/<split>/<fold>/grt__fmax/<key>__<trace>.npz` | Raw GRT at its F-max |
| `records/val_*/<fold>/{R,C,L}__own/<view>__<trace>.npz` | Single sensors on validation frames |
| `logits/<split>/<fold>/s<seed>/<method>_<mode>/<key>/<trace>/` | `frames.zst`, `index.npy`, `rows.npy`, `ts.npy`, `meta.json` |
| `logits/<split>/<fold>/grt/<key>/<trace>/` | GRT, same format; `key` = `r-<radar variant>`, or the view on validation |
| `curves/<split>/<fold>/...npz` | Per-frame values at every threshold of `GRID`: `curve [frames, thresholds, vars]`, `vars`, `grid`, `row`, `ts`. Validation: all frames. Test: every 8th GT row |
| `attribution/<fold>/s<seed>/<column>/<key>__<trace>.npz` | `false_cells`, `true_cells` `[frames, 8 labels, 4 range bands]`, every 8th GT row, at R1 |
| `gates/<fold>/s<seed>/<mode>/<key>__<trace>.npz` | GRLF weights `w4 [frames, 4, 256, 64]` uint8 (R, L, C, keep radar), every 40th GT row |
| `sheets/<fold>/<row>.png` | Contact sheets, seed 0. Hahner rows are named `__NOT-FOR-OSHKOSH` |
| `reports/gate_tier1.md`, `gate_tier2_{r1,fmax}.md` | Gate table per fold and seed, with `.json`. PROPOSED |
| `reports/tier2_summary.md`, `reports/pilot.md` | Operating points, clean F comparison, AP, directed terms, buckets, first-hit, swap, attribution, gate weights; pilot checks |
| `pilot/` | Pilot logits, every 80th GT row. Not for analysis |

## Keys and splits

`<split>`: `test`; `val_assigned` (each validation frame under its own scenario; `scen` says which); `val_clean` (every validation frame clean). Validation frames are the fold's `val` rows with the final traces removed: 1,113 / 1,057 / 874, from the other two development locations. Validation selects; test only reports.

`<key>` is what a mode's input depends on, so rows with the same input share a shard: `defs.input_key(row, mode)`, e.g. `r-mud_s3__c-tc_mud_s3`. On validation the key is the view. The loader maps rows to keys for you.

`mode`: `CLR`, `CR`, `R` (camera and LiDAR absent). Stored on test: `raa_rc` CR, R; `raa_rcl` CLR, and CR on clean only; `ralf` CLR, CR, R; `grt`. See `plan.json` for anything the budget cut.

## Record columns

All float32, one row per frame (`frame` = GT row of the stride-4 root, `ts`, `trace`). Distances in metres. On `val_assigned` there is also `scen`.

| Column | Meaning |
|---|---|
| `chamfer_m` | Pinned nrdk Chamfer in metres (bins × 0.0873772): `(d_gt + d_pred) / 2`, 5.592 m if either set is empty |
| `d_gt_m`, `d_pred_m` | GT → nearest prediction, prediction → nearest GT. NaN when `on_empty` fired |
| `cells_pred`, `cells_gt`, `on_empty` | Cells within the FOV; `on_empty` is 1 if either set is empty |
| `p025 r025 f025`, `p05 r05 f05`, `p10 r10 f10`, `p20 r20 f20` | Precision, recall, F at τ = 0.25, 0.5, 1.0, 2.0 m, `d < τ`. F = 0 if P + R = 0 |
| `b0_10_*`, `b10_22_*` | The same set for range < 10 m and ≥ 10 m. The bucket picks the points averaged; nearest neighbours are searched in the whole other set. No predicted or no GT point in the bucket: Chamfer 5.592 m, F 0. Filter on `b*_cells_gt > 0` when averaging |
| `fh_mae_m` | First-hit range error per FOV azimuth column, over columns where both have a hit |
| `fh_cov`, `fh_false`, `fh_r05` | GT columns with a predicted hit; predicted columns with no GT hit; GT columns with a predicted first hit within 0.5 m |

`op`: `r1` stored per-run threshold (R: `prob ≥ 3/255`); `fmax` the best grid threshold for mean F@0.5 on `val_assigned`, held fixed across rows; `stored` the existing `metrics.npz`; `swap` the map against GT of the same trace at least 30 s away; `own` a sensor's own binary map. Flags `reference_only` (rule 1) and `nc_derived` (rule 11) come from `(method, mode, row)`.

## Logits

`level = clamp(ceil((logit + 10) × 10) − 1, 0, 255)`, uint8, FOV columns only, one zstd frame per map. `logit > t` is exactly `level >= threshold_level(t)` for `t` on the 0.1 grid, ties included. Level 0 is `logit ≤ −9.9`, so anything deeper cannot be ranked. `dequantise` returns mid-points (error ≤ 0.05 unclipped). C and L have no logits: they are binary maps with one operating point.

`attribution` labels: `none` (no input within 0.5 m: the model generated the cell), `L`, `C`, `R`, `L+C`, `L+R`, `C+R`, `L+C+R`. Range bands 0–5, 5–10, 10–15, 15–22.4 m. R means `prob ≥ 3/255`.

**Numerical noise.** Autocast rounds to bf16, and the result depends a little on what else is in the batch: a rerun of the same batch is identical, but changing the batch size moved logits by up to 0.125. Do not read meaning into threshold differences below about 0.1 logit.

## Rules for readers

- Select on validation, report on test. `baselines/<fold>/test/` and `curves/test/` exist so nobody reruns anything, not to choose from.
- `hsmoke_*` are research-only (rule 11). Do not use Hahner rows for selection.
- Numbers in the store are not claims. Do not write to this store from a reader; put derived files elsewhere.
