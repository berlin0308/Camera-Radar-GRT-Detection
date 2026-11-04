# Scoreboard data: design

Status: design, reviewed 2026-11-04 by three fresh-context agents (`egm:egm-design`, `egm:egm-codebase-details`, `egm:egm-implementation-readiness`) under Po-Lin's instruction for this package, findings handled below. No typed `/egm:*` commands. Budget for this package: 40 GPU-hours, 500 GB of new disk. Everything it produces is exploratory until Po-Lin adopts a
rule. Names: `raa_*` = CAPRA, `ralf` / `g1r_*` = GRLF.

## Problem

A map that uses no sensor scores a Chamfer close to CAPRA's on mud S3, so the current scoreboard cannot say how much of a score
comes from sensors. Research also needs to test thresholds and post-hoc rules, but CAPRA and GRLF test maps were never stored:
each new question means another GPU run. This package measures and stores; it does not decide what the evidence means.

## What it produces

Everything lands under `data_s4/scoreboard/` (`data_s4` by default; a driver takes a caller's `IQ1M_DATA` and sets `IQ1M_STRIDE=4`, because
`bev/grt_tokens_rows.py` reads the wrong frames without it), never over existing results. Git holds code and docs only.

```
scoreboard/
  STATUS.md                     done / running / missing, cost so far, known problems
  manifest/<host>_<pid>.jsonl   one line per finished output, one file per writer: path, kind, git commit, definition, frames, bytes, sha256
  ledger/<host>_<pid>.jsonl     cumulative GPU seconds per forward pass
  baselines/<fold>/             orders/ (maps), val/ (curves), selection.json, test/ (curves, written only after selection.json)
  records/<split>/<fold>/       per-frame metrics; one npz per unique map; the alias from (row, mode) to a map is computed by defs.input_key
  logits/<split>/<fold>/s<seed>/<method>_<mode>/<key>/<trace>/ {frames.zst, index.npy, meta.json}
  logits/<split>/<fold>/grt/<key>/<trace>/ ...
  curves/<split>/<fold>/        per-frame threshold curves on sampled frames
  gates/, attribution/, sheets/, reports/
```

`<split>` is `test`, `val_assigned` or `val_clean` (baseline records: `val`; GT is the same in both views). A *unique map* (`key`) is what a
mode's input depends on, the same dedupe as `fusion.raa_protocol.mode_key`, so the six rows that share `r-clean__c-tc_clean` under
CR are stored once. The loader hides this. `reference_only` and `nc_derived` depend on the row and mode, so the loader computes them from
`defs`, not from a shard.

## Frames

**Test:** the fold's test traces, in the `data_s4` frame order. Every GT row for stored maps (R, C, L, baselines) and for the
existing `metrics.npz`. Logits and logit-derived records use every 2nd GT row (2.5 Hz), because storing all frames would exceed the
disk budget (estimate below). 10 s bootstrap blocks still hold about 25 frames.

**Validation:** the fold's `split == "val"` rows of `cache/t2_scale/assign` **minus `outdoor/shadyside.west` and
`bike/edgewood.*`**. GRT's training traces have only `train` rows, so these frames are all from the other two development locations, GRT never
trained on them, and every cache exists at those rows (1,113 / 1,057 / 874 frames for fifth / central / ptbreeze). On ptbreeze they are all
handheld, a bike fold selected on handheld frames; this is stated, not fixable without the final traces. Two views: `assigned` (each frame under its own scenario, as the training pipeline saw it) and `clean` (every
validation frame clean).

**Finding to report, not to fix:** protocol v3 item 1 says the final folds are "never trained, scored or inspected", but
`fusion.token_adapter_scale.fold_items` loops over `grt_train() + HELD`, so dev-fold models trained on 4,177 of about 47k frames
from the final traces, and 602–696 of the 1,500 validation frames behind each stored R1 threshold come from them. This package
keeps the stored R1 values and retrains nothing, excludes those traces from everything it computes, and reports this plainly
for Po-Lin to judge. Only row lists were read to find this; no GT or score of those traces.

## Methods and rows

Rows: the report's 31 rows (`configs/fusion/g1r_v1.yaml`: `scenarios | eval_scenarios`). Columns: R, C, L, RALF (R+C), RAA (R+C),
RALF (R+C+L), RAA (R+C+L), fold × seed 0 / 1. Each record carries `reference_only` (rule 1: L and R+C+L on clean / night rows) and
`nc_derived` (`hsmoke_*`: the LiDAR variant comes from Hahner's CC BY-NC simulator, rule 11; no `scoreboard/` file imports it).

| method_mode | test rows (keys) | why |
|---|---|---|
| `raa_rc_CR`, `ralf_CR` | 22 | report columns |
| `raa_rcl_CLR`, `ralf_CLR` | 31 | report columns |
| `raa_rc_R`, `ralf_R` | 17 | camera-absent path, which Research asked about |
| `raa_rcl_CR` | clean only | the "clean L absent" row of the claim 2 set |
| `grt` | 17 | anchor; same quantisation, same pass |

Cut first if disk runs short: `raa_rcl` R / CR (the rest of them are not stored at all, for that reason), then `ralf_R`.

## Tier 1: no GPU

### No-sensor baselines

Training frames: the fold's `split == "train"` rows, minus final traces (a slightly smaller set than the models trained on; stated
because of the finding above). GT is condition-free, so a baseline scores the same on every row.

| variant | map | n chosen from |
|---|---|---|
| `fixed_cd` / `fixed_f` (the gate's baselines) | top-n cells of the per-cell mean clean-LiDAR map, within the FOV | validation: min mean Chamfer / max mean F@0.5 |
| `ring_cd` / `ring_f` | the k range rings with the highest mean occupancy | same |
| `platform_cd` / `platform_f` | as `fixed_*`, but only training traces on the fold's platform (handheld or bike) | validation frames of that platform; on ptbreeze none exist, so all validation frames |
| `onetrace_cd` / `onetrace_f` | as `fixed_*`, from the single training trace that scores best | 400 validation frames, leaving out the candidate trace's own frames |

`fixed_loto` repeats the fixed map's n-to-score curve with each validation frame scored on a map that excludes its own trace. It measures how
much sharing a trace biases n. The gate uses `fixed_*` because the brief fixes "validation frames"; if the two pick different n, the report shows both skills.

n grid: 1k, 2k, 3k, 5k, 7.5k, 10k, 15k, 20k, 30k, 40k, 50k, 60k, 80k, 100k, 120k, 140k, 163k (whole FOV). The full n-to-score curve is
saved for validation and test frames in separate folders, so other choices can be read later without rerunning. Test frames report; they never
select. `baselines.py` writes `selection.json` before it opens a test frame; `load.skill()` defaults to that selection and labels any other choice `exploratory`.

A prior fitted on a *test* trace (an "oracle scene prior") is out: it fits a parameter on test frames.

### Per-frame records

Computed on predicted cells ∧ FOV vs GT ∧ FOV, same as `eval.fscore_eval.ChamferF`, from one KD-tree query in each direction:

- `chamfer_m`: pinned nrdk definition, `(mean d_gt + mean d_pred) / 2 × RES`, with `on_empty = 64` bins = 5.592 m if either set is empty.
- `d_gt_m` (GT → nearest prediction), `d_pred_m` (prediction → nearest GT), both NaN when `on_empty` fired.
- `cells_pred`, `cells_gt`, `on_empty`.
- `p_T`, `r_T`, `f_T` for τ in 0.25, 0.5, 1.0, 2.0 m. `f_T = 0` if `p + r = 0`.
- The same set for buckets `b0_10` (range < 10 m) and `b10_22` (range ≥ 10 m).
- First-hit (polar, per FOV azimuth column; first occupied range bin): `fh_mae_m` over columns where both have a hit,
  `fh_cov` = share of GT columns with a predicted hit, `fh_false` = share of predicted columns with no GT hit,
  `fh_r05` = share of GT columns with a predicted first hit within 0.5 m.

**Bucket rule.** A bucket selects the *points being averaged*; the nearest neighbour is still searched in the whole other set. So a
GT point at 9.9 m matched by a prediction at 10.1 m counts as matched, and there is no artificial boundary. If a bucket holds no
predicted point or no GT point, its Chamfer is 5.592 m (`on_empty` applied per bucket) and its F is 0: P is 0 with no predicted point, R is 0
with no GT point, and otherwise each is computed against the whole other set, as is the directed term of the side that has points. Report tables average
bucket numbers only over frames with GT in the bucket; the per-frame store keeps every frame and its counts. Per-bucket numbers do not sum to the frame's.

Tier 1 record sources: R (`radar_bev/<v>/prob.npy ≥ 3`), C and L (`occ.npy`), with `valid.npy` and sector mixes handled exactly as
`scripts/protocol_v3_report._single`, and baselines. RALF and RAA test maps do not exist yet, so Tier 1 uses their `metrics.npz`
(every row: Chamfer, P, R, F at 0.5 m), which are enough for skill and the gate. Tier 2 adds the rest.

### Skill and the gate

`SS_CD = 1 − CD / CD_fixed`, `SS_F = (F − F_fixed) / (1 − F_fixed)`, means over the fold's frames (per-frame F averaged, as the
report does), `CD_fixed` from `fixed_cd`, `F_fixed` from `fixed_f`. CIs: `scripts/protocol_v3_report` block bootstrap (10 s blocks over
the fold's traces, 2,000 resamples, 95 % percentile), the ratio recomputed in each resample with the same weights on both sides.

**Proposed gate, not adopted (Po-Lin decides):** a row supports claim 1 or 2 only if both skill CIs exclude 0. One state per (method_mode, row,
fold, seed): `pass` (both lower bounds > 0), `below` (either upper bound < 0), `unresolved`, and `reference` for `reference_only` cells, which are never `pass`. The stored data are the
per-frame scores and CIs; states exist only in reports labelled PROPOSED. Frames of the method and baseline are joined on (trace, row), with n reported.

## Tier 2: GPU budget

### Forward passes

- **RAA + GRT:** tokens for degraded test frames are not cached (1 MB each would take about 340 GB at every 2nd row), so one live
  GRT pass per (radar variant, trace) = 68 passes. Each pass runs all RAA adapters of that trace's fold (seeds 0, 1; rc, rcl) on every
  key needing that radar variant, with camera and LiDAR features built once per key. `I/Q` degradation is deterministic per frame
  (seeded by timestamp), so a run can be resumed by group.
- **RALF:** per key, one `FusionEvalSet` pass running both seeds. Inputs are the stored radar `prob.npy`, as RALF was scored.
- **Validation:** cached tokens, no live GRT; RALF as above.

Both `score()` functions inline their forward pass, so `forward.py` imports their building blocks (`V2Src`, `drop_channels`, `load_grt`, `rows_loader`) and repeats the same two lines of autocast, and the pilot below proves the logits reproduce the stored scores. RALF needs 31 passes, not 70: one pass per row plus `drop_channels` serves all modes, skipping keys already done, with `g1_protocol.score`'s input-equality assert kept.

### Quantisation

`level = clamp(ceil((logit + 10) × 10) − 1, 0, 255)`, uint8, FOV columns only (638 × 256), one zstd frame per map frame.

- This makes every threshold on the 0.1 grid exact, ties included: `logit > t ⇔ level ≥ (t + 10) × 10` (R1 values are on the 0.5 grid). Autocast gives
  bf16 logits (steps of 1/32 near −4.5), so exact ties at a threshold are common and a plain `floor` would break reproduction. Level 0 means
  "≤ −9.9". Anything lower cannot be ranked; a reader doing top-k deeper than that gets ties, and the loader exposes the count.
- R's R1 point is `prob ≥ 3` (`uint8(sigmoid × 255)`, logit ≥ ln(3/252) = −4.431, off the grid), so R's R1 records always come from
  `prob.npy`, and the `grt` logits are for curves and for F-max. The pass checks them against `prob.npy` and writes the mismatch to the manifest.
- CAPRA residual = RAA logit − `grt` logit on the same radar variant (`defs.radar_key`) is derived offline by `load.residual()`, with error ≤ 0.1 except where either side clips; the function also returns that mask.

### Pilot, then budget

A first sample on 320 frames of fifth gave 15–85 KB per compressed map at a −8 clip. Assuming 55 KB, 897 map sets (846 + 51 `grt`) at every 2nd row come to about 335 GB, plus
validation 5 GB, records and curves 10 GB. Every frame would be about 670 GB. GPU: 345k GRT frames at the measured 25 fps is 3.8 GPU-h before the extra keys; RAA about 8–12 GPU-h, RALF about
4 GPU-h, validation under 1 GPU-h.

**A pilot runs before any full pass:** all folds, seeds, columns and keys on every 40th GT row. It writes real KB per map by column and GPU seconds to `STATUS.md`, and compares every (method, mode, key) with stored
`metrics.npz` on the identical rows: mean Chamfer within 0.01 m, or the run stops non-zero before a full pass. It also compares the `grt` logit against `prob.npy`. From the pilot's real numbers, the driver picks the stride.

**Ladder if the projection (kept per column, cumulative) passes 450 GB:** drop `ralf_R`, then `raa_rc_R` for the second seed; past that the pilot fails and the run stops. **Hard stops**: `store.budget_check` at 38 GPU-h or 480 GB raises, and the driver exits non-zero with no done line (rule 13). `ledger/` holds wall time × GPUs including NAS waits.

### Offline, from logits

- **F-max:** per (method_mode, fold, seed), the threshold in −8 … +3 (step 0.5, RALF's grid) with the highest mean F@0.5 over `val/assigned`.
  Held fixed across rows, like R1. Records are written for both R1 and F-max on all stored frames, test and validation.
- **Curves:** per-frame values at each grid threshold, on all validation frames and every 8th GT row of test. **Validation and test
  are kept in separate files.** Per-frame Chamfer, directed terms, cells, P / R / F at 0.25, 0.5, 1.0 m.
- **Tolerance AP:** from those curves: `AP_T = Σ (R_k − R_{k−1}) P_k` over thresholds, descending, `R_0 = 0`, with frame-mean P and R. Named
  `ap_grid_T` because it is threshold-free only down to the grid.
- **Clean F comparison on validation:** paired bootstrap of R vs RAA (R+C), R vs RALF (R+C) at R1 and F-max on `val/clean`, per fold
  and seed. On validation, a model's F-max was picked on similar frames, so this compares validated operating points rather than
  held-out ones; the same pair is also reported on test.
- **Swap control:** the method's map against the GT of the same trace's nearest row at least 30 s later (else at least 30 s earlier), R1 only, every 8th GT row; skipped frames are counted. The drop from the
  matched score is the frame-specific part (E2 on the Research page).
- **False-cell attribution:** a false cell is predicted at R1 and at least 0.5 m from any GT cell (the complement of the metric's `d < τ`). Source: within 0.5 m of an occupied
  L input cell, of a C input cell, or of R (`prob ≥ 3`), a 7-way label plus `none`, split by range band (0–5, 5–10, 10–15, 15–22.4 m).
  Rows: ptbreeze `hsmoke_s3`, `night4_lsector3`, `mud_s3` first, then every row and fold on every 8th GT row if CPU allows.
- **GRLF gate maps:** weights `w4` (R, L, C, keep radar), uint8, azimuth-pooled ×4 to 256 × 64, every 40th GT row, every row and mode.
  Their summary by row and range goes to `reports/`.
- **Contact sheets:** GT, the fixed map, R, RALF and RAA (both modes) on 6 evenly spaced frames per row and fold, seed 0, R1, plus the
  F-max panel for RAA (R+C). PNG at about 200 KB each.

Gaps by construction: C and L are stored as binary maps, so they have one operating point and no curve. Camera logits would need
another camnet forward pass, and L has no logit at all.

## Using it

`scoreboard/load.py`: `records(...)` returns a pandas DataFrame filtered by method, mode, row, fold, seed, split, op-point, with `frame`
and `ts`; `logits(...)` / `residual(...)` iterate maps; `skill(...)` recomputes skill for a chosen baseline. The CLI (`python -m
scoreboard.load`) does the same for quick checks. It opens files read-only and raises on a shard whose size or hash disagrees with the
manifest. `docs/scoreboard-data.md` is the data dictionary, with worked examples.

A logit shard is written to a temporary folder and renamed whole; other files use tmp + atomic rename, so what Research sees is complete. A finished shard is reused only if its definition and `FORWARD_VERSION` match; otherwise the run stops. `STATUS.md` is
rewritten by a small helper after each stage. Jobs: `scripts/run_scoreboard_tier1.sh`, `run_scoreboard_tier2.sh` (`scripts/lib/paths.sh`, `chain.sh`, registered in `tests/test_driver_failures.py`), tmux `sb1`, `sb2`, logs
`data_s4/logs/jobs/sb_*.log`; CPU stages run under `nice` with 24 workers without torch (`scoreboard/metrics.py` imports none; `records()` loads lazily).

## Integrity

- Definitions go to `docs/experiments.md` before any new score. A later change gets a dated line saying why and that scores had been seen.
- Before writing this, the author saw: Research's pages, the existing report, and a reproduction check on 320 fifth frames of stored
  scores (no new metric, no baseline).
- Validation selects. Test only reports.
- Final-fold traces: filtered by one function (`defs.dev_only`), and the catalog asserts none is present.

## Tests

`tests/test_scoreboard.py`, stdlib `unittest`:

- metric units: pinned Chamfer equal to nrdk's on random grids, bucket rule, first-hit, quantiser exactness at grid thresholds;
- the fixed map scored against itself, through the record writer: skill exactly 0 for each `_cd` / `_f` pair;
- clean LiDAR predicting a clean row: skill near 1 (real data, sampled), and exactly 1 on frames with GT if L is `clean`;
- empty output: Chamfer 5.592 m and negative skill;
- recomputing stored predictions reproduces `metrics.npz` (R, C, L exactly on sampled frames; RAA / RALF by the pilot above);
- shuffled frames lower the skill, and a row shift of ±1 degrades scores: stored timestamps equal GT's;
- a baseline's training rows, validation rows and test traces do not overlap, and no final trace appears anywhere.

## Not in scope

No retraining, no new degradation rows, no evidence-threshold method, no change to `GRT/nrdk` or the pinned Chamfer, no change to any
existing result, claim or plan wording, no Notion writes, no final-fold data, no Tartan\*.
