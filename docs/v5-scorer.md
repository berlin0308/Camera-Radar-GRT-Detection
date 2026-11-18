# Protocol v5 scorer additions (Eng, 2026-11-13): section 4.6, CPU only

`eval/v5_score.py`, plus `sbev/gate_v5.py` `val_dets` / `gate_from_dets` / `gate` (the recipe gate read from the validation `det.npz`). Design: `docs/designs/v5-detection-first.md` sections 4.2, 4.3, 4.6, 6, 10; constants `configs/v5_detection.yaml` (unchanged, sha256 checked). **No v5 AP has been computed:** the code was run only on synthetic det files and synthetic truths (`tests/test_v5_score.py`), never on real forwards (none exist) or on the det-v1 labels.

## What it does
- **Guards.**
  - The config sha256 must be the registered one.
  - Margin, sensitivities and motion eligibility come from `configs/v4_strata.yaml` (its own registered sha256 is checked), with asserts that `configs/v5_detection.yaml` states the same values.
  - A label set must be frozen and pass `detect.gt_build.verify`. Its version and MANIFEST sha256 go into every output.
  - `provisional:*` labels need `--allow-provisional` (the config says `provisional_allowed: false`), and the output is then marked provisional.
- **Cell rule.**
  - delta with a paired 10 s block-bootstrap CI.
  - Outcome words at 0.05, plus the 0.025 and 0.10 sensitivities.
  - A statement holds only if S0 to S3 agree.
  - Skill guard: below the prior's AP + 0.05 a cell reads `no_skill`.
- **D1.**
  - Per fold, plus fifth's seed 1 (seeds must agree).
  - Radar-not-used guard: neither fusion column's lower bound against C reaches 0.05 under every scoring.
  - GT-source companion: a delta on OpenBox-origin boxes and one on VoxelNeXt-origin boxes; the other source's boxes become ignore regions, as Amendment A's motion strata.
  - Control rule for a KILL: on every fold, C+R-GRT vs C+R-CFAR-1 must be good enough, and C+R-GRT-5 vs C+R-CFAR must not be GRT needed; otherwise "sweep-attributed" or "controls missing".
  - Anything else is NOT DECIDED, worded "not resolved on the development folds".
- **D2:** per family, the S1 to S4 mean (`strata_score.paired_mean`), counted over families with one outcome on all three folds.
- **D3:** per row, the CI of AP(C+R-GRT) − max(AP(R-GRT head), AP(C)); the v4-style min is the sensitivity.
- **DiD_M:** four series under one set of weights. It is eligible only under the 0.40 unknown share and the 40-box / 15-block minimum; otherwise descriptive, never a claim. `score()` still does not build the motion series. Since the `motion-v5` freeze (2026-11-18, section 6.1), `scripts/v5_motion_series.py` builds them from this module's pieces and `detect/motion_v5.load()` (hash-checked). It reads every cell twice (`auto` and `motion`) under S0 to S3; results are in `docs/results/v5-motion-series.md`.
- **nuScenes-style AP** (sensitivity): written for C, C+R-GRT and C+R-CFAR, both classes, near, clean; see Implementation choices.
- **Table A** cells (VRU / vehicle × near / far, clean) carry the same outcome words.
- **Detections:** `sbev/forward_v5.py`'s pre-NMS `det.npz`, with the NMS radius chosen per column on its validation rows (`gate_v5.choose_nms`). A label row missing from a det file is refused.

## Implementation choices (the design is silent; recorded here)
1. **D3's max is taken per bootstrap resample** (the better of R-GRT and C in each resample), not fixed by the point estimate.
2. **The GT-source companion uses Amendment A's minimum cell** (40 counted boxes in 15 blocks). A source below it reads "n too small" and is not compared; otherwise the 13 to 21 % VoxelNeXt-origin share of near VRU would make every fold "depend on the GT source" by noise.
3. **nuScenes-style AP uses det-v1's 101-point precision envelope**, then nuScenes' `calc_ap` clipping (recall levels up to 0.1 dropped, precision − 0.1 clipped at 0, / 0.9). It averages over 0.5, 1, 2 and 4 m.
4. **The skill guard reads the prior's AP on the same test rows (S0)**, with K chosen on validation (`gate_v5.prior`), and overrides the statement of every margin.
5. **A column counts as available only with its validation det files** too (its NMS radius is chosen on them), so a column with test files only is skipped rather than stopping the run.
6. **D3 needs the radar-only R-GRT head's detections** (`det/r_grt/<row>/<trace>`). Until those exist, D3 reads NOT DECIDED with that reason.

## Commands (after the freeze and the forwards; not run)
```
python -m sbev.gate_v5 gate --version det-gt-v1-dev
python -m eval.v5_score score --version det-gt-v1-dev --out $V5_ROOT/results/v5_score.json
```
