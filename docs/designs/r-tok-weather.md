# R-tok under v5 weather: pre-registration

Written 2026-11-15, before any weather score of R-tok, R-logits or R-map exists. Po-Lin approved the idea ("好", via main, 11/15). GPU spend waits for his separate OK (rule 7).

## 1. Question

Does R-tok's lead over R-map, and over the no-sensor prior, hold when the radar is degraded by rain, snow or mud at severities S1–S4? R-tok is the box head on GRT's frozen occ2d decoder tokens (`docs/designs/r-tok.md`). The question is about robustness only: no head is trained on degraded data (CLAUDE.md non-goal), so this measures how heads trained on clean radar behave under the v5 simulator.

## 2. What is fixed

- **Heads.** The trained seed 0 and seed 1 heads, as they are (`results/det_v1/rtok/rtok_{rtok,rlogits,rmap}_<fold>_s<seed>/head.pt`). No retraining. The NMS radius per class and the prior's K per class stay as each head selected them on clean selection rows. There is no reselection under weather.
- **Inputs.** Radar only.
  - R-tok and R-logits read GRT occ2d decoder tokens of the degraded radar.
  - R-map reads the v5 weather probability maps (`scoreboard_v5/cache/radar_bev/<cond>_s<lvl>`).
  - Both come from the raw I/Q degraded by `configs/degradation_v5.yaml` (sha256 `7434008f…8800`, the file that stamped the v5 maps). The degradation noise is seeded by the frame timestamp, so a forward over the scored rows only gives the same frames as the v5 maps. This is checked: `sigmoid(W·token + b)` must reproduce the stored v5 probability within 3 of 255 levels on every checked row, as `detect/rtok.py check_alignment` does for clean.
- **Conditions.** rain, snow and mud at S1, S2, S3 and S4: 12 conditions. Clean is the reference and is not rerun: it is the seed 0 and seed 1 results already reported. Smoke is not included: it was not rebuilt under v5.
- **Folds.** fifth, central and ptbreeze (the development folds). The rows are each fold's det-v1 test label rows (10,115 rows in all). Final folds are never read; `refuse_final` guards the loaders.
- **Labels and scoring.** `det-gt-v1-dev` (frozen, verify must pass). The ground truth is the clean-LiDAR labels for every condition: the weather degrades only the radar.
  - S0 is primary. S1–S3 are reported as sensitivity only.
  - AP in [0, 10) m, per class (VRU, vehicle).
  - 95 % paired 10 s block bootstrap, with the same blocks and weights as the clean score.
- **Labels of a difference.** The rule of `docs/designs/r-tok.md` §5:
  - `better`: the CI is above 0.
  - `worse`: the CI is below 0.
  - `unresolved (±h)`: otherwise, with h the CI half-width. Unresolved is never read as "no difference".

## 3. Comparisons

For each condition, fold, class and seed:

| comparison | role |
|---|---|
| R-tok − R-map | primary: does the lead over the occupancy-map head hold |
| R-tok − prior | primary: does R-tok still carry anything above the no-sensor prior |
| R-tok − R-logits | secondary: is the token's extra information still there |
| R-map − prior | context: does the R-map head still carry anything |
| R-tok(cond) − R-tok(clean), R-map(cond) − R-map(clean) | descriptive drop, with no label (unpaired across inputs: the same rows, but different detections) |

## 4. Outcomes, fixed now

A comparison is decided per condition and class, over the 3 folds and 2 seeds (6 labels, S0):

| labels of R-tok − R-map | what the report says |
|---|---|
| `better` on all 6 | the lead holds under this condition |
| `better` on some, none `worse` | the lead holds on some folds or seeds only; reported per fold, no condition-level claim |
| `unresolved` or `worse` on every fold, on both seeds | the lead is lost under this condition |
| any `worse` | reported as such, whatever the rest |

The same table applies to R-tok − prior: "lost" means that under this condition R-tok's detections are not shown to beat the no-sensor prior.

Reading over levels. Each condition is read as a sequence S1 → S4. The report gives the highest level at which the lead holds, and whether the pattern is monotone. A non-monotone pattern (held at S3, lost at S2) is reported as such and is not smoothed.

Multiplicity. There are 12 conditions × 2 classes × 3 folds × 2 seeds = 144 primary labels per comparison. There is no correction. Claims are made only at the condition × class level, using the 6-label rule above. A single label is never quoted as a finding on its own.

Two seeds do not estimate head-training variance. Each seed's CI covers frame sampling only. A condition-level claim needs both seeds, which is why the rule asks for all 6 labels.

## 5. What this does not test

- The simulator. The v5 degradation has ASSUMED terms (`configs/degradation_v5.yaml`, `docs/experiments.md` Protocol v5). A result here is a result under that simulator.
- Training on weather. A lost lead does not mean the token has no information under weather. It means the clean-trained head does not use it.
- Camera or fusion. This is radar only.

## 6. Cost (measured on a smoke run before this was approved; see §7)

The tokens for the scored rows are exported by `bev/grt_tokens_rows.py` with `IQ1M_DEGRADATION_CONFIG=configs/degradation_v5.yaml`. Every GPU second is booked on the R-tok ledger line (`results/det_v1/rtok/ledger.tsv`, stage prefix `w_`). The work runs on GPU 1 (A6000) only, nice 10, 8 loader workers. (Run on 11/15: Po-Lin approved GPUs 0 and 1, both A6000, so every forward of this run is on one GPU type (rule 15); one lane per GPU, 6 loader workers each. See §8.)

## 7. Smoke and estimates (11/15)

**Tokens for the weather forwards had not been saved.** The v5 weather forwards (`scripts/run_v5_phase0.sh grt`) ran `bev/grt_to_bev.py`, which keeps only `occ` and `prob`. The only token caches are `clean` and `scale/` (pre-v5: `configs/degradation.yaml`, levels 2–3, T2 rows). So Po-Lin's 11/12 request to keep tokens on the v5 weather forwards was not carried out.

**Smoke run** (GPU 1, `rain_s2`, every 5th fifth test row, 545 rows; log `logs/det_v1/rtok_weather_smoke.log`, output `cache/grt_tokens/occ2d_small/v5_smoke/`):
- Timing: 31 s in the loop (17.6 rows/s, set by reading raw I/Q from the NAS) plus about 28 s to start up. Booked 59 s, stage `smoke_tokens_rain_s2_fifth_545`.
- Alignment: on 109 of the rows, `sigmoid(W·token + b)` matches the stored v5 `rain_s2` probability to at most 1.03 of 255 levels. The median gap to the clean map on the same rows is 193 levels. So the rows-only forward reproduces the v5 frames.

**Estimate (ESTIMATE, from the smoke):**

| item | basis | GPU-h | disk |
|---|---|---|---|
| tokens, 12 conditions × 10,115 test rows | 0.057 s/row + 30 s start per condition | 2.0 | 119 GiB (1 MiB/row, fp16) |
| head inference, 12 conditions × 3 folds × 2 seeds × 3 heads | token reads dominate (about 10 GiB per condition) | 0.3–0.5 | detections only, < 1 GiB |
| bootstraps and labels (S0–S3) | CPU, nice 19, ≤ 8 threads, server5 per rule 15 | 0 | — |
| **total** | | **≈ 2.5** (stop proposed at 3.5) | **≈ 120 GiB** |

- Forwarding the full traces instead would cost about 3.0 GPU-h, from the v5 ledger (about 900 s per condition over the 4 traces), and 4 times the disk. The rows-only forward is cheaper.
- Inline heads, which keep no tokens, would save the 119 GiB but not GPU time, and they would leave nothing to reuse (for example, for a v5 token fusion column).
- The R-tok ledger line is at 6.72 GPU-h after the smoke. Its current stop is 8, so the job needs that stop raised, to about 10.5.

## 8. Run (11/15)

Po-Lin: "同意，开跑" (via main, 11/15): about 2.5 GPU-h, the weather tag stops at 3.5 GPU-h, the R-tok line's stop raised from 8 to 10.5; GPUs 0 and 1 (both A6000, one GPU type); tokens under `cache/grt_tokens/occ2d_small/`.
- Code: `detect/rtok_weather.py`, `scripts/run_rtok_weather.sh` (lanes `rtokw_g0`, `rtokw_g1`; logs `logs/det_v1/rtok_weather_g{0,1}.log`), scoring on server5 CPUs (logs `logs/det_v1/rtok_weather_score_s5_{a,b,c}.log`). Nothing in §2–§4 changed.
- GPU: 2.85 GPU-h on the weather tag (12 conditions; tokens 37–555 s and inference 294–429 s per condition, slower as this machine's load rose to about 67; includes the 59 s smoke and a 73 s first attempt that failed on the known occ2d jaxtyping bug before any token was written). The R-tok line is at 9.54 GPU-h. Disk: 119 GiB of tokens (`cache/grt_tokens/occ2d_small/v5`), 1.1 GiB of detections and reports.
- Input check: for every condition and trace, sigmoid(W·token + b) is within 1.07 of 255 levels of the stored v5 map on the 5 checked rows (refused at 3); the v5 maps' timestamps equal the clean radar rows; every token folder carries the v5 stamp.
- Consistency check of the scorer: the prior, which does not depend on the radar, gives exactly the clean report's AP and CI under S0–S3 on rain_s1 fifth seed 0.
- Results: `docs/rtok-weather-results.md` and `docs/experiments.md` (11/15).
