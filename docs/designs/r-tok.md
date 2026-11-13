# R-tok: a Table 5 method that reads GRT's decoder tokens instead of its occupancy map

Status: design note, revised 2026-11-09 after two `egm` reviews (design, implementation readiness). Budgeted package ≤ 6 GPU-h (Po-Lin, 2026-11-09: "Yes, queue R-tok", relayed by main). Source: Explore `explore/radar-representation` @ `56fb056`, `docs/explore-radar-representation.md` §3c and §4. Protocol in force: `docs/designs/detection-protocol.md` (det-v1) with Amendments 1–4. Code: `detect/rtok.py`, `eval/rtok_report.py`, `scripts/run_rtok.sh`; tests `tests/test_rtok.py`.

## 1. Question and claim

GRT's occ2d decoder emits 1,024 tokens per frame (64 azimuth patches × 16 range patches, 512-d, token index `a * 16 + r`). Its occupancy output is a frozen linear function of each token: patch logits = `Wt + b`, 256 values (`logit = caz * 16 + crng` inside the 16 × 16-cell patch). Explore found that a linear probe on the token finds about twice as many pedestrians at 1 % false positives as any probe on the occupancy output (§3c: TPR 0.47 vs 0.21 with OpenBox labels, 0.47 vs 0.28 with VoxelNeXt labels), and that the part of the token in the null space of `W` does as well as the whole token.

Claim to test, radar only, clean rows: **a box head on the frozen decoder tokens (R-tok) has higher det-v1 AP than the same trunk on the occupancy logits (R-logits), and than the existing R head on the occupancy map (R-map).** The first comparison carries the claim that the occupancy output drops usable information; the second says whether Table 5 should show R-tok.

Not claimed: that radar sees what LiDAR cannot. Labels need LiDAR points on the object (Explore §1). R-tok is a method with its own read-out: its trunk is larger than R-map's and works on the 64 × 16 patch grid, so R-tok − R-map is a Table 5 comparison, not an ablation.

Disclosure. The probes that motivated R-tok were trained on fifth and tested on central and the two ptbreeze traces with OpenBox and VoxelNeXt labels: the same development folds this design scores, on a different label set. R-tok is one pre-specified configuration, with no tuning against any score.

## 2. What changes against the Explore proposal

| Explore proposal | Here | Why |
|---|---|---|
| VoxelNeXt boxes on 31 GRT traces (B1, ≈ 1.7 GPU-h, not run) | The frozen det-v1 labels of the other development locations, by location | Amendment 3 (11/07): every Table 5 head trains on `det-gt-v1-dev`. B1 is not run; its GPU-h are not spent |
| Tokens on 31 training traces | Tokens on the development traces only (cached, clean) | The training rows are label rows of the development traces |
| "Never OpenBox or Claude output" | The labels are Claude's, Yihao's and Po-Lin's, audited | Amendment 3 replaced D2 |
| Outputs per patch | Outputs on the 256 × 256 grid by depth-to-space | `targets`, `decode` and the scorer stay as they are, and all three kinds share one output grid |

## 3. Method

**Input.** `data_s4/cache/grt_tokens/occ2d_small/clean/<trace>/tokens.npy`, fp16 `[rows, 1024, 512]`, row `r` = row `r` of `radar_bev/clean/<trace>/prob.npy` (the cache index that label rows use). One row is read from the memory map, reshaped to `[64, 16, 512]` and transposed to `[512, 64, 16]`. Nothing is held in RAM.

**Trunk (`TokHead`).** Two position channels (azimuth −1…1 over 64, range 0…1 over 16) are concatenated; 1 × 1 conv (cin + 2 → 128) + batch norm + ReLU (the batch norm standardises each channel after the first linear layer, for the token and the logits input alike); four residual blocks of two 3 × 3 convs (dilations 1, 2, 4, 1), padding keeps 64 × 16. About 1.4 M parameters.

**Output.** Two separate 3 × 3 + 1 × 1 heads give `C × 4 × 16` channels per patch (4 pooled azimuth columns × 16 range bins: a patch is 16 × 16 native cells and the head works on azimuth pooled × 4). They are rearranged to `[C, 256, 256]` with pooled column = `a * 4 + sa`, range bin = `r * 16 + sr`; `C` = 2 (VRU, vehicle heatmap) and 6 (dAz, dR, log l, log w, sin, cos). Because 1 × 1 outputs know nothing across patch edges, a depthwise 3 × 3 conv (identity at initialisation) follows on each output map so neighbouring patches can agree. The heatmap bias starts at −4. The rearrangement is unit-tested; `decode`, the focal loss and NMS are `detect/bev_box_head.py`'s.

**Recipe (item 11, identical for every kind).** 8,000 steps, batch 32, AdamW 1e-3, weight decay 1e-4, OneCycle 0.1, clip 5, bf16, no augmentation, uniform draws over the training rows with the run seed.

**Loss.** Focal loss on the heatmap plus 0.5 × L1 on the regression at positive cells, normalised as `bev_box_head`. Rows, targets and the masked loss are `detect/head_a3.py`'s (`train_rows`, `selection_rows`, `test_rows`, `targets_a3`, `focal_masked`), the one trainer of Amendment 3 for every method's head, not a copy: an ignore region (people in vehicles, occluded pedestrians, `unclear` and unresolved teacher boxes, the edge band) and every non-counted box is masked out of the heatmap loss inside its **footprint**, and so is every cell outside the scoring region; ignore cells carry no regression target; positives are never masked. Counted boxes inside the scoring region are the positives. (Revised 2026-11-13: an earlier draft masked a disc of the class matching radius around each ignore region, which is not the registered rule, `detection-protocol.md` section 8 and `configs/det_protocol.yaml` `ignore: mask_heatmap_loss`.) Depiction, reflection, other and dropped candidates are background.

**Rows (Amendment 3).** For a fold, the other development locations' label rows (`label_rows_with_teacher`), outside each trace's validation window (first to last v3.1 validation shard row, over every fold that validates on the trace) and not within 10 s (on `lidar_ts`) before the window's first row (`head_a3.train_rows`; revised 2026-11-13: the counts after the gap were 6,249 / 5,946 / 4,911 with the draft's own window, 6,251 / 5,948 / 4,913 with `head_a3`'s); selection rows: the fold's v3.1 validation shard rows that carry labels; test rows: the fold's label rows. Acceptance numbers, checked against Amendment 3:

| fold | training rows before the gap (Amendment 3) | after the 10 s gap | validation shard rows | with labels |
|---|---|---|---|---|
| fifth | 6,287 | 6,251 | 1,113 | 1,106 |
| central | 5,984 | 5,948 | 1,057 | 1,051 |
| ptbreeze | 4,937 | 4,913 | 874 | 869 |

The 5–7 shard rows per fold without labels have no OpenBox frame. Per-class NMS radius is chosen by [0, 10) m AP on the selection rows (S0). The 0.1-false-positives-per-frame threshold belongs to Table 5's own pipeline and is not part of this AP comparison.

**Labels.** Only `det-gt-v1-dev`, verified by `gt_build.truth`. The driver waits for its `MANIFEST.json`. Provisional labels are allowed for smoke runs only.

**Checks before every run (`check_alignment`).** Token `ts.npy` equals the radar `ts.npy` on every trace used; every training, selection and test row exists in the token cache; and `sigmoid(Wt + b)` rearranged to the 1,024 × 256 grid matches the stored probability of one row to within 3 of 255 levels (this verifies `unpatch_state.pt` and the patch layout).

**Folds, seed.** fifth, central, ptbreeze (back + out), seed 0.

## 4. Controls

| Control | What it isolates | Implementation |
|---|---|---|
| (a) **R-logits**: the same trunk on `Wt + b` as a 256-channel map on the 64 × 16 grid | The information the occupancy output drops. `Wt + b` is linear in the token and the trunk's first layer is linear, so R-tok can represent everything R-logits can; the difference is the 256-d null space, plus 32 k stem parameters of 1.4 M | A frozen 1 × 1 conv with GRT's `unpatch_state.pt` in front of an identical trunk with cin = 256 |
| (b) **R-map**: `detect/bev_box_head.py::Head(1)` on the 256 × 256 probability map pooled × 4 over azimuth | What the det-v1 protocol already scores as R | Trained here with the same code, rows, labels, recipe and selection as the others. If the Amendment 3 run trains R with another code path, the two must be compared before either is reported |
| (c) **No-sensor prior** | The floor | `detect/prior_detector.detections` / `select_k`, with cell counts of the same training rows' counted label centres and K chosen on the same selection rows (not the stored VoxelNeXt counts) |

Known bias. R-logits carries sub-patch position natively in its 256 channels; R-tok must encode it in the token. A VRU matches within 1.0 m, smaller than a 1.4 m range patch. If this costs R-tok, R-tok − R-logits understates the null-space information; the sign of the bias is against the claim. R-null (null-space projection only) is not run, for budget.

## 5. Outcomes, fixed before any head is trained

Every paired difference (10 s block bootstrap, 95 %) gets one label: `better` (CI above 0), `worse` (CI below 0), or `unresolved (±h)`, with h the CI half-width, the smallest difference that fold could resolve. Unresolved is never read as "no difference" (protocol §4.8). Labels are reported per fold and class, under S0 and under the three sensitivity scorings. Decisions are per fold, not pooled.

| R-tok − R-logits | R-tok − R-map | What the report says |
|---|---|---|
| better on every fold, S0–S3 | better | The token holds information the occupancy output drops, and Table 5 gains a row that beats R |
| better | unresolved or worse | The information exists but the head does not turn it into AP over R-map |
| unresolved or worse | better | R-tok beats R-map through resolution or capacity, not the null space; shown as a method row only, no claim about the token |
| unresolved or worse | unresolved or worse | Not supported |

**Kill criterion.** For a class, if R-tok − R-map is `unresolved` or `worse` on every fold, the report says plainly that R-tok does not beat the occupancy-map head on det-v1, whatever the probes showed. A `worse` on any fold is reported as such.

One seed: the bootstrap covers frame sampling, not head-training variance (11/04 showed non-overlapping seed CIs on ptbreeze). If the measured cost leaves room, a second seed of R-tok and R-logits (≈ 0.3 GPU-h per fold) is run and both seeds shown. Training and held-out loss on up to 256 selection rows are logged every 2,000 steps as a diagnostic of overfitting (4,900–6,300 rows, 1.4 M parameters); they are never used to stop or tune.

## 6. Scoring and report

`eval/det_score.py` as is (footprint matching, [0, 10) m, S0–S3), per fold, `results/det_v1/rtok/rtok_report_<fold>_s<seed>.json`; `eval/rtok_report.py` writes `rtok_report_s<seed>.md` with the AP table, the labelled differences and the sensitivity labels. R-tok is a clean-only row: degraded-radar tokens exist at assigned rows only and are not used, so it takes no part in degraded-row rankings or the §4.7 pair check. LiDAR rule 1 does not apply (radar only).

## 7. Cost and risk

Measured on a 100-step smoke run (GPU 1, fifth, warm cache, 400 rows) and extrapolated to 8,000 steps: R-tok ≈ 9 s per 100 steps (≈ 0.2 GPU-h), R-logits ≈ 5 s (≈ 0.11), R-map ≈ 33 s (≈ 0.73; B2 measured 0.63–0.65). Per fold ≈ 1.05, three folds ≈ 3.1 GPU-h plus selection and scoring, about 3.5 (ASSUMED until a full run: the token reads are 1 MB per row, about 256 GB of draws per head from a 6 GB working set, and may be I/O-bound on a cold cache). Ceiling 6. If a full run puts the total above 6, stop and report the new estimate.

The R-map heads are also Table 5's own R row if Amendment 3's run uses this code path, so that cost may be shared.

Risks: (1) token reads on the shared NAS: workers read the memory map, ≤ 12 GB RSS; the job waits while `anon` in `/sys/fs/cgroup/memory.stat` is above 40 GB (main's rule, 11/09, after an Eng OOM kill). (2) The head runs on any GPU (no OpenPCDet op), and `run_rtok.sh` takes only an idle one, never preempting `v4q_*`. (3) Block structure from the 1 × 1 outputs: the depthwise smoothing and NMS handle it; the selected NMS radius per class is in each report so a large radius flags a seam problem.

## 8. Smoke runs and the final folds

The smoke runs (`--smoke`, 60–100 steps, about 400 rows, provisional labels, `*_smoke` directories) check plumbing only. The scorer was run once on them to test the pipeline; nothing was read into a decision and no smoke number is recorded. A result needs frozen labels.

R-tok is not part of the final-fold run unless Po-Lin decides it should be. If it joins, `TokHead`, the recipe and the post-processing are frozen as written here and the head trains on the label rows of all three development locations (Amendment 3's final protocol). The token directories of `outdoor/shadyside.west`, `bike/edgewood.back` and `bike/edgewood.out` exist and are never opened (`refuse_final`).

## 9. Not decided here

Doppler or class auxiliaries, degraded-radar tokens, R-null, unfreezing the decoder (NO-GO, Explore §4).
