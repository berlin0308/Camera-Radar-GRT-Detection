# B15 blank-image control: results (2026-11-13)

Pre-registration: [blank_check_prereg.md](blank_check_prereg.md) (commit 1cd0f1a, before any call). Sample: [blank_check_sample.json](blank_check_sample.json). Code: `detect/motion_blank_check.py`. Batches: 6 (3 arms x 2 models, 100 requests each, 0 errors); 6.13 USD of the 10 USD cap; the motion budget stands at 104.36 USD of 200.

## Reading

**IMAGES, for both models, by the pre-registered rule (rho = 0.00 against the 0.40 line): the labels do not come from priors.** Every one of the 400 blank-arm replies (2 models x 2 blank arms x 100 items) is `unsure`, and none is unparsed. The reasons name the grey image: "the camera crops are blank", "fewer than two usable frames" (rubric R7). Without the images neither model guesses "stopped" for a car-shaped item or "unsure" for a person by habit; it says there is nothing to judge. The retest with real images reproduces the original answers (Opus 94 %, kappa 0.91; Fable 88 %, kappa 0.82), so the contrast is not noise.

**What this does not show.**
- Kappa is exactly 0 for a constant answer, so rho = 0 is the floor: the check separates "reads priors" from "needs the image", and cannot say more than that on the image side. The answers follow the rubric's rule for missing frames; they do not prove that the pixels are read correctly (that is Yihao's audit, `detect/motion_score.py`).
- A grey image is an explicit "no data" signal. A harder prior test is a plausible but wrong image (the crops of another item, the BEV kept or not); not run (it would cost about 3.4 USD of the 3.87 USD left, and was not briefed).
- With only the camera crops grey (`cam_blank`) both models still answer `unsure`, although they read the BEV map: 49 (Opus) and 31 (Fable) of the 100 replies give a displacement estimate from the dots, within 0.1 m of their original estimate (median, correlation 0.81 and 0.98). So the BEV track does not carry a definite answer by itself under rubric v1: the camera frames are needed to say moving or stopped. This is a property of the rubric text (R7), not of the models' vision.
- Only "unknown" boxes were sampled, `ignore` was not; n = 100 per model.

## Numbers (sample as drawn; 95 % stratified-bootstrap intervals; the report as written by `motion_blank_check.py report`)

100 sampled items, the sample as drawn (balanced over moving / stopped / unsure, VRU-heavy) is the primary measure; the population-weighted line (weights N/n per stratum; pool = consensus moving / stopped / unsure items outside the audit, 3355 items) is secondary. Stratified bootstrap, 2000 resamples, seed 15, 95 % intervals; kappa and rho as defined in `blank_check_prereg.md`.

## opus (claude-opus-5-5), 100 items with all answers

| arm | agreement with the model's own original answer | kappa | share unsure | share unparsed |
|---|---|---|---|---|
| cam_blank: camera crops grey, BEV kept | 41 % [38 %, 44 %] | 0.00 [0.00, 0.00] | 100 % | 0 % |
| both_blank: camera and BEV grey (priors only) | 41 % [38 %, 44 %] | 0.00 [0.00, 0.00] | 100 % | 0 % |
| retest: real images again (reference) | 94 % [90 %, 98 %] | 0.91 [0.84, 0.97] | 45 % | 0 % |

rho (kappa blank / kappa retest): camera grey 0.00 [0.00, 0.00]; both grey 0.00 [0.00, 0.00].
Agreement gap to the retest (points): camera grey 53 [48, 58]; both grey 53 [48, 58].

**Reading (opus), both-blank arm: IMAGES.** Camera-grey arm for the source of the signal: IMAGES.

Population-weighted (secondary): cam_blank agreement 73 %, kappa -0.00; both_blank agreement 73 %, kappa -0.00; retest agreement 96 %, kappa 0.91; rho both grey -0.00.

- vru (60 items): cam_blank agreement 37 %, kappa 0.00; both_blank agreement 37 %, kappa 0.00; retest agreement 97 %, kappa 0.95
- vehicle (40 items): cam_blank agreement 48 %, kappa 0.00; both_blank agreement 48 %, kappa 0.00; retest agreement 90 %, kappa 0.84

Answers of the both-grey arm against the original (rows original, columns grey; counts, unweighted):

| original \ grey | moving | stopped | unsure | ignore | ? |
|---|---|---|---|---|---|
| moving (29) | 0 | 0 | 29 | 0 | 0 |
| stopped (28) | 0 | 0 | 28 | 0 | 0 |
| unsure (41) | 0 | 0 | 41 | 0 | 0 |
| ignore (2) | 0 | 0 | 2 | 0 | 0 |

## fable (claude-fable-5-1), 100 items with all answers

| arm | agreement with the model's own original answer | kappa | share unsure | share unparsed |
|---|---|---|---|---|
| cam_blank: camera crops grey, BEV kept | 25 % [22 %, 28 %] | 0.00 [0.00, 0.00] | 100 % | 0 % |
| both_blank: camera and BEV grey (priors only) | 25 % [22 %, 28 %] | 0.00 [0.00, 0.00] | 100 % | 0 % |
| retest: real images again (reference) | 88 % [82 %, 94 %] | 0.82 [0.73, 0.91] | 31 % | 0 % |

rho (kappa blank / kappa retest): camera grey 0.00 [0.00, 0.00]; both grey 0.00 [0.00, 0.00].
Agreement gap to the retest (points): camera grey 63 [56, 69]; both grey 63 [56, 69].

**Reading (fable), both-blank arm: IMAGES.** Camera-grey arm for the source of the signal: IMAGES.

Population-weighted (secondary): cam_blank agreement 45 %, kappa -0.00; both_blank agreement 45 %, kappa -0.00; retest agreement 79 %, kappa 0.67; rho both grey -0.00.

- vru (60 items): cam_blank agreement 23 %, kappa 0.00; both_blank agreement 23 %, kappa 0.00; retest agreement 90 %, kappa 0.85
- vehicle (40 items): cam_blank agreement 28 %, kappa 0.00; both_blank agreement 28 %, kappa 0.00; retest agreement 85 %, kappa 0.78

Answers of the both-grey arm against the original (rows original, columns grey; counts, unweighted):

| original \ grey | moving | stopped | unsure | ignore | ? |
|---|---|---|---|---|---|
| moving (31) | 0 | 0 | 31 | 0 | 0 |
| stopped (42) | 0 | 0 | 42 | 0 | 0 |
| unsure (25) | 0 | 0 | 25 | 0 | 0 |
| ignore (2) | 0 | 0 | 2 | 0 | 0 |

Reference, the two models' original answers on the same items: agreement 78 %, kappa 0.68 (independence baseline 31 %).

## Overall reading: IMAGES

Cost of this check: $6.13 of 10 USD; motion budget in total $104.36 of 200 USD.
