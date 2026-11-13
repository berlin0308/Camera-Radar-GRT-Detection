# B15 blank-image control: pre-registration (2026-11-13, written before any API call)

**Question (B15 of the direction review; Po-Lin approved the check via main, 11/13).** Do the Claude motion labels of the v5 pass (Opus 5.5 and Fable 5.1, 4,081 Amendment A "unknown" boxes) read the images, or do they answer from priors (a parked-looking car is "stopped", a person is "unsure")? Cap: 10 USD for this check; the motion budget stays at 200 USD (98.22 USD spent before this check). No radar, no Doppler, no automatic speed in any input. Code: `detect/motion_blank_check.py`, tests `tests/test_motion_blank_check.py`.

## Design

**Items.** 100 items of the pass, seeded (seed 15) and stratified by consensus label x class, VRU-heavy: VRU 18 moving, 18 stopped, 12 unsure (both models unsure), 12 unsure (models disagree); vehicle 10 of each of the same four. The 200 audit items (Yihao's sheet) are out of the pool before the draw (0 overlap, checked), as are the ten gold items (a different id space) and the consensus-`ignore` items (the pool is moving / stopped / unsure only, as briefed). Ids and strata: `blank_check_sample.json`. The draw is fixed by this commit; it is not redrawn.

**Request.** For every item and both models, the pass's own request (`motion_pass.request`: rubric v1 as the system prompt, the ten worked examples, the same item text, effort medium, Message Batches), with one change per arm. A unit test checks that every other block is identical.

| arm | camera crops | BEV map | what it tests |
|---|---|---|---|
| `cam_blank` | mid-grey (128), same size | real | the brief: the crop replaced by a blank of the same size |
| `both_blank` | mid-grey | mid-grey | nothing but the rubric and the ten examples is left: the pure-priors arm |
| `retest` | real | real | a second answer from the same model with the real images: the ceiling that two image-based answers reach |

**Why three arms, not one.** The BEV map carries the ego-compensated track and the 1 m grid, so it hands the model the displacement (the pilot's finding). With only the camera crop grey, a high agreement would show that the labels read the BEV, not that they read priors; priors can only be isolated with both images grey. The `retest` arm is the reference "agreement two image-based answers reach", per model (same model, same inputs, new sample); the two models' original answers on the same items give a second reference.

## Measure

For each model m, each arm X: agreement a(X) = share of the 100 items whose answer in X equals m's own original answer (four words; an unparsed reply counts as a disagreement); the agreement expected if the two were independent, e(X), from the two marginals; Cohen's kappa k(X) = (a - e) / (1 - e), which removes the agreement that comes from both saying "unsure" often. Primary = the sample as drawn (balanced over the three labels, VRU-heavy); secondary = population-weighted (weights N/n per stratum). 95 % intervals from a stratified bootstrap (2000 resamples, seed 15; the same resamples for all arms, so differences are paired).

**rho(X) = k(X) / k(retest).** The share of the image-based agreement that is still there without the image(s).

## Reading (fixed now; thresholds ASSUMED, no measurement behind them)

Per model, on the `both_blank` arm, by the point estimate (marked "borderline" when the 95 % interval crosses a threshold):

- **PRIORS** if rho >= 0.75: the labels do not need the pixels. v5's motion axis is reported as **unvalidated** and the VLM labels are dropped from it.
- **IMAGES** if rho <= 0.40: the labels use the images (near chance, or mostly "unsure" without them: a blank answer set with an unsure share >= 70 % lands here through a low kappa).
- **MIXED** in between: reported as such, with the per-class table; Po-Lin decides.
- **NO VERDICT** if k(retest) < 0.40: the model's own answers are too unstable for the contrast to mean anything.

Overall = the band both models share; if they differ, **SPLIT** and both are reported. The `cam_blank` arm is read with the same thresholds but does not enter the priors verdict: a high rho there says the camera adds little beyond the BEV track (the labels read the LiDAR-derived track), a low rho says the camera crops carry the decision.

## What this can and cannot show

- A PRIORS result would be decisive against the axis. An IMAGES result shows the answers depend on the images, **not that they are right**: a labeller that says "unsure" on a grey image is doing what rubric R7 asks. Whether they are right is Yihao's audit (`detect/motion_score.py`).
- Only "unknown" boxes are in the pool (the automatic speed could not decide), so base rates are not those of all boxes. `ignore` items are not sampled; `ignore` (a poster, a person in a van) is the most pixel-dependent answer, so this check says nothing on it.
- n = 100 per model: a 95 % interval on an agreement is about +-8 points.
- A grey image is out of distribution; a model may react to it differently from a real but uninformative view. Report the unsure share beside every agreement.

## Cost and order

From the pass's own per-item usage: about 1.0 USD (Opus) and 1.8 USD (Fable) per 100 items, so about 2.8-3.4 USD per arm and about 8-10 USD for three. Run in this order, each arm only if (spent on this check + its projection) stays under 10 USD: `cam_blank` (the brief), `both_blank`, `retest`. If `retest` does not fit for Fable, it is run for Opus alone and the Fable reference is the cross-model agreement; the report says so. Batches run on the pass's cached prefix (the Files API examples are still uploaded).

Results will go to `blank_check_results.md` in this folder; labels, consensus and the audit sheet are not touched.
