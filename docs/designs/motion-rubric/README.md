# Motion rubric: candidate examples and Claude pilot (2026-11-11)

Main's brief (Po-Lin "go 記得用API credits"): an example sheet for a moving / stopped / unsure rubric, from which Po-Lin picks the examples that go into Yihao's labelling page and into the Claude prompt of the v5 motion pass (the boxes whose automatic motion label of Protocol v4 Amendment A is "unknown"). This folder labels nothing and changes no protocol file.

**Browse:** the full set (`index.html` and all 29 cards) is not in git, see "Kept out of git" below; open `index.html` of `$IQ1M_DATA/labels/motion_v5/candidates_full/` in a browser (29 cards, grouped, with my proposed answer and a one-line reason; the pilot answers are on the cards). Data: `candidates/candidates.json`, my picks and reasons: `chosen.json`. Code: `detect/motion_rubric.py`, tests `tests/test_motion_rubric.py`.

## What a card shows

- Camera crops at t-1 s, t and t+1 s, one fixed window per card (so image motion against the background is visible), the track's own OpenBox teacher box in yellow (none where the track does not reach that frame, marked in red).
- An ego-compensated BEV track in the sensor frame at t: forward up, 1 m grid, yellow dots every 0.2 s over the 2 s window and footprints at the three shown frames, the rig's path in green, the clean-LiDAR GT cells of the three frames in gray as static context (static things stay sharp, movers smear).
- In small print, for Po-Lin and main only: the automatic track (the same association, gate, window and speed as `detect/motion_labels.py`, Amendment A), the sample count, class, range, the rig's speed and yaw change.

## Sources and what is excluded

All 29 come from OpenBox teacher boxes on the development traces (`outdoor/fifth`, `outdoor/shadyside.central`, `bike/ptbreeze.back`, `bike/ptbreeze.out`): 5, 10, 4 and 10 cards. Final-fold traces are not opened (`fusion.dev_split.refuse_final`). A track is eligible only if its centre row t has `t % 4 == 2` (so t-5, t, t+5 are all off the 4-row label grid), none of the three rows is a v3.1 test label row or a v3.1 validation shard row, and none holds any box of `labels/det_gt/work/key.json` (so no gold-gate, Yihao, Po-Lin-queue or audit item can come from these frames), with a valid pose on all 11 rows. 13,057 tracks passed; categories were seeded-shuffled and thinned to one per 40 s per trace, then chosen by eye from contact sheets (about 55 candidates viewed).

## Categories (29 cards)

| category | cards | proposed |
|---|---|---|
| clear moving: pedestrian walking (m04, m18, m21), cyclist and scooter rider (m16, m01), car driving (m12, m17) | 7 | moving |
| clear stopped: pedestrian standing (m19, m28), standing group (m05, m06), parked car (m26, m09), car stopped in front of the rig (m03) | 7 | stopped |
| trap: walks alongside the rig at its speed (m20, m13) | 2 | moving |
| trap: stands still while the rig turns (m22, m10) | 2 | stopped |
| trap: standing, box yaw swings by 70 degrees or more (m14, m29) | 2 | stopped |
| trap: slow shuffle 0.7-1.1 m in 2 s (m25, m27) | 2 | unsure |
| trap: slow shuffle about 0.5 m (m08) | 1 | stopped |
| trap: occluded or a short track (m02 moving after the pilot, m24) | 2 | m02 moving, m24 unsure |
| trap: walker and stander within 2.5 m, track could swap (m11 moving after the pilot, m07) | 2 | m11 moving, m07 unsure |
| trap: person inside a van or car (m23, m15) | 2 | ignore |

**Not found / not as asked:**
- **Turning in place, waving, holding a bike:** no confirmed example. OpenBox has no pose; I picked standing people whose box yaw swings by 70 degrees or more (m14, m29), but a still frame cannot show a turn or a wave. Finding one needs the video.
- **Cyclist:** OpenBox has no bicycle class in these traces (only pedestrian and car); the two riders (m16 cyclist, m01 scooter) are pedestrian-class boxes with a speed of 2.5 m/s or more. m16 rides next to the rig (itself a bike) at the rig's speed, so it is also an alongside trap.
- **Car stopped at a light, parked car:** the data cannot tell a light from a queue; m03 and m09 are "static car ahead", m26 is parked at the kerb.
- **A shuffle of 0.5 m** falls under the draft rule's 0.6 m, which makes it "stopped", not "unsure" as in the brief. I made the 0.7-1.1 m ones the unsure examples and kept one 0.5 m card (m08) to test the lower threshold.
- **Teacher false positives** appear in the pool: a box on an advertising poster showing a person and boxes on window reflections (seen among the discarded candidates). A rubric needs a sentence for "the box is not on a real person".

## Claude pilot

Draft rubric prompt in `candidates/pilot.json` (`prompt`) and `detect/motion_rubric.py` (`PILOT_PROMPT`): 2 s window; judge displacement against the static background or the grid, never the image position; 1.2 m or more moving, 0.6 m or less stopped, otherwise unsure, when in doubt unsure; plus "ignore" for a person inside a vehicle (the brief lists it as a trap, so I added the word). Claude sees only the two images per card: no radar, no Doppler, no automatic speed (`test_prompt_has_no_automatic_speed`). Plain calls, effort medium, one call per card, 4 in parallel; raw replies in `$IQ1M_DATA/labels/motion_v5/candidates_full/pilot_raw/` (not in git).

| model | runs | agree with my proposal | cost (USD) |
|---|---|---|---|
| claude-opus-5-5 ($4 / $20 per M tokens) | 2 | 26 / 29 both runs (the two runs give the same answer on all 29) | 0.659 for both (99.6k tokens in, 13.0k out) |
| claude-fable-5-1 ($10 / $50) | 1 | 27 / 29 (28 of 29 agree with Opus) | 0.698 (49.8k in, 4.0k out) |

Total 1.36 USD. Confusion (rows = proposed, columns = Claude), Opus and Fable the same except where noted:

| proposed \ Claude | moving | stopped | unsure | ignore |
|---|---|---|---|---|
| moving (9) | 9 | 0 | 0 | 0 |
| stopped (12) | 0 | 11 (Fable 12) | 1 (Fable 0) | 0 |
| unsure (6) | 2 | 0 | 4 | 0 |
| ignore (2) | 0 | 0 | 0 | 2 |

**Where Claude differs (3 cards, the same in every run unless noted):**
- m11 (walker and stander within 2.5 m): Claude says moving, estimate 2.0 m, the same as the track (2.03 m). On the stills the walker is clearly walking; my "unsure" rested on a swap risk the images do not show. Probably my answer is the wrong one.
- m02 (walker emerging from trees, the rig on a bike at about 9 m/s): Claude says moving, 1.3-2.0 m (track 2.15 m). The person is visible and moving at -1 s; my "unsure" came from the short track. Probably mine is wrong.
- m08 (0.5 m sway): Opus says unsure twice (it estimates 0.65-0.7 m), Fable says stopped (0.4 m). A real boundary case; the threshold needs a tolerance.

**The two image-vs-BEV traps did not catch Claude:** walks alongside the rig (m20, m13) and stands while the rig turns (m22, m10) were all right in every run, as were the two in-vehicle cards, the occluded one with a true gap (m24) and the unsure shuffles (m25, m27). Claude reads the grid, and its displacement estimates match the track's (a typical error of 0.1-0.5 m).

**Limits of this pilot:** the BEV track hands Claude the displacement, so the cards test the reading rule, not the track. A harder test is a card where the teacher track itself is wrong (a box on a poster or a reflection, a swap between two walkers, a missed person): none of my 29 is one, and the 3 cards where Claude and I differ are cases where my proposal was the doubtful one. With 29 cards, one disagreement is 3.4 points. The unsure class is the weak one: 4 of 6 agree and the other 2 are cases where the evidence points to a definite answer.

## Rubric v1, gold gate, Claude pass and Yihao's sheet (11/11, main's brief after the pilot)

- **Rubric v1:** [rubric.md](rubric.md), English with a Chinese gloss per rule, generated from `detect/motion_rubric_v1.py` (a test checks the two agree). Changes from the draft: **ignore** also covers a box that is not on a real person or vehicle; a tolerance band at the boundaries (stopped up to 0.5 m, unsure 0.5-1.0 m, 1.0-1.4 m unsure unless the walking posture is clear, moving from 1.4 m). Main's brief gave the bands 0.5-0.7 m and 1.0-1.4 m; I read 0.7-1.0 m as unsure too, since the draft rule already made it unsure. m02 and m11 are now **moving** in `chosen.json` (my first proposals were the doubtful ones). The thresholds are ASSUMED.
- **Ten worked examples:** m04, m12, m20, m11, m19, m26, m22, m25, m24, m23 (main's pick), with their answer and a one-line reason; no automatic speed anywhere.
- **Gold gate:** [gold/index.html](gold/index.html), ten new items for Po-Lin to confirm through main (`gold_chosen.json`; images in `gold/`). Same eligibility rules as the cards, none of the 29 and no scene within 15 rows of one, none in any det-v1 item row. Answers: 5 moving, 4 stopped, 1 ignore; the traps with a certain answer are two "alongside the rig" walkers (moving) and a person on an advertising board (ignore). No certain rig-turns or in-vehicle case was left (the good ones are already cards), so there are 2 trap kinds beyond the clear cases, not 3-4 of different kinds. Pass bar 9 of 10.
- **Claude pass:** `detect/motion_pass.py`. Items = the 4,081 counted Amendment A "unknown" boxes within 10 m (VRU and vehicle; OpenBox and VoxelNeXt) of the three development folds, from the stored motion labels (`results/v4_amend/motion_labels`); images in `data_s4/labels/motion_v5/images`. `claude-opus-5-5`, Message Batches, a cached prefix (rubric as the system prompt, ten examples by Files API id), effort medium, a cost probe of 100 items before the rest, cap 100 USD. Inputs per item: the camera crops and the BEV track only. Answers and the estimated displacement in `labels/motion_v5/claude/claude.json`, cost per batch in `claude/usage.jsonl`.
- **Yihao's sheet:** `detect/motion_sheet.py` + `motion_sheet.html`, one offline HTML with embedded images (rubric, examples, gold gate scored in the page, audit); `detect/motion_score.py` scores his export (agreement per class with Wilson bounds, the v5 6.1 bar). No det-v1 file is touched.

## Two-model disagreement (11/11-11/12)

On the first 100 items 29 disagreed, all of them "unsure" against a definite answer. On the 1,328 VRU items 20.2 % disagree (250 of 268 are unsure against a definite answer, 18 are opposite definite answers, 17 of them ignore vs stopped); on 2,122 vehicles 37.3 %, mostly Opus unsure / Fable stopped. Opus says unsure more often (VRU 51 % vs 43 %, vehicle 64 % vs 38 %). On the disagreements Opus reads displacement closer to the middle of the 0.5-1.0 m unsure band (VRU: unsure / stopped 0.7 m vs 0.3 m, unsure / moving 1.0 m vs 2.0 m). Read as a calibration difference at the band edge, not noise; rubric v1 is unchanged (Po-Lin via main, 11/12) and Yihao's audit, which oversamples the disagreements, shows which model is closer to a human reading. `python detect/motion_pass.py disagree [--group vru|vehicle]` prints the table.

## Result of the pass (11/12): consensus label x class

All 4,081 items have both models' answers; total spend 98.22 USD (Opus 35.56, Fable 61.31, pilot 1.36) of the 200 USD cap. `labels/motion_v5/consensus.json`.

| class | moving | stopped | unsure (both said unsure) | unsure (disagree) | ignore | items |
|---|---|---|---|---|---|---|
| VRU | 136 | 108 | 496 | 268 | 320 | 1,328 |
| vehicle | 200 | 364 | 909 | 1,048 | 232 | 2,753 |

1,316 of 4,081 items (32 %) are disagreements; they get `unsure` in the consensus with both answers kept. The audit (`labels/motion_v5/sheet/motion_sheet.html`, 200 items) takes 100 from the disagreements (class x answer pair) and 100 from the agreed items (class x answer); `detect/motion_score.py` scores the export per consensus, Opus and Fable, with Wilson bounds and a weighted line.

## Yihao's sheet as an Artifact (11/12)

`detect/motion_sheet_artifact.py build --out <dir>` writes `index.html` (41 kB) + `img/<id>_{cam.jpg,bev.png}` (440 images, 31.7 MB; 441 files in all), from `detect/motion_sheet_page.html`. Same content and order as the offline sheet: rubric, ten examples, the ten-item gold gate (same hashed key, answers as in `gold/CONFIRMED.md`, pass bar 9 of 10), then the 200 audit items of `audit_key.json` in its order (not resampled). The page carries ids and images only (a test checks that no model answer, consensus or stratum string is in it). Publish in two calls to one URL (an artifact publish takes at most 255 files): `publish_plan.json` lists the two batches; capabilities `{"db": {}, "user": {}, "downloads": true}`.

Rows go to the collection `motion_ratings`, one document per rater x item as the answer is clicked (comments after 0.7 s of no typing): `<rater>__a__<id>` (answer, comment), `<rater>__g__<id>` (gold answer), `<rater>__gate__gate` (correct, passed, gold answers). The rater name (letters, digits, `-`; lower-cased) is the key, so a test rater does not mix with Yihao. Reload restores from the database (the page reads only its own rater's rows). Export JSON stays as a backup (same shape as the offline export).

Score (rows pulled by ArtifactData, then the existing scorer; `--rater yihao` scores only his rows):

    ArtifactData list motion_ratings, out_dir=<dir>      # all rows as files
    python detect/motion_score.py --rows <dir> --rater yihao --key $IQ1M_DATA/labels/motion_v5/sheet/audit_key.json --out report.md

End-to-end test on the published page (rater `test-eng`, in a signed-in Chrome, then rows deleted): gate 10/10 pass, four audit items with one comment saved as they were clicked, reload restored them, the rows read back through ArtifactData and the scorer ran on them.

## B15 blank-image control (11/13)

Do the Claude motion labels read the images or priors? 100 items (seeded, stratified, VRU-heavy, audit set excluded), both models, camera crops grey / camera and BEV grey / real images again. Result: every blank-arm reply is `unsure` ("blank image, fewer than two usable frames"), real-image retest kappa 0.91 (Opus) and 0.82 (Fable) - the labels do not come from priors (reading IMAGES). The BEV track alone does not yield a definite answer under rubric v1. 6.13 USD; pre-registration [blank_check_prereg.md](blank_check_prereg.md), results [blank_check_results.md](blank_check_results.md).

## Kept out of git (generated, rebuildable)

On master are the code, the rubric, `chosen.json`, `gold_chosen.json`, the ten worked examples (`candidates/m04..m26` images: the Claude prompt, the sheet and the Artifact read them), `candidates/candidates.json` and `pilot.json`, and the ten gold items (`gold/`). Left out to keep generated data off master (about 3 MB): `candidates/index.html`, the images of the 19 cards that are not worked examples, and `candidates/pilot_raw/` (the 11/11 pilot's raw replies, 87 files). A full copy of the whole `candidates/` folder is in `$IQ1M_DATA/labels/motion_v5/candidates_full/` (data_s4 on the server). The cards rebuild with `detect/motion_rubric.py render` from `chosen.json` (needs the traces); the pilot replies cost about 1.4 USD to regenerate. The 4,081 item images, `claude/`, `consensus.json`, the audit sheet and `blank_check/` are under `$IQ1M_DATA/labels/motion_v5/` and never in git.
