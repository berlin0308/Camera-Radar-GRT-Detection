# Motion rubric: candidate examples and Claude pilot (2026-11-11)

Main's brief (Po-Lin "go 記得用API credits"): an example sheet for a moving / stopped / unsure rubric, from which Po-Lin picks the examples that go into Yihao's labelling page and into the Claude prompt of the v5 motion pass (the boxes whose automatic motion label of Protocol v4 Amendment A is "unknown"). This folder labels nothing and changes no protocol file.

**Browse:** open `candidates/index.html` in a browser (29 cards, grouped, with my proposed answer and a one-line reason; the pilot answers are on the cards). Data: `candidates/candidates.json`, my picks and reasons: `chosen.json`. Code: `detect/motion_rubric.py`, tests `tests/test_motion_rubric.py`.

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
| trap: occluded or a short track (m02, m24) | 2 | unsure |
| trap: walker and stander within 2.5 m, track could swap (m11, m07) | 2 | unsure |
| trap: person inside a van or car (m23, m15) | 2 | ignore |

**Not found / not as asked:**
- **Turning in place, waving, holding a bike:** no confirmed example. OpenBox has no pose; I picked standing people whose box yaw swings by 70 degrees or more (m14, m29), but a still frame cannot show a turn or a wave. Finding one needs the video.
- **Cyclist:** OpenBox has no bicycle class in these traces (only pedestrian and car); the two riders (m16 cyclist, m01 scooter) are pedestrian-class boxes with a speed of 2.5 m/s or more. m16 rides next to the rig (itself a bike) at the rig's speed, so it is also an alongside trap.
- **Car stopped at a light, parked car:** the data cannot tell a light from a queue; m03 and m09 are "static car ahead", m26 is parked at the kerb.
- **A shuffle of 0.5 m** falls under the draft rule's 0.6 m, which makes it "stopped", not "unsure" as in the brief. I made the 0.7-1.1 m ones the unsure examples and kept one 0.5 m card (m08) to test the lower threshold.
- **Teacher false positives** appear in the pool: a box on an advertising poster showing a person and boxes on window reflections (seen among the discarded candidates). A rubric needs a sentence for "the box is not on a real person".

## Claude pilot

Draft rubric prompt in `candidates/pilot.json` (`prompt`) and `detect/motion_rubric.py` (`PILOT_PROMPT`): 2 s window; judge displacement against the static background or the grid, never the image position; 1.2 m or more moving, 0.6 m or less stopped, otherwise unsure, when in doubt unsure; plus "ignore" for a person inside a vehicle (the brief lists it as a trap, so I added the word). Claude sees only the two images per card: no radar, no Doppler, no automatic speed (`test_prompt_has_no_automatic_speed`). Plain calls, effort medium, one call per card, 4 in parallel; replies in `candidates/pilot_raw/`.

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
