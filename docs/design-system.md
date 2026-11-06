# Design system: meaning decides appearance

One rule: **the same sensor, method or state looks the same in every figure, slide, poster panel and video shot**, so a reader understands a figure before reading its legend. Colour is never decoration. Code: `eval/style.py` (tokens and matplotlib style). Check: `tests/test_style.py` and `python -m eval.style`.

Decided 2026-11-05 and 2026-11-06 with Po-Lin (his choices are marked **[Po-Lin]**; defaults I took and he has not confirmed are marked **[default]**).

## Decisions and preferences

| | Decision | Who |
|---|---|---|
| GT is black, radar is red | GT = ink: black on light, white on dark (black on the dark surface has contrast 1.08:1, invisible) | **[Po-Lin]** proposed; the dark flip is my rule |
| Palette | Option C "warm means radar": radar is the only warm sensor; camera and LiDAR are cool; a mix containing radar leans warm | **[Po-Lin]** picked C |
| One palette for light and dark | Sensor and method colours are identical on every background. Only ink, neutrals and the error orange flip | **[Po-Lin]** agreed |
| R+C purple | Red + blue = purple, acceptable | **[Po-Lin]** |
| R+C+L | Wine `#A84168` (all three, still warm). Alternatives he saw: gold-brown, steel blue, purple line with LiDAR-green casing. Not yet confirmed | **[default]** |
| Mix encoding | Solid hue for lines and thin regions; legends, bars and large areas, including large BEV regions, show the recipe as stripes (`mix_patches`, `bev_colours`). Braided lines and dither were drawn and rejected for now | **[Po-Lin]** asked for stripes on large areas on 2026-11-06 |
| Ours stands out, baselines recede | Ours = CAPRA | from the brief |
| Rollout | The whole MSCV Capstone Notebook and How Fusion Fails are restyled; slide text, numbers, claims, notes, sizes and layout unchanged (2026-11-06) | **[Po-Lin]** |
| Figures | Regenerated from stored data on a white background (`apply("light")`) into new files, never over a stored figure; a figure whose numbers cannot be reproduced exactly keeps its original | **[Po-Lin]** |
| Mixed BEV regions | R+C, R+C+L and the like are all stripes, never the mix colour | **[Po-Lin]** |
| Default map mode | Source mode is the default for BEV maps on new example slides; error mode stays where a slide is about errors (2026-11-06) | **[Po-Lin]** "default 畫 source mode" |
| Never colour alone | Every identity colour has a second encoding: marker, line style, weight, glyph or label | from the brief |

## Tokens

### Sensors and mixes (same on every background)

| Token | Hex | Second encoding |
|---|---|---|
| radar R | `#F0505A` | circle marker |
| camera C | `#1D68FF` | square marker |
| LiDAR L | `#009E81` | triangle marker |
| R+C | `#8B4DC3` | diamond; recipe stripes red/blue |
| R+C+L | `#A84168` | plus marker; recipe stripes red/blue/green |
| C+L | `#5996D6` | rarely drawn |

R+L has no token: it is not a claim row and the palette has no room for a seventh colour (the best candidates miss the colour-vision floor, 7.9 against 8). The legacy sweep figure draws it in grey.

### Per background

| Token | Light | Dark | Meaning |
|---|---|---|---|
| surface | `#FFFFFF` | `#161A20` | figure background (a figure carries its own background) |
| ink | `#111111` | `#F4F3EE` | **GT**, FN, primary text |
| muted | `#5C6470` | `#A4ACB6` | secondary text, "neither", baselines with no sensor |
| grid | `#E4E6E8` | `#303741` | gridlines, FOV edge and range arcs |
| TP | `#6B95A0` | `#5E8793` | predicted and GT within 0.5 m: recedes |
| FP / bad | `#E8590C` | `#FF8A3D` | predicted with no GT near; below the fixed map. Text: `#C2410C` on light |
| good | `#0B7285` | `#3BB8CE` | pass; always with a ✓ |
| unresolved | `#8A9099` | `#7D858F` | CI touches zero; always with a ? |
| severity S1–S4 | `#A9B4BF #7F8E9C #546475 #223040` | `#46525E #73818F #A3AFBB #DCE3EA` | one hue, light to dark on light, reversed on dark |
| conditions | see `eval/style.py` | | labels and one-line-per-condition charts only, always with a marker |

## What each colour means (and does not)

- **A hue names sensors.** If a mark is red it uses radar. It is never "bad". Errors are orange (FP, bad, below the fixed map), and orange never names a sensor.
- **GT is ink.** Always on top of predictions, so exact overlaps show as black. Never a sensor colour.
- **Weight and line style name the method.** The same sensors give the same hue: CAPRA (R+C) and GRLF (R+C) are both purple, CAPRA thick, solid, filled; GRLF thin, dashed, hollow. A method with no sensor (fixed map, U-Net, reliability, entropy-steered) is grey, dotted, with its own marker and a direct label.
- **Conditions are not methods.** Rain is blue and camera is blue: when lines are methods, the condition goes in the panel title, not in a colour.
- **Severity is a ramp.** S1–S4 is one hue from light to dark. Never a rainbow, never the sensor colours.
- **Gate states carry a glyph:** ✓ pass, × below, ? unresolved, R reference (rule 1).

### Two map modes, never mixed in one panel

1. **Source mode** (what did each sensor see; **the default**, **[Po-Lin]** 2026-11-06): prediction cells in the colour of the sensors that also contain them (radar only, camera only, both = R+C stripes, neither = grey), GT black on top. A single sensor's own map is drawn in its colour. Code: `eval/deck_figures.py` `source_parts`, `source_map`, `source_legend`. Errors are then read from the panel's numbers (Chamfer, F, and the false-positive share in the slide text), not from colour.
2. **Error mode** (where is it wrong): TP grey-teal, FP orange, FN black. No sensor colours.

### Stripes on BEV maps (source mode)

`eval/style.bev_colours(mask, "R+C", mode, period_m)` gives each occupied cell its colour: one sensor is solid; **a mix is all stripes and the mix colour is never drawn** (**[Po-Lin]**, 2026-11-06: "stripes, no purple"). Diagonal bands (45 degrees in metric space, global phase, so neighbouring regions and panels line up), one band per sensor of the recipe: R+C alternates radar and camera, R+C+L cycles radar, camera, LiDAR. Pick the period for the figure's size with `stripe_period_m(axis_px, span_m, period_px)`: 14 px per period at slide size, 8 px on the contact sheets. A region narrower than one period shows one band or two, so a wall alternates along its length rather than across it. The first version kept a solid purple rim and striped only thick regions; Po-Lin asked for stripes everywhere. The cost is a loud picture: a mixed region no longer reads as one hue, only as the two sensors side by side, which is the intent.

Not for error maps: error mode uses TP, FP, FN only; stripes belong to source mode.

## Rule 1 on a chart

L and R+C+L are near-oracle where LiDAR is intact: GRLF (R+C+L) copies the GT's own sensor and sits at 0.02 m. Draw those rows as a **reference** (`REFERENCE`: alpha 0.45, dotted, hollow) or leave them out; they are never the headline. In the 2026-11-05 palette page the rain and snow rows showed GRLF (R+C+L) 7× lower than CAPRA (R+C+L) (rain S1, fifth: 0.019 against 0.137 m). Those numbers are right and are not a result: LiDAR hardly changes in the simulated rain and snow. On rows where LiDAR does fail (smoke S3–S4, mud S3–S4, sector, dropout) CAPRA (R+C+L) is lower in most, not all, rows (fifth smoke S3: GRLF 0.356, CAPRA 0.440).

## Do and don't

| Do | Don't |
|---|---|
| Show the sensors' recipe as stripes in a legend: red/blue for R+C | Use a gradient for "mixed": it reads as a value scale |
| Direct-label the lines that matter (CAPRA, the best baseline) | Rely on the colour legend alone |
| Put GT on top, black, drawn smaller than the prediction cell so an exact match still shows its colour | Draw GT in a sensor colour or under the prediction, or at full size over a prediction that equals it (the cell looks missing) |
| Keep one background per figure and render GT as ink | Put black GT on the dark surface |
| Use FP orange for errors, and ✓ × ? glyphs for states | Use red for "bad" |
| Draw baselines grey and dotted | Give every baseline its own bright hue |
| Use a text-safe orange (`#C2410C`) for numbers on cream or white | Put FP orange `#E8590C` text on white (3.6:1) |

## Plotting preferences

- Log y-axis for Chamfer across S1–S4 when values span a decade; otherwise linear from 0.
- Table figures: bold the row that is ours; never colour a whole row by a sensor.
- Figure carries its own background and size: 13 × 5.6 in for a full slide, 6.4 × 4.6 in for half a slide, 7 × 5 in for a poster column, 13 × 2.9 in for a row of BEV maps; text 10 pt minimum at final size.
- Title says what is plotted; caption says the frame, fold, seed and the PROPOSED / exploratory status. Hahner rows keep their rule 11 label.

## Using it

```python
from eval.style import apply, line_kwargs, sensor_color, ink, mix_patches, SURFACE
apply("light")                                    # or "dark"
ax.plot(x, y, **line_kwargs("CAPRA (R+C)", "light"))
ax.scatter(gx, gy, c=ink("light"), zorder=3)      # GT on top
for kw in mix_patches("R+C+L", "light"):          # recipe stripes: radar fill, camera stripes, LiDAR stripes
    ax.add_patch(Rectangle((0, 0), 1, 1, **kw))
```

Adopted so far (colours only, numbers unchanged): `eval/make_tables.py`, `eval/weights_figure.py` (the RGB weight maps stay literal red/green/blue channels), `eval/deck_figures.py` (the regenerated deck figures), `scoreboard/sheets.py` (`--out` writes to a copy; the formal store is not touched, and its 93 existing sheets keep the old blue/orange colours because an existing PNG is never overwritten, so a sheet generated later looks different). Everything else keeps its old colours until it is next edited.

## Validation

Dataviz validator, all pairs of the six sensor colours, Machado 2009 at severity 1.0, OKLab ΔE × 100. `eval/style.py` re-implements the same model (checked against the validator on the same pairs).

| Check | Result | Threshold |
|---|---|---|
| Marks on the surface | 3.11:1 light, 3.01:1 dark (worst colour) | ≥ 3 |
| Worst pair, normal vision | 15.1 (LiDAR, camera+LiDAR) | ≥ 15 |
| Worst pair, protanopia | 9.7 (camera, radar+camera) | ≥ 8 |
| Worst pair, deuteranopia | 8.9 (LiDAR, R+C+L) | ≥ 8 |
| Worst pair, tritanopia | 3.4 (LiDAR, camera+LiDAR) | reported only; the pair has different markers |
| GT ink on its surface | 18.9:1 light, 15.7:1 dark | ≥ 12 |
| Error orange against radar red, normal vision | 7.1 light, 13.6 dark | ≥ 7 |

Known weak spots, all covered by a second encoding: LiDAR and C+L are close under tritanopia; the error orange is 5.3 from radar red under colour-vision simulation on white (use the glyph and the position); projector washout (modelled as 0.85 peak plus 25 % ambient) puts radar and R+C+L at ΔE 5.6, so weight and markers carry it. Not tested: a real projector, real colour-blind readers (simulation only).

## Deck rollout, 2026-11-06

Tools: `scripts/deck_restyle.py` restyles slide files (colours only; it refuses a slide whose visible text or notes would change; `tests/test_deck_restyle.py`), `eval/deck_figures.py` regenerates figures. Backups of every slide as read: `/home/nas/Personal/Andy/deck_backup_2026-11-06/{notebook,how-fusion-fails}` (175 + 42 slides, with `deck.json` and the version read: Notebook `1793823499-132c`, How Fusion Fails `1793823500-1b62`). The design system is installed in both decks (Fusion Look, `project/ds/fusion-look/tokens.json`).

What changed: the old orange accent (eyebrows, emphasis borders, arrows, highlights) becomes a neutral slate on light slides and light ink on dark ones, because orange now means error. Our results rows get the R+C tint. Orange tints on cards become a neutral tint. In the "For Matt" slides blue ("GRT provides") becomes pass-teal and orange ("not provided", "bottleneck") becomes error orange, and green becomes slate, so the three kinds stay distinct. Pass labels (green) become pass-teal. Navy becomes the deck ink. The radar charts (`dt-sensors`) and the speed curves (`sf-curve`) use the sensor colours with a marker shape per series. The CAPRA diagram (`cwhere`) draws CAPRA in R+C purple, the camera box in camera blue and GRLF as a thin purple outline. In How Fusion Fails the teal accent becomes neutral, except pass or fail labels (`rigdata`, `t1leak`), which become teal and orange.

Kept as they were, because the sentence or the picture next to them names the old colour: `t2-camera`, `rp-example`, `rp-smoke`, `rp-rain` (colours that name boxes in an unchanged figure), `gr-mech`, `r-scoreboard`, `sf-flow` ("橘底", "橘色兩列", "橘色 = 新加的判斷": the orange stays, or the sentence would be false), `sf-curve`'s orange "stopped" band, and in How Fusion Fails `power` and `cedit`.

Figures regenerated from stored data (new files, white background, same numbers as the originals): How Fusion Fails `read` (GRT CD 0.33 F 0.87 12k cells; CAPRA R+C CD 0.09 F 0.95 11k), `dense` and `rdscore` (same image; fixed map CD 1.08 F 0.35 80k) and `t1gate` (the Tier 2 gate table, seed 0 at R1, with the seed-1 dots; Hahner rows are marked † and the file name ends `__NOT-FOR-OSHKOSH`). Their numbers come out equal to the originals' labels.

Figures kept (not regenerated), with the reason:
- `rain`, `mudraw`, `same`, `withcam` (How Fusion Fails): the stored scoreboard reproduces F and the cell counts but Chamfer differs by 0.01 m (for example rain S3: 0.65 against 0.66) because stored logits are quantised to 0.1; `mudraw`'s top-n panel also depends on tie-breaking. Not identical, so the originals stay.
- Every other How Fusion Fails figure (tokens, attention, logit change, histograms, power, thresholds, detection heads, teacher boxes, boards) and all 76 figures of the Notebook: the data they need is not in the scoreboard store (GRT tokens, attention, cube statistics, detector outputs) or the generating script is not in the repository, or the script writes to a formal output path (`eval/figures.py`, `eval/make_tables.py`, `eval/weights_figure.py` write under `<root>/figures`). Giving those scripts an `--out` option and running them is the next step if you want them restyled too.
- Because the originals use the older bright teal for TP, a slide that shows both an old and a regenerated figure mixes two TP shades until the rest are regenerated. The words "青色" and "橙色" on those slides stay true (grey-teal and orange).

## Version lines and the "latest" slides, 2026-11-06 (Notebook)

**[Po-Lin]** asked for the old Notebook slides to say what version they are, and for a few slides at the end showing the latest progress "like the palette page". Tool: `scripts/deck_latest.py` (`tests/test_deck_latest.py`).

- **Version line** (bottom of every slide, 24 px mono, one line above the notes): `OLD · as of <date> · protocol <v> · commit <hash>` in error orange, or `background · as of <date> · commit <hash>` in grey. OLD = a slide that reports results, decisions, plans or proposals dated before the current protocol (94 slides: the lab log, the 10/12 and 10/13 proposals, the status and Gate 1 snapshots, the speed and CAPRA result slides, the results board, the plan). Background = definitions and explainers (81 slides). The as-of date comes from the slide's own eyebrow, else from its section. The commit is the first master commit that contains that state (`COMMITS` in the script; the 10/17 and 10/18 work was committed on 11/03, so those slides point at `e52c60a`). Protocol: none before 10/17, v1 on 10/17 (superseded), v3 from 10/18, with "v3.1 clean split pending". Result slides from 10/15 on also say that development-fold training used final-trace frames (found 11/04).
- **Judgement calls, mine:** which slides are background and which are OLD, and the as-of date of a slide with no date on it. They are tables in `scripts/deck_latest.py`; change a row and rerun.
- **Six new slides at the end** (section "latest"): where the project stands, the scoreboard gate table, CAPRA against GRLF per condition (R+C+L only where LiDAR fails), how to read the maps now (error mode and stripes), this palette, and what is open. Every number is read from the scoreboard gate table or `numbers.json` of `eval/deck_figures.py`, or quoted from the source named in the slide's notes. Nothing is a claim.
- **Not verified:** the new slides were sized by hand from their content and never rendered, so check the first screen of each for overflow.

## Example slides, weather × severity, 2026-11-06 (Notebook)

**[Po-Lin]** asked for one example per slide covering every weather and severity, showing where CAPRA does better, what could be improved and what each weather does. Tools: `eval/deck_figures.py --only examples` (run with `IQ1M_DATA` set to the sweep root, because the camera degrader reads it) and `scripts/deck_examples.py` (`tests/test_deck_examples.py`). Section "examples" at the end of the Notebook: an intro, 20 slides (night, rain, snow, smoke, mud × S1–S4), a summary table and a takeaways slide.

- **Frame choice, fixed before any map was drawn:** one fifth frame per weather, the same for S1–S4 so the severity ramp shows on one scene. Per frame, gain = GRLF minus CAPRA Chamfer (R+C, R1, seed 0), averaged over S1–S4; keep frames with at least the median GT cell count; take the frame nearest the 80th percentile. It is a typical win, not the best frame, and because it is chosen on the mean, CAPRA loses to GRLF on 5 of the 20 rows on that frame (rain S2–S3, snow S4, mud S3–S4). Those slides say so in the "可以加強" card.
- **Figure:** the camera panel is the stored pinhole frame through the same physics degrader the trained camera model saw (`augment/camera_physics.Degrader`); GRT and the camera model from the stored caches; GRLF and CAPRA from stored logits at R1. Maps in source mode.
- **Text:** every number comes from the gate table (fifth means, seed 0; gate states over 3 folds × 2 seeds), the per-frame records (shares of frames) or `configs/degradation.yaml` (weather parameters), computed by the script. The only words not computed are the takeaways slide's suggestion ("draw less when neither sensor can be trusted"), marked as a suggestion in its notes.
- **Not verified:** the slides were sized from their content and never rendered (no browser on the server). The figure is 960 × 514 px on the slide, so the panel titles are small.

## Detection-semantics pilot slides, 2026-11-06 (Notebook, exploratory)

Asked by Po-Lin through main: the camera-semantics detection pilot (`explore/detection-semantics`) with concrete frames. Section "detsem", seven slides after the examples (Notebook slides 205-211): the question and the heads H0-H3, four frames, the numbers, what it means and does not mean. Every slide is marked EXPLORATORY with the explore commit.

- **Two steps.** `scripts/detsem_extract.py --explore <worktree> --out <new folder>` (run with `IQ1M_DATA` = the sweep root, `IQ1M_STRIDE=4`, `JAXTYPING_DISABLE=1`) imports the pilot's own scoring code from the explore worktree, read only, so the drawn candidates are exactly the ones it scored (its NMS, global top-K, teacher loader, ignore rules, crop rectangle); it writes `detsem.json` and camera crops, and copies the numbers from the branch's committed result files. `eval/deck_detsem.py` draws from that folder; `scripts/deck_detsem_slides.py` writes the slides. Rerunning the extractor gives identical examples and crops (checked).
- **Frames, fixed rules, seed 0, one draw each:** `gain` (test fifth, tall counted teacher pedestrian box within 10 m, found by H2's top-K and not H0's; 80 such boxes), `miss` (found by neither; 34), `copy` (validation, teacher box rated `not`, found by H3 and not H2; 5 of 33), `wrong` (validation, an H2 gained box rated `not`; 3 of 60). The `gain` and `miss` draws landed on the same crossing, 20 rows apart.
- **Drawing:** BEV close-up (12 m × 7.6 m around the box, sensor ▲, 2 m bar): LiDAR GT cells light grey, teacher pedestrian boxes ink (ignored short boxes dashed), vehicles muted; H0 hollow muted rings drawn on top, H2 filled R+C diamonds, H3 hollow R+C squares. All heads read the same R+C map, so they share a hue and differ by marker. Bars of camera arms use the R+C stripes, H0 a light grey reference (not the no-sensor muted).
- **Words not computed:** what a crop shows ("a group of people by a mailbox", "a pole with a crossing sign", "a garage entrance") is my reading of the image, said so in the notes. `not` labels are the pilot's Claude ratings; no human has checked them.

## det-v1 decision record slide, 2026-11-06 (Notebook)

Asked by Po-Lin through main: one slide on the det-v1 plan change for Table 5 (design PR #10, `docs/designs/detection-protocol.md` @ 6a9aed0). Section "det-v1", slide `det-v1-decision`, appended after the detection-semantics slides (Notebook slide 212), so 205-211 keep their numbers. `scripts/deck_detv1_slide.py --out <new folder>` writes it; `tests/test_deck_detv1.py`.

- **Layout:** a five-step label-flow diagram in HTML boxes with SVG arrows (candidates → blind Claude labels → routing by confidence → Po-Lin's blind audits → frozen `det-gt-v1-dev`). Routing has three boxes: `high` accepted (pass teal border, ✓), uncertain near VRU to Po-Lin (dark, the one human step), other uncertain to ignore or dropped (dashed muted). No sensor colour: nothing on it is a sensor. Three cards below: why, classes and metric, plan change and status (dark).
- **Tag:** footer `DECISION RECORD 11/06` with the doc and commit; bottom line `decision record · as of 11/06`.
- **Wording vs main's brief:** "15 of 17 apparent misses are the same car" is §1.4's "15 of 17 have an OpenBox vehicle 2.0-3.2 m away" (9 with the centre inside the VoxelNeXt box), so the slide says "mostly the same car's surface box". "B2 ≈ 5 GPU-h" is the B1-B2 total in §7.4 (B2 alone ≈ 3).

## Protocol v3.1 result slides, 2026-11-06 (Notebook)

Asked by Po-Lin: the new results appended at the end, Chamfer and F. Section "v31", Notebook slides 213-219: intro, one slide per development fold, the paired CAPRA − GRLF grid, claim 2 (R+C+L when LiDAR fails), takeaways. Earlier slides are unchanged; 176-204 keep the old-split numbers and the intro says so.

- **Three steps.** `scripts/v31_extract.py --code <git archive of eng/baselines-clean-split @ 682b905> --commit 682b905 --out <new folder>` (with `SCOREBOARD_ROOT` = the v3.1 store, `SCOREBOARD_PROFILE=v31`) imports that code read only, copies `reports/long.csv` (seed 0) and computes CAPRA − GRLF per row, fold and metric with the report's own block bootstrap; every paired mean equals long.csv (checked, 372 of 372). `eval/deck_v31.py` draws; `scripts/deck_v31_slides.py` writes the slides, with every count and direction computed. `tests/test_deck_v31.py`.
- **Reading rule (the v3.1 report's):** Chamfer at `cd_min`, F@0.5 at F-max; R1 is not used for comparison. The camera is a binary map with one operating point.
- **Drawing:** per fold, Chamfer on top (log) and F below, R+C only: CAPRA thick purple, GRLF dashed hollow purple, GRT red, camera blue, U-Net grey dotted, fixed map dotted. R+C+L is a table of each method's worst row over the 23 LiDAR-degraded, non-Hahner rows (rules 1 and 11). The paired grid uses pass teal ✓, error orange × and grey ? as the gate does.


**Notebook, oral and website slides** (Slides type, 1920 × 1080): type scale 60 title / 44 heading / 30 body / 24 caption and footer, nothing under 24 on new slides; margins 128 px, footer one 24 px row at bottom 64 px; one idea per slide. A figure is a plate: put it on its own background (white) inside the slide, `object-fit: contain`, with its sensors and GT as above. Slide chrome is neutral: no orange or red accents (they mean error or radar). "Ours" rows get a purple tint (the method's own colour) and bold; bad numbers use `#C2410C` with a × or the word. Existing slides keep their sizes until reworked: several carry 21–23 px text.

**Poster:** figures at `poster_col` (7 × 5 in) or wider, 14 pt minimum text at final size, white background, same tokens; print-safe because every colour pair is also separated by lightness or a second encoding.

**Video** (1920 × 1080, 24 fps, dark base `#1B2430` or `#121110`): same sensor colours; GT white; title-safe 90 %, action-safe 93 %; captions at least 36 px; no 1–2 px coloured detail (H.264 subsamples chroma, thin red/blue stripes smear). Already rendered shots keep radar orange `#E07A2E` and camera `#60A5FA`; re-render only when a shot is next opened.

**Not yet aligned with this system (listed, not changed):** the rendered video shots; the Oral deck (red text for bad numbers, orange FP in figures); How Fusion Fails figures (bright teal TP); the Notebook deck beyond the three sample slides.
