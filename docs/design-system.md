# Design system: meaning decides appearance

One rule: **the same sensor, method or state looks the same in every figure, slide, poster panel and video shot**, so a reader understands a figure before reading its legend. Colour is never decoration. Code: `eval/style.py` (tokens and matplotlib style). Check: `tests/test_style.py` and `python -m eval.style`.

Decided 2026-11-05 with Po-Lin (his choices are marked **[Po-Lin]**; defaults I took and he has not confirmed are marked **[default]**).

## Decisions and preferences

| | Decision | Who |
|---|---|---|
| GT is black, radar is red | GT = ink: black on light, white on dark (black on the dark surface has contrast 1.08:1, invisible) | **[Po-Lin]** proposed; the dark flip is my rule |
| Palette | Option C "warm means radar": radar is the only warm sensor; camera and LiDAR are cool; a mix containing radar leans warm | **[Po-Lin]** picked C |
| One palette for light and dark | Sensor and method colours are identical on every background. Only ink, neutrals and the error orange flip | **[Po-Lin]** agreed |
| R+C purple | Red + blue = purple, acceptable | **[Po-Lin]** |
| R+C+L | Wine `#A84168` (all three, still warm). Alternatives he saw: gold-brown, steel blue, purple line with LiDAR-green casing. Not yet confirmed | **[default]** |
| Mix encoding | Solid hue everywhere; legends, bars and large areas show the recipe as stripes (`mix_patches`). Braided lines and dither were drawn and rejected for now | **[default]**; he asked for alternatives to plain blending and has not chosen |
| Ours stands out, baselines recede | Ours = CAPRA | from the brief |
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

1. **Source mode** (what did each sensor see): prediction cells in the colour of the sensors that also contain them (radar only, camera only, both, neither = grey), GT black on top.
2. **Error mode** (where is it wrong): TP grey-teal, FP orange, FN black. No sensor colours.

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

Adopted so far (colours only, numbers unchanged): `eval/make_tables.py`, `eval/weights_figure.py` (the RGB weight maps stay literal red/green/blue channels), `scoreboard/sheets.py` (`--out` writes to a copy; the formal store is not touched, and its 93 existing sheets keep the old blue/orange colours because an existing PNG is never overwritten, so a sheet generated later looks different). Everything else keeps its old colours until it is next edited.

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

## Slides, poster, video

**Notebook, oral and website slides** (Slides type, 1920 × 1080): type scale 60 title / 44 heading / 30 body / 24 caption and footer, nothing under 24 on new slides; margins 128 px, footer one 24 px row at bottom 64 px; one idea per slide. A figure is a plate: put it on its own background (white) inside the slide, `object-fit: contain`, with its sensors and GT as above. Slide chrome is neutral: no orange or red accents (they mean error or radar). "Ours" rows get a purple tint (the method's own colour) and bold; bad numbers use `#C2410C` with a × or the word. Existing slides keep their sizes until reworked: several carry 21–23 px text.

**Poster:** figures at `poster_col` (7 × 5 in) or wider, 14 pt minimum text at final size, white background, same tokens; print-safe because every colour pair is also separated by lightness or a second encoding.

**Video** (1920 × 1080, 24 fps, dark base `#1B2430` or `#121110`): same sensor colours; GT white; title-safe 90 %, action-safe 93 %; captions at least 36 px; no 1–2 px coloured detail (H.264 subsamples chroma, thin red/blue stripes smear). Already rendered shots keep radar orange `#E07A2E` and camera `#60A5FA`; re-render only when a shot is next opened.

**Not yet aligned with this system (listed, not changed):** the rendered video shots; the Oral deck (red text for bad numbers, orange FP in figures); How Fusion Fails figures (bright teal TP); the Notebook deck beyond the three sample slides.
