# Radar vs camera reflections: report

Explore lane, report-only, 2026-11-14. Pre-registration and its addendum: `radar-reflection-check-prereg.md` (committed before any score was computed against a label). Branch `explore/radar-reflection-check` (a hand-made worktree; main suggested the name `explore/radar-ghost`). Exploratory: it changes nothing in the det-v1 protocol, adds no labels, reads only development traces.

## Answer

**Not with this radar and this processing, not reliably.** Doppler gives a weak hint that reflections and depictions are *less* moving than pedestrians (handheld AUC 0.63, 95 % interval 0.50–0.76). The interval only just excludes chance, it falls short of the pre-registered bar (lower bound ≥ 0.60), and the positive control (real static objects, label `other`) is just as weak (0.58 [0.47, 0.70]), so the measure barely sees motion at all. When pedestrians and non-persons are also matched on echo strength the hint is no longer distinguishable from chance (0.60 [0.45, 0.75]). Echo amplitude points the same way as a cue (reflections and depictions are *stronger* than pedestrians at the same range, AUC 0.35–0.39, intervals reach 0.47–0.50) but not strongly enough to use. GRT occupancy does not separate them (S5 0.47, S6 0.59, both intervals contain 0.5), which is expected since it is trained to say "something is there".

Pre-registered verdict for the primary score S2 (handheld, non-person N vs pedestrian P): **weak**. Rule: useful needs a lower bound ≥ 0.60, both parts the same side of 0.5, the K control with lower bound ≥ 0.60, and a ≥ 0.55 point estimate with the deployable ego estimate. Here: lower bound 0.503 (fails), reflection 0.62 and depiction 0.64 (same side), K lower bound 0.47 (fails), vel-head 0.64 (passes).

Pedestrian against vehicle (main's RCS question): **amplitude is not a pedestrian-versus-vehicle cue at our ranges**; GRT occupancy is. Details below.

## What was measured

524 labelled queue boxes (Po-Lin's `labels`, with his three same-day corrections) on the dev traces `outdoor/fifth`, `outdoor/shadyside.central` (handheld) and `bike/ptbreeze.back|out`. Per box: GRT's own `Spectrum` cube at the box's row (`[64 Doppler, 8 azimuth, 256 range]`), a 22.5° azimuth bin by ±0.5 m range window around the box, ego motion compensated with SLAM speed (reference) and with GRT's `vel/small` head (deployable), and GRT's `occ2d` occupancy probability at the box. The vehicle reference class V is 320 Claude-labelled `vehicle`/`high` OpenBox boxes under 10 m, 80 per trace (not Po-Lin-reviewed). Pair-level AUC `P(score_pedestrian > score_other)` over pairs on the same trace within ±1 m in range; 95 % intervals from 2000 resamples of 10 s blocks. 0.5 = no separation; `<` 0.5 means the other class scores higher than pedestrians.

Boxes / pedestrian boxes / admissible pairs (handheld | bike):

| class vs pedestrian | handheld | bike |
|---|---|---|
| N | 89 / 132 / 2085 | 10 / 156 / 212 |
| reflection | 45 / 132 / 1075 | n/a (2 boxes) |
| depiction | 44 / 132 / 1010 | n/a (8 boxes) |
| K_other | 88 / 132 / 1733 | 12 / 156 / 192 |
| V | 160 / 132 / 2263 | 160 / 156 / 2820 |

## Handheld (primary population)

| score | N | reflection | depiction | K_other | V |
|---|---|---|---|---|---|
| S2 non-static share (primary) | 0.63 [0.50, 0.76] | 0.62 [0.47, 0.76] | 0.64 [0.49, 0.79] | 0.58 [0.47, 0.70] | 0.45 [0.33, 0.58] |
| S3 Doppler spread | 0.61 [0.48, 0.73] | 0.58 [0.42, 0.73] | 0.64 [0.48, 0.77] | 0.55 [0.45, 0.67] | 0.44 [0.33, 0.56] |
| S1 local contrast | 0.38 [0.27, 0.50] | 0.41 [0.27, 0.56] | 0.35 [0.21, 0.53] | 0.47 [0.38, 0.59] | 0.49 [0.41, 0.57] |
| S4 radar points | 0.41 [0.30, 0.53] | 0.42 [0.29, 0.56] | 0.41 [0.29, 0.56] | 0.52 [0.42, 0.63] | 0.58 [0.50, 0.67] |
| S5 GRT occ. max | 0.47 [0.36, 0.58] | 0.49 [0.36, 0.62] | 0.44 [0.31, 0.59] | 0.41 [0.32, 0.53] | 0.34 [0.26, 0.43] |
| S6 GRT occ. mean | 0.59 [0.45, 0.70] | 0.62 [0.46, 0.75] | 0.56 [0.41, 0.70] | 0.44 [0.34, 0.53] | 0.34 [0.25, 0.43] |
| S7 peak power, R⁴ | 0.35 [0.25, 0.47] | 0.37 [0.24, 0.52] | 0.33 [0.22, 0.49] | 0.53 [0.44, 0.63] | 0.60 [0.52, 0.68] |
| S8 mean power, R⁴ | 0.39 [0.29, 0.50] | 0.39 [0.27, 0.53] | 0.38 [0.28, 0.51] | 0.52 [0.43, 0.62] | 0.59 [0.50, 0.67] |
| S9 peak vs baseline | 0.36 [0.25, 0.48] | 0.39 [0.25, 0.54] | 0.33 [0.20, 0.51] | 0.52 [0.43, 0.63] | 0.60 [0.52, 0.68] |

N = reflection ∪ depiction; K_other = positive control; V = vehicles. Columns are AUC [95 % interval].

## Pooled over both platforms

| score | N | K_other | V |
|---|---|---|---|
| S2 non-static share (primary) | 0.63 [0.50, 0.75] | 0.59 [0.48, 0.71] | 0.56 [0.47, 0.66] |
| S3 Doppler spread | 0.59 [0.47, 0.70] | 0.56 [0.46, 0.67] | 0.54 [0.45, 0.63] |
| S1 local contrast | 0.40 [0.30, 0.52] | 0.47 [0.37, 0.57] | 0.39 [0.33, 0.46] |
| S4 radar points | 0.44 [0.34, 0.55] | 0.51 [0.41, 0.61] | 0.43 [0.35, 0.52] |
| S5 GRT occ. max | 0.46 [0.35, 0.56] | 0.42 [0.32, 0.51] | 0.32 [0.25, 0.38] |
| S6 GRT occ. mean | 0.57 [0.44, 0.68] | 0.43 [0.33, 0.52] | 0.29 [0.22, 0.35] |
| S7 peak power, R⁴ | 0.38 [0.29, 0.49] | 0.52 [0.42, 0.61] | 0.45 [0.37, 0.53] |
| S8 mean power, R⁴ | 0.41 [0.32, 0.52] | 0.50 [0.41, 0.60] | 0.44 [0.36, 0.52] |
| S9 peak vs baseline | 0.38 [0.28, 0.50] | 0.52 [0.42, 0.62] | 0.44 [0.36, 0.52] |


## Bike (descriptive: 10 non-person boxes)

| score | N | K_other | V |
|---|---|---|---|
| S2 non-static share (primary) | 0.62 [0.34, 0.84] | 0.74 [0.51, 0.93] | 0.65 [0.54, 0.76] |
| S3 Doppler spread | 0.46 [0.28, 0.65] | 0.65 [0.40, 0.87] | 0.62 [0.51, 0.72] |
| S1 local contrast | 0.63 [0.35, 0.87] | 0.44 [0.18, 0.66] | 0.32 [0.23, 0.41] |
| S4 radar points | 0.66 [0.42, 0.84] | 0.40 [0.13, 0.69] | 0.31 [0.22, 0.42] |
| S5 GRT occ. max | 0.37 [0.12, 0.69] | 0.44 [0.21, 0.66] | 0.29 [0.21, 0.39] |
| S6 GRT occ. mean | 0.42 [0.15, 0.76] | 0.30 [0.08, 0.55] | 0.24 [0.17, 0.33] |
| S7 peak power, R⁴ | 0.64 [0.40, 0.84] | 0.42 [0.16, 0.68] | 0.34 [0.25, 0.43] |
| S8 mean power, R⁴ | 0.65 [0.51, 0.79] | 0.36 [0.13, 0.63] | 0.32 [0.23, 0.41] |
| S9 peak vs baseline | 0.61 [0.36, 0.83] | 0.46 [0.19, 0.73] | 0.32 [0.22, 0.42] |

The bike S2 values saturate (median S2 about 0.6–0.8 for every class, including vehicles and pedestrians): at 2–7 m/s ego speed a 22.5° bin spans a ±0.8 m/s smear of the static Doppler line, so "non-static" fires on the static scene. Treat the bike columns as uninformative.

## Rate view

Share of boxes with S2 ≥ 0.2 (handheld): pedestrian 77 % [69, 86], reflection 53 % [37, 71], depiction 64 % [47, 82], other 69 % [57, 80], vehicle 81 % [74, 87]. Even for pedestrians the median S2 is only 0.24 (25th percentile 0.20): in most boxes the 22.5° bin is dominated by the static scene beside or behind the person, or the person stands still.

## Checks and sensitivity

- **Ego estimate.** Vel head scaled by one factor per trace (0.98–0.99) against SLAM: MAE 0.06 and 0.07 m/s handheld, 0.16 and 0.19 m/s bike. S2 handheld N vs P with the vel head: 0.64 [0.51, 0.77] (SLAM 0.63).
- **Fixed τ** (0.3 / 0.5 / 1.0 m/s instead of 0.5 + 0.1·v_ego): 0.58 [0.46, 0.71] / 0.61 [0.48, 0.74] / 0.59 [0.47, 0.71]. **Three azimuth bins:** 0.60 [0.47, 0.73]. **Range tolerance 0.5 / 2.0 m:** 0.63 [0.49, 0.76] / 0.62 [0.50, 0.75]. All handheld rows have ego speed ≥ 1 m/s, so the "moving rows only" check equals the main one.
- **Multi-score M** (logistic on S1–S5, held-out by 10 s block): N vs P 0.57 [0.45, 0.68]; K vs P 0.53 [0.41, 0.65]. Combining scores does not help.
- **Post-hoc (not registered, run after seeing S2 and S1 move together; read as diagnostics):** S2 with pairs also matched on local contrast (|ΔS1| ≤ 2 dB, 455 pairs): N 0.60 [0.45, 0.75], K 0.57 [0.46, 0.71], V 0.45 [0.31, 0.62]. S2 restricted to "point" cells (power > 10× the frame median): N 0.41 [0.30, 0.55], K 0.57 [0.47, 0.67]. The N result flips direction, so the registered S2 gap is not a stable Doppler signature. Among handheld pedestrians S2 and S1 correlate at −0.21.
- **Instrument (label-free).** The cube has a fixed 0 m/s line (bins 31–33 zeroed, addendum A1). Doppler sign is σ = −1 on all four traces (sign votes 0.21 / 0.22 on the bike traces against 0.10 / 0.10, 0.69 against 0.48 on fifth, 0.74 against 0.50 on central). Azimuth bin order checked against occupancy mass on one trace only (`ptbreeze.back`).

## Amplitude and vehicles (main's addition, secondary)

- **Reflection / depiction vs pedestrian.** S7 peak power (R⁴-normalised) 0.35 [0.25, 0.47]; S8 0.39 [0.29, 0.50]; S9 against the measured per-cell baseline 0.36 [0.25, 0.48]. Reflections 0.37 / 0.39 / 0.39 and depictions 0.33 / 0.38 / 0.33 on S7 / S8 / S9. Reflections and depictions return more than pedestrians at the same range, consistent with specular glass and flat walls. With nine scores looked at, the Bonferroni level is 0.0056, and these are 95 % intervals whose upper bounds (0.47–0.50) barely clear 0.5, so they would not survive it. They do not reach the bar that the primary score had to meet (a bound at 0.40 or 0.60).
- **Vehicle vs pedestrian, amplitude.** Handheld S7 0.60 [0.52, 0.68], S9 0.60 [0.52, 0.68]: pedestrians are *stronger* than vehicles, the opposite of the RCS expectation. Bike S7 0.34 [0.25, 0.43], S9 0.32 [0.22, 0.42]: vehicles stronger, as expected. Pooled S7 0.45 [0.37, 0.53]: no separation. The queue pedestrians are the hard near-VRU cases standing next to walls and storefronts, a 22.5° bin at 5 m is about 2 m wide and holds everything beside the person, and the vehicle boxes are surface boxes of parked cars, so box-level amplitude here is not an object RCS.
- **Vehicle vs pedestrian, Doppler.** S2 0.45 [0.33, 0.58] handheld and 0.65 [0.54, 0.76] bike, pooled 0.56 [0.47, 0.66]: platform-dependent and not a cue.
- **Vehicle vs pedestrian, GRT occupancy.** S5 0.34 [0.26, 0.43] and S6 0.34 [0.25, 0.43] handheld, 0.29 [0.21, 0.39] and 0.24 [0.17, 0.33] bike, pooled 0.32 [0.25, 0.38] and 0.29 [0.22, 0.35]. Vehicles get higher and larger occupancy than pedestrians on both platforms. This is the only class cue in the table, and it is a size cue (a vehicle surface box covers more cells), not a reflectivity one.

## Limits

- **Standing people have no Doppler.** No motion label was used. The AUC for any Doppler score cannot exceed the share of moving pedestrians, and the 25th percentile of pedestrian S2 (0.20) matches the non-person median, so a good part of the queue pedestrians looks static.
- **Azimuth resolution.** The cube has 8 azimuth bins of 22.5° (native resolution about 14°, i.e. about 1.2 m cross-range at 5 m and 2.4 m at 10 m; the brief's rule of thumb is about 1 m at 5–10 m, and the cube's bins are coarser than that). A reflection next to a real person, or a person next to a wall, shares one bin. This is the main reason the K control is weak.
- **Ego motion.** Heading is taken along the boresight, which suits neither a swaying handheld rig nor a bike taking a turn. The static-line error from azimuth quantisation is up to about 0.8 m/s at 6 m/s ego speed, which is why the bike columns saturate.
- **Radar multipath.** A mover in front of glass puts its own ghost in the reflection's cell; the reflection can then look like a mover. This test cannot separate that from a real person.
- **The sample.** Queue boxes are the cases Claude and the second rater could not settle. 88 of 99 non-person boxes come from one trace (`shadyside.central`), each storefront contributes several correlated frames, bike has 10 non-person boxes, and the labels are camera judgements, not radar truth. 10 s blocks are the resampling unit; the handheld comparison has 74 blocks, 36 of them with non-person boxes, so the percentile intervals are probably still a little optimistic.
- **Vehicle reference.** Claude `high` labels, 80 random boxes per trace; the A5 audit checks them only in aggregate.
- **Not tried:** finer azimuth than the cube's 8 bins (beamforming the raw 8×2 array at the box azimuth), multi-frame Doppler or tracks (a walking person is a mover across frames, a reflection moves with the real person), CFAR points from the classical chain.

## What this means

For det-v1, a radar gate for reflections would reject few of them at an acceptable cost to pedestrians. At best it is a prior (a reflection tends to be a bit less mobile and a bit stronger than a person at the same spot), and a gated head would learn that from the I/Q, not from a rule we write. The idea has more chance as a multi-frame, finer-azimuth cue, which this single-frame cube cannot test.

## Reproduce

```bash
IQ1M_DATA=$CAPSTONE_ROOT/data_s4 IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 19 python -m explore.radar_reflection.extract            # labelled + calibration rows
IQ1M_DATA=... python -m explore.radar_reflection.extract --vehicles                                                                                             # vehicle rows (vehicles.csv)
IQ1M_DATA=... python -m explore.radar_reflection.analyze --out docs/explore/radar-reflection-check                                                              # features.csv, results.json
```
Cubes: `data_s4/explore/radar-reflection/` (not committed, 555 MB). Inputs and outputs in `radar-reflection-check/`: `labels.csv`, `vehicles.csv`, `features.csv` (per-box scores), `results.json` (every AUC, interval, pair count, per-trace sign votes and vel-head scale). Code in `explore/radar_reflection/`, tests in `tests/test_radar_reflection.py`. CPU only, nice 19, 4 torch threads plus 2 loader workers.
