# Fusion samples for the oral: where GRT fusion helps and where it hurts

**Fifth fold, seed 0, interim.** These are descriptive samples from one development fold and one seed, with clean-trained networks. They make no claim.
No final-fold trace was read: `refuse_final` is called on every trace list.

Figures are in `docs/explore/fusion-samples-assets/`:
- `panel_a.png`, `panel_b.png`, `panel_c.png`, two frames each;
- `samples.json`, the selected frames and their scores;
- `grt_at_box.md`, the population check below.

Code: `analysis/fusion_samples/samples.py`, with the driver `analysis/fusion_samples/run.sh`. It ran on server5, CPU only, with no GPU.

## What each panel shows

Each frame has four panels:
1. The camera frame the model saw, on the row's camera input, with the truth box projected.
2. The BEV with the truth box and each column's VRU detections at its own threshold.
3. The GRT occupancy map that enters C+R-GRT. It goes through the model's own conversion: uint8 / 255, then the polar-to-BEV resampling.
4. The 5-sweep CFAR points that enter C+R-CFAR, coloured by Doppler.

Rows use the v5 conventions:
- Rows without `_rc` corrupt both sensors.
- `night` keeps the radar clean.
- `radar_absent` zeroes the radar input. C reads no radar, so C on `radar_absent` is C on `clean`.

**Thresholds.** Each column uses its VRU score at 0.1 false positives per frame on the fifth validation rows (`eval.det_score.threshold_at_fppf`, after the column's validation-chosen NMS):

| Column | Threshold | Validation FP/frame | Validation recall |
|---|---|---|---|
| C | 0.161 | 0.099 | 0.79 |
| C+R-GRT | 0.128 | 0.099 | 0.85 |
| C+R-CFAR | 0.112 | 0.099 | 0.87 |

**Truths.** A near VRU is counted, in the scoring region, and 0–10 m away (det-gt-v1-dev, S0). There are 184 of them on the 2725 fifth test frames, in 40 blocks of 10 s.

**Selection rule.** For each row:
- Among the near VRUs with the panel's outcome, take the one at the median box range (the lower median).
- Panel (c) uses one row for both frames. Its second frame is drawn at random (`default_rng(0)`) from a different 10 s block.

## Recall at the operating point (near VRU, n = 184)

| Row | C | C+R-GRT | C+R-CFAR |
|---|---|---|---|
| clean | 0.83 | 0.89 | 0.89 |
| night_s4 | 0.15 | 0.43 | 0.25 |
| smoke_s3 | 0.08 | 0.16 | 0.16 |
| mud_s3 | 0.26 | 0.06 | 0.33 |
| radar_absent | 0.83 (C on clean) | 0.13 | 0.63 |
| rain_s4 | 0.40 | 0.38 | 0.57 |

## Panels and counts

**(a) GRT helps under heavy camera degradation**

| Row | C+R-GRT finds, C and C+R-CFAR both miss | Reverse: C or C+R-CFAR finds, C+R-GRT misses |
|---|---|---|
| night_s4 | 40 of 184 (22 of 40 blocks) | 13 |
| smoke_s3 | 10 of 184 (6 blocks) | 16 |

- **Night frame 10568:** the camera is nearly black, so C scores 0.00. The clean GRT map reads 0.95 at the person and C+R-GRT scores 0.83; C+R-CFAR scores 0.05 on the same scene.
- **Smoke frame 5292:** C scores 0.00 and C+R-GRT 0.34.

Night is the clear case. In smoke the operating point is a tie: GRT's AP gain over C (+0.33) does not show up as more people found than C+R-CFAR finds.

**(b) GRT fusion hurts**

| Row | C finds, C+R-GRT misses | Reverse: C+R-GRT finds, C misses |
|---|---|---|
| mud_s3 | 39 of 184 (19 blocks) | 3 |
| radar_absent | 129 of 184 (33 blocks) | 0 |

- **Mud frame 10408:** the GRT map is empty at the person (0.00) and C+R-GRT scores 0.00. C scores 0.32 and C+R-CFAR 0.64.
- **Radar-absent frame 3672:** clear camera. C scores 0.63, C+R-GRT 0.00 and C+R-CFAR 0.52.

**(c) CFAR wins in heavy rain** (rain_s4: C+R-CFAR finds and C+R-GRT misses 44 of 184, 26 blocks; the reverse is 9)

- **Frame 5288:** the GRT map reads 0.66 at the person, yet C+R-GRT scores 0.01. C scores 0.57 and C+R-CFAR 0.81.
- **Frame 2244** (random pick): C scores 0.16, C+R-GRT 0.00 and C+R-CFAR 0.54.

## Population check: GRT input at the person (`grt_at_box.md`)

Each value is the maximum of the GRT input within 1 m of the truth box, as the median [IQR] over near VRUs:

| Row | All near VRUs | Share below 0.2 | Subgroup |
|---|---|---|---|
| clean | 0.88 [0.57, 0.96] | 0.10 | — |
| night_s4 | 0.88 | 0.10 | clean radar |
| smoke_s3 | 0.90 | 0.10 | smoke radar is nearly clean |
| mud_s3 | 0.00 [0.00, 0.01] | 0.92 | C-finds / GRT-misses: 0.00, share below 0.2 = 0.97 |
| rain_s4 | 0.37 [0.14, 0.66] | 0.36 | GRT-misses: 0.39–0.44; GRT-finds: 0.38 |

In rain_s4 the GRT value at the person does not separate the people C+R-GRT misses from the ones it finds.

## Reading (interim, one fold, one seed)

1. **(a)** When the camera fails and the radar is clean (night), the GRT map still marks the person, and C+R-GRT finds people that C and C+R-CFAR both miss (40 vs 13).
2. **(b)** C+R-GRT leans on its radar map. When the map is empty (mud wipes it at 92 % of people; radar_absent zeroes it), it suppresses a person the camera alone finds: 39 vs 3 on mud_s3, 129 vs 0 on radar_absent. C+R-CFAR keeps the camera's detection (0.33 and 0.63 recall).
3. **(c)** Rain weakens the GRT map (median 0.37 vs 0.88 clean) without emptying it. C+R-GRT still loses people, and the map value at the person does not predict which ones. The likely reason is that a rain-shaped map is outside what the clean-trained network saw, but this note does not test it. C+R-CFAR, reading sparse points, holds up better (44 vs 9).

All three readings rest on one fold and one seed, with networks trained on clean data only.
