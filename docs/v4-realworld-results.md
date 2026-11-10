# Protocol v4 on Po-Lin's red-rover captures: results (2026-11-11)

Pre-registration: `docs/designs/v4-realworld.md` (PR #20, merged before any score). Po-Lin confirmed the indoor windows ("Yes, they're right") before scoring; the labels were not regenerated and their sha256s in the report equal section 11. Full generated report: `docs/results/v4-realworld-report.md` (from `$IQ1M_DATA/scoreboard_v4/reports/v4_realworld.{md,json}` in `data_s4/realworld_v4`; json sha256 `fbd4aa920870b4d4...`). Checkpoints: fold fifth, seed 0; thresholds: the formal clean-validation `cd_min`, unchanged. GPU: 0.57 GPU-h on ledger line `realworld` (stop 2). C+R-RA and C+R-CFAR 1 sweep: **not run** (their fifth runs were not trained when scoring started; may be added later in a reviewed commit, labelled as added after the main readout).

## Verdict (section 5, as pre-registered)

| statistic | real (primary windows) | real (sensitivity: all outdoor windows) | simulated, fifth (S3 / S4) |
|---|---|---|---|
| A. camera DiD: [C - R-GRT]_night - [C - R-GRT]_day | **+1.26 [+0.96, +1.61]** | +0.53 [+0.26, +0.77] | +0.84 / +1.39 |
| B. [C+R-GRT - C+R-CFAR]_night (paired) | **-0.58 [-0.70, -0.46]** | -0.55 [-0.64, -0.46] | -0.20 / -0.38 |
| C. B_night - B_day | **-0.78 [-0.97, -0.61]** | -0.40 [-0.55, -0.24] | -0.20 / -0.38 |
| A with the 10/29 yaw-matched R-GRT | +1.30 [+1.00, +1.65] | +0.56 [+0.30, +0.80] | |

**Verdict: reproduce** on the primary windows, and the same on the sensitivity set (not attitude-sensitive) and with the yaw-matched day maps (not mount-sensitive). Meters of Chamfer; 95 % CIs from the 10 s block bootstrap. This is one night capture and one statement about it, not a claim about night in general.

## Means (primary windows; Chamfer m [95 % CI])

| condition (frames / blocks) | C | R-GRT | C+R-CFAR | C+R-GRT | MetaBEV |
|---|---|---|---|---|---|
| fifth clean (Table 1, reference) | 0.694 | 0.514 | 0.418 | 0.418 | |
| day (790 / 71) | 0.950 [0.83, 1.09] | 1.082 [0.83, 1.38] | 0.657 [0.57, 0.75] | 0.861 [0.67, 1.08] | 0.726 |
| dusk (149 / 15) | 2.472 [1.47, 3.54] | 1.347 [0.81, 1.95] | 1.672 [0.89, 2.55] | 1.214 [0.77, 1.69] | 1.741 |
| night (588 / 51) | 1.708 [1.46, 1.98] | 0.583 [0.48, 0.69] | 1.289 [1.08, 1.51] | 0.714 [0.58, 0.87] | 1.411 |

## What to read with the verdict (section 6, no bars)
- **The day reference is hard for the radar.** On the primary day windows R-GRT is at 1.08 m (fifth clean 0.51) and C+R-GRT loses to C+R-CFAR in the day (+0.20 [+0.07, +0.36]); on all outdoor day windows GRT wins again (-0.15). Part of A and C therefore comes from a weak day side. **B does not use the day at all** and is the cleanest result: at night, on the same frames, C+R-GRT is 0.58 m better than C+R-CFAR, larger than in simulation.
- **Radar holds:** R-GRT is *better* at night than in the day (-0.50 [-0.81, -0.22]); the scenes differ (different routes), so this is not a light effect. Mean GT cells: day 1,132, night 1,409.
- **Follow the failing camera** (phi, Amendment A): at night C+R-CFAR follows the worse sensor more (phi 0.59 [0.54, 0.63], above both in 21 % of kept frames) than C+R-GRT (0.18 [0.15, 0.22], 3 %). In the day both ~0.2-0.25.
- **C2 at night:** C+R-GRT is 0.13 [0.08, 0.19] m *worse* than min(C, R-GRT) = R-GRT; C+R-CFAR 0.71 m worse. Fusion does not beat the radar alone in real night.
- **Day domain gap** vs fifth clean: C +0.26, R-GRT +0.57, C+R-CFAR +0.24, C+R-GRT +0.44 m; the order changes (on the day captures C < R-GRT and C+R-CFAR < C+R-GRT).
- **CP calibration** (secondary): slightly worse than the primary everywhere (C+R-GRT night 0.728 vs 0.714; day 0.877 vs 0.861), as expected if GRT already carries the rig's geometry.
- **Yaw-matched 10/29 maps**: do not help the day radar (R-GRT 1.121 vs 1.082), so the 3.5 deg mount difference is not what makes the day radar weak.
- **Failure rows** (night): camera absent C+R-GRT 0.82 / C+R-CFAR 1.64; radar absent 3.13 / 2.36.
- **MetaBEV** is worse than plain C+R-GRT at night (1.41 vs 0.71).
- Dusk: 15 blocks, descriptive only; GRT < CFAR there too (-0.46 [-0.91, -0.05]).

## Changes after the pre-registration
- `realworld/v4_score.py`: JSON serialisation of numpy scalars in the report writer (`_plain`); the first report run stopped at writing the file. No statistic changed.
