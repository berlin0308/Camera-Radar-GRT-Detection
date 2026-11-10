# C+R-RA: the radar input, frozen in writing (Protocol v4 Amendment A, section 5)

Status: **frozen 2026-11-10, before any RA cache was built for a development-fold row and before any RA score.** Constants: `configs/ra_freeze.yaml` (sha256 recorded in every cache's `meta.json`). Code: `bev/ra_to_bev.py`. A change needs a dated line here saying why and that no RA score had been seen.

**What C+R-RA is.** The same Simple-BEV network, recipe, rows, metrics and reference as C+R-GRT (Track A), with the radar channel replaced by a range-azimuth magnitude map of the same radar frame GRT sees: no CFAR, no learning, no Doppler, one frame. It tests whether GRT's gain comes from learning or only from a dense map.

## Frozen choices

| item | choice |
|---|---|
| Frame | the radar frame at the GT row (one frame, as GRT); the same `augment/radar_degrade` degradation as the GRT and CFAR paths, rows of Protocol v3.2 |
| Window | Hann in range and Doppler (`xwr.rsp.jax.AWR1843Boost(window=True)`) |
| FFTs | range-Doppler FFT, then zero-padded elevation (8) x azimuth (128) FFT (the sizes of the CFAR path) |
| Doppler handling | none: power summed non-coherently over **all 64 Doppler bins**, zero Doppler included (static clutter stays; GRT sees it too) |
| Elevation | power summed over the 8 elevation bins |
| Power and scale | P = sum of squared magnitudes; dB = 10 log10(P + 1) |
| Normalisation | u8 = round(255 clip((dB - 103) / (151 - 103), 0, 1)). 103 / 151 dB: mean over 20 of GRT's 35 training traces (25 random clean rows each, seed 0; no development-fold trace, no test frame) of the 1st percentile (103.3) and the 99.9th percentile (151.1). Per-trace spread: p1 101.6-104.6, p99.9 143.7-156.5. Degraded rows use the same constants (rain/mud attenuation lowers levels; clipping at 0 is part of the input) |
| Cartesian / polar resample | The cache keeps the native [128 azimuth, 256 range] u8 map. At load it is resampled linearly in u = sin(angle) onto the 1024-bin polar grid GRT's probability map uses (az = -90 + 180 i / 1023, BEV: negative = left; azimuth bin k is arcsin(-1 + 2k/127) as in xwr's `PointCloud`, with the CFAR path's az-sign -1); range bins are native; range bin 0 is zero. The rest of the pipeline (polar to the Simple-BEV radar BEV) is the one C+R-GRT uses, input channel count 1, values in [0, 1] |
| Training / model | clean-only, 25,000 steps x 40, seed 0, the Track A recipe; the camera encoder and BEV decoder load from the same checkpoint |

## Checks done before freezing

- Orientation: on one training trace (`bike/bloomfield.back`, 25 rows), the strongest 2 % of RA cells beyond 2.6 m lie within 3 cells of LiDAR GT 13.9 % of the time with this orientation and 3.8 % with the azimuth flipped (base rate 3.7 %). The sign is therefore right; nothing was tuned on it.
- Cost: 25 rows in 6 s with 2 workers on CPU.

## Caveats stated with the result

RA has no Doppler. C+R-CFAR has 5 sweeps, RA and GRT 1 frame. The 103 / 151 dB limits are from clean training frames; degraded rows can clip. "Indistinguishable" is the amendment's mCE CI within +-0.05 (ASSUMED).
