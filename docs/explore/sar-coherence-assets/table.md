| Curve | n scatterers | 50 ms | 250 ms | 500 ms |
|---|---|---|---|---|
| Poses (smoothed, regressed ts, calibrated) | 232 | 0.36 [0.21, 0.58] | 0.13 [0.07, 0.21] | 0.11 [0.05, 0.22] |
| Raw host timestamps | 232 | 0.38 [0.26, 0.53] | 0.13 [0.07, 0.24] | 0.09 [0.05, 0.18] |
| Raw SLAM 10 Hz poses | 232 | 0.36 [0.25, 0.48] | 0.13 [0.07, 0.22] | 0.09 [0.04, 0.19] |
| No lever / time-offset calibration | 232 | 0.32 [0.19, 0.45] | 0.12 [0.07, 0.19] | 0.08 [0.04, 0.17] |
| No motion compensation | 232 | 0.28 [0.16, 0.41] | 0.08 [0.05, 0.14] | 0.07 [0.04, 0.13] |
| + autofocus: PGA common phase (leave-one-out) | 232 | 0.43 [0.29, 0.60] | 0.15 [0.07, 0.23] | 0.13 [0.06, 0.21] |
| + autofocus: per-frame 3-DoF position (leave-one-out) | 232 | 0.37 [0.25, 0.58] | 0.14 [0.07, 0.23] | 0.12 [0.05, 0.21] |
| Poses, gates.3.lat only | 116 | 0.36 [0.22, 0.57] | 0.17 [0.09, 0.28] | 0.15 [0.08, 0.27] |
| + 3-DoF autofocus, gates.3.lat only | 116 | 0.37 [0.26, 0.59] | 0.16 [0.10, 0.28] | 0.15 [0.07, 0.26] |
| Poses, baker.1.fwd only | 116 | 0.37 [0.20, 0.59] | 0.10 [0.05, 0.17] | 0.09 [0.04, 0.17] |
| + 3-DoF autofocus, baker.1.fwd only | 116 | 0.37 [0.24, 0.58] | 0.11 [0.06, 0.19] | 0.09 [0.04, 0.17] |
| Rig-fixed TX-RX coupling, no compensation (radar's own stability; n = windows) | 20 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| Extrapolation: fit on first 0.55 s, predict ahead (pooled, 95 % CI over windows) | 232 | 0.09 [0.03, 0.18] | 0.11 [0.04, 0.22] | 0.04 [0.01, 0.15] |
| Synthetic, ideal (median of 6 targets) | 6 | 1.00 | 1.00 | 1.00 |
| Synthetic, decoherent (median of 6 targets) | 6 | 0.18 | 0.17 | 0.24 |
| Synthetic, pose random walk 0.1 mm/frame/axis | 6 | 0.93 | 0.84 | 0.77 |
| Synthetic, pose random walk 0.25 mm/frame/axis | 6 | 0.66 | 0.24 | 0.29 |
| Synthetic, pose random walk 0.5 mm/frame/axis | 6 | 0.27 | 0.21 | 0.14 |
| Synthetic, pose random walk 1.0 mm/frame/axis | 6 | 0.22 | 0.23 | 0.30 |

| Within-frame lag | 0.8 ms | 3.1 ms | 12.4 ms | 24.9 ms | 49.0 ms |
|---|---|---|---|---|---|
| Poses (window fit) | 0.94 [0.78, 0.97] | 0.71 [0.51, 0.82] | 0.27 [0.14, 0.40] | 0.19 [0.12, 0.31] | 0.19 [0.12, 0.28] |
| Frame focused on itself (upper reference) | 0.99 [0.95, 1.00] | 0.96 [0.89, 0.99] | 0.91 [0.80, 0.96] | 0.90 [0.75, 0.95] | 0.93 [0.79, 0.97] |
| Rig-fixed coupling | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |

```
{
 "verdict": "FAIL",
 "verdict_autofocus": "FAIL",
 "g250": 0.13201364129781723,
 "g250_af": 0.14565476658794033,
 "n_windows": 20,
 "n_scatterers": 232,
 "JE_window_median": 0.020033427514135838,
 "JE_self_median": 0.8781235218048096,
 "calib": {
  "gates.3.lat": {
   "carrier": 1.0,
   "s_az": 1.0,
   "s_el": 1.0,
   "delta": 0.02800000000000001,
   "lever": [
    0.1499999999999999,
    -0.08000000000000004,
    -5.551115123125783e-17
   ],
   "score": 0.1789081497117877
  },
  "baker.1.fwd": {
   "carrier": 1.0,
   "s_az": -1.0,
   "s_el": -1.0,
   "delta": 0.034000000000000016,
   "lever": [
    0.1999999999999999,
    0.09999999999999992,
    -5.551115123125783e-17
   ],
   "score": 0.1870640693232417
  }
 },
 "ts_fit": {
  "gates.3.lat": {
   "period_s": 0.05000068935431056,
   "resid_rms_ms": 0.1376266123129283,
   "resid_p99_ms": 0.503921508789062,
   "max_gap_ms": 50.88448524475098
  },
  "baker.1.fwd": {
   "period_s": 0.05000079988263416,
   "resid_rms_ms": 0.16080227850355946,
   "resid_p99_ms": 0.6019020080566405,
   "max_gap_ms": 51.38063430786133
  }
 },
 "windows": {
  "gates.3.lat": [
   277,
   547,
   817,
   1087,
   1357,
   1628,
   1898,
   2168,
   2438,
   2709
  ],
  "baker.1.fwd": [
   279,
   1340,
   2401,
   3462,
   4523,
   5585,
   6646,
   7707,
   8768,
   9830
  ]
 },
 "speed": {
  "gates.3.lat": 1.0090447033821297,
  "baker.1.fwd": 1.0372995091256858
 }
}
```
