### G. Layer by layer, example pair and four more pairs (fifth, seed 0; thresholds C 0.143, C+R-GRT 0.182; R-tok 0.10)

|  | row | range m | Doppler peak - static line (m/s) | box power off the line | GRT map max | 25 nearest tokens: people / static | R-tok VRU score | C score | C+R-GRT score |
|---|---|---|---|---|---|---|---|---|---|
| walking (example) | 5820 | 5.9 | -1.42 | 54 % | 0.89 | 23 / 2 | 0.748 | 0.50 | 0.89 |
| standing (example) | 10368 | 6.2 | -0.01 | 26 % | 0.70 | 9 / 15 | 0.000 | 0.55 | 0.23 |
| walking, pair 1 | 8448 | 5.5 | -1.27 | 76 % | 0.95 | 22 / 2 | 0.334 | 0.63 | 0.89 |
| standing, pair 1 | 2252 | 5.6 | +0.02 | 20 % | 0.51 | 11 / 10 | 0.000 | 0.68 | 0.40 |
| walking, pair 2 | 1508 | 6.9 | +1.10 | 79 % | 0.99 | 20 / 4 | 0.795 | 0.55 | 0.82 |
| standing, pair 2 | 3652 | 7.0 | +0.29 | 28 % | 0.42 | 13 / 11 | 0.000 | 0.39 | 0.00 (below thr) |
| walking, pair 3 | 5468 | 2.7 | -1.35 | 71 % | 0.93 | 16 / 9 | 0.788 | 0.10 (below thr) | 0.84 |
| standing, pair 3 | 3668 | 2.8 | -0.07 | 20 % | 0.96 | 8 / 17 | 0.000 | 0.68 | 0.08 (below thr) |
| walking, pair 4 | 9060 | 6.2 | -1.36 | 72 % | 0.80 | 23 / 2 | 0.556 | 0.58 | 0.79 |
| standing, pair 4 | 10404 | 6.3 | -0.00 | 28 % | 0.60 | 3 / 17 | 0.000 | 0.52 | 0.60 |
| walking, pair 5 | 5544 | 4.5 | -1.66 | 67 % | 0.91 | 23 / 2 | 0.256 | 0.59 | 0.92 |
| standing, pair 5 | 10892 | 4.5 | -0.03 | 18 % | 0.89 | 7 / 18 | 0.013 | 0.64 | 0.53 |

### H. The same layers over every near VRU of fifth (medians)

| pedestrian | n | box power off the static line | abs(Doppler peak - static line) m/s | GRT map max | tokens: people / static (of 25) | R-tok score | C score | C+R-GRT score |
|---|---|---|---|---|---|---|---|---|
| walking | 95 | 0.70 | 1.00 | 0.95 | 22 / 2 | 0.399 | 0.59 | 0.86 |
| standing | 33 | 0.21 | 0.05 | 0.77 | 11 / 13 | 0.000 | 0.54 | 0.54 |
