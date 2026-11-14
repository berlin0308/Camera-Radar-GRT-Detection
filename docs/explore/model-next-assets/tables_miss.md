#### Misses of vru at 0-10 m (R-tok, operating point): 963 of 1641

| what the head did | count | share of misses |
|---|---|---|
| no peak >= 0.01 within the match radius | 526 | 0.55 |
| no same-class peak; other-class peak on it | 204 | 0.21 |
| peak survives NMS, score below the operating point | 193 | 0.20 |
| peak removed by NMS | 27 | 0.03 |
| consumed by a neighbouring GT | 13 | 0.01 |

No-peak misses of vru by GRT map response in the box:

| GRT map | count |
|---|---|
| map empty <0.05 | 62 |
| map weak 0.05-0.5 | 189 |
| map strong >=0.5 | 275 |

#### Misses of vehicle at 0-10 m (R-tok, operating point): 1189 of 4893

| what the head did | count | share of misses |
|---|---|---|
| peak survives NMS, score below the operating point | 692 | 0.58 |
| no peak >= 0.01 within the match radius | 446 | 0.38 |
| consumed by a neighbouring GT | 21 | 0.02 |
| no same-class peak; other-class peak on it | 20 | 0.02 |
| peak removed by NMS | 10 | 0.01 |

No-peak misses of vehicle by GRT map response in the box:

| GRT map | count |
|---|---|
| map empty <0.05 | 16 |
| map weak 0.05-0.5 | 147 |
| map strong >=0.5 | 283 |

#### VRU 0-10 m: motion label x ego speed

| motion | ego speed | n GT | R-tok recall@op | share with GRT map >= 0.5 | share with any peak in radius |
|---|---|---|---|---|---|
| moving | ego <0.3 m/s | 67 | 0.21 [0.13, 0.31] (n=67) | 0.73 | 0.39 |
| moving | ego 0.3-1.2 | 68 | 0.13 [0.03, 0.32] (n=68) | 0.65 | 0.35 |
| moving | ego >=1.2 | 557 | 0.77 [0.72, 0.83] (n=557) | 0.92 | 0.87 |
| stopped | ego <0.3 m/s | 118 | 0.03 [0.00, 0.04] (n=118) | 0.55 | 0.13 |
| stopped | ego 0.3-1.2 | 14 | 0.14 [0.00, 0.43] (n=14) | 0.86 | 0.21 |
| stopped | ego >=1.2 | 198 | 0.14 [0.09, 0.19] (n=198) | 0.77 | 0.25 |
| unknown | ego <0.3 m/s | 53 | 0.06 [0.00, 0.15] (n=53) | 0.30 | 0.21 |
| unknown | ego 0.3-1.2 | 41 | 0.10 [0.02, 0.32] (n=41) | 0.51 | 0.24 |
| unknown | ego >=1.2 | 525 | 0.35 [0.29, 0.42] (n=525) | 0.68 | 0.49 |

#### VRU 0-10 m: fold x motion label

| fold | motion | n GT | R-tok recall@op | median ego speed (m/s) |
|---|---|---|---|---|
| central | moving | 312 | 0.84 [0.80, 0.88] (n=312) | 1.47 |
| central | stopped | 144 | 0.17 [0.10, 0.23] (n=144) | 1.46 |
| central | unknown | 215 | 0.27 [0.18, 0.36] (n=215) | 1.46 |
| fifth | moving | 95 | 0.94 [0.89, 0.98] (n=95) | 1.41 |
| fifth | stopped | 33 | 0.12 [0.00, 0.23] (n=33) | 1.40 |
| fifth | unknown | 56 | 0.30 [0.12, 0.52] (n=56) | 1.40 |
| ptbreeze | moving | 285 | 0.36 [0.28, 0.45] (n=285) | 1.69 |
| ptbreeze | stopped | 153 | 0.03 [0.00, 0.05] (n=153) | 0.02 |
| ptbreeze | unknown | 348 | 0.34 [0.25, 0.42] (n=348) | 4.87 |

#### VRU 0-10 m with ego speed >= 1.2 m/s

| motion | n GT | R-tok recall@op | median GRT map in box |
|---|---|---|---|
| moving | 557 | 0.77 [0.72, 0.83] (n=557) | 0.93 |
| stopped | 198 | 0.14 [0.08, 0.19] (n=198) | 0.80 |
| unknown | 525 | 0.35 [0.28, 0.42] (n=525) | 0.75 |

#### VRU 0-10 m: crowding (other GT of the class within 2 m)

| crowd | n GT | R-tok recall@op |
|---|---|---|
| alone | 1048 | 0.48 [0.41, 0.54] (n=1048) |
| 1 other within 2 m | 378 | 0.34 [0.27, 0.42] (n=378) |
| >=2 others | 215 | 0.21 [0.14, 0.30] (n=215) |

#### VRU recall by motion label and range (labels exist for near-bucket boxes mostly)

| motion | range m | n GT | R-tok recall@op |
|---|---|---|---|
| moving | 0-2.5 | 58 | 0.84 [0.75, 0.93] (n=58) |
| moving | 10-15 | 306 | 0.52 [0.45, 0.58] (n=306) |
| moving | 15-22.4 | 126 | 0.36 [0.26, 0.47] (n=126) |
| moving | 2.5-5 | 188 | 0.71 [0.60, 0.81] (n=188) |
| moving | 5-7.5 | 218 | 0.62 [0.53, 0.72] (n=218) |
| moving | 7.5-10 | 228 | 0.59 [0.48, 0.70] (n=228) |
| stopped | 0-2.5 | 39 | 0.13 [0.03, 0.22] (n=39) |
| stopped | 10-15 | 64 | 0.02 [0.00, 0.05] (n=64) |
| stopped | 15-22.4 | 22 | 0.05 [0.00, 0.19] (n=22) |
| stopped | 2.5-5 | 84 | 0.20 [0.13, 0.29] (n=84) |
| stopped | 5-7.5 | 124 | 0.06 [0.01, 0.11] (n=124) |
| stopped | 7.5-10 | 83 | 0.04 [0.00, 0.11] (n=83) |

#### VRU 0-10 m: fold x ego speed

| fold | ego | n GT | R-tok recall@op | share labelled stopped |
|---|---|---|---|---|
| central | ego >= 0.3 m/s | 671 | 0.51 [0.43, 0.60] (n=671) | 0.21 |
| fifth | ego >= 0.3 m/s | 184 | 0.60 [0.44, 0.75] (n=184) | 0.18 |
| ptbreeze | ego < 0.3 m/s | 238 | 0.08 [0.05, 0.15] (n=238) | 0.50 |
| ptbreeze | ego >= 0.3 m/s | 548 | 0.37 [0.29, 0.46] (n=548) | 0.06 |

#### False positives at the operating point (R-tok)

| class | FPs | FP per frame | with no teacher candidate in 2.5 m | ... of which GRT map >= 0.5 at the FP | ... map < 0.1 | share at < 10 m |
|---|---|---|---|---|---|---|
| vru | 1011 | 0.100 | 726 | 0.28 | 0.37 | 0.45 |
| vehicle | 1011 | 0.100 | 848 | 0.13 | 0.50 | 0.21 |

#### Recall@op on subsets of near-VRU GT (the GT other rows are not scored differently; only the denominator changes)

| GT kept | n | R-tok recall@op |
|---|---|---|
| all counted | 1641 | 0.41 [0.36, 0.48] (n=1641) |
| drop VoxelNeXt-only GT | 1523 | 0.44 [0.38, 0.51] (n=1523) |
| drop stopped GT | 1311 | 0.49 [0.43, 0.55] (n=1311) |
| keep moving GT only | 692 | 0.66 [0.58, 0.75] (n=692) |
| drop ego < 0.3 m/s rows | 1403 | 0.47 [0.41, 0.53] (n=1403) |
