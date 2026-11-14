### A. Range

| class | range m | n GT | R-tok AP | R-tok recall@op [CI] | R-tok found | R-map AP | R-map recall@op [CI] | R-map found |
|---|---|---|---|---|---|---|---|---|
| vru | 0-2.5 | 160 | 0.57 | 0.49 [0.38, 0.61] | 0.67 | 0.00 | nan [nan, nan] | nan |
| vru | 2.5-5 | 405 | 0.46 | 0.47 [0.40, 0.56] | 0.60 | 0.00 | nan [nan, nan] | nan |
| vru | 5-7.5 | 530 | 0.35 | 0.37 [0.29, 0.46] | 0.49 | 0.00 | nan [nan, nan] | nan |
| vru | 7.5-10 | 546 | 0.38 | 0.39 [0.31, 0.46] | 0.51 | 0.00 | nan [nan, nan] | nan |
| vru | 10-15 | 712 | 0.36 | 0.41 [0.36, 0.48] | 0.56 | 0.00 | nan [nan, nan] | nan |
| vru | 15-22.4 | 371 | 0.10 | 0.21 [0.16, 0.26] | 0.33 | 0.00 | nan [nan, nan] | nan |
| vehicle | 0-2.5 | 622 | 0.93 | 0.78 [0.73, 0.82] | 0.93 | 0.00 | nan [nan, nan] | nan |
| vehicle | 2.5-5 | 1738 | 0.94 | 0.86 [0.83, 0.88] | 0.95 | 0.00 | nan [nan, nan] | nan |
| vehicle | 5-7.5 | 1176 | 0.81 | 0.70 [0.67, 0.73] | 0.87 | 0.00 | nan [nan, nan] | nan |
| vehicle | 7.5-10 | 1357 | 0.79 | 0.67 [0.64, 0.70] | 0.85 | 0.00 | nan [nan, nan] | nan |
| vehicle | 10-15 | 1827 | 0.51 | 0.45 [0.42, 0.48] | 0.77 | 0.00 | nan [nan, nan] | nan |
| vehicle | 15-22.4 | 556 | 0.10 | 0.16 [0.13, 0.20] | 0.45 | 0.00 | nan [nan, nan] | nan |

### B. GRT map response in the box (head-independent), 0-10 m

| class | GRT map max in box | n GT (0-10 m) | R-tok recall@op | R-map recall@op | R-logits recall@op |
|---|---|---|---|---|---|
| vru | 0-0.05 | 72 | 0.01 [0.00, 0.06] | nan [nan, nan] | 0.00 [0.00, 0.00] |
| vru | 0.05-0.3 | 186 | 0.06 [0.03, 0.12] | nan [nan, nan] | 0.01 [0.00, 0.02] |
| vru | 0.3-0.7 | 358 | 0.24 [0.18, 0.30] | nan [nan, nan] | 0.04 [0.02, 0.07] |
| vru | 0.7-1 | 1025 | 0.57 [0.51, 0.63] | nan [nan, nan] | 0.20 [0.17, 0.23] |
| vehicle | 0-0.05 | 73 | 0.56 [0.42, 0.69] | nan [nan, nan] | 0.19 [0.11, 0.30] |
| vehicle | 0.05-0.3 | 466 | 0.62 [0.58, 0.67] | nan [nan, nan] | 0.41 [0.36, 0.46] |
| vehicle | 0.3-0.7 | 1030 | 0.68 [0.64, 0.71] | nan [nan, nan] | 0.47 [0.43, 0.51] |
| vehicle | 0.7-1 | 3324 | 0.80 [0.78, 0.82] | nan [nan, nan] | 0.55 [0.52, 0.57] |

### C. Where R-tok's near misses sit (0-10 m)

| class | GRT map in box | misses | share of misses | absent (no detection within radius) | low (detected, below operating score) | consumed |
|---|---|---|---|---|---|---|
| vru | map empty (<0.05) | 71 | 0.07 | 70 | 1 | 0 |
| vru | map weak (0.05-0.5) | 296 | 0.31 | 254 | 38 | 4 |
| vru | map strong (>=0.5) | 596 | 0.62 | 433 | 154 | 9 |
| vehicle | map empty (<0.05) | 32 | 0.03 | 17 | 15 | 0 |
| vehicle | map weak (0.05-0.5) | 329 | 0.28 | 157 | 166 | 6 |
| vehicle | map strong (>=0.5) | 828 | 0.70 | 302 | 511 | 15 |

### D. Strata, vru, near

**fold**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| central | 671 | 0.51 [0.44, 0.60] (n=671) | n/a |
| fifth | 184 | 0.60 [0.43, 0.79] (n=184) | n/a |
| ptbreeze | 786 | 0.28 [0.21, 0.38] (n=786) | n/a |

**teacher source**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| openbox | 1523 | 0.44 [0.38, 0.50] (n=1523) | n/a |
| voxelnext | 118 | 0.08 [0.03, 0.13] (n=118) | n/a |

**Claude confidence**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| high | 1390 | 0.46 [0.40, 0.54] (n=1390) | n/a |
| low | 45 | 0.09 [0.00, 0.18] (n=45) | n/a |
| medium | 206 | 0.15 [0.10, 0.21] (n=206) | n/a |

**teacher class**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| car | 5 | 0.20 [0.00, 1.00] (n=5) | n/a |
| car+rider | 2 | 0.00 [0.00, 0.00] (n=2) | n/a |
| pedestrian | 1443 | 0.39 [0.33, 0.46] (n=1443) | n/a |
| pedestrian+rider | 191 | 0.60 [0.46, 0.73] (n=191) | n/a |

**visible extent e (m)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| 0.5-1.0 | 433 | 0.25 [0.19, 0.32] (n=433) | n/a |
| 1.0-1.4 | 896 | 0.43 [0.37, 0.51] (n=896) | n/a |
| 1.4-1.8 | 311 | 0.59 [0.49, 0.66] (n=311) | n/a |
| >=1.8 | 1 | 1.00 [1.00, 1.00] (n=1) | n/a |

**motion label (Amendment A)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| moving | 692 | 0.66 [0.57, 0.73] (n=692) | n/a |
| stopped | 330 | 0.10 [0.06, 0.14] (n=330) | n/a |
| unknown | 619 | 0.31 [0.24, 0.37] (n=619) | n/a |

**CFAR points in the box, 5 sweeps**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| 0 | 8 | 0.62 [0.38, 0.88] (n=8) | n/a |
| 1-2 | 7 | 0.43 [0.14, 0.86] (n=7) | n/a |
| 3-7 | 32 | 0.28 [0.12, 0.42] (n=32) | n/a |
| >=8 | 1594 | 0.41 [0.35, 0.48] (n=1594) | n/a |

**ego speed**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| <0.3 m/s | 238 | 0.08 [0.05, 0.14] (n=238) | n/a |
| 0.3-1.2 | 123 | 0.12 [0.05, 0.29] (n=123) | n/a |
| 1.2-2.5 | 910 | 0.52 [0.45, 0.58] (n=910) | n/a |
| >=2.5 | 370 | 0.47 [0.40, 0.55] (n=370) | n/a |

### D. Strata, vehicle, near

**fold**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| central | 2277 | 0.67 [0.64, 0.70] (n=2277) | n/a |
| fifth | 458 | 0.86 [0.82, 0.90] (n=458) | n/a |
| ptbreeze | 2158 | 0.83 [0.80, 0.85] (n=2158) | n/a |

**teacher source**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| openbox | 4762 | 0.77 [0.75, 0.78] (n=4762) | n/a |
| voxelnext | 131 | 0.47 [0.36, 0.56] (n=131) | n/a |

**Claude confidence**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| high | 4889 | 0.76 [0.74, 0.78] (n=4889) | n/a |
| low | 1 | 0.00 [0.00, 0.00] (n=1) | n/a |
| medium | 3 | 0.00 [0.00, 0.00] (n=3) | n/a |

**teacher class**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| bicycle | 2 | 0.00 [0.00, 0.00] (n=2) | n/a |
| car | 4885 | 0.76 [0.74, 0.78] (n=4885) | n/a |
| pedestrian | 3 | 0.00 [0.00, 0.00] (n=3) | n/a |
| truck | 3 | 0.67 [0.00, 1.00] (n=3) | n/a |

**visible extent e (m)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| <0.5 | 91 | 0.51 [0.39, 0.61] (n=91) | n/a |
| 0.5-1.0 | 1881 | 0.69 [0.67, 0.72] (n=1881) | n/a |
| 1.0-1.4 | 2244 | 0.80 [0.78, 0.83] (n=2244) | n/a |
| 1.4-1.8 | 570 | 0.83 [0.79, 0.86] (n=570) | n/a |
| >=1.8 | 107 | 0.73 [0.63, 0.84] (n=107) | n/a |

**motion label (Amendment A)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| moving | 2657 | 0.82 [0.81, 0.85] (n=2657) | n/a |
| stopped | 905 | 0.64 [0.60, 0.69] (n=905) | n/a |
| unknown | 1331 | 0.70 [0.67, 0.73] (n=1331) | n/a |

**CFAR points in the box, 5 sweeps**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| 0 | 32 | 0.66 [0.50, 0.81] (n=32) | n/a |
| 1-2 | 32 | 0.66 [0.48, 0.81] (n=32) | n/a |
| 3-7 | 73 | 0.66 [0.56, 0.76] (n=73) | n/a |
| >=8 | 4756 | 0.76 [0.74, 0.78] (n=4756) | n/a |

**ego speed**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| <0.3 m/s | 323 | 0.65 [0.56, 0.74] (n=323) | n/a |
| 0.3-1.2 | 89 | 0.70 [0.60, 0.81] (n=89) | n/a |
| 1.2-2.5 | 2738 | 0.71 [0.68, 0.73] (n=2738) | n/a |
| >=2.5 | 1743 | 0.86 [0.84, 0.88] (n=1743) | n/a |

### D. Strata, vru, far

**fold**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| central | 488 | 0.26 [0.21, 0.31] (n=488) | n/a |
| fifth | 199 | 0.45 [0.33, 0.57] (n=199) | n/a |
| ptbreeze | 396 | 0.39 [0.31, 0.50] (n=396) | n/a |

**teacher source**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| openbox | 958 | 0.35 [0.30, 0.40] (n=958) | n/a |
| voxelnext | 125 | 0.28 [0.17, 0.42] (n=125) | n/a |

**Claude confidence**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| high | 1076 | 0.34 [0.29, 0.40] (n=1076) | n/a |
| low | 2 | 0.00 [0.00, 0.00] (n=2) | n/a |
| medium | 5 | 0.60 [0.20, 1.00] (n=5) | n/a |

**teacher class**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| pedestrian | 940 | 0.29 [0.24, 0.34] (n=940) | n/a |
| pedestrian+rider | 143 | 0.67 [0.53, 0.76] (n=143) | n/a |

**visible extent e (m)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| 0.5-1.0 | 680 | 0.32 [0.25, 0.38] (n=680) | n/a |
| 1.0-1.4 | 377 | 0.37 [0.31, 0.44] (n=377) | n/a |
| 1.4-1.8 | 26 | 0.46 [0.30, 0.62] (n=26) | n/a |

**motion label (Amendment A)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| moving | 432 | 0.47 [0.41, 0.54] (n=432) | n/a |
| stopped | 86 | 0.02 [0.00, 0.08] (n=86) | n/a |
| unknown | 565 | 0.29 [0.23, 0.36] (n=565) | n/a |

**CFAR points in the box, 5 sweeps**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| 0 | 124 | 0.19 [0.11, 0.26] (n=124) | n/a |
| 1-2 | 57 | 0.32 [0.19, 0.46] (n=57) | n/a |
| 3-7 | 104 | 0.32 [0.23, 0.42] (n=104) | n/a |
| >=8 | 798 | 0.37 [0.32, 0.44] (n=798) | n/a |

**ego speed**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| <0.3 m/s | 34 | 0.03 [0.00, 0.10] (n=34) | n/a |
| 0.3-1.2 | 42 | 0.17 [0.04, 0.48] (n=42) | n/a |
| 1.2-2.5 | 708 | 0.31 [0.25, 0.37] (n=708) | n/a |
| >=2.5 | 299 | 0.48 [0.38, 0.58] (n=299) | n/a |

### D. Strata, vehicle, far

**fold**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| central | 864 | 0.23 [0.20, 0.26] (n=864) | n/a |
| fifth | 396 | 0.50 [0.44, 0.55] (n=396) | n/a |
| ptbreeze | 1123 | 0.46 [0.43, 0.49] (n=1123) | n/a |

**teacher source**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| openbox | 2059 | 0.40 [0.38, 0.43] (n=2059) | n/a |
| voxelnext | 324 | 0.26 [0.21, 0.32] (n=324) | n/a |

**Claude confidence**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| high | 2383 | 0.38 [0.36, 0.41] (n=2383) | n/a |

**teacher class**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| bicycle | 1 | 0.00 [0.00, 0.00] (n=1) | n/a |
| car | 2372 | 0.39 [0.36, 0.41] (n=2372) | n/a |
| truck | 10 | 0.30 [0.00, 0.60] (n=10) | n/a |

**visible extent e (m)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| <0.5 | 790 | 0.33 [0.29, 0.37] (n=790) | n/a |
| 0.5-1.0 | 1285 | 0.42 [0.38, 0.44] (n=1285) | n/a |
| 1.0-1.4 | 222 | 0.41 [0.34, 0.47] (n=222) | n/a |
| 1.4-1.8 | 37 | 0.41 [0.24, 0.56] (n=37) | n/a |
| >=1.8 | 49 | 0.37 [0.24, 0.53] (n=49) | n/a |

**motion label (Amendment A)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| moving | 498 | 0.54 [0.49, 0.59] (n=498) | n/a |
| stopped | 373 | 0.36 [0.30, 0.42] (n=373) | n/a |
| unknown | 1512 | 0.34 [0.31, 0.37] (n=1512) | n/a |

**CFAR points in the box, 5 sweeps**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| 0 | 201 | 0.33 [0.27, 0.39] (n=201) | n/a |
| 1-2 | 133 | 0.38 [0.30, 0.47] (n=133) | n/a |
| 3-7 | 195 | 0.30 [0.23, 0.36] (n=195) | n/a |
| >=8 | 1854 | 0.40 [0.37, 0.43] (n=1854) | n/a |

**ego speed**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| <0.3 m/s | 188 | 0.39 [0.29, 0.50] (n=188) | n/a |
| 0.3-1.2 | 29 | 0.34 [0.17, 0.52] (n=29) | n/a |
| 1.2-2.5 | 1264 | 0.31 [0.29, 0.35] (n=1264) | n/a |
| >=2.5 | 902 | 0.48 [0.45, 0.52] (n=902) | n/a |

### E. False positives at the operating point (all ranges)

| head | class | origin of the false positive (at the operating point) | count | share | median GRT map near it | median score |
|---|---|---|---|---|---|---|
| R-tok | vru | no teacher candidate within 2.5 m | 726 | 0.72 | 0.19 | 0.07 |
| R-tok | vru | labelled object, other class | 105 | 0.10 | 0.36 | 0.08 |
| R-tok | vru | labelled object, same class (offset) | 66 | 0.07 | 0.38 | 0.09 |
| R-tok | vru | candidate, unresolved (openbox) | 43 | 0.04 | 0.36 | 0.08 |
| R-tok | vru | candidate, unresolved (voxelnext) | 42 | 0.04 | 0.13 | 0.09 |
| R-tok | vru | candidate labelled other | 16 | 0.02 | 0.53 | 0.07 |
| R-tok | vru | duplicate of a TP | 6 | 0.01 | 0.84 | 0.10 |
| R-tok | vru | candidate labelled reflection | 3 | 0.00 | 0.63 | 0.05 |
| R-tok | vru | candidate labelled depiction | 2 | 0.00 | 0.93 | 0.13 |
| R-tok | vru | candidate labelled unclear | 2 | 0.00 | 0.08 | 0.05 |
| R-tok | vehicle | no teacher candidate within 2.5 m | 841 | 0.83 | 0.10 | 0.16 |
| R-tok | vehicle | duplicate of a TP | 61 | 0.06 | 0.24 | 0.13 |
| R-tok | vehicle | labelled object, other class | 44 | 0.04 | 0.25 | 0.13 |
| R-tok | vehicle | candidate, unresolved (voxelnext) | 34 | 0.03 | 0.10 | 0.15 |
| R-tok | vehicle | labelled object, same class (offset) | 15 | 0.01 | 0.04 | 0.18 |
| R-tok | vehicle | candidate, unresolved (openbox) | 8 | 0.01 | 0.24 | 0.21 |
| R-tok | vehicle | candidate labelled other | 4 | 0.00 | 0.42 | 0.10 |
| R-tok | vehicle | candidate labelled depiction | 3 | 0.00 | 0.22 | 0.27 |
| R-tok | vehicle | candidate labelled unclear | 1 | 0.00 | 0.00 | 0.09 |
