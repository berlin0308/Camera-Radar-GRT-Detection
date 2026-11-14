### A. Range

| class | range m | n GT | R-tok AP | R-tok recall@op [CI] | R-tok found | R-map AP | R-map recall@op [CI] | R-map found |
|---|---|---|---|---|---|---|---|---|
| vru | 0-2.5 | 160 | 0.57 | 0.49 [0.40, 0.60] | 0.67 | 0.54 | 0.24 [0.15, 0.31] | 0.81 |
| vru | 2.5-5 | 405 | 0.46 | 0.47 [0.40, 0.56] | 0.60 | 0.26 | 0.28 [0.23, 0.34] | 0.68 |
| vru | 5-7.5 | 530 | 0.35 | 0.37 [0.30, 0.46] | 0.49 | 0.14 | 0.18 [0.13, 0.22] | 0.61 |
| vru | 7.5-10 | 546 | 0.38 | 0.39 [0.31, 0.47] | 0.51 | 0.10 | 0.15 [0.11, 0.20] | 0.58 |
| vru | 10-15 | 712 | 0.36 | 0.41 [0.35, 0.48] | 0.56 | 0.08 | 0.12 [0.09, 0.16] | 0.62 |
| vru | 15-22.4 | 371 | 0.10 | 0.21 [0.16, 0.26] | 0.33 | 0.01 | 0.01 [0.00, 0.02] | 0.37 |
| vehicle | 0-2.5 | 622 | 0.93 | 0.78 [0.73, 0.82] | 0.93 | 0.98 | 0.52 [0.47, 0.58] | 0.98 |
| vehicle | 2.5-5 | 1738 | 0.94 | 0.86 [0.83, 0.88] | 0.95 | 0.92 | 0.60 [0.57, 0.64] | 0.96 |
| vehicle | 5-7.5 | 1176 | 0.81 | 0.70 [0.67, 0.74] | 0.87 | 0.66 | 0.45 [0.42, 0.49] | 0.95 |
| vehicle | 7.5-10 | 1357 | 0.79 | 0.67 [0.63, 0.70] | 0.85 | 0.58 | 0.44 [0.41, 0.47] | 0.94 |
| vehicle | 10-15 | 1827 | 0.51 | 0.45 [0.42, 0.48] | 0.77 | 0.30 | 0.20 [0.18, 0.23] | 0.89 |
| vehicle | 15-22.4 | 556 | 0.10 | 0.16 [0.13, 0.19] | 0.45 | 0.07 | 0.04 [0.02, 0.06] | 0.78 |

### B. GRT map response in the box (head-independent), 0-10 m

| class | GRT map max in box | n GT (0-10 m) | R-tok recall@op | R-map recall@op | R-logits recall@op |
|---|---|---|---|---|---|
| vru | 0-0.05 | 72 | 0.01 [0.00, 0.06] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| vru | 0.05-0.3 | 186 | 0.06 [0.02, 0.11] | 0.03 [0.01, 0.06] | 0.01 [0.00, 0.02] |
| vru | 0.3-0.7 | 358 | 0.24 [0.18, 0.30] | 0.06 [0.04, 0.09] | 0.04 [0.02, 0.07] |
| vru | 0.7-1 | 1025 | 0.57 [0.50, 0.63] | 0.29 [0.25, 0.34] | 0.20 [0.16, 0.23] |
| vehicle | 0-0.05 | 73 | 0.56 [0.43, 0.69] | 0.07 [0.02, 0.13] | 0.19 [0.10, 0.30] |
| vehicle | 0.05-0.3 | 466 | 0.62 [0.57, 0.68] | 0.34 [0.30, 0.38] | 0.41 [0.36, 0.47] |
| vehicle | 0.3-0.7 | 1030 | 0.68 [0.64, 0.71] | 0.48 [0.45, 0.51] | 0.47 [0.44, 0.50] |
| vehicle | 0.7-1 | 3324 | 0.80 [0.78, 0.83] | 0.55 [0.53, 0.58] | 0.55 [0.52, 0.57] |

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
| central | 671 | 0.51 [0.43, 0.59] (n=671) | 0.24 [0.19, 0.29] (n=671) |
| fifth | 184 | 0.60 [0.45, 0.76] (n=184) | 0.36 [0.26, 0.48] (n=184) |
| ptbreeze | 786 | 0.28 [0.22, 0.37] (n=786) | 0.13 [0.10, 0.16] (n=786) |

**teacher source**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| openbox | 1523 | 0.44 [0.38, 0.51] (n=1523) | 0.21 [0.18, 0.25] (n=1523) |
| voxelnext | 118 | 0.08 [0.03, 0.13] (n=118) | 0.06 [0.02, 0.11] (n=118) |

**Claude confidence**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| high | 1390 | 0.46 [0.40, 0.54] (n=1390) | 0.23 [0.19, 0.26] (n=1390) |
| low | 45 | 0.09 [0.02, 0.19] (n=45) | 0.07 [0.02, 0.14] (n=45) |
| medium | 206 | 0.15 [0.10, 0.21] (n=206) | 0.05 [0.02, 0.08] (n=206) |

**teacher class**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| car | 5 | 0.20 [0.00, 0.51] (n=5) | 0.00 [0.00, 0.00] (n=5) |
| car+rider | 2 | 0.00 [0.00, 0.00] (n=2) | 0.00 [0.00, 0.00] (n=2) |
| pedestrian | 1443 | 0.39 [0.33, 0.45] (n=1443) | 0.21 [0.17, 0.24] (n=1443) |
| pedestrian+rider | 191 | 0.60 [0.46, 0.73] (n=191) | 0.16 [0.10, 0.21] (n=191) |

**visible extent e (m)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| 0.5-1.0 | 433 | 0.25 [0.18, 0.32] (n=433) | 0.07 [0.04, 0.10] (n=433) |
| 1.0-1.4 | 896 | 0.43 [0.36, 0.50] (n=896) | 0.22 [0.18, 0.27] (n=896) |
| 1.4-1.8 | 311 | 0.59 [0.49, 0.68] (n=311) | 0.33 [0.27, 0.40] (n=311) |
| >=1.8 | 1 | 1.00 [1.00, 1.00] (n=1) | 0.00 [0.00, 0.00] (n=1) |

**motion label (Amendment A)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| moving | 692 | 0.66 [0.58, 0.74] (n=692) | 0.36 [0.30, 0.42] (n=692) |
| stopped | 330 | 0.10 [0.06, 0.15] (n=330) | 0.07 [0.04, 0.11] (n=330) |
| unknown | 619 | 0.31 [0.25, 0.37] (n=619) | 0.08 [0.06, 0.11] (n=619) |

**CFAR points in the box, 5 sweeps**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| 0 | 8 | 0.62 [0.25, 0.88] (n=8) | 0.00 [0.00, 0.00] (n=8) |
| 1-2 | 7 | 0.43 [0.14, 0.72] (n=7) | 0.00 [0.00, 0.00] (n=7) |
| 3-7 | 32 | 0.28 [0.13, 0.42] (n=32) | 0.09 [0.00, 0.19] (n=32) |
| >=8 | 1594 | 0.41 [0.35, 0.48] (n=1594) | 0.20 [0.17, 0.23] (n=1594) |

**ego speed**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| <0.3 m/s | 238 | 0.08 [0.05, 0.14] (n=238) | 0.12 [0.07, 0.18] (n=238) |
| 0.3-1.2 | 123 | 0.12 [0.04, 0.26] (n=123) | 0.10 [0.04, 0.17] (n=123) |
| 1.2-2.5 | 910 | 0.52 [0.45, 0.58] (n=910) | 0.25 [0.20, 0.31] (n=910) |
| >=2.5 | 370 | 0.47 [0.39, 0.56] (n=370) | 0.16 [0.12, 0.20] (n=370) |

### D. Strata, vehicle, near

**fold**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| central | 2277 | 0.67 [0.64, 0.70] (n=2277) | 0.44 [0.42, 0.47] (n=2277) |
| fifth | 458 | 0.86 [0.82, 0.90] (n=458) | 0.55 [0.48, 0.61] (n=458) |
| ptbreeze | 2158 | 0.83 [0.80, 0.85] (n=2158) | 0.57 [0.54, 0.60] (n=2158) |

**teacher source**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| openbox | 4762 | 0.77 [0.75, 0.78] (n=4762) | 0.51 [0.49, 0.53] (n=4762) |
| voxelnext | 131 | 0.47 [0.36, 0.57] (n=131) | 0.40 [0.31, 0.47] (n=131) |

**Claude confidence**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| high | 4889 | 0.76 [0.74, 0.78] (n=4889) | 0.51 [0.49, 0.53] (n=4889) |
| low | 1 | 0.00 [0.00, 0.00] (n=1) | 0.00 [0.00, 0.00] (n=1) |
| medium | 3 | 0.00 [0.00, 0.00] (n=3) | 0.00 [0.00, 0.00] (n=3) |

**teacher class**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| bicycle | 2 | 0.00 [0.00, 0.00] (n=2) | 0.00 [0.00, 0.00] (n=2) |
| car | 4885 | 0.76 [0.74, 0.77] (n=4885) | 0.51 [0.49, 0.53] (n=4885) |
| pedestrian | 3 | 0.00 [0.00, 0.00] (n=3) | 0.00 [0.00, 0.00] (n=3) |
| truck | 3 | 0.67 [0.00, 1.00] (n=3) | 0.67 [0.00, 1.00] (n=3) |

**visible extent e (m)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| <0.5 | 91 | 0.51 [0.41, 0.61] (n=91) | 0.33 [0.24, 0.43] (n=91) |
| 0.5-1.0 | 1881 | 0.69 [0.67, 0.72] (n=1881) | 0.46 [0.43, 0.49] (n=1881) |
| 1.0-1.4 | 2244 | 0.80 [0.78, 0.83] (n=2244) | 0.56 [0.53, 0.59] (n=2244) |
| 1.4-1.8 | 570 | 0.83 [0.79, 0.86] (n=570) | 0.54 [0.48, 0.60] (n=570) |
| >=1.8 | 107 | 0.73 [0.63, 0.85] (n=107) | 0.37 [0.29, 0.46] (n=107) |

**motion label (Amendment A)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| moving | 2657 | 0.82 [0.80, 0.84] (n=2657) | 0.58 [0.55, 0.60] (n=2657) |
| stopped | 905 | 0.64 [0.59, 0.68] (n=905) | 0.37 [0.34, 0.41] (n=905) |
| unknown | 1331 | 0.70 [0.67, 0.73] (n=1331) | 0.47 [0.44, 0.49] (n=1331) |

**CFAR points in the box, 5 sweeps**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| 0 | 32 | 0.66 [0.48, 0.83] (n=32) | 0.34 [0.16, 0.52] (n=32) |
| 1-2 | 32 | 0.66 [0.51, 0.81] (n=32) | 0.31 [0.16, 0.48] (n=32) |
| 3-7 | 73 | 0.66 [0.57, 0.76] (n=73) | 0.40 [0.28, 0.51] (n=73) |
| >=8 | 4756 | 0.76 [0.74, 0.78] (n=4756) | 0.51 [0.49, 0.53] (n=4756) |

**ego speed**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| <0.3 m/s | 323 | 0.65 [0.56, 0.74] (n=323) | 0.30 [0.23, 0.37] (n=323) |
| 0.3-1.2 | 89 | 0.70 [0.61, 0.80] (n=89) | 0.40 [0.29, 0.53] (n=89) |
| 1.2-2.5 | 2738 | 0.71 [0.68, 0.73] (n=2738) | 0.46 [0.44, 0.49] (n=2738) |
| >=2.5 | 1743 | 0.86 [0.84, 0.88] (n=1743) | 0.63 [0.60, 0.66] (n=1743) |

### D. Strata, vru, far

**fold**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| central | 488 | 0.26 [0.22, 0.31] (n=488) | 0.06 [0.04, 0.09] (n=488) |
| fifth | 199 | 0.45 [0.33, 0.56] (n=199) | 0.09 [0.03, 0.15] (n=199) |
| ptbreeze | 396 | 0.39 [0.30, 0.50] (n=396) | 0.11 [0.06, 0.17] (n=396) |

**teacher source**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| openbox | 958 | 0.35 [0.30, 0.40] (n=958) | 0.08 [0.06, 0.11] (n=958) |
| voxelnext | 125 | 0.28 [0.17, 0.41] (n=125) | 0.09 [0.02, 0.16] (n=125) |

**Claude confidence**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| high | 1076 | 0.34 [0.29, 0.40] (n=1076) | 0.08 [0.06, 0.11] (n=1076) |
| low | 2 | 0.00 [0.00, 0.00] (n=2) | 0.00 [0.00, 0.00] (n=2) |
| medium | 5 | 0.60 [0.20, 1.00] (n=5) | 0.40 [0.00, 0.80] (n=5) |

**teacher class**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| pedestrian | 940 | 0.29 [0.25, 0.34] (n=940) | 0.06 [0.04, 0.08] (n=940) |
| pedestrian+rider | 143 | 0.67 [0.53, 0.76] (n=143) | 0.23 [0.13, 0.33] (n=143) |

**visible extent e (m)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| 0.5-1.0 | 680 | 0.32 [0.26, 0.39] (n=680) | 0.06 [0.04, 0.10] (n=680) |
| 1.0-1.4 | 377 | 0.37 [0.31, 0.44] (n=377) | 0.12 [0.08, 0.16] (n=377) |
| 1.4-1.8 | 26 | 0.46 [0.27, 0.65] (n=26) | 0.15 [0.04, 0.30] (n=26) |

**motion label (Amendment A)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| moving | 432 | 0.47 [0.40, 0.53] (n=432) | 0.11 [0.08, 0.14] (n=432) |
| stopped | 86 | 0.02 [0.00, 0.07] (n=86) | 0.02 [0.00, 0.06] (n=86) |
| unknown | 565 | 0.29 [0.23, 0.36] (n=565) | 0.08 [0.05, 0.11] (n=565) |

**CFAR points in the box, 5 sweeps**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| 0 | 124 | 0.19 [0.11, 0.26] (n=124) | 0.03 [0.01, 0.07] (n=124) |
| 1-2 | 57 | 0.32 [0.19, 0.45] (n=57) | 0.05 [0.00, 0.12] (n=57) |
| 3-7 | 104 | 0.32 [0.22, 0.42] (n=104) | 0.04 [0.01, 0.08] (n=104) |
| >=8 | 798 | 0.37 [0.31, 0.44] (n=798) | 0.10 [0.07, 0.14] (n=798) |

**ego speed**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| <0.3 m/s | 34 | 0.03 [0.00, 0.09] (n=34) | 0.03 [0.00, 0.12] (n=34) |
| 0.3-1.2 | 42 | 0.17 [0.05, 0.45] (n=42) | 0.05 [0.00, 0.14] (n=42) |
| 1.2-2.5 | 708 | 0.31 [0.26, 0.37] (n=708) | 0.07 [0.05, 0.10] (n=708) |
| >=2.5 | 299 | 0.48 [0.38, 0.58] (n=299) | 0.13 [0.07, 0.20] (n=299) |

### D. Strata, vehicle, far

**fold**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| central | 864 | 0.23 [0.20, 0.26] (n=864) | 0.08 [0.06, 0.10] (n=864) |
| fifth | 396 | 0.50 [0.44, 0.56] (n=396) | 0.15 [0.11, 0.20] (n=396) |
| ptbreeze | 1123 | 0.46 [0.43, 0.50] (n=1123) | 0.24 [0.21, 0.26] (n=1123) |

**teacher source**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| openbox | 2059 | 0.40 [0.38, 0.43] (n=2059) | 0.17 [0.15, 0.19] (n=2059) |
| voxelnext | 324 | 0.26 [0.21, 0.31] (n=324) | 0.15 [0.12, 0.19] (n=324) |

**Claude confidence**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| high | 2383 | 0.38 [0.36, 0.41] (n=2383) | 0.17 [0.15, 0.18] (n=2383) |

**teacher class**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| bicycle | 1 | 0.00 [0.00, 0.00] (n=1) | 0.00 [0.00, 0.00] (n=1) |
| car | 2372 | 0.39 [0.37, 0.41] (n=2372) | 0.17 [0.15, 0.18] (n=2372) |
| truck | 10 | 0.30 [0.00, 0.60] (n=10) | 0.20 [0.00, 0.50] (n=10) |

**visible extent e (m)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| <0.5 | 790 | 0.33 [0.29, 0.37] (n=790) | 0.13 [0.10, 0.15] (n=790) |
| 0.5-1.0 | 1285 | 0.42 [0.38, 0.45] (n=1285) | 0.19 [0.16, 0.21] (n=1285) |
| 1.0-1.4 | 222 | 0.41 [0.34, 0.48] (n=222) | 0.20 [0.15, 0.25] (n=222) |
| 1.4-1.8 | 37 | 0.41 [0.22, 0.57] (n=37) | 0.14 [0.05, 0.26] (n=37) |
| >=1.8 | 49 | 0.37 [0.24, 0.54] (n=49) | 0.10 [0.02, 0.22] (n=49) |

**motion label (Amendment A)**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| moving | 498 | 0.54 [0.49, 0.60] (n=498) | 0.23 [0.18, 0.27] (n=498) |
| stopped | 373 | 0.36 [0.31, 0.42] (n=373) | 0.16 [0.13, 0.20] (n=373) |
| unknown | 1512 | 0.34 [0.31, 0.37] (n=1512) | 0.15 [0.13, 0.17] (n=1512) |

**CFAR points in the box, 5 sweeps**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| 0 | 201 | 0.33 [0.26, 0.40] (n=201) | 0.11 [0.07, 0.16] (n=201) |
| 1-2 | 133 | 0.38 [0.29, 0.45] (n=133) | 0.17 [0.11, 0.24] (n=133) |
| 3-7 | 195 | 0.30 [0.24, 0.36] (n=195) | 0.13 [0.09, 0.17] (n=195) |
| >=8 | 1854 | 0.40 [0.37, 0.43] (n=1854) | 0.17 [0.15, 0.19] (n=1854) |

**ego speed**

| value | n GT | R-tok recall@op [CI] | R-map recall@op [CI] |
|---|---|---|---|
| <0.3 m/s | 188 | 0.39 [0.28, 0.48] (n=188) | 0.14 [0.09, 0.20] (n=188) |
| 0.3-1.2 | 29 | 0.34 [0.19, 0.55] (n=29) | 0.24 [0.10, 0.38] (n=29) |
| 1.2-2.5 | 1264 | 0.31 [0.28, 0.35] (n=1264) | 0.11 [0.09, 0.13] (n=1264) |
| >=2.5 | 902 | 0.48 [0.45, 0.52] (n=902) | 0.25 [0.22, 0.27] (n=902) |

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
| R-map | vru | no teacher candidate within 2.5 m | 777 | 0.77 | 0.38 | 0.43 |
| R-map | vru | labelled object, other class | 108 | 0.11 | 0.62 | 0.45 |
| R-map | vru | candidate, unresolved (openbox) | 56 | 0.06 | 0.55 | 0.42 |
| R-map | vru | labelled object, same class (offset) | 39 | 0.04 | 0.36 | 0.45 |
| R-map | vru | candidate, unresolved (voxelnext) | 12 | 0.01 | 0.28 | 0.40 |
| R-map | vru | candidate labelled other | 12 | 0.01 | 0.70 | 0.44 |
| R-map | vru | candidate labelled unclear | 3 | 0.00 | 0.58 | 0.46 |
| R-map | vru | candidate labelled depiction | 2 | 0.00 | 0.81 | 0.37 |
| R-map | vru | candidate labelled reflection | 1 | 0.00 | 0.93 | 0.40 |
| R-map | vru | duplicate of a TP | 1 | 0.00 | 0.65 | 0.34 |
| R-map | vehicle | no teacher candidate within 2.5 m | 881 | 0.87 | 0.29 | 0.45 |
| R-map | vehicle | labelled object, other class | 52 | 0.05 | 0.43 | 0.43 |
| R-map | vehicle | duplicate of a TP | 28 | 0.03 | 0.45 | 0.41 |
| R-map | vehicle | candidate, unresolved (openbox) | 15 | 0.01 | 0.58 | 0.43 |
| R-map | vehicle | candidate, unresolved (voxelnext) | 14 | 0.01 | 0.08 | 0.47 |
| R-map | vehicle | labelled object, same class (offset) | 10 | 0.01 | 0.55 | 0.43 |
| R-map | vehicle | candidate labelled other | 5 | 0.00 | 0.44 | 0.56 |
| R-map | vehicle | candidate labelled reflection | 2 | 0.00 | 0.51 | 0.46 |
| R-map | vehicle | candidate labelled in_vehicle | 2 | 0.00 | 0.44 | 0.50 |
| R-map | vehicle | candidate labelled depiction | 1 | 0.00 | 0.69 | 0.55 |
| R-map | vehicle | candidate labelled unclear | 1 | 0.00 | 0.60 | 0.78 |
