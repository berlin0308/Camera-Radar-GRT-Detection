# Motion audit: Yihao vs the Opus / Fable consensus

Rater(s): yihao-zhao. Answered 200 of 200 items (0 left).

Gold gate: 10/10, PASS

Agreement with Yihao, Wilson 95% in brackets; BAR = agreement >= 0.85 and lower bound >= 0.75 (v5 6.1).
The sample oversamples the disagreements: a row over all items is a rate over the sample, the weighted line below re-weights it to the pass.

| items | consensus | Opus | Fable |
|---|---|---|---|
| all | 60/200 = 0.300 [0.241, 0.367] | 97/200 = 0.485 [0.417, 0.554] | 91/200 = 0.455 [0.387, 0.524] |
| vru | 31/92 = 0.337 [0.249, 0.438] | 43/92 = 0.467 [0.369, 0.569] | 43/92 = 0.467 [0.369, 0.569] |
| vehicle | 29/108 = 0.269 [0.194, 0.359] | 54/108 = 0.500 [0.407, 0.593] | 48/108 = 0.444 [0.354, 0.538] |
| agreed | 58/100 = 0.580 [0.482, 0.672] | 58/100 = 0.580 [0.482, 0.672] | 58/100 = 0.580 [0.482, 0.672] |
| disagreed | 2/100 = 0.020 [0.006, 0.070] | 39/100 = 0.390 [0.300, 0.488] | 33/100 = 0.330 [0.246, 0.427] |

Weighted to the pass (point estimate): consensus 0.270, opus 0.300, fable 0.468

Where Opus and Fable disagree (100 audited): only Opus right 39, only Fable right 33, neither 28.

Per stratum:

| stratum | consensus | Opus | Fable |
|---|---|---|---|
| vehicle/agree/ignore | 6/13 = 0.462 [0.232, 0.709] | 6/13 = 0.462 [0.232, 0.709] | 6/13 = 0.462 [0.232, 0.709] |
| vehicle/agree/moving | 11/12 = 0.917 [0.646, 0.985] | 11/12 = 0.917 [0.646, 0.985] | 11/12 = 0.917 [0.646, 0.985] |
| vehicle/agree/stopped | 12/13 = 0.923 [0.667, 0.986] | 12/13 = 0.923 [0.667, 0.986] | 12/13 = 0.923 [0.667, 0.986] |
| vehicle/agree/unsure | 0/13 = 0.000 [0.000, 0.228] | 0/13 = 0.000 [0.000, 0.228] | 0/13 = 0.000 [0.000, 0.228] |
| vehicle/disagree/ignore-moving | 0/2 = 0.000 [0.000, 0.658] | 0/2 = 0.000 [0.000, 0.658] | 2/2 = 1.000 [0.342, 1.000] |
| vehicle/disagree/ignore-stopped | 0/6 = 0.000 [0.000, 0.390] | 0/6 = 0.000 [0.000, 0.390] | 6/6 = 1.000 [0.610, 1.000] |
| vehicle/disagree/ignore-unsure | 0/6 = 0.000 [0.000, 0.390] | 2/6 = 0.333 [0.097, 0.700] | 0/6 = 0.000 [0.000, 0.390] |
| vehicle/disagree/moving-ignore | 0/6 = 0.000 [0.000, 0.390] | 6/6 = 1.000 [0.610, 1.000] | 0/6 = 0.000 [0.000, 0.390] |
| vehicle/disagree/moving-stopped | 0/1 = 0.000 [0.000, 0.793] | 1/1 = 1.000 [0.207, 1.000] | 0/1 = 0.000 [0.000, 0.793] |
| vehicle/disagree/moving-unsure | 0/6 = 0.000 [0.000, 0.390] | 6/6 = 1.000 [0.610, 1.000] | 0/6 = 0.000 [0.000, 0.390] |
| vehicle/disagree/stopped-ignore | 0/5 = 0.000 [0.000, 0.434] | 5/5 = 1.000 [0.566, 1.000] | 0/5 = 0.000 [0.000, 0.434] |
| vehicle/disagree/stopped-moving | 0/1 = 0.000 [0.000, 0.793] | 0/1 = 0.000 [0.000, 0.793] | 1/1 = 1.000 [0.207, 1.000] |
| vehicle/disagree/stopped-unsure | 0/6 = 0.000 [0.000, 0.390] | 5/6 = 0.833 [0.436, 0.970] | 0/6 = 0.000 [0.000, 0.390] |
| vehicle/disagree/unsure-ignore | 0/6 = 0.000 [0.000, 0.390] | 0/6 = 0.000 [0.000, 0.390] | 0/6 = 0.000 [0.000, 0.390] |
| vehicle/disagree/unsure-moving | 0/6 = 0.000 [0.000, 0.390] | 0/6 = 0.000 [0.000, 0.390] | 5/6 = 0.833 [0.436, 0.970] |
| vehicle/disagree/unsure-stopped | 0/6 = 0.000 [0.000, 0.390] | 0/6 = 0.000 [0.000, 0.390] | 5/6 = 0.833 [0.436, 0.970] |
| vru/agree/ignore | 10/13 = 0.769 [0.497, 0.918] | 10/13 = 0.769 [0.497, 0.918] | 10/13 = 0.769 [0.497, 0.918] |
| vru/agree/moving | 6/12 = 0.500 [0.254, 0.746] | 6/12 = 0.500 [0.254, 0.746] | 6/12 = 0.500 [0.254, 0.746] |
| vru/agree/stopped | 12/12 = 1.000 [0.758, 1.000] BAR | 12/12 = 1.000 [0.758, 1.000] BAR | 12/12 = 1.000 [0.758, 1.000] BAR |
| vru/agree/unsure | 1/12 = 0.083 [0.015, 0.354] | 1/12 = 0.083 [0.015, 0.354] | 1/12 = 0.083 [0.015, 0.354] |
| vru/disagree/ignore-stopped | 0/6 = 0.000 [0.000, 0.390] | 2/6 = 0.333 [0.097, 0.700] | 4/6 = 0.667 [0.300, 0.903] |
| vru/disagree/ignore-unsure | 0/6 = 0.000 [0.000, 0.390] | 2/6 = 0.333 [0.097, 0.700] | 0/6 = 0.000 [0.000, 0.390] |
| vru/disagree/moving-ignore | 1/1 = 1.000 [0.207, 1.000] | 0/1 = 0.000 [0.000, 0.793] | 0/1 = 0.000 [0.000, 0.793] |
| vru/disagree/moving-unsure | 0/6 = 0.000 [0.000, 0.390] | 3/6 = 0.500 [0.188, 0.812] | 0/6 = 0.000 [0.000, 0.390] |
| vru/disagree/stopped-unsure | 0/6 = 0.000 [0.000, 0.390] | 6/6 = 1.000 [0.610, 1.000] | 0/6 = 0.000 [0.000, 0.390] |
| vru/disagree/unsure-ignore | 0/6 = 0.000 [0.000, 0.390] | 0/6 = 0.000 [0.000, 0.390] | 2/6 = 0.333 [0.097, 0.700] |
| vru/disagree/unsure-moving | 1/6 = 0.167 [0.030, 0.564] | 1/6 = 0.167 [0.030, 0.564] | 3/6 = 0.500 [0.188, 0.812] |
| vru/disagree/unsure-stopped | 0/6 = 0.000 [0.000, 0.390] | 0/6 = 0.000 [0.000, 0.390] | 5/6 = 0.833 [0.436, 0.970] |

Confusion (rows consensus, columns Yihao):

| consensus \ Yihao | moving | stopped | unsure | ignore |
|---|---|---|---|---|
| moving | 17 | 4 | 3 | 0 |
| stopped | 1 | 24 | 0 | 0 |
| unsure | 41 | 70 | 3 | 11 |
| ignore | 2 | 7 | 1 | 16 |
