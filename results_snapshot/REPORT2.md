# Sweep 2: action-boundary anchoring vs anchoring rate (VLM features, EPIC streams)

## 1. Methods vs source (mean difference over 18 settings, positive count)

| method                     | d clip vs source   | d seg vs source   |
|:---------------------------|:-------------------|:------------------|
| PL, no anchor              | -17.78 (1/18)      | -6.52 (6/18)      |
| PL + anchor@oracle a0.5    | -2.01 (7/18)       | -0.84 (7/18)      |
| PL + anchor@random a0.5    | -2.69 (5/18)       | -1.82 (4/18)      |
| PL + anchor@fixed a0.5     | -6.89 (3/18)       | -2.48 (7/18)      |
| PL + anchor@pred a0.5      | -4.33 (3/18)       | -2.45 (3/18)      |
| PL + reset@oracle (a0)     | +1.65 (16/18)      | +0.22 (10/18)     |
| ENT + anchor@oracle a0.5   | -5.29 (3/18)       | -2.44 (5/18)      |
| ENT + anchor@pred a0.5     | -8.02 (2/18)       | -2.73 (6/18)      |
| cache only                 | +3.46 (17/18)      | +0.89 (14/18)     |
| cache + PL                 | -18.15 (1/18)      | -6.94 (6/18)      |
| cache + PL + anchor@oracle | -2.40 (9/18)       | -0.95 (8/18)      |
| cache + PL + anchor@random | -5.71 (5/18)       | -2.21 (6/18)      |
| cache + PL + anchor@pred   | -6.27 (5/18)       | -2.46 (6/18)      |

## 2. Is it the BOUNDARIES or the RATE?

| contrast                   | d clip        | d seg         |
|:---------------------------|:--------------|:--------------|
| pl a0: oracle vs random    | +0.90 (14/18) | +0.60 (15/18) |
| pl a0: oracle vs fixed     | +0.56 (12/18) | +0.05 (11/18) |
| pl a0: pred vs random      | -1.50 (4/18)  | -0.50 (5/18)  |
| pl a0: oracle vs pred      | +2.40 (14/18) | +1.11 (14/18) |
| pl a0.5: oracle vs random  | +0.68 (10/18) | +0.98 (12/18) |
| pl a0.5: oracle vs fixed   | +4.87 (13/18) | +1.64 (12/18) |
| pl a0.5: pred vs random    | -1.64 (8/18)  | -0.63 (8/18)  |
| pl a0.5: oracle vs pred    | +2.32 (11/18) | +1.61 (12/18) |
| ent a0: oracle vs random   | +1.73 (17/18) | +1.34 (16/18) |
| ent a0: oracle vs fixed    | +1.24 (15/18) | +0.93 (13/18) |
| ent a0: pred vs random     | -0.97 (7/18)  | +0.08 (8/18)  |
| ent a0: oracle vs pred     | +2.70 (15/18) | +1.25 (17/18) |
| ent a0.5: oracle vs random | -0.00 (8/18)  | -0.08 (8/18)  |
| ent a0.5: oracle vs fixed  | +5.81 (15/18) | +1.71 (10/18) |
| ent a0.5: pred vs random   | -2.73 (6/18)  | -0.37 (10/18) |
| ent a0.5: oracle vs pred   | +2.73 (14/18) | +0.29 (8/18)  |

## 3. Anchor strength (mean clip / seg accuracy, oracle and predicted boundaries)

| loss   | boundaries   |   alpha |   clip |   seg |
|:-------|:-------------|--------:|-------:|------:|
| pl     | oracle       |    0    |  39.47 | 31.89 |
| pl     | oracle       |    0.25 |  38.97 | 31.39 |
| pl     | oracle       |    0.5  |  35.81 | 30.83 |
| pl     | oracle       |    0.75 |  29.22 | 28.5  |
| pl     | pred         |    0    |  37.07 | 30.78 |
| pl     | pred         |    0.25 |  36.1  | 30.82 |
| pl     | pred         |    0.5  |  33.49 | 29.22 |
| pl     | pred         |    0.75 |  29.41 | 28.12 |
| ent    | oracle       |    0    |  40.34 | 32.41 |
| ent    | oracle       |    0.25 |  38.8  | 31.44 |
| ent    | oracle       |    0.5  |  32.53 | 29.24 |
| ent    | oracle       |    0.75 |  24.06 | 27.2  |
| ent    | pred         |    0    |  37.64 | 31.16 |
| ent    | pred         |    0.25 |  35.15 | 30.26 |
| ent    | pred         |    0.5  |  29.8  | 28.94 |
| ent    | pred         |    0.75 |  25.12 | 27.31 |

## 4. Combination with the training-free cache

| contrast                                 | d clip        | d seg        |
|:-----------------------------------------|:--------------|:-------------|
| cache + PL vs cache                      | -21.61 (1/18) | -7.83 (5/18) |
| cache + PL + anchor@oracle vs cache      | -5.87 (8/18)  | -1.84 (7/18) |
| cache + PL + anchor@pred vs cache        | -9.74 (5/18)  | -3.35 (5/18) |
| cache + PL + anchor@random vs cache      | -9.17 (3/18)  | -3.10 (4/18) |
| cache + PL: anchor@pred vs anchor@random | -0.57 (6/18)  | -0.25 (9/18) |

## 5. Predicted boundary quality (precision / recall vs ground-truth action boundaries, %)

|                     |   b_prec |   b_rec |
|:--------------------|---------:|--------:|
| ('clip_b16', 'D2')  |     55.5 |    50.2 |
| ('clip_b16', 'D3')  |     56.6 |    48.4 |
| ('clip_b16', 'rec') |     54.3 |    54.2 |
| ('clip_l14', 'D2')  |     56.5 |    47.3 |
| ('clip_l14', 'D3')  |     57.7 |    49.4 |
| ('clip_l14', 'rec') |     54.8 |    54.1 |
| ('xclip', 'D2')     |     53.9 |    45.8 |
| ('xclip', 'D3')     |     55.9 |    46.6 |
| ('xclip', 'rec')    |     52.2 |    49.7 |

## 6. Pre-registered decision rules

| rule                                                                                               | result   |
|:---------------------------------------------------------------------------------------------------|:---------|
| R1 boundaries matter: oracle beats random (same rate) by >=1.0 clip, >=2/3 settings, seg not worse | FAIL     |
| R2 works without labels: predicted boundaries recover >=50% of oracle-vs-random gain               | FAIL     |
| R3 useful: cache + PL + anchor@pred beats cache by >=0.5 clip, >=2/3 settings, seg not worse       | FAIL     |

## 7. Same rules at alpha = 0 (full reset at each boundary; not in the original rule code, reported separately)

| rule                                              | result   |
|:--------------------------------------------------|:---------|
| R1 at alpha=0: oracle reset beats random reset    | PASS     |
| R2 at alpha=0: predicted boundaries recover >=50% | FAIL     |
