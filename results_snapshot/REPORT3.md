# Sweep 3: online action-boundary detectors for drift control

## 1. Anchoring with each boundary type vs source

| method               | d clip vs source   | d seg vs source   |
|:---------------------|:-------------------|:------------------|
| pl a0 oracle         | +1.65 (16/18)      | +0.22 (10/18)     |
| pl a0 random         | +0.75 (13/18)      | -0.39 (7/18)      |
| pl a0 pred           | -0.75 (8/18)       | -0.89 (5/18)      |
| pl a0 pcls           | -0.04 (9/18)       | -0.25 (8/18)      |
| pl a0 learn          | -0.72 (7/18)       | -0.93 (5/18)      |
| pl a0.5 oracle       | -2.01 (7/18)       | -0.84 (7/18)      |
| pl a0.5 random       | -2.69 (5/18)       | -1.82 (4/18)      |
| pl a0.5 pred         | -4.33 (3/18)       | -2.45 (3/18)      |
| pl a0.5 pcls         | -3.18 (4/18)       | -2.09 (2/18)      |
| pl a0.5 learn        | -4.11 (4/18)       | -2.18 (5/18)      |
| ent a0 oracle        | +2.52 (15/18)      | +0.74 (13/18)     |
| ent a0 random        | +0.79 (12/18)      | -0.60 (6/18)      |
| ent a0 pred          | -0.18 (9/18)       | -0.52 (9/18)      |
| ent a0 pcls          | +0.80 (11/18)      | +0.28 (12/18)     |
| ent a0 learn         | +0.26 (10/18)      | -0.29 (9/18)      |
| ent a0.5 oracle      | -5.29 (3/18)       | -2.44 (5/18)      |
| ent a0.5 random      | -5.28 (4/18)       | -2.35 (3/18)      |
| ent a0.5 pred        | -8.02 (2/18)       | -2.73 (6/18)      |
| ent a0.5 pcls        | -5.42 (3/18)       | -1.54 (7/18)      |
| ent a0.5 learn       | -7.83 (3/18)       | -2.06 (7/18)      |
| cache only           | +3.46 (17/18)      | +0.89 (14/18)     |
| cache + pl a0 oracle | +4.84 (16/18)      | +0.58 (12/18)     |
| cache + pl a0 random | +3.92 (15/18)      | -0.08 (11/18)     |
| cache + pl a0 pcls   | +2.74 (13/18)      | +0.50 (9/18)      |
| cache + pl a0 learn  | -0.48 (10/18)      | -1.12 (10/18)     |

## 2. Detectors vs random and oracle (same boundary rate); recovery = (det - random) / (oracle - random)

| loss   |   alpha | detector   | oracle vs random   | det vs random (clip)   | det vs random (seg)   | recovery   |
|:-------|--------:|:-----------|:-------------------|:-----------------------|:----------------------|:-----------|
| pl     |     0   | pred       | +0.90 (14/18)      | -1.50 (4/18)           | -0.50 (5/18)          | -1.65      |
| pl     |     0   | pcls       | +0.90 (14/18)      | -0.79 (6/18)           | +0.14 (9/18)          | -0.87      |
| pl     |     0   | learn      | +0.90 (14/18)      | -1.47 (4/18)           | -0.54 (4/18)          | -1.62      |
| pl     |     0.5 | pred       | +0.68 (10/18)      | -1.64 (8/18)           | -0.63 (8/18)          | -2.41      |
| pl     |     0.5 | pcls       | +0.68 (10/18)      | -0.49 (9/18)           | -0.26 (9/18)          | -0.72      |
| pl     |     0.5 | learn      | +0.68 (10/18)      | -1.42 (7/18)           | -0.35 (8/18)          | -2.09      |
| ent    |     0   | pred       | +1.73 (17/18)      | -0.97 (7/18)           | +0.08 (8/18)          | -0.56      |
| ent    |     0   | pcls       | +1.73 (17/18)      | +0.01 (8/18)           | +0.88 (13/18)         | 0.01       |
| ent    |     0   | learn      | +1.73 (17/18)      | -0.53 (7/18)           | +0.31 (9/18)          | -0.31      |
| ent    |     0.5 | pred       | -0.00 (8/18)       | -2.73 (6/18)           | -0.37 (10/18)         | n/a        |
| ent    |     0.5 | pcls       | -0.00 (8/18)       | -0.13 (5/18)           | +0.81 (10/18)         | n/a        |
| ent    |     0.5 | learn      | -0.00 (8/18)       | -2.55 (5/18)           | +0.29 (11/18)         | n/a        |

## 3. With the training-free cache (alpha 0)

| contrast                     | d clip        | d seg         |
|:-----------------------------|:--------------|:--------------|
| cache + pl + oracle vs cache | +1.38 (13/18) | -0.31 (10/18) |
| cache + pl + random vs cache | +0.46 (10/18) | -0.97 (6/18)  |
| cache + pl + pcls vs cache   | -0.72 (7/18)  | -0.40 (7/18)  |
| cache + pl + learn vs cache  | -3.94 (6/18)  | -2.01 (7/18)  |

## 4. Boundary detection quality vs ground truth (precision / recall %)

|                       |   b_prec |   b_rec |
|:----------------------|---------:|--------:|
| ('learn', 'clip_b16') |     44.4 |    43.9 |
| ('learn', 'clip_l14') |     46.6 |    43.1 |
| ('learn', 'xclip')    |     42.8 |    42   |
| ('pcls', 'clip_b16')  |     45.6 |    45.3 |
| ('pcls', 'clip_l14')  |     46.6 |    45.4 |
| ('pcls', 'xclip')     |     44.1 |    40.8 |
| ('pred', 'clip_b16')  |     55.5 |    50.9 |
| ('pred', 'clip_l14')  |     56.3 |    50.3 |
| ('pred', 'xclip')     |     54   |    47.4 |

## 5. Decision rules

| rule                                              | result   |
|:--------------------------------------------------|:---------|
| R1 oracle beats random, alpha 0                   | PASS     |
| R1 oracle beats random, alpha 0.5                 | FAIL     |
| R2 pred recovers >=50% of oracle gain, alpha 0    | FAIL     |
| R2 pcls recovers >=50% of oracle gain, alpha 0    | FAIL     |
| R2 learn recovers >=50% of oracle gain, alpha 0   | FAIL     |
| R2 pred recovers >=50% of oracle gain, alpha 0.5  | FAIL     |
| R2 pcls recovers >=50% of oracle gain, alpha 0.5  | FAIL     |
| R2 learn recovers >=50% of oracle gain, alpha 0.5 | FAIL     |
| R3 cache + pl + pcls beats cache                  | FAIL     |
| R3 cache + pl + learn beats cache                 | FAIL     |
