# VLM test-time adaptation on EPIC streams

## 1. Source accuracy (no adaptation): zero-shot (zs) and linear probe on D1 (lp)

|                    |   ('clip_acc', 'D1') |   ('clip_acc', 'D2') |   ('clip_acc', 'D3') |   ('clip_acc', 'rec') |   ('seg_acc', 'D1') |   ('seg_acc', 'D2') |   ('seg_acc', 'D3') |   ('seg_acc', 'rec') |
|:-------------------|---------------------:|---------------------:|---------------------:|----------------------:|--------------------:|--------------------:|--------------------:|---------------------:|
| ('clip_b16', 'lp') |                42.9  |                29.23 |                38.67 |                 34.14 |               42.53 |               34.27 |               35.93 |                35.21 |
| ('clip_b16', 'zs') |                30.37 |                36.47 |                44.31 |                 40.55 |               21.84 |               25.47 |               29.88 |                27.96 |
| ('clip_l14', 'lp') |                44.82 |                38.43 |                42.2  |                 40.39 |               43.45 |               38.4  |               37.78 |                38.05 |
| ('clip_l14', 'zs') |                26.15 |                37.39 |                39.17 |                 38.32 |               17.93 |               28.4  |               27.82 |                28.07 |
| ('xclip', 'lp')    |                42.39 |                26.6  |                34.99 |                 30.97 |               44.14 |               30.13 |               36.14 |                33.53 |
| ('xclip', 'zs')    |                26.92 |                44.5  |                41.51 |                 42.95 |               18.39 |               28.53 |               26.9  |                27.61 |

## 2. Best label-free adaptation per setting vs source (clip accuracy)

| model    | src   | stream   |   source | best_config                        |   best |   d_clip |   d_seg |
|:---------|:------|:---------|---------:|:-----------------------------------|-------:|---------:|--------:|
| clip_b16 | lp    | D2       |    29.23 | none|clip|a-1|r0|c10 lr=0          |  32.1  |     2.87 |    0.26 |
| clip_b16 | lp    | D3       |    38.67 | pl|clip|a0.5fixed|r0|c00 lr=0.0001 |  46.53 |     7.86 |    1.54 |
| clip_b16 | lp    | rec      |    34.14 | none|clip|a-1|r0|c10 lr=0          |  39    |     4.86 |    0.58 |
| clip_b16 | zs    | D2       |    36.47 | plau|clip|a0.5au|r0|c00 lr=0.0001  |  41.51 |     5.04 |    0    |
| clip_b16 | zs    | D3       |    44.31 | none|clip|a-1|r0|c11 lr=0          |  46.45 |     2.14 |    0.61 |
| clip_b16 | zs    | rec      |    40.55 | plau|clip|a0.5au|r0|c00 lr=0.0001  |  43.5  |     2.95 |   -1.39 |
| clip_l14 | lp    | D2       |    38.43 | none|clip|a-1|r0|c10 lr=0          |  44.92 |     6.49 |   -0.4  |
| clip_l14 | lp    | D3       |    42.2  | none|clip|a-1|r0|c11 lr=0          |  47.03 |     4.83 |    1.75 |
| clip_l14 | lp    | rec      |    40.39 | none|clip|a-1|r0|c10 lr=0          |  45.21 |     4.82 |    0.1  |
| clip_l14 | zs    | D2       |    37.39 | none|clip|a-1|r0|c10 lr=0          |  42.63 |     5.24 |    1.87 |
| clip_l14 | zs    | D3       |    39.17 | pl|window|a-1|r0|c00 lr=0.0001     |  42.47 |     3.3  |   -2.56 |
| clip_l14 | zs    | rec      |    38.32 | none|clip|a-1|r0|c10 lr=0          |  44.64 |     6.32 |    2.94 |
| xclip    | lp    | D2       |    26.6  | none|clip|a-1|r0|c10 lr=0          |  34.85 |     8.25 |    4.14 |
| xclip    | lp    | D3       |    34.99 | none|clip|a-1|r0|c11 lr=0          |  40.71 |     5.72 |    0.51 |
| xclip    | lp    | rec      |    30.97 | none|clip|a-1|r0|c11 lr=0          |  37.84 |     6.87 |    2.08 |
| xclip    | zs    | D2       |    44.5  | none|clip|a-1|r0|c10 lr=0          |  47.71 |     3.21 |    0    |
| xclip    | zs    | D3       |    41.51 | pl|clip|a0.5au|r0|c00 lr=0.0001    |  46.26 |     4.75 |    2.36 |
| xclip    | zs    | rec      |    42.95 | none|clip|a-1|r0|c10 lr=0          |  45.59 |     2.64 |    0.81 |

Settings where best label-free TTA beats source by >=0.5 clip: **18/18**

## 3. Key contrasts (each method at its best lr per setting; mean difference over settings)

| contrast                                            | all streams                | long recurring stream    |
|:----------------------------------------------------|:---------------------------|:-------------------------|
| Per action unit vs per clip (entropy)               | +0.13 (positive in 6/18)   | +3.28 (positive in 2/6)  |
| Per action unit vs fixed window (entropy)           | -1.86 (positive in 4/18)   | -0.38 (positive in 0/6)  |
| Per action unit vs per clip (pseudo-label)          | +1.52 (positive in 6/18)   | +2.92 (positive in 3/6)  |
| Per action unit vs fixed window (pseudo-label)      | -0.70 (positive in 5/18)   | +2.51 (positive in 1/6)  |
| Action-pooled PL vs clip PL (per clip)              | -0.26 (positive in 2/18)   | +0.01 (positive in 1/6)  |
| Action-pooled PL vs clip PL (per unit)              | +0.03 (positive in 4/18)   | +0.00 (positive in 1/6)  |
| Anchor@action vs anchor@fixed (entropy)             | +5.81 (positive in 15/18)  | +7.75 (positive in 6/6)  |
| Anchor@action vs anchor@fixed (PL)                  | +4.87 (positive in 13/18)  | +5.30 (positive in 5/6)  |
| Anchor@action vs no anchor (entropy)                | +10.54 (positive in 17/18) | +13.42 (positive in 6/6) |
| Reset every 500 vs no reset (entropy)               | +2.05 (positive in 12/18)  | +9.06 (positive in 6/6)  |
| Unit cache vs clip cache (TDA-style, training-free) | -0.02 (positive in 7/18)   | -0.36 (positive in 2/6)  |
| Clip cache vs source                                | +3.46 (positive in 17/18)  | +4.08 (positive in 6/6)  |

## 4. Perfect-signal upper bound (true labels, causal); metric = first-clip accuracy of each new action

| contrast       | first-clip acc diff       |
|:---------------|:--------------------------|
| unit vs clip   | -1.63 (positive in 1/18)  |
| unit vs window | +0.15 (positive in 12/18) |

## 5. Drift on the long recurring stream (accuracy last quarter minus first quarter, best lr)

| method                  |   mean acc |   first quarter |   last quarter |   drift |
|:------------------------|-----------:|----------------:|---------------:|--------:|
| source                  |      37.89 |           37.32 |          38.39 |    1.07 |
| entropy, no protection  |      19.19 |           19.53 |          17.94 |   -1.58 |
| entropy + anchor@action |      32.61 |           28.87 |          34.33 |    5.46 |
| entropy + anchor@fixed  |      24.86 |           24.02 |          25.33 |    1.31 |
| entropy + reset         |      28.25 |           23.59 |          29.9  |    6.32 |
| PL, no protection       |      19.55 |           19.61 |          18.45 |   -1.16 |
| PL + anchor@action      |      34.84 |           33.64 |          35.66 |    2.02 |
| PL + reset              |      27.16 |           24.47 |          28.77 |    4.3  |
| clip cache              |      41.97 |           41.65 |          43.25 |    1.6  |
| unit cache              |      41.61 |           40.44 |          43.3  |    2.86 |

## 6. Gradient probe: cosine(label-free update, true supervised update of the NEXT action unit)

|                                   |   single |    unit |   window |
|:----------------------------------|---------:|--------:|---------:|
| ('clip_b16', 'lp', 'D2', 'ent')   |  -0.0497 | -0.0551 |  -0.0626 |
| ('clip_b16', 'lp', 'D2', 'pl')    |  -0.0185 | -0.0257 |  -0.0337 |
| ('clip_b16', 'lp', 'D2', 'plau')  |  -0.0185 | -0.0169 |  -0.0353 |
| ('clip_b16', 'lp', 'rec', 'ent')  |  -0.0497 | -0.0551 |  -0.0626 |
| ('clip_b16', 'lp', 'rec', 'pl')   |  -0.0185 | -0.0257 |  -0.0337 |
| ('clip_b16', 'lp', 'rec', 'plau') |  -0.0185 | -0.0169 |  -0.0353 |
| ('clip_b16', 'zs', 'D2', 'ent')   |  -0.0276 | -0.0347 |  -0.0425 |
| ('clip_b16', 'zs', 'D2', 'pl')    |  -0.0109 | -0.0084 |  -0.0058 |
| ('clip_b16', 'zs', 'D2', 'plau')  |  -0.0109 | -0.0216 |  -0.01   |
| ('clip_b16', 'zs', 'rec', 'ent')  |  -0.0276 | -0.0347 |  -0.0425 |
| ('clip_b16', 'zs', 'rec', 'pl')   |  -0.0109 | -0.0084 |  -0.0058 |
| ('clip_b16', 'zs', 'rec', 'plau') |  -0.0109 | -0.0216 |  -0.01   |
| ('clip_l14', 'lp', 'D2', 'ent')   |  -0.063  | -0.0685 |  -0.0709 |
| ('clip_l14', 'lp', 'D2', 'pl')    |  -0.0481 | -0.0559 |  -0.0604 |
| ('clip_l14', 'lp', 'D2', 'plau')  |  -0.0481 | -0.0546 |  -0.0703 |
| ('clip_l14', 'lp', 'rec', 'ent')  |  -0.063  | -0.0685 |  -0.0709 |
| ('clip_l14', 'lp', 'rec', 'pl')   |  -0.0481 | -0.0559 |  -0.0604 |
| ('clip_l14', 'lp', 'rec', 'plau') |  -0.0481 | -0.0546 |  -0.0703 |
| ('clip_l14', 'zs', 'D2', 'ent')   |   0.0133 |  0.0085 |   0.0007 |
| ('clip_l14', 'zs', 'D2', 'pl')    |   0.0052 |  0.0008 |  -0.0007 |
| ('clip_l14', 'zs', 'D2', 'plau')  |   0.0052 |  0.0053 |   0.0023 |
| ('clip_l14', 'zs', 'rec', 'ent')  |   0.0133 |  0.0085 |   0.0007 |
| ('clip_l14', 'zs', 'rec', 'pl')   |   0.0052 |  0.0008 |  -0.0007 |
| ('clip_l14', 'zs', 'rec', 'plau') |   0.0052 |  0.0053 |   0.0023 |
| ('xclip', 'lp', 'D2', 'ent')      |  -0.0329 | -0.0462 |  -0.0433 |
| ('xclip', 'lp', 'D2', 'pl')       |  -0.0209 | -0.019  |  -0.0357 |
| ('xclip', 'lp', 'D2', 'plau')     |  -0.0209 | -0.0366 |  -0.0044 |
| ('xclip', 'lp', 'rec', 'ent')     |  -0.0329 | -0.0462 |  -0.0433 |
| ('xclip', 'lp', 'rec', 'pl')      |  -0.0209 | -0.019  |  -0.0357 |
| ('xclip', 'lp', 'rec', 'plau')    |  -0.0209 | -0.0366 |  -0.0044 |
| ('xclip', 'zs', 'D2', 'ent')      |  -0.0064 | -0.0146 |  -0.0284 |
| ('xclip', 'zs', 'D2', 'pl')       |   0.0179 |  0.0113 |  -0.0121 |
| ('xclip', 'zs', 'D2', 'plau')     |   0.0179 |  0.019  |   0.0022 |
| ('xclip', 'zs', 'rec', 'ent')     |  -0.0064 | -0.0146 |  -0.0284 |
| ('xclip', 'zs', 'rec', 'pl')      |   0.0179 |  0.0113 |  -0.0121 |
| ('xclip', 'zs', 'rec', 'plau')    |   0.0179 |  0.019  |   0.0022 |
