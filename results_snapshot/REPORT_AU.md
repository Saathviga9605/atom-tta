# Action-unit TTA on official ViTTA components (EPIC, TSM-SSv2 source D1)

Trained: BN affine only via official freeze_except_bn/collect_bn_params (106 tensors, 53120 params), Adam. Loss: official BNFeatureHook l1 alignment to source BN stats (EMA momentum 0.1) + 0.1 x official prediction consistency (2nd view = half frame rate). BN layers in EVAL mode (normalise with source stats; only gamma/beta adapt), except 'norm' = train-mode BN reference. Same for all conditions: predict before update; EMA starts at current stats after a restart; 2nd view does not move stats; source stats frozen copy.

## 1. All runs (mean over seeds)

|                            |   clip_acc |   seg_acc |   first_acc |   n_restart |   n_updates |
|:---------------------------|-----------:|----------:|------------:|------------:|------------:|
| ('D2', 'au', 1e-05)        |      28.1  |     33.87 |       34    |         750 |        2402 |
| ('D2', 'au', 0.0001)       |      19.9  |     28.13 |       27.87 |         750 |        2402 |
| ('D2', 'clip', 1e-05)      |      28.77 |     33.6  |       34.13 |           1 |        2402 |
| ('D2', 'clip', 0.0001)     |      19.9  |     28    |       27.73 |           1 |        2402 |
| ('D2', 'fixed', 1e-05)     |      28.06 |     33.87 |       33.87 |         801 |        2402 |
| ('D2', 'fixed', 0.0001)    |      19.82 |     28.13 |       27.87 |         801 |        2402 |
| ('D2', 'norm', 0.0)        |      19.86 |     30.93 |       29.6  |           0 |           0 |
| ('D2', 'shuffled', 1e-05)  |      28.27 |     33.82 |       34.13 |         750 |        2402 |
| ('D2', 'shuffled', 0.0001) |      19.84 |     28.09 |       27.82 |         750 |        2402 |
| ('D2', 'source', 0.0)      |      33.81 |     36.8  |       34.8  |           0 |           0 |
| ('D2', 'sup_au', 1e-05)    |      40.76 |     41.07 |       37.47 |           0 |         750 |
| ('D2', 'sup_au', 0.0001)   |      48.04 |     48.67 |       42.4  |           0 |         750 |
| ('D2', 'sup_clip', 1e-05)  |      49.67 |     44    |       40.27 |           0 |        2402 |
| ('D2', 'sup_clip', 0.0001) |      57.29 |     48.27 |       45.6  |           0 |        2402 |
| ('D3', 'au', 1e-05)        |      21.46 |     27.82 |       28.34 |         974 |        2609 |
| ('D3', 'au', 0.0001)       |      22.08 |     29.36 |       29.77 |         974 |        2609 |
| ('D3', 'clip', 1e-05)      |      22.23 |     28.85 |       29.26 |           1 |        2609 |
| ('D3', 'clip', 0.0001)     |      22.31 |     29.47 |       29.77 |           1 |        2609 |
| ('D3', 'fixed', 1e-05)     |      21.35 |     27.62 |       28.23 |         870 |        2609 |
| ('D3', 'fixed', 0.0001)    |      22.04 |     29.26 |       29.77 |         870 |        2609 |
| ('D3', 'norm', 0.0)        |      20.54 |     29.16 |       28.23 |           0 |           0 |
| ('D3', 'shuffled', 1e-05)  |      21.41 |     27.82 |       28.41 |         974 |        2609 |
| ('D3', 'shuffled', 0.0001) |      22.51 |     29.67 |       29.95 |         974 |        2609 |
| ('D3', 'source', 0.0)      |      23.27 |     27.1  |       26.69 |           0 |           0 |
| ('D3', 'sup_au', 1e-05)    |      35.45 |     37.99 |       34.91 |           0 |         974 |
| ('D3', 'sup_au', 0.0001)   |      47.07 |     44.97 |       41.38 |           0 |         974 |
| ('D3', 'sup_clip', 1e-05)  |      47.07 |     42.71 |       39.73 |           0 |        2609 |
| ('D3', 'sup_clip', 0.0001) |      54.7  |     44.15 |       41.68 |           0 |        2609 |

## 2. D2: paired differences, each condition at its best lr (95% bootstrap CI over segments)

| contrast                                            | clip acc               | segment acc            | first-clip acc (no leakage)   |
|:----------------------------------------------------|:-----------------------|:-----------------------|:------------------------------|
| MAIN: action unit vs official per-clip              | -0.08 [-0.68, +0.61]   | +0.27 [-0.40, +0.93]   | -0.13 [-0.94, +0.80]          |
| BUG CHECK: true vs shuffled boundaries (same count) | -0.04 [-0.29, +0.25]   | +0.04 [-0.31, +0.36]   | -0.13 [-0.67, +0.31]          |
| action unit vs fixed window                         | +0.14 [-0.20, +0.56]   | +0.00 [-0.53, +0.53]   | +0.13 [-0.40, +0.80]          |
| old design (update at unit end) vs per-clip         | n/a                    | n/a                    | n/a                           |
| per-clip ViTTA vs source                            | -0.88 [-3.34, +1.60]   | -3.20 [-6.40, -0.13]   | -0.67 [-3.60, +2.27]          |
| BN train mode only vs source                        | -4.68 [-8.32, -1.27]   | -5.87 [-10.27, -1.60]  | -5.20 [-9.47, -1.07]          |
| POSITIVE CONTROL: supervised per clip vs source     | +11.03 [+7.64, +14.44] | +11.47 [+7.20, +15.60] | +10.80 [+6.80, +14.80]        |
| POSITIVE CONTROL: supervised per unit vs source     | +7.97 [+5.41, +10.65]  | +11.87 [+8.40, +15.60] | +7.60 [+4.27, +10.93]         |

## 2. D3: paired differences, each condition at its best lr (95% bootstrap CI over segments)

| contrast                                            | clip acc                | segment acc             | first-clip acc (no leakage)   |
|:----------------------------------------------------|:------------------------|:------------------------|:------------------------------|
| MAIN: action unit vs official per-clip              | -0.11 [-0.61, +0.41]    | -0.10 [-0.82, +0.62]    | +0.00 [-0.62, +0.62]          |
| BUG CHECK: true vs shuffled boundaries (same count) | -0.14 [-0.53, +0.28]    | -0.31 [-0.75, +0.17]    | -0.17 [-0.65, +0.31]          |
| action unit vs fixed window                         | +0.07 [-0.29, +0.44]    | +0.10 [-0.21, +0.41]    | +0.00 [-0.41, +0.41]          |
| old design (update at unit end) vs per-clip         | n/a                     | n/a                     | n/a                           |
| per-clip ViTTA vs source                            | +2.86 [-0.87, +6.44]    | +2.36 [-1.85, +6.16]    | +3.08 [-0.92, +6.88]          |
| BN train mode only vs source                        | +2.15 [-0.73, +5.00]    | +2.05 [-1.44, +5.34]    | +1.54 [-1.75, +4.83]          |
| POSITIVE CONTROL: supervised per clip vs source     | +15.16 [+11.77, +18.77] | +17.04 [+13.04, +21.05] | +14.99 [+11.19, +19.00]       |
| POSITIVE CONTROL: supervised per unit vs source     | +14.15 [+11.24, +17.18] | +17.86 [+14.27, +21.56] | +14.68 [+11.40, +18.28]       |

## 3. Verdict

| check                                                                                          | result                                      |
|:-----------------------------------------------------------------------------------------------|:--------------------------------------------|
| P1 positive control: supervised per-UNIT updates beat source (first-clip, CI > 0, all targets) | PASS                                        |
| P2 positive control: supervised per-CLIP updates beat source (first-clip, CI > 0, all targets) | PASS                                        |
| B1 true boundaries differ from shuffled (CI > 0, all targets)                                  | NO                                          |
| MAIN action unit vs official per-clip ViTTA                                                    | NO CLEAR DIFFERENCE between AU and per-clip |

How to read: if P1 FAILS, the unit plumbing is broken and nothing else should be trusted. If P1 PASSES, the label-free comparisons are trustworthy.
