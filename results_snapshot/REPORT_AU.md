# Action-unit TTA on official ViTTA components (EPIC, TSM-SSv2 source D1)

Trained: BN affine only via official freeze_except_bn/collect_bn_params (106 tensors, 53120 params), Adam. Loss: official BNFeatureHook l1 alignment to source BN stats (EMA momentum 0.1) + 0.1 x official prediction consistency (2nd view = half frame rate). Same for all conditions: predict before update; EMA starts at current stats after a restart; 2nd view does not move stats; source stats frozen copy.

## 1. All runs (mean over seeds)

|                           |   clip_acc |   seg_acc |   first_acc |   n_restart |   n_updates |
|:--------------------------|-----------:|----------:|------------:|------------:|------------:|
| ('D2', 'au', 1e-05)       |      19.73 |     30.8  |       29.73 |         750 |        2402 |
| ('D2', 'au', 5e-05)       |      19.44 |     30.93 |       30.27 |         750 |        2402 |
| ('D2', 'au_end', 1e-05)   |      19.82 |     30.93 |       29.2  |         750 |         750 |
| ('D2', 'au_end', 5e-05)   |      19.86 |     30.93 |       29.33 |         750 |         750 |
| ('D2', 'clip', 1e-05)     |      19.78 |     30.67 |       29.73 |           1 |        2402 |
| ('D2', 'clip', 5e-05)     |      19.28 |     31.2  |       30    |           1 |        2402 |
| ('D2', 'fixed', 1e-05)    |      19.69 |     30.8  |       29.6  |         801 |        2402 |
| ('D2', 'fixed', 5e-05)    |      19.44 |     31.2  |       30.27 |         801 |        2402 |
| ('D2', 'norm', 0.0)       |      19.86 |     30.93 |       29.6  |           0 |           0 |
| ('D2', 'shuffled', 1e-05) |      19.71 |     30.8  |       29.64 |         750 |        2402 |
| ('D2', 'shuffled', 5e-05) |      19.36 |     31.2  |       30.18 |         750 |        2402 |
| ('D2', 'source', 0.0)     |      33.85 |     36.8  |       34.8  |           0 |           0 |
| ('D2', 'sup_au', 1e-05)   |      19.9  |     30.8  |       29.33 |           0 |         750 |
| ('D2', 'sup_au', 5e-05)   |      20.86 |     31.47 |       30.4  |           0 |         750 |
| ('D2', 'sup_clip', 1e-05) |      24.15 |     32.8  |       32.67 |           0 |        2402 |
| ('D2', 'sup_clip', 5e-05) |      42.01 |     40.67 |       39.33 |           0 |        2402 |
| ('D3', 'au', 1e-05)       |      20.12 |     28.44 |       27.93 |         974 |        2609 |
| ('D3', 'au', 5e-05)       |      22.15 |     30.7  |       30.29 |         974 |        2609 |
| ('D3', 'au_end', 1e-05)   |      20.39 |     28.95 |       28.23 |         974 |         974 |
| ('D3', 'au_end', 5e-05)   |      20.2  |     28.54 |       28.03 |         974 |         974 |
| ('D3', 'clip', 1e-05)     |      20.28 |     28.64 |       28.13 |           1 |        2609 |
| ('D3', 'clip', 5e-05)     |      18.86 |     28.03 |       27.93 |           1 |        2609 |
| ('D3', 'fixed', 1e-05)    |      20.08 |     28.54 |       28.03 |         870 |        2609 |
| ('D3', 'fixed', 5e-05)    |      22.08 |     30.49 |       30.08 |         870 |        2609 |
| ('D3', 'norm', 0.0)       |      20.54 |     29.26 |       28.23 |           0 |           0 |
| ('D3', 'shuffled', 1e-05) |      20.11 |     28.54 |       27.99 |         974 |        2609 |
| ('D3', 'shuffled', 5e-05) |      22.23 |     31.49 |       30.73 |         974 |        2609 |
| ('D3', 'source', 0.0)     |      23.23 |     27    |       26.59 |           0 |           0 |
| ('D3', 'sup_au', 1e-05)   |      20.58 |     29.36 |       28.54 |           0 |         974 |
| ('D3', 'sup_au', 5e-05)   |      23.69 |     32.34 |       31.83 |           0 |         974 |
| ('D3', 'sup_clip', 1e-05) |      23.92 |     32.03 |       31.11 |           0 |        2609 |
| ('D3', 'sup_clip', 5e-05) |      46.99 |     38.09 |       40.55 |           0 |        2609 |

## 2. D2: paired differences, each condition at its best lr (95% bootstrap CI over segments)

| contrast                                            | clip acc             | segment acc           | first-clip acc (no leakage)   |
|:----------------------------------------------------|:---------------------|:----------------------|:------------------------------|
| MAIN: action unit vs official per-clip              | +0.00 [-0.27, +0.33] | +0.13 [+0.00, +0.40]  | +0.00 [-0.40, +0.40]          |
| BUG CHECK: true vs shuffled boundaries (same count) | +0.04 [-0.00, +0.13] | +0.00 [+0.00, +0.00]  | +0.09 [+0.00, +0.27]          |
| action unit vs fixed window                         | +0.07 [+0.00, +0.20] | +0.00 [+0.00, +0.00]  | +0.13 [+0.00, +0.40]          |
| old design (update at unit end) vs per-clip         | -0.00 [-0.86, +0.80] | +0.27 [-0.40, +1.07]  | -0.40 [-1.47, +0.67]          |
| per-clip ViTTA vs source                            | -4.36 [-8.12, -0.49] | -6.13 [-10.67, -1.60] | -5.07 [-9.47, -0.80]          |
| BN train mode only vs source                        | -4.74 [-8.41, -1.27] | -5.87 [-10.27, -1.60] | -5.20 [-9.47, -1.07]          |
| POSITIVE CONTROL: supervised per clip vs source     | +5.62 [+1.88, +9.56] | +3.87 [-0.93, +8.67]  | +4.53 [-0.13, +9.33]          |
| POSITIVE CONTROL: supervised per unit vs source     | -3.76 [-7.37, -0.19] | -5.33 [-9.60, -1.07]  | -4.40 [-8.40, -0.27]          |

## 2. D3: paired differences, each condition at its best lr (95% bootstrap CI over segments)

| contrast                                            | clip acc               | segment acc            | first-clip acc (no leakage)   |
|:----------------------------------------------------|:-----------------------|:-----------------------|:------------------------------|
| MAIN: action unit vs official per-clip              | +1.40 [-1.15, +4.01]   | +2.05 [-0.72, +4.93]   | +2.16 [-0.51, +5.03]          |
| BUG CHECK: true vs shuffled boundaries (same count) | -0.33 [-1.08, +0.34]   | -0.79 [-1.61, +0.03]   | -0.44 [-1.30, +0.38]          |
| action unit vs fixed window                         | +0.12 [-0.07, +0.40]   | +0.21 [+0.00, +0.51]   | +0.21 [+0.00, +0.51]          |
| old design (update at unit end) vs per-clip         | +0.01 [-0.72, +0.72]   | +0.31 [-0.72, +1.23]   | +0.10 [-0.72, +0.92]          |
| per-clip ViTTA vs source                            | +2.11 [-0.75, +5.06]   | +1.64 [-1.75, +4.93]   | +1.54 [-1.75, +4.93]          |
| BN train mode only vs source                        | +2.25 [-0.61, +5.13]   | +2.26 [-1.13, +5.54]   | +1.64 [-1.64, +4.93]          |
| POSITIVE CONTROL: supervised per clip vs source     | +12.11 [+8.56, +15.68] | +11.09 [+7.08, +15.20] | +13.96 [+10.06, +17.86]       |
| POSITIVE CONTROL: supervised per unit vs source     | +5.58 [+2.50, +8.61]   | +5.34 [+1.75, +8.83]   | +5.24 [+1.75, +8.83]          |

## 3. Verdict

| check                                                                                          | result                                      |
|:-----------------------------------------------------------------------------------------------|:--------------------------------------------|
| P1 positive control: supervised per-UNIT updates beat source (first-clip, CI > 0, all targets) | FAIL                                        |
| P2 positive control: supervised per-CLIP updates beat source (first-clip, CI > 0, all targets) | FAIL                                        |
| B1 true boundaries differ from shuffled (CI > 0, all targets)                                  | NO                                          |
| MAIN action unit vs official per-clip ViTTA                                                    | NO CLEAR DIFFERENCE between AU and per-clip |

How to read: if P1 FAILS, the unit plumbing is broken and nothing else should be trusted. If P1 PASSES, the label-free comparisons are trustworthy.
