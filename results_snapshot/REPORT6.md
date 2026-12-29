# Sweep 6: why do online detectors lose to random resets?

18 settings, no cache, full classifier reset. Each part vs random resets at its own count. hit/fa = detector resets near (+-1) / away from a true boundary; caught/miss = true boundaries the detector did / did not find (reset at the exact oracle time).

## 1. Value of each part (clip | seg vs own random)

| loss   | detector     | hit                                      | fa                                      | caught                                   | miss                                     |
|:-------|:-------------|:-----------------------------------------|:----------------------------------------|:-----------------------------------------|:-----------------------------------------|
| ent    | pred         | -0.87 [-2.16, +0.31] (7/18) / seg +0.12  | -3.90 [-6.29, -1.61] (2/18) / seg +0.01 | -0.24 [-1.43, +0.83] (11/18) / seg +0.52 | -0.55 [-0.95, -0.14] (4/18) / seg -0.94  |
| ent    | pcls         | +0.51 [-0.59, +1.44] (14/18) / seg +1.00 | -4.12 [-5.63, -2.65] (2/18) / seg -2.39 | +0.82 [+0.19, +1.43] (14/18) / seg +1.07 | +0.22 [-0.27, +0.76] (11/18) / seg -0.38 |
| ent    | det_bnd      | -0.58 [-1.83, +0.34] (9/18) / seg +0.14  | -4.84 [-6.30, -3.49] (1/18) / seg -2.27 | +0.05 [-0.46, +0.47] (12/18) / seg +0.36 | +0.91 [+0.04, +1.90] (10/18) / seg -0.06 |
| ent    | det_vchg     | -1.75 [-3.55, -0.29] (7/18) / seg -0.30  | -4.87 [-5.85, -4.06] (0/18) / seg -2.48 | -0.83 [-1.86, +0.05] (8/18) / seg +0.24  | +1.29 [+0.57, +2.05] (15/18) / seg +0.23 |
| pl     | pred         | -0.75 [-2.11, +0.89] (7/18) / seg +0.30  | -5.55 [-8.14, -3.18] (1/18) / seg -1.17 | -0.44 [-1.81, +0.78] (9/18) / seg +0.41  | -0.90 [-1.72, -0.17] (5/18) / seg -0.97  |
| pl     | pcls         | -0.46 [-1.99, +0.88] (8/18) / seg +0.48  | -6.22 [-7.75, -4.76] (1/18) / seg -3.90 | +0.38 [-0.89, +1.51] (12/18) / seg +0.79 | +0.56 [+0.21, +0.96] (12/18) / seg +0.11 |
| pl     | det_bnd      | -0.73 [-1.72, +0.17] (8/18) / seg +0.29  | -4.49 [-5.84, -3.11] (1/18) / seg -1.95 | -0.55 [-1.27, +0.21] (4/18) / seg +0.30  | +1.00 [+0.11, +1.88] (13/18) / seg +0.22 |
| pl     | det_vchg     | -1.81 [-3.43, -0.41] (5/18) / seg -0.15  | -4.13 [-5.57, -2.78] (1/18) / seg -1.95 | -0.63 [-1.88, +0.54] (7/18) / seg +0.42  | +1.33 [+0.55, +2.10] (14/18) / seg +0.28 |
| ent    | oracle (all) | +1.27 [+0.84, +1.70] (16/18)             |                                         |                                          |                                          |
| pl     | oracle (all) | +0.98 [+0.41, +1.58] (12/18)             |                                         |                                          |                                          |

## 2. Are the missed boundaries the valuable ones? (gain of miss minus gain of caught, both vs own random)

| loss   | detector   | miss gain - caught gain      |
|:-------|:-----------|:-----------------------------|
| ent    | pred       | -0.31 [-1.52, +0.87] (6/18)  |
| ent    | pcls       | -0.60 [-1.27, +0.07] (6/18)  |
| ent    | det_bnd    | +0.86 [-0.23, +2.10] (8/18)  |
| ent    | det_vchg   | +2.12 [+0.96, +3.34] (13/18) |
| pl     | pred       | -0.46 [-2.22, +1.05] (10/18) |
| pl     | pcls       | +0.18 [-1.05, +1.47] (9/18)  |
| pl     | det_bnd    | +1.55 [+0.18, +2.92] (15/18) |
| pl     | det_vchg   | +1.96 [+0.26, +3.69] (11/18) |

## 3. What do caught / missed / false-alarm points look like? (dx = feature change from previous clip, 1 - cos)

| det      |   n_fire |   n_hit |    n_fa |   n_caught |   n_miss |   dx_caught |   dx_miss |   dx_fa |   dx_nonboundary |   vchg_share_caught |   vchg_share_miss |
|:---------|---------:|--------:|--------:|-----------:|---------:|------------:|----------:|--------:|-----------------:|--------------------:|------------------:|
| det_bnd  |  1860.83 | 1512.28 | 348.556 |    1513    |  784.667 |       0.127 |     0.086 |   0.065 |            0.049 |               0.807 |             0.748 |
| det_vchg |  1543.11 | 1276.89 | 266.222 |    1342.06 |  955.611 |       0.13  |     0.088 |   0.069 |            0.049 |               0.818 |             0.744 |
| pcls     |  1509    | 1255.83 | 253.167 |    1279.67 | 1018     |       0.142 |     0.078 |   0.087 |            0.049 |               0.818 |             0.745 |
| pred     |  1741.22 | 1562.22 | 179     |    1387.22 |  910.444 |       0.157 |     0.05  |   0.136 |            0.049 |               0.824 |             0.729 |

## 4. Readout

| explanation                                                        | holds in   |
|:-------------------------------------------------------------------|:-----------|
| E1 missed boundaries worth more than caught ones (detector x loss) | 5/8        |
| E2 false alarms worse than random resets                           | 8/8        |
| E3 detector hits (+-1) better than random resets                   | 1/8        |
