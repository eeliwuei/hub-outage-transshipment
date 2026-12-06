# Round 3 Formal Verdict (`policy3` + `hbound`, fresh `test3`, n = 20,000, post-audit)

- **Verdict (with R3/HB1 hidden certificate for (b))**: **`useful_not_breakthrough`**
- **Verdict (original full-info bound only for (b))**: **`no_breakthrough`**

## Criteria Summary
- **(a) Registered (B1-B5, >=5%, Holm, no detected increase in CVaR95)**: **6/6** (note: full-obs B5 is untuned, 0 train episodes).
- **(a-strict) Strict reference (B1-B6, B6-belief, anchor, D1)**: **3/6** at >=5% (strict_x3: 3/6); **6/6** at >=1%.
- **(b) Gap <= 5% to numerically certified upper bound**: **5/6** with R3/HB1 hidden certificate; **3/6** with full-info bound only.
- **(c) Structure matters (A1/A4)**: **Not directly tested in pre-registered A1/A4 form** (descriptive component ablations reported separately).
- **(d) N=2 beats every Kim method by >=20%**: **PASS** (best Kim K3-greedy = 230.1 vs policy3 N2_full 801.8 [3.48x], N2_hidden 661.7 [2.88x]).

## Family: registered (6/6 >=5%, 6/6 >=1%)
| cell | ref | policy3 | ref test3 | diff (SE) | gain % | 95% CI | p Holm | CVaR diff [CI] | pass 5% |
|---|---|---|---|---|---|---|---|---|---|
| N10_full | B5 | 4620.1 | 4293.9 | +326.2 (1.01) | +7.60% | [324.2, 328.2] | 0.0006 | -0.753 [-0.770, -0.735] | yes |
| N10_hidden | B4-belief | 4131.6 | 3523.6 | +608.0 (2.07) | +17.26% | [604.1, 612.1] | 0.0006 | -1.076 [-1.102, -1.048] | yes |
| N20_full | B5 | 9824.7 | 9195.2 | +629.5 (1.57) | +6.85% | [626.4, 632.6] | 0.0006 | -0.966 [-0.981, -0.950] | yes |
| N20_hidden | B5-belief | 9083.2 | 8058.4 | +1024.8 (3.11) | +12.72% | [1018.7, 1030.8] | 0.0006 | -0.641 [-0.653, -0.628] | yes |
| N50_full | B5 | 24273.4 | 22854.8 | +1418.7 (2.64) | +6.21% | [1413.5, 1423.8] | 0.0006 | -0.351 [-0.362, -0.340] | yes |
| N50_hidden | B5-belief | 22614.7 | 20507.0 | +2107.7 (4.85) | +10.28% | [2098.2, 2116.9] | 0.0006 | -0.623 [-0.635, -0.609] | yes |

## Family: strict_2E (3/6 >=5%, 6/6 >=1%)
| cell | ref | policy3 | ref test3 | diff (SE) | gain % | 95% CI | p Holm | CVaR diff [CI] | pass 5% |
|---|---|---|---|---|---|---|---|---|---|
| N10_full | B6 | 4620.1 | 4429.9 | +190.2 (1.15) | +4.29% | [187.9, 192.5] | 0.0006 | -0.804 [-0.822, -0.785] | no |
| N10_hidden | B6-belief | 4131.6 | 3773.0 | +358.6 (2.02) | +9.50% | [354.7, 362.5] | 0.0006 | -1.322 [-1.348, -1.295] | yes |
| N20_full | B6 | 9824.7 | 9532.3 | +292.4 (1.37) | +3.07% | [289.7, 295.1] | 0.0006 | -0.924 [-0.941, -0.906] | no |
| N20_hidden | B6-belief | 9083.2 | 8558.7 | +524.5 (1.52) | +6.13% | [521.5, 527.5] | 0.0006 | -0.668 [-0.679, -0.657] | yes |
| N50_full | B6 | 24273.4 | 23610.3 | +663.1 (1.93) | +2.81% | [659.3, 666.9] | 0.0006 | -0.306 [-0.317, -0.295] | no |
| N50_hidden | B6-belief | 22614.7 | 21475.0 | +1139.7 (3.12) | +5.31% | [1133.6, 1145.8] | 0.0006 | -0.506 [-0.517, -0.494] | yes |

## Family: strict_x3 (3/6 >=5%, 6/6 >=1%)
| cell | ref | policy3 | ref test3 | diff (SE) | gain % | 95% CI | p Holm | CVaR diff [CI] | pass 5% |
|---|---|---|---|---|---|---|---|---|---|
| N10_full | B6 | 4620.1 | 4429.9 | +190.2 (1.15) | +4.29% | [187.9, 192.5] | 0.0006 | -0.804 [-0.822, -0.785] | no |
| N10_hidden | B6-belief-x3 | 4131.6 | 3773.1 | +358.6 (2.00) | +9.50% | [354.7, 362.5] | 0.0006 | -1.293 [-1.318, -1.266] | yes |
| N20_full | B6-x3 | 9824.7 | 9535.4 | +289.3 (1.31) | +3.03% | [286.7, 291.9] | 0.0006 | -0.823 [-0.839, -0.806] | no |
| N20_hidden | B6-belief-x3 | 9083.2 | 8561.4 | +521.8 (1.54) | +6.09% | [518.7, 524.7] | 0.0006 | -0.647 [-0.657, -0.636] | yes |
| N50_full | B6 | 24273.4 | 23610.3 | +663.1 (1.93) | +2.81% | [659.3, 666.9] | 0.0006 | -0.306 [-0.317, -0.295] | no |
| N50_hidden | B6-belief | 22614.7 | 21475.0 | +1139.7 (3.12) | +5.31% | [1133.6, 1145.8] | 0.0006 | -0.506 [-0.517, -0.494] | yes |

## Family: vs_shdpo2 (3/6 >=5%, 6/6 >=1%)
| cell | ref | policy3 | ref test3 | diff (SE) | gain % | 95% CI | p Holm | CVaR diff [CI] | pass 5% |
|---|---|---|---|---|---|---|---|---|---|
| N10_full | shdpo2 | 4620.1 | 4500.6 | +119.5 (1.04) | +2.65% | [117.5, 121.5] | 0.0006 | -0.857 [-0.876, -0.839] | no |
| N10_hidden | shdpo2 | 4131.6 | 3784.6 | +347.0 (1.29) | +9.17% | [344.5, 349.5] | 0.0006 | -0.273 [-0.292, -0.255] | yes |
| N20_full | shdpo2 | 9824.7 | 9653.6 | +171.1 (1.04) | +1.77% | [169.0, 173.1] | 0.0006 | -0.640 [-0.656, -0.625] | no |
| N20_hidden | shdpo2 | 9083.2 | 8425.5 | +657.7 (1.92) | +7.81% | [653.9, 661.4] | 0.0006 | -0.434 [-0.448, -0.420] | yes |
| N50_full | shdpo2 | 24273.4 | 23832.3 | +441.1 (1.50) | +1.85% | [438.2, 444.1] | 0.0006 | -0.074 [-0.085, -0.063] | no |
| N50_hidden | shdpo2 | 22614.7 | 21020.1 | +1594.6 (5.20) | +7.59% | [1584.7, 1604.6] | 0.0006 | -0.533 [-0.546, -0.521] | yes |

## Family: vs_shdpo2_probe (0/3 >=5%, 3/3 >=1%)
| cell | ref | policy3 | ref test3 | diff (SE) | gain % | 95% CI | p Holm | CVaR diff [CI] | pass 5% |
|---|---|---|---|---|---|---|---|---|---|
| N10_hidden | shdpo2_probe | 4131.6 | 3947.1 | +184.5 (0.98) | +4.68% | [182.6, 186.5] | 0.0003 | -0.149 [-0.164, -0.134] | no |
| N20_hidden | shdpo2_probe | 9083.2 | 8833.1 | +250.1 (0.84) | +2.83% | [248.5, 251.7] | 0.0003 | -0.185 [-0.195, -0.175] | no |
| N50_hidden | shdpo2_probe | 22614.7 | 22055.4 | +559.3 (2.01) | +2.54% | [555.3, 563.1] | 0.0003 | -0.241 [-0.251, -0.229] | no |

## (b) Numerically Certified Upper Bounds (`bounds2` full / `hbound` hidden)
| cell | policy3 (SE) | full-info UB | gap vs full | hidden UB (method) | gap vs hidden | <=5% (hbound) |
|---|---|---|---|---|---|---|
| N2_full | 801.8 (0.98) | 803.6 | 0.22% | - | - | yes |
| N2_hidden | 661.7 (1.46) | 803.6 | 17.65% | 706.4 (joint_belief) | 6.32% | no |
| N10_full | 4620.1 (5.97) | 4827.5 | 4.30% | - | - | yes |
| N10_hidden | 4131.6 (7.80) | 4827.5 | 14.42% | 4458.0 (ir_d1) | 7.32% | no |
| N20_full | 9824.7 (4.83) | 10065.1 | 2.39% | - | - | yes |
| N20_hidden | 9083.2 (7.73) | 10065.1 | 9.76% | 9460.5 (ir_d1) | 3.99% | yes |
| N50_full | 24273.4 (5.51) | 24732.7 | 1.86% | - | - | yes |
| N50_hidden | 22614.7 (11.03) | 24732.7 | 8.56% | 23413.4 (ir_d1) | 3.41% | yes |

## Descriptive Headroom Analysis vs Strict Reference (M6)
| cell | strict ref | ref test3 | matched UB | max possible gain | actual gain | headroom closed |
|---|---|---|---|---|---|---|
| N10_full | B6 | 4429.9 | 4827.5 | 8.98% | +4.29% | 47.8% |
| N10_hidden | B6-belief | 3773.0 | 4458.0 | 18.15% | +9.50% | 52.4% |
| N20_full | B6 | 9532.3 | 10065.1 | 5.59% | +3.07% | 54.9% |
| N20_hidden | B6-belief | 8558.7 | 9460.5 | 10.54% | +6.13% | 58.2% |
| N50_full | B6 | 23610.3 | 24732.7 | 4.75% | +2.81% | 59.1% |
| N50_hidden | B6-belief | 21475.0 | 23413.4 | 9.03% | +5.31% | 58.8% |

## 2x2 Probe Attribution Decomposition on Hidden Cells (M7)
| cell | D2P | D2P no-probe | S-HDPO v2 | S-HDPO v2 + probe | probe on D2P | probe on S-HDPO | D2P vs S-HDPO+probe |
|---|---|---|---|---|---|---|---|
| N10_hidden | 4131.6 | 3704.0 | 3784.6 | 3947.1 | +427.6 | +162.4 | +184.5 (+4.68%) |
| N20_hidden | 9083.2 | 8288.4 | 8425.5 | 8833.1 | +794.8 | +407.6 | +250.1 (+2.83%) |
| N50_hidden | 22614.7 | 20972.0 | 21020.1 | 22055.4 | +1642.7 | +1035.3 | +559.3 (+2.54%) |

## Descriptive Component Ablations on `test3` (F2/M1)
| cell | ablation | policy3 | ablation mean | loss (SE) | loss % |
|---|---|---|---|---|---|
| N10_full | P3_raw_ir2 | 4620.1 | 4502.4 | +117.7 (1.23) | 2.55% |
| N10_full | P3_no_trans | 4620.1 | 2663.3 | +1956.8 (5.97) | 42.35% |
| N10_hidden | P3_raw_ir2 | 4131.6 | 2999.4 | +1132.2 (5.30) | 27.40% |
| N10_hidden | P3_no_trans | 4131.6 | 2213.3 | +1918.3 (5.87) | 46.43% |
| N10_hidden | P3_no_probe | 4131.6 | 3704.0 | +427.6 (2.67) | 10.35% |
| N20_full | P3_raw_ir2 | 9824.7 | 9161.3 | +663.4 (4.64) | 6.75% |
| N20_full | P3_no_trans | 9824.7 | 4662.6 | +5162.1 (14.34) | 52.54% |
| N20_hidden | P3_raw_ir2 | 9083.2 | 7253.6 | +1829.6 (10.91) | 20.14% |
| N20_hidden | P3_no_trans | 9083.2 | 3954.8 | +5128.4 (13.89) | 56.46% |
| N20_hidden | P3_no_probe | 9083.2 | 8288.4 | +794.8 (3.85) | 8.75% |
| N50_full | P3_raw_ir2 | 24273.4 | 22587.3 | +1686.2 (14.25) | 6.95% |
| N50_full | P3_no_trans | 24273.4 | 10970.1 | +13303.3 (35.85) | 54.81% |
| N50_hidden | P3_raw_ir2 | 22614.7 | 19101.3 | +3513.4 (25.58) | 15.54% |
| N50_hidden | P3_no_trans | 22614.7 | 9414.3 | +13200.4 (34.15) | 58.37% |
| N50_hidden | P3_no_probe | 22614.7 | 20972.0 | +1642.7 (7.80) | 7.26% |
