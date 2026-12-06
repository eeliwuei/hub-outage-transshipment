# Round-2 upper bounds on the gain of KimNet(N, full obs, kfrac) (`bounds2/`)

Built 2026-12-01/02. Every number is read from `out/*.json` (collected by `collect2.py` in `out/bounds2.json`; this file is written by `make_md.py`). Full observation; the bounds also bound the hidden-observation case. Only train / dev / val paths were used. Splits test and test2 were never used. The decisions are DESIGN_MAIN.md entries B3r2, B3r2-c and B3r2-d.

## Result

The new information-relaxation (IR) bound is valid at N=2 against the converged exact optimum, but the 2% slack target is **not met** at N=2: the reported bound (mean + 1.96 SE) is 3.22% above the optimum at kfrac 0 and 2.03% at kfrac 0.5; the means alone are 2.47% and 1.62% above. The round-1 Lagrangian bound is 8.03% and 3.98% above. For N = 10, 20, 50 the true optimum is unknown, so their slack is not measured: at N >= 10 this is a valid upper bound with UNKNOWN slack, and the gap of a policy to it is NOT an optimality gap (finding B2-1; the pre-set 2% target failed in every cell where the slack could be measured). In hidden-observation cells it is a full-information bound, which a hidden-observation policy need not reach. At N = 3 (kfrac 0; compared with a lattice-DP approximation of the optimum, 993.54) the IR mean is 5.08% and the 95% bound 6.70% above it (SE 0.79% of the mean). So the N=2 slack does not carry over to other networks, and a small slack at N >= 10 must not be assumed.

## Exact optimum at N=2 and the Lagrangian grid (internal checks F3 / F1)

`dp2g.py` is a GPU port of `env/dp2.py` with every integer order 0..QMAX and every integer shipment up to SMAX (tolerance 0.01 on the Odoni bracket). One Bellman step equals `dp2.Joint` on a small grid: max abs difference 0.0 (kfrac 0) and 0.0 (kfrac 0.5).

| kfrac | gain (NMAX,QMAX,SMAX = 400,450,100) | (550,600,140) | (700,800,180) = reported | change of last step | bracket | states shipping at the cap |
|---|---|---|---|---|---|---|
| 0.0 | 803.5432 | 803.5697 | **803.5694** | -0.0003 | [803.5651, 803.5738] | 0.33% of states |
| 0.5 | 878.7760 | 878.7757 | **878.7754** | -0.0002 | [878.7717, 878.7792] | 0.58% of states |

Lagrangian bound at the round-1 multipliers, grid factors 1, 2, 4, 8, 16, 32 (certify_grid.py copy, tolerance 1e-6 relative; this longer ladder was left by the first round-2 attempt; entries B3r2 / B3r2-c say "not recomputed", which is inaccurate in wording):

| kfrac | ladder | last step | converged | slack vs exact |
|---|---|---|---|---|
| 0.0 | 1x 867.4900, 2x 867.9915, 4x 868.0603, 8x 868.0603, 16x 868.0603, 32x 868.0603 | -5.0e-06 | True | 8.03% |
| 0.5 | 1x 913.7796, 2x 913.7799, 4x 913.7799, 8x 913.7799, 16x 913.7799, 32x 913.7799 | -3.6e-07 | True | 3.98% |

## The new bound: information relaxation with a dual penalty

### Proof sketch of validity

Model: full state s = (I, e), e the exact exogenous Markov chain (regime, hub state), integer stock; a stationary optimal policy pi (a policy with infinite mean stock has reward -infinity because of holding costs, so finite mean stock can be assumed). Let V(s) = sum_i v_i(I_i, e_i) be ANY function with at most linear growth, and

    phi(s, a) = rbar(s, a) + E[V(s') | s, a] - V(s),     rbar = expected one-period reward.

1. With s_0 ~ the stationary law of pi, E sum_{t<T} phi(s_t, a_t) = T g_pi (the telescoping sum has zero mean because E V(s_0) = E V(s_T)). The expectation E[V(s') | s, a] is computed exactly from the exact demand / loss / exo laws (pmfs and the exo matrix), so the penalty z_t = r_t + V(s_{t+1}) - E[...] has conditional mean zero for every non-anticipative policy. Hence g_pi <= (1/T) E max over I_0 >= 0 and all a_0..a_{T-1} of sum_t phi, where the inner maximisation knows the whole exogenous path omega (demand, loss, regime, hubs) and may start at any stock. This is (Brown, Smith & Sun 2010) and is valid for any V.
2. Relaxation: the free initial stock and the knowledge of omega only increase the maximum, so the right side is >= the value under every policy started from the stationary law. It is an upper bound on the GAIN (long-run mean per period), not on the 260-period episode mean. A finite T only adds a nonnegative O(1/T) bonus (the free start).
3. Per path, the coupling between retailers is shipments (x_ij >= 0, o_i = sum_j x_ij, n_j = sum_i x_ij, cost c_ij). For any prices alpha_{t,i} and beta_{t,j} = min_{i != j}(alpha_{t,i} + c_ij): -sum c_ij x_ij <= sum_i alpha_i o_i - sum_j beta_j n_j, so the joint maximum is at most the sum over retailers of 1-D dynamic programs (weak duality). Prices are optimised per path by subgradient steps; any prices are valid.
4. Stock grid. Each retailer is solved on a common integer grid 0..NCY with the value extended linearly beyond the top (slope from the round-1 no-arbitrage function W, prices projected onto the set where a stored unit cannot earn a profit). The linear continuation is exact when the check below holds; the numerical checks are in the next section and are **not a proof of the tail**.
5. Statistical part: paths are drawn from the stationary law (env sampler after 1500 discarded periods; TV distance to the exact stationary exo law 1.0e-11 (start_tv in the logs)), V is chosen on dev paths, and the reported bound is mean + 1.96 SE over val paths, plus the increase of the mean (if any) on the doubled grid. This is a 95% confidence statement, not a deterministic bound.

### Numerical checks and their limits

* V tables: piecewise linear (knots every 5 s_i) on 0..400 s_i, trained on TRAIN paths (convex objective), one- and two-stage (V_a, then V_b / V_c). Pricing iterations per path: 150-400 Adam subgradient steps.
* "lin_err" is the largest deviation of the top 10 increments of the per-retailer value from the assumed tail slope. It is not small (column below): the linear tail is not exact at the grid top for some (t, path), so the tail is a numerical approximation. The check that matters is the ladder: at the final prices the per-path problem is re-solved on a grid twice as large; the mean changes by at most the amount in the column "ladder increase" (added to the bound).
* N=2 joint (undecomposed) perfect-information DP on the same penalty (`jointdp2.py`): on 32 dev paths of T=260 the joint mean is 827.86 and the decomposed bound on the same V and paths is 831.37 (restriction at the joint grid top; diagnostic only). So at N=2 the decomposition costs little and most of the N=2 slack comes from the separable V and the path information.

* Pathwise domination test (`domcheck.py`, N=10, kfrac 0, 8 dev paths, T=260): the penalised value of 4 policies (order-up-to rules, far from optimal, so this is a weak test), recomputed by independent numpy code from the pmfs, is below the per-path dual on every path: violations [0, 0, 0, 0], smallest gap (total over the path) [458933.1, 441275.0, 637738.7, 318384.3].
* Pathwise domination test (`domcheck.py`, N=2, kfrac 0, 16 dev paths, T=520): the penalised value of 5 policies (first: the exact-DP table policy of env/dp2, mean penalised value 797.8 against dual mean 826.6 per period; the others are order-up-to rules), recomputed by independent numpy code from the pmfs, is below the per-path dual on every path: violations [0, 0, 0, 0, 0], smallest gap (total over the path) [5463.8, 176535.0, 129621.3, 159152.4, 137572.1].

## Table (reported bound = mean + 1.96 SE + ladder increase; gain per period)

| N | kfrac | V | val paths | T | mean | SE (% of mean) | IR UB 95% | control-variate mean | ladder increase | lin_err max | round-1 Lagrangian | IR vs Lagrangian | finished |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.0 | `v2_N2_k0.0_np64_it400_T520_k5_b` | 192 | 1040 | 823.40 | 2.28 (0.277%) | **829.42** | 827.81 | 0.0062 (max per-path change 0.242) | 2.00 | 868.06 | -4.45% | yes |
| 2 | 0.5 | `v2_N2_k0.5_np64_it400_T520_k5_b` | 96 | 1040 | 893.01 | 1.47 (0.165%) | **896.62** | 895.71 | 0.0000 (max per-path change 2.27e-13) | 1.60 | 913.78 | -1.88% | yes |
| 10 | 0.0 | `v2_N10_k0.0_np128_it200_T260_k5_c` | 160 | 1040 | 4803.26 | 12.33 (0.257%) | **4827.52** | 4785.21 | 0.0871 (max per-path change 1.78) | 4.21 | 5078.39 | -4.94% | yes |
| 10 | 0.5 | `v2_N10_k0.5_np32_it300_T260_k5_a` | 32 | 1040 | 5203.94 | 13.91 (0.267%) | **5231.21** | 5195.32 | 0.0000 (max per-path change 9.09e-13) | 2.94 | 5363.49 | -2.47% | yes |
| 20 | 0.0 | `v2_N20_k0.0_np128_it200_T260_k5_c` | 32 | 1040 | 10013.75 | 26.19 (0.262%) | **10065.08** | 10020.68 | 0.0000 (max per-path change 1.82e-12) | 0.77 | 10319.52 | -2.47% | yes |
| 20 | 0.5 | `v2_N20_k0.5_np32_it300_T260_k5_a` | 16 | 1040 | 10235.51 | 16.76 (0.164%) | **10268.36** | 10211.99 | 0.0000 (max per-path change 0) | 0.68 | 10435.60 | -1.60% | yes |
| 50 | 0.0 | `v2_N50_k0.0_np64_it150_T260_k5_c` | 16 | 1040 | 24692.38 | 20.55 (0.083%) | **24732.66** | 24700.32 | 0.0000 (max per-path change 0) | 0.23 | 25064.82 | -1.33% | yes |
| 50 | 0.5 | `v2_N50_k0.5_np16_it200_T260_k5_a` | 8 | 1040 | 24849.32 | 15.90 (0.064%) | **24884.29** | 24858.60 | 0.0000 (max per-path change 0) | 0.16 | 25116.27 | -0.92% | yes |

SE target (<= 0.3% of the mean) is met in every finished cell of this table (not in the N = 3 check). The control-variate column regresses the path values on 5 exogenous features with known stationary means; the reported bound is the larger of the plain and the control-variate estimate (rule in B3r2-c). At N=2 kfrac 0 the val paths had less outage time than the stationary law.

With few val paths the normal 1.96 is too small; the same bound with the Student-t quantile (plain mean): N10_k0.5 (n=32): 5232.31, N20_k0.0 (n=32): 10067.16, N20_k0.5 (n=16): 10271.23, N50_k0.0 (n=16): 24736.18, N50_k0.5 (n=8): 24886.92. The reported column uses 1.96 as the protocol prescribes.

### Validation at N=2 (exact optimum of the first table)

| kfrac | exact | IR mean | IR UB 95% | valid (UB and mean >= exact) | slack of mean | slack of UB | target <= 2% |
|---|---|---|---|---|---|---|---|
| 0.0 | 803.569 | 823.40 | 829.42 | True | 2.47% | 3.22% | NOT met |
| 0.5 | 878.775 | 893.01 | 896.62 | True | 1.62% | 2.03% | NOT met |

## Second validation point: N = 3, kfrac 0 (one hub, sizes 1.163, 1.997, 0.845)

N = 3 has one hub and 6 exogenous states, so a DP on a coarse stock lattice is affordable (`dp_coarse.py`): orders, shipments and stocks are multiples of DL, demand and loss are the exact integer laws, the next stock is rounded to the two neighbouring lattice points with mean-preserving random rounding (linear interpolation of V), cap 400 s_i, shipments <= 100. It is an approximation, not an exact DP and not a bound; its error is measured at N=2 (all lattice errors are negative there and shrink with DL).

| lattice DP | gain | bracket | N=2 exact (dp2g) | error |
|---|---|---|---|---|
| N2_DL10 | 802.814 | [802.789, 802.838] | 803.569 | -0.756 (-0.094%) |
| N2_DL5 | 803.101 | [803.077, 803.126] | 803.569 | -0.468 (-0.058%) |
| N2_DL2 | 803.500 | [803.475, 803.524] | 803.569 | -0.070 (-0.009%) |
| N3_DL10 | 993.157 | [993.107, 993.207] | (no exact) | - |
| N3_DL5 | 993.495 | [993.445, 993.544] | (no exact) | - |
| N3_DL4 | 993.541 | [993.492, 993.591] | (no exact) | - |

Sensitivity of the lattice DP to its caps (DL = 10; run names hold cap and shipment cap): dpc_N2_k0.0_DL10_cap400_s100_rechk: 802.814, dpc_N2_k0.0_DL10_cap550_s180_chk: 802.856, dpc_N3_k0.0_DL10_cap400_s100_rechk: 993.157, dpc_N3_k0.0_DL10_cap400_s200_smaxchk: 993.157, dpc_N3_k0.0_DL10_cap550_s100_capchk: 993.572.

IR bound at N=3 (V `v2_N3_k0.0_np64_it400_T520_k5_b`, 192 val paths): mean 1044.03 (SE 8.22), UB 95% 1060.15; against the DL=4 lattice optimum 993.54: slack of the mean 5.08%, slack of the UB 6.70%. Lagrangian UB (1x / 1.5x grid, no larger ladder) 1219.88, slack 22.78%. If the lattice error at N=3 is like that at N=2 (first table: negative, shrinking with DL), these slacks are slightly overstated. N=3 is not a cell of the design; it is used only for this check.

N = 4 (also 6 exogenous states) was not attempted. A rough estimate for the same code at DL=10 is 2.4 million lattice points per exo state and several thousand shipment vectors, which is probably affordable but needs a general transport-cost routine; so N=4 is not shown to be infeasible. An EXACT integer-stock DP at N=3 (about 125 million stock points per exo state at cap 400 s_i, with a joint order maximisation) was not attempted either.

## All IR evaluation runs (every val / dev run of ir2, nothing dropped)

| run | split | paths | T | mean | SE | used in the table |
|---|---|---|---|---|---|---|
| `ir2_dev_N10_k0.0_lagr_np16_it20_T260_nb2.2_t` | dev | 16 | 260 | 4953.43 | 20.88 | dev comparison / diagnostic |
| `ir2_dev_N10_k0.0_v2_N10_k0.0_np128_it200_T260_k5_c_np16_it150_T520_nb2.2_cmpC` | dev | 16 | 520 | 4801.75 | 61.41 | dev comparison / diagnostic |
| `ir2_dev_N10_k0.0_v2_N10_k0.0_np32_it300_T260_k5_a_np16_it150_T520_nb2.2_cmpA` | dev | 16 | 520 | 4803.92 | 60.91 | dev comparison / diagnostic |
| `ir2_dev_N20_k0.0_v2_N20_k0.0_np128_it200_T260_k5_c_np16_it150_T520_nb2.2_cmpC` | dev | 16 | 520 | 10028.94 | 44.52 | dev comparison / diagnostic |
| `ir2_dev_N20_k0.0_v2_N20_k0.0_np32_it300_T260_k5_a_np16_it150_T520_nb2.2_cmpA` | dev | 16 | 520 | 10038.00 | 43.41 | dev comparison / diagnostic |
| `ir2_dev_N2_k0.0_lagr_np32_it0_T260_nb2.2_a0` | dev | 32 | 260 | 868.11 | 0.08 | dev comparison / diagnostic |
| `ir2_dev_N2_k0.0_lagr_np32_it200_T260_nb2.2_a1` | dev | 32 | 260 | 833.69 | 8.07 | dev comparison / diagnostic |
| `ir2_dev_N2_k0.0_v2_N2_k0.0_np64_it300_T260_k5_a_np32_it150_T1040_nb2.2_cmpa` | dev | 32 | 1040 | 831.09 | 3.90 | dev comparison / diagnostic |
| `ir2_dev_N2_k0.0_v2_N2_k0.0_np64_it300_T260_k5_a_np32_it200_T260_nb2.2_d1` | dev | 32 | 260 | 831.37 | 8.33 | dev comparison / diagnostic |
| `ir2_dev_N2_k0.0_v2_N2_k0.0_np64_it300_T260_k5_a_np32_it200_T520_nb2.2_d2` | dev | 32 | 520 | 827.62 | 6.77 | dev comparison / diagnostic |
| `ir2_dev_N2_k0.0_v2_N2_k0.0_np64_it400_T520_k5_b_np32_it150_T1040_nb2.2_cmpb` | dev | 32 | 1040 | 830.79 | 3.93 | dev comparison / diagnostic |
| `ir2_dev_N2_k0.5_v2_N2_k0.5_np64_it300_T260_k5_a_np32_it150_T1040_nb2.2_cmpa` | dev | 32 | 1040 | 896.97 | 1.70 | dev comparison / diagnostic |
| `ir2_dev_N2_k0.5_v2_N2_k0.5_np64_it400_T520_k5_b_np32_it150_T1040_nb2.2_cmpb` | dev | 32 | 1040 | 896.82 | 1.71 | dev comparison / diagnostic |
| `ir2_dev_N3_k0.0_v2_N3_k0.0_np64_it300_T260_k5_a_np32_it150_T1040_nb2.2_cmpa` | dev | 32 | 1040 | 1082.80 | 11.46 | dev comparison / diagnostic |
| `ir2_dev_N3_k0.0_v2_N3_k0.0_np64_it400_T520_k5_b_np32_it150_T1040_nb2.2_cmpb` | dev | 32 | 1040 | 1080.82 | 11.61 | dev comparison / diagnostic |
| `ir2_dev_N50_k0.0_lagr_np8_it100_T520_nb2.2_cmpl` | dev | 8 | 520 | 24696.76 | 51.10 | dev comparison / diagnostic |
| `ir2_dev_N50_k0.0_lagr_np8_it3_T260_nb2.2_t` | dev | 8 | 260 | 24966.50 | 17.72 | dev comparison / diagnostic |
| `ir2_dev_N50_k0.0_v2_N50_k0.0_np16_it200_T260_k5_a_np8_it100_T520_nb2.2_cmpa` | dev | 8 | 520 | 24711.09 | 51.87 | dev comparison / diagnostic |
| `ir2_dev_N50_k0.0_v2_N50_k0.0_np16_it200_T260_k5_a_np8_it150_T520_nb2.2_cmpA` | dev | 8 | 520 | 24701.67 | 54.16 | dev comparison / diagnostic |
| `ir2_dev_N50_k0.0_v2_N50_k0.0_np64_it150_T260_k5_c_np8_it150_T520_nb2.2_cmpC` | dev | 8 | 520 | 24669.98 | 53.58 | dev comparison / diagnostic |
| `ir2_val_N10_k0.0_v2_N10_k0.0_np128_it200_T260_k5_c_np32_it200_T1040_nb2.2_q0` | val | 32 | 1040 | 4803.42 | 30.64 | yes |
| `ir2_val_N10_k0.0_v2_N10_k0.0_np128_it200_T260_k5_c_np32_it200_T1040_nb2.2_q1` | val | 32 | 1040 | 4795.96 | 30.43 | yes |
| `ir2_val_N10_k0.0_v2_N10_k0.0_np128_it200_T260_k5_c_np32_it200_T1040_nb2.2_q2` | val | 32 | 1040 | 4823.10 | 23.50 | yes |
| `ir2_val_N10_k0.0_v2_N10_k0.0_np128_it200_T260_k5_c_np32_it200_T1040_nb2.2_q3` | val | 32 | 1040 | 4747.06 | 32.01 | yes |
| `ir2_val_N10_k0.0_v2_N10_k0.0_np128_it200_T260_k5_c_np32_it200_T1040_nb2.2_q4` | val | 32 | 1040 | 4846.75 | 16.81 | yes |
| `ir2_val_N10_k0.0_v2_N10_k0.0_np32_it300_T260_k5_a_np32_it200_T1040_nb2.2_p2` | val | 32 | 1040 | 4805.78 | 30.56 | no (superseded V_a) |
| `ir2_val_N10_k0.5_v2_N10_k0.5_np32_it300_T260_k5_a_np32_it200_T1040_nb2.2_p2` | val | 32 | 1040 | 5203.94 | 13.91 | yes |
| `ir2_val_N20_k0.0_v2_N20_k0.0_np128_it200_T260_k5_c_np16_it200_T1040_nb2.2_q0` | val | 16 | 1040 | 10035.78 | 31.77 | yes |
| `ir2_val_N20_k0.0_v2_N20_k0.0_np128_it200_T260_k5_c_np16_it200_T1040_nb2.2_q1` | val | 16 | 1040 | 9991.72 | 41.95 | yes |
| `ir2_val_N20_k0.0_v2_N20_k0.0_np32_it300_T260_k5_a_np16_it200_T1040_nb2.2_p2` | val | 16 | 1040 | 10041.96 | 31.25 | no (superseded V_a) |
| `ir2_val_N20_k0.5_v2_N20_k0.5_np32_it300_T260_k5_a_np16_it200_T1040_nb2.2_p2` | val | 16 | 1040 | 10235.51 | 16.76 | yes |
| `ir2_val_N2_k0.0_v2_N2_k0.0_np64_it300_T260_k5_a_np96_it250_T1040_nb2.2_p1` | val | 96 | 1040 | 821.88 | 3.43 | no (superseded V_a) |
| `ir2_val_N2_k0.0_v2_N2_k0.0_np64_it400_T520_k5_b_np96_it250_T1040_nb2.2_f1` | val | 96 | 1040 | 821.51 | 3.44 | yes |
| `ir2_val_N2_k0.0_v2_N2_k0.0_np64_it400_T520_k5_b_np96_it250_T1040_nb2.2_f2` | val | 96 | 1040 | 825.29 | 2.99 | yes |
| `ir2_val_N2_k0.5_v2_N2_k0.5_np64_it300_T260_k5_a_np96_it250_T1040_nb2.2_p1` | val | 96 | 1040 | 893.18 | 1.48 | no (superseded V_a) |
| `ir2_val_N2_k0.5_v2_N2_k0.5_np64_it400_T520_k5_b_np96_it250_T1040_nb2.2_f1` | val | 96 | 1040 | 893.01 | 1.47 | yes |
| `ir2_val_N3_k0.0_v2_N3_k0.0_np64_it400_T520_k5_b_np96_it250_T1040_nb2.2_f1` | val | 96 | 1040 | 1038.26 | 12.34 | yes |
| `ir2_val_N3_k0.0_v2_N3_k0.0_np64_it400_T520_k5_b_np96_it250_T1040_nb2.2_f2` | val | 96 | 1040 | 1049.81 | 10.90 | yes |
| `ir2_val_N50_k0.0_v2_N50_k0.0_np16_it200_T260_k5_a_np8_it200_T1040_nb2.2_p2` | val | 8 | 1040 | 24742.12 | 22.47 | no (superseded V_a) |
| `ir2_val_N50_k0.0_v2_N50_k0.0_np64_it150_T260_k5_c_np8_it200_T1040_nb2.2_q0` | val | 8 | 1040 | 24719.84 | 23.08 | yes |
| `ir2_val_N50_k0.0_v2_N50_k0.0_np64_it150_T260_k5_c_np8_it200_T1040_nb2.2_q1` | val | 8 | 1040 | 24664.91 | 32.59 | yes |
| `ir2_val_N50_k0.5_v2_N50_k0.5_np16_it200_T260_k5_a_np8_it200_T1040_nb2.2_p2` | val | 8 | 1040 | 24849.32 | 15.90 | yes |

V choice on dev, N10: dev a 4803.918566361104 c 4801.745275602157 -> out/v2_N10_k0.0_np128_it200_T260_k5_c.npz (rule: lower dev mean)

V choice on dev, N20: dev a 10037.99826729138 c 10028.937711465698 -> out/v2_N20_k0.0_np128_it200_T260_k5_c.npz (rule: lower dev mean)

V choice on dev, N50: dev a 24701.668664217505 c 24669.980793398943 -> out/v2_N50_k0.0_np64_it150_T260_k5_c.npz (rule: lower dev mean)

V choice on dev, N3: dev a 1082.7953367566067 b 1080.8151615727272 -> out/v2_N3_k0.0_np64_it400_T520_k5_b.npz

V choice on dev, N2 kfrac 0.5: dev a 896.970664010413 b 896.8179033507545 -> out/v2_N2_k0.5_np64_it400_T520_k5_b.npz

V choice on dev, N2 kfrac 0: dev a 831.0862 b 830.7903 -> out/v2_N2_k0.0_np64_it400_T520_k5_b.npz (rule: lower dev mean)

## Path accounting

| split | paths generated | path-periods incl. burn-in |
|---|---|---|
| dev | 1768 | 1,772,800 |
| train | 3152 | 2,851,840 |
| val | 1072 | 2,722,880 |

128 run logs. planned paths from log headers (an aborted run is counted at its planned size); checks (3 paths), the jointdp2 diagnostic (32 dev paths) and the timing of dp runs are not included; the first N=50 kfrac 0.5 val attempt (8 paths) had its log overwritten by the restart and is added: +8 val paths. The killed first N=3 V_b training (64 train paths, log overwritten) and domcheck.py (dev: 16 + 16 paths at N=2 plus one killed repeat, 8 at N=10; 4-5 simple policies per path) are NOT in these counts. Every run uses exogenous paths only: the only simulated policies are those of domcheck.py (custom loop); the episode counter of the env is not used.

## Not done / limits

* The per-path price iterations are stopped at 200-250 steps, not converged: e.g. in the first N=10 kfrac 0 val batch the mean still fell by 2.4 (0.05%) over the last 20 steps (log). More steps would lower the bounds a little; any stopping point is valid.
* N = 3 slack is far above 2% (see Result); the cause was not isolated. The separable penalty V cannot represent the joint value of the network stock during an outage of the only hub; this is a hypothesis, not tested.
* Slack <= 2% is **not** met at N=2 (kfrac 0: 3.22%, kfrac 0.5: 2.03% by the 95% bound).
* The tail of the per-path stock grid is checked by a x2 ladder, not proved (see lin_err).
* The slack at N = 10, 20, 50 is not known; the only validated cells are N=2 (exact) and N=3 (lattice DP). Whether the N>=10 bounds are tight is not established here.
* State-dependent Lagrange multipliers (indexed by exo state and network stock): not done (B3r2-c). A network-stock index would break the per-retailer split; not tried.
* kfrac 0.5 (secondary) for N >= 10 uses V_a only, one val batch; N = 50 kfrac 0.5 has 8 val paths.
* V_c / V_b continuations use more training paths, chosen on dev; no test or test2 path was used anywhere.
* IR bounds are on the gain. They are not bounds on the 260-period episode mean; see BOUND.md for the warm-up loophole.
* Superseded first-attempt code (irp.py, irpo.py, irpn.py) and its outputs are not reported (DESIGN_MAIN.md B3r2).
