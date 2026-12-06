# Upper bounds for KimNet(N, full obs, kfrac) (`bounds/`)

Built 2026-11-29/30. Design Section 2. Every number here is read from `out/*.json` (collected in
`out/bounds.json` by `collect.py`). Full observation; the bounds also bound the hidden case.

## What is bounded

* **Lagrangian UB** bounds the **long-run mean reward per period (gain)** of every policy. It is the bound to
  use. It is not a bound on the 260-period episodic mean that `evaluate()` returns. That mean can be pushed up by
  free orders in the unscored warm-up (issue B-bounds-1: +5.3 per period at N=2 for 100 free units)
  and by running stock down at the end. For a policy that does not use the clock, the episodic mean is close to
  its gain (N=2 exact DP policy: episodic 805.74 (SE 2.14, 4,000 val episodes) vs gain 803.27; `exact_sim` in bounds.json).
* **IR UB** (information relaxation) bounds the **episodic env metric** of every policy, including ones that
  exploit the warm-up. It is a sample mean (SE given).
* **No-outage UB** bounds the gain. **No-transshipment optimum** is an exact lower reference (achieved by a
  policy; its simulated value is shown).

## Table (mean reward per period)

| N | kfrac | Lagrangian UB (gain) | IR UB (mean, SE) | no-outage UB | no-transship optimum | best policy sim (SE) | exact |
|---|---|---|---|---|---|---|---|
| 2 | 0.0 | 868.1 | 1023.9 (3.07) | 974.5 | 494.0 | 752.2 (3.34) | 803.269 |
| 2 | 0.5 | 913.8 | 1036.9 (2.34) | 974.5 | 714.5 | 834.4 (1.94) | 878.609 |
| 5 | 0.0 | 1846.1 | 2791.0 (47.74) | 2891.6 | 1473.5 | 1488.7 (16.62) | - |
| 5 | 0.5 | 2337.0 | 2950.3 (27.02) | 2891.6 | 2135.7 | 2143.3 (9.24) | - |
| 10 | 0.0 | 5078.4 | 6085.4 (40.93) | 5754.0 | 2927.6 | 4334.1 (19.35) | - |
| 10 | 0.5 | 5363.5 | 6158.7 (28.60) | 5754.0 | 4230.9 | 4905.1 (11.22) | - |
| 20 | 0.0 | 10319.5 | 11462.5 (44.42) | 10743.9 | 5464.8 | 8888.3 (34.65) | - |
| 20 | 0.5 | 10435.6 | 11550.6 (33.40) | 10743.9 | 7911.1 | 9490.3 (28.86) | - |
| 50 | 0.0 | 25064.8 | 27545.6 (83.03) | 25595.6 | 12999.5 | 21709.0 (76.93) | - |
| 50 | 0.5 | 25116.3 | 27678.5 (67.03) | 25595.6 | 18827.3 | 23836.7 (28.36) | - |

Lower references simulated on the val split (NT, LAG, LAGD: 4,000 episodes at N=2, 2,000 at N=5 and 10, 1,000 at
N >= 20; POOL: 2,000 at N <= 10, 1,000 at N >= 20):
NT = exact no-transshipment tables; POOL = tuned pooling rule on top of NT (`pool.py`, 60-point grid on the
train split); LAG / LAGD = Lagrangian heuristic built from the bound's own tables (`heur.py`).

| N | kfrac | NT (SE) | POOL (SE) [cd, ck, cx] | LAG (SE) | LAGD (SE) |
|---|---|---|---|---|---|
| 2 | 0.0 | 493.8 (3.28) | 752.2 (3.34) [3.0, 0.25, 0.25] | 554.4 (3.74) | 539.3 (3.92) |
| 2 | 0.5 | 714.5 (1.88) | 834.4 (1.94) [2.0, 0.25, 0.25] | 809.6 (1.64) | 795.7 (1.82) |
| 5 | 0.0 | 1488.7 (16.62) | 1488.7 (16.62) [1.5, 0.25, 0.25] | 1425.9 (16.73) | 1401.2 (16.88) |
| 5 | 0.5 | 2143.3 (9.24) | 2143.3 (9.24) [1.5, 0.25, 0.25] | 2091.6 (8.63) | 2058.2 (8.89) |
| 10 | 0.0 | 2940.9 (27.41) | 4334.1 (19.35) [3.0, 0.25, 0.25] | 3079.7 (31.29) | 3037.6 (32.04) |
| 10 | 0.5 | 4235.1 (15.51) | 4905.1 (11.22) [1.5, 0.25, 0.25] | 4444.1 (16.68) | 4391.6 (17.63) |
| 20 | 0.0 | 5459.2 (63.45) | 8888.3 (34.65) [2.0, 0.25, 0.25] | 7636.6 (74.62) | 7713.6 (75.06) |
| 20 | 0.5 | 7905.8 (35.82) | 9487.3 (20.58) [1.5, 0.25, 0.25] | 9490.3 (28.86) | 9489.9 (29.68) |
| 50 | 0.0 | 12958.1 (137.03) | 21620.5 (75.30) [2.0, 0.25, 0.25] | 21208.0 (74.55) | 21709.0 (76.93) |
| 50 | 0.5 | 18798.6 (78.20) | 22700.3 (46.16) [1.5, 0.25, 0.25] | 23773.7 (27.83) | 23836.7 (28.36) |

## Validation

* N=2 (exact DP, `env/dp2.py`):
  * kfrac 0: Lagrangian UB 868.06 >= exact gain 803.269 (bracket top 803.279). Slack 64.78 (8.1%). (Before the 2026-11-30 fix: 867.86, slack 64.58; see 'Grid ladder' below.)
  * kfrac 0.5: Lagrangian UB 913.78 >= exact gain 878.609 (top 878.619). Slack 35.16 (4.0%).
  * IR: 1023.9 (SE 3.07) and 1036.9 (SE 2.34). Slack 27.5% and 18.0% over the exact gain. Both far above the
    exact policy's simulated episodic mean (805.74, SE 2.14, and 879.47, SE 1.20; 4,000 val episodes).
  * No-outage UB 974.5 is above both.
  * Single-retailer subproblem without a market reproduces `dp2.py single`: 2 x gain = 493.985 at kfrac 0
    (dp2 with order cap 450: 493.985; with cap 300: 493.640) and 714.469 at kfrac 0.5 (dp2: 714.165 on its
    coarser small-order grid). These are copied into `N2_single_retailer_check` in bounds.json. Our grid uses every integer order, so it is slightly higher, as expected.
* Every Lagrangian UB is above every simulated policy reward in this folder (`check_bound_above_best_sim` in
  bounds.json, all true). Every no-transshipment gain agrees with its simulation within 2 SE.
* **Grid ladder (fixed 2026-11-30, fix bounds-F1).** The truncated DP discards stock above NMAX, so it is a
  restriction of the relaxation and its value can only grow with the grid. The old rule "report max(UB, UB on a
  1.5x grid)" was therefore not a certificate: at N=2 kfrac 0 it gave 867.86, below the value on larger grids.
  `certify_grid.py` now re-solves every cell at its stored multipliers on grids 1x, 2x, 4x, ... (stock NMAX =
  400 f s_i, order range 300 f s_i, RVI tolerance 5e-4 on the Odoni upper bracket) until the last doubling changes
  the bound by less than 2e-5 of its value. The reported Lagrangian UB is the value on the largest grid
  (`out/grid_N*_k*_lagr_N*_k*.json`, collected as `lagrangian_gain_UB` in bounds.json; the old value is kept as
  `lagrangian_gain_UB_old_max_rule`). This is a numerical convergence check, not a proof of the tail.

| N | kfrac | old (max rule) | ladder | last step | converged |
|---|---|---|---|---|---|
| 2 | 0.0 | 867.860 | 1x: 867.490, 2x: 867.992, 4x: 868.061, 8x: 868.061, 16x: 868.061 | -0.0002 | True |
| 2 | 0.5 | 913.781 | 1x: 913.780, 2x: 913.781, 4x: 913.781 | -0.0001 | True |
| 5 | 0.0 | 1844.936 | 1x: 1843.079, 2x: 1845.482, 4x: 1846.033, 8x: 1846.107, 16x: 1846.108 | +0.0006 | True |
| 5 | 0.5 | 2336.717 | 1x: 2336.333, 2x: 2336.844, 4x: 2336.949, 8x: 2336.951 | +0.0015 | True |
| 10 | 0.0 | 5078.323 | 1x: 5077.959, 2x: 5078.384, 4x: 5078.389 | +0.0044 | True |
| 10 | 0.5 | 5363.494 | 1x: 5363.490, 2x: 5363.493, 4x: 5363.493 | -0.0000 | True |
| 20 | 0.0 | 10319.583 | 1x: 10319.508, 2x: 10319.519, 4x: 10319.520 | +0.0007 | True |
| 20 | 0.5 | 10435.669 | 1x: 10435.597, 2x: 10435.602, 4x: 10435.603 | +0.0011 | True |
| 50 | 0.0 | 25064.834 | 1x: 25064.824, 2x: 25064.823 | -0.0004 | True |
| 50 | 0.5 | 25116.280 | 1x: 25116.269, 2x: 25116.269 | -0.0002 | True |

  The N=2 kfrac 0 value converges at 868.061 (4x, 8x and 16x agree to 1e-4), confirming an
  independent DP (868.061 at 5x). N=5 kfrac 0 moved by +1.17 against the old rule; every other cell by at most
  +0.07, and at N=20 and N=50 the new values are slightly LOWER than the old ones (by up to 0.07) because the
  tighter RVI tolerance gives a tighter upper bracket. The no-arbitrage margin of the multiplier search was not
  changed (lagr.py now accepts B_HMARGIN, default 1e-3 as before); with the ladder converged it was not needed.
  No-arbitrage condition holds at every reported multiplier (max violation -0.001 <= 0).
* An earlier version of the multiplier search had no no-arbitrage constraint. It produced smaller numbers that
  were NOT bounds (at N=5 stock piled up at the grid cap, to be sold at the outage price). Those files were
  overwritten, so their values are not reported.
* N=3 exact DP: **not done**. A joint integer DP at N=3 (three stocks up to ~300, 6 exogenous states,
  shipments on 6 arcs) did not fit the time budget, and a coarse grid would give only a lower value, not the
  optimum. So the bounds are validated against an exact optimum only at N=2. At N >= 5 they are checked only
  against simulated policies and by the grid tests.

## Tightness

Gap of the Lagrangian UB over the best simulated policy, as a share of the UB (`lagrangian_gain_UB_gap_to_best_sim_rel`).
The true optimum lies between the two numbers, so this is the largest possible slack of the bound and the largest
possible optimality gap of the best policy.

| N | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|
| kfrac 0 | 13.3% | 19.4% | 14.7% | 13.9% | 13.4% |
| kfrac 0.5 | 8.7% | 8.3% | 8.6% | 9.1% | 5.1% |

* Where the optimum is known (N=2) the bound itself is 8.1% (kfrac 0) and 4.0% (kfrac 0.5) above it, and the
  best simple policy (POOL) is 6.4% and 5.0% below it. So at N=2 the bound's slack is 56% (kfrac 0) and 44% (kfrac 0.5) of the UB-to-policy gap.
* The IR bound is much looser at every N (14-47% above the best policy; 27.5% / 18.0% above the N=2 optimum).
  It removes all demand uncertainty. Its only use is as an independent check and as a bound on the episodic
  metric including the warm-up loophole.
* The no-outage bound is above the Lagrangian bound in every cell (at N=50 by only 2.1%). So at large N the
  price relaxation removes almost all of the outage cost. Reason: whenever some hub is up, the no-arbitrage
  condition keeps the pool price near the order cost (lambda 11.0-12.3 at N=50, `lam` in the json), so a
  retailer under a down hub can buy any amount at about 12-13.5 in the same period. In the real network the
  units must already sit in a neighbour's beginning stock and pay the real CT_ij (mean 4.0, the relaxation
  charges about the nearest-neighbour cost). This is where the slack comes from.
* Consequence for the pre-registered criterion (b) (gap to the validated bound <= 5% in 4 of 6 primary cells,
  N in {10, 20, 50}, kfrac 0): the best policy here is 13-15% below the bound in those cells, and the bound is
  8% loose even at N=2. A method would have to beat POOL/LAGD by about 9-10% before (b) can hold through this
  bound. The N=2 exact route of (b) is unaffected.
* kfrac 0.5 cells are tighter (5-9%) because outages cost less, so the relaxation's error is smaller.

How to read a policy against the bound: compare its long-run mean (or its val episodic mean if it does not use
the clock; the difference was 2.5 (1.1 SE) at N=2) with the Lagrangian UB. A policy whose episodic mean exceeds the UB
by more than a few SE is either exploiting the warm-up (B-bounds-1) or there is a bug.

## Files

| file | content |
|---|---|
| `model.py` | per-retailer pmfs of round(s Z), exogenous spaces (full pattern for G <= 4, exact lumped (regime, #down, own) chain for G = 10), grids |
| `sub.py` | single-retailer relaxed DP: Bellman operator (all integer orders, pool trade), RVI with Odoni bracket, stationary law, episodic version |
| `certify_grid.py` | grid ladder at the stored multipliers -> `out/grid_N*_k*_lagr_N*_k*.json` (fix bounds-F1) |
| `episodic_check.py` | finite-horizon (260-period) Lagrangian at the stored multipliers, free start stock and start 30 -> `out/episodic_N2_k*.json` (fix bounds-F2) |
| `lagr.py` | multiplier search (cutting planes + trust region + no-arbitrage cuts), certification on all retailers and on a 1.5x grid (superseded by `certify_grid.py`); no-transshipment optimum; no-outage bound -> `out/lagr_N*_k*.json`, `_tables.npz`, `.log` |
| `ir.py` | information relaxation MIP per path -> `out/ir_N*_k*.json` |
| `heur.py`, `pool.py` | lower references simulated in the env -> `out/heur_*.json`, `out/pool_*.json` |
| `warmup_loophole.py` | size of the warm-up loophole -> `out/warmup_loophole.json` |
| `collect.py` | -> `out/bounds.json` and the table above |
| `out/lagr_N20_k0.0_surrogate.*`, `out/lagr_N2_k*_n800_q600.*` | first-phase N=20 run (subset search), N=2 2x-grid runs |

## Not done / limitations

* No exact optimum beyond N = 2; no N = 3 DP.
* The truncation of the stock grid is checked numerically (grid ladder to convergence, `certify_grid.py`), not proved.
* The integrality argument (Step 5 below) is a sketch.
* Multipliers: N = 50 used the subset surrogate only (12 of 50 retailers in the search, all 50 in the
  certified value); its search had not converged (last predicted decrease 0.76 at kfrac 0, 0.05 at kfrac 0.5).
  A better multiplier could only lower these UBs. N = 20 kfrac 0: subset search (certified 10365.76), then a full
  search warm-started from it (10319.58, stopped at the wall limit, last predicted decrease 0.17); the smaller is reported.
* The multiplier index for N = 50 is (regime, number of hubs down), not the full 3072-state pattern.
* IR uses few paths at large N (10 at N = 50) and HiGHS stopped at the time limit on most paths for N >= 20;
  the dual bound is used, so values stay valid but are a little looser (mean dual-primal gap <= 0.25%).
* The Lagrangian heuristic table for N = 20 kfrac 0 (`heur_N20_k0.0.json`) was made from the subset-phase
  multipliers (any multiplier gives a feasible policy).
* No risk-constrained (CVaR) bound.
* POOL's chosen (ck, cx) sit at the lower edge of its grid, so POOL is not fully tuned; it is only a lower reference.
* The first multiplier searches without the no-arbitrage constraint (and a first k0.5 version that also counted the
  rate-limited down-hub orders as unlimited) were discarded and rerun; only the reruns are in out/.

## Proof sketches

Notation. Period t, state (I, e): beginning stock I in R^N_+, exogenous state e = (regime, hub pattern),
observed. Actions: orders q >= 0, shipments X >= 0 (zero diagonal). Out-flow o_i = sum_j X_ij <= I_i,
in-flow n_j = sum_i X_ij. Reward R = sum_i [G-part of i] - 10 sum q - sum I - sum_ij c_ij X_ij.

### 1. Lagrangian (price) relaxation

Step 1 (transport cost). Take numbers a_i, b_j with a_i + b_j <= c_ij for all i != j. Then for every X >= 0
with zero diagonal, sum_ij c_ij X_ij >= sum_ij (a_i + b_j) X_ij = sum_i a_i o_i + sum_j b_j n_j.
We use a_i = b_i = m_i / 2, m_i = min_{j != i} c_ij. This is valid because c is symmetric:
c_ij >= max(m_i, m_j) >= (m_i + m_j) / 2. At N = 2 it is exact (c = 2, a = b = 1).

Step 2 (drop the routing). Any feasible (o, n) satisfies sum_i o_i = sum_j n_j and 0 <= o_i <= I_i.
Keep only these conditions. This enlarges the feasible set.

Step 3 (dualise the balance). For any function lambda(k(e)) add lambda(k(e_t)) (sum o - sum n). The added
term is 0 on the feasible set, so the objective of every feasible policy is unchanged. Then drop the balance.
This enlarges the feasible set again. The result: retailer i sells to a pool at u_i(e) = lambda - a_i and buys
at v_i(e) = lambda + b_i, with no limit except o_i <= I_i.

Step 4 (decomposition). In the relaxed problem the reward is a sum over i of terms that depend on
(I_i, e, own actions). Given e, the demands and supply losses are independent across retailers and over time,
and e is exogenous. So the relaxed Bellman operator applied to H(I, e) = sum_i h_i(I_i, e) equals
sum_i T_i h_i(I_i, e). For each i let g^_i = max_{I_i, e} (T_i h_i - h_i) (Odoni). Then
T H <= H + sum_i g^_i. For any non-anticipative policy of the true problem (history-dependent, randomised,
continuous actions), telescoping over t gives E[sum_{t<T} R_t] <= T sum_i g^_i + H(s_0) - E H(s_T).
With H bounded, dividing by T and letting T -> infinity: the long-run mean reward is <= sum_i g^_i.
The reported UB is sum_i g^_i computed after relative value iteration, so it does not need convergence to be
an upper bound of the relaxed (grid) problem.

Step 5 (integer grid). Data are integer (demand, loss, caps K_i, start stock). For integer stock the
one-period objective is piecewise linear in (w = y - I, q) with breakpoints on lines w = c, q = c, w + q = c
(c integer). That system is totally unimodular, so every linear piece is a polyhedron with integer vertices,
and an integer action is optimal. By induction the value is piecewise linear with integer breakpoints and the
integer DP equals the continuous one. (Sketch; not a full proof.)

Step 6 (truncation; this is the part that is checked numerically, not proved). The DP truncates stock at
NMAX_i = ceil(400 s_i) and post-order stock at AMAX_i = NMAX_i + ceil(300 s_i). Two checks:
(a) no-arbitrage. A unit kept only to be sold to the pool later is worth W(e) = -1 + max(u(e), E W(e')).
If E_e W(e') > cost of acquiring an unlimited number of units in e (10 by order when some retailer's own hub is
up in e; always v(e) from the pool), the untruncated subproblem is unbounded and the truncated number is not a
bound. (A down hub at kfrac 0.5 delivers at most K per period, so that route is rate-limited and not counted.)
The multiplier search enforces E_e W <= acquisition
cost in every e (cutting planes on this convex constraint); the final lambda is checked (hoard_max_viol <= 0).
(b) grid enlargement. The relaxed problem is re-solved at the final lambda on grids 1x, 2x, 4x, ... until the
last doubling changes the value by less than 2e-5 of it; the value on the largest grid is reported. (Until
2026-11-30 the rule was max(UB, UB on 1.5x grid); that is not a certificate, since truncation only lowers the
value; fix bounds-F1.) The differences are listed under Validation.
The first runs without check (a) gave smaller numbers that were NOT bounds (N = 5: stock piled at the cap to
be sold at the outage price). They are overwritten.

Step 7 (multipliers). UB(lambda) is convex (a maximum of affine functions of lambda). A subgradient is the
expected net pool supply per multiplier index under the stationary law of the subproblem policies. We use a
cutting-plane method with a box trust region (Kelley), plus the no-arbitrage cuts. Any lambda gives a valid
bound; the best feasible value is reported. For N = 20 and 50 the search uses a size-stratified subset of
retailers per hub (8 and 12 retailers), weighted by group size, as a cheaper surrogate; the reported UB is then
computed on all N retailers at the chosen lambda (the subset only affects which lambda is used, not validity). The multiplier index is the full exogenous state
(regime x hub pattern) for G <= 4 (N <= 20: 12, 6, 12, 48 values). For N = 50 (G = 10 hubs, 3072 patterns)
it is (regime, number of hubs down): 33 values. The retailer then needs only (regime, number down, own hub);
since hubs have identical hazards this lumped chain is exactly Markov (checked against the full chain for G = 4:
max error 4e-16). A coarser index gives a weaker but still valid bound.

What makes the bound loose. The balance holds only in expectation per exogenous state, not path by path:
a retailer under a down hub can buy any amount at the pool price even when the others hold little stock.
Geography is relaxed to the nearest-neighbour cost m_i. The relaxation is tightest when many retailers share
each exogenous state (large N), and loosest at N = 2.

### 2. Information relaxation (perfect information, zero penalty)

For any non-anticipative policy pi and any sample path w, reward(pi, w) <= max over all action sequences of
reward(w) (the clairvoyant optimum). Taking expectations, E[clairvoyant] >= value of every policy
(Brown, Smith and Sun 2010 with zero penalty). Per path the clairvoyant problem over the 260 scored periods is
a deterministic fixed-charge network flow. It is solved as a MIP and we use HiGHS's dual bound, which is >=
the path optimum even if the solver stops early. Further relaxations, each only enlarging the feasible set:
free stock at the first scored period (this covers the free warm-up orders, issue B-bounds-1); for N >= 20
shipments through a virtual pool at cost a_i + b_j <= c_ij; the delivery written q = r + L y, r <= U y,
y binary, with U = network demand in the next 42 periods (a unit held 42 periods costs at least
42 + 10 > 52, its maximum value, so some optimum respects U). The bound is a sample mean; we report the mean,
its SE and mean + 1.96 SE. It bounds the episodic env metric (what evaluate() returns), including policies that
exploit the warm-up. It is not tight because it removes all demand uncertainty.

### 3. No-outage bound

Remove outages and allow free disposal of delivered units before demand. Any policy of the outage problem can be
copied: order the same q, receive (q - L)^+, dispose of the part above min((q - L)^+, K). So the no-outage
problem with disposal is a relaxation. It still has transshipment, so it is bounded with the same price
relaxation (one exogenous state, one scalar price, bisection). The same number serves both kfrac.

### 4. No-transshipment optimum (lower reference)

With X = 0 the problem separates exactly into N single-retailer DPs on (I_i, regime, own hub) (for G > 4 on the
lumped chain; other hubs carry no information about the own hub's future given the regime). The gain is
exact up to the same grid. It is achieved by a policy and simulated in the env (val split) as a check.
