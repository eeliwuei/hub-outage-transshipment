# POLICY3: dual-to-primal planner (round 3, val only)

All numbers from files in out/ (policy3.json unless another file is named). kfrac 0. VAL episodes = those of evaluate.py (n = 4000 / 2000 / 2000 / 1000 at N = 2 / 10 / 20 / 50), same episodes for every policy, all under NoClock. test, test2, test3 never simulated. One planner fit per cell (a second fit seed at N = 10 only, below).

## Val table (reward; paired difference = planner minus reference seed-average, SE over val episodes)

| cell | planner val (se) | best B1-B5 | B6 | anchor | D1 (5 seeds) | S-HDPO v2 (5 seeds: min..max) | R1 (3 seeds, info) | planner - S-HDPO v2 (se, %) | planner - best B1-B5 (se, %) | planner - strict reference (name, %) | gap to bounds2 ub |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N2_full | 801.5 (2.1) | B5 758.8 | 772.4 | 758.8 | 780.4 | 790.4 (788.4..791.2) | - | +11.1 (0.3, +1.41%) | +42.7 (0.4, +5.63%) | D1 +21.1 (0.3, +2.70%) | 0.26% |
| N2_hidden | 662.7 (3.2) | B3-belief 649.1 | - | 629.2 | 641.2 | 629.2 (629.2..629.2) | - | +33.5 (0.6, +5.33%) | +13.6 (0.7, +2.09%) | B3-belief +13.6 (0.7, +2.09%) | 17.53% |
| N10_full | 4619.2 (18.3) | B5 4293.0 | 4429.4 | 4293.0 | 4302.5 | 4500.1 (4493.5..4506.4) | 4208.3 | +119.1 (3.3, +2.65%) | +326.2 (3.1, +7.60%) | B6 +189.8 (3.5, +4.28%) | 4.31% |
| N10_hidden | 4124.8 (24.1) | B4-belief 3519.1 | - | 3588.2 | 3680.0 | 3777.1 (3764.2..3789.0) | 3838.6 | +347.7 (4.0, +9.21%) | +605.7 (6.3, +17.21%) | D1 +444.8 (3.9, +12.09%) | 14.56% |
| N20_full | 9825.2 (15.1) | B5 9199.6 | 9536.5 | 9199.6 | 8316.3 | 9658.9 (9652.6..9664.0) | 9455.3 | +166.3 (3.2, +1.72%) | +625.7 (4.9, +6.80%) | B6 +288.7 (4.2, +3.03%) | 2.38% |
| N20_hidden | 9086.3 (24.3) | B5-belief 8064.3 | - | 8190.9 | 7423.7 | 8429.9 (8406.4..8469.8) | 8602.3 | +656.4 (5.9, +7.79%) | +1022.0 (9.8, +12.67%) | anchor +895.4 (7.2, +10.93%) | 9.72% |
| N50_full | 24248.2 (25.6) | B5 22833.9 | 23591.2 | 22833.9 | 15691.3 | 23814.5 (23805.6..23819.1) | - | +433.7 (6.5, +1.82%) | +1414.3 (11.7, +6.19%) | B6 +657.0 (8.5, +2.79%) | 1.96% |
| N50_hidden | 22589.6 (50.9) | B5-belief 20471.9 | - | 20620.9 | 14646.6 | 21002.7 (20830.2..21108.7) | - | +1586.8 (23.2, +7.56%) | +2117.7 (22.8, +10.34%) | anchor +1968.6 (20.2, +9.55%) | 8.67% |

Strict reference = best by val among B1-B6, anchor, D1 (entry R3). The bound is the full-information bound, also for hidden cells. CVaR95 / fill of the planner and of each reference are in out/policy3.json.

### Seed-wise against S-HDPO v2 (paired, val)

| cell | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|
| N2_full | +11.4 (0.3) | +10.3 (0.3) | +13.1 (0.3) | +10.3 (0.3) | +10.6 (0.3) |
| N2_hidden | +33.5 (0.6) | +33.5 (0.6) | +33.5 (0.6) | +33.5 (0.6) | +33.5 (0.6) |
| N10_full | +125.7 (3.7) | +121.4 (3.8) | +112.8 (2.9) | +118.9 (2.8) | +116.9 (3.3) |
| N10_hidden | +335.8 (4.2) | +341.7 (4.5) | +359.8 (4.2) | +360.6 (4.3) | +340.6 (4.4) |
| N20_full | +162.7 (3.2) | +169.0 (3.2) | +166.1 (3.2) | +161.2 (3.2) | +172.6 (3.2) |
| N20_hidden | +644.1 (5.9) | +680.0 (6.6) | +616.5 (5.5) | +674.2 (6.1) | +667.3 (6.9) |
| N50_full | +429.0 (6.5) | +429.2 (6.4) | +432.7 (6.4) | +435.2 (6.6) | +442.6 (6.4) |
| N50_hidden | +1622.9 (25.7) | +1480.9 (21.2) | +1482.0 (20.1) | +1759.3 (29.2) | +1589.0 (23.2) |

### CVaR95 (unmet 20-window / mean network demand, val)

| cell | planner | reference best B1-B5 | strict reference |
|---|---|---|---|
| N2_full | 9.502 | B5 10.461 | D1 10.027 |
| N2_hidden | 11.343 | B3-belief 12.583 | B3-belief 12.583 |
| N10_full | 9.592 | B5 10.316 | B6 10.355 |
| N10_hidden | 10.901 | B4-belief 12.020 | D1 11.789 |
| N20_full | 3.939 | B5 4.889 | B6 4.837 |
| N20_hidden | 5.224 | B5-belief 5.851 | anchor 6.505 |
| N50_full | 1.761 | B5 2.080 | B6 2.040 |
| N50_hidden | 2.456 | B5-belief 3.063 | anchor 3.494 |

N=2 full: exact gain 803.57 (bounds2). On these 4000 val episodes the exact DP table policy (env/out/dp2 tables) gives 805.74; planner - DP optimum = -4.24 (paired se 0.24, -0.53%). Raw planner val minus 803.57 = -2.07 (the val paths are 2.2 above the gain; use the paired number).

## Method

* V(s) = sum_i v_i(I_i, e_i), started from the round-2 information-relaxation V (bounds2/out/v2_*). planner3.py / plan3.c compute, per state,
  H_i (exact expectation over demand and exogenous transition), K_i (value of post-transport stock including the best order, exact expectation
  over the supply loss), an integer transport by successive best augmenting paths (chunk ladder 8-2-1 or 16-4-1, undo edges), and the best order.
  One thread per process; CPU only, so N = 50 full takes about 30 s per 1,000 val episodes on 16 processes.
* Refit on TRAIN (fit3.py, "dual value iteration"): each visited state gives the marginal value of one unit of each retailer's stock,
  lam_i(I) = -1 + clip(K_i'(I), alpha_i, beta_i) with the planner's own transport prices; the slope tables v_i'(I, e) move to the conditional
  mean of lam_i (kernel in I, weight = belief mass on e), then are projected to be nonincreasing (concave V). About 1,900 to 19,000 train
  episodes per cell. No regression on rewards.
* Few scales by CMA-ES on TRAIN (cma3.py, 10 parameters: horizontal scale by regime x hub state, shortage premium, dependence on the share
  of hubs down, transport-cost multiplier; hidden: probe size and price).
* Hidden obs: exact HMM filter belief over (regime, hub vector) (baselines/filter.py); V is linear in the belief and refitted on hidden
  rollouts. Information value: hub with no informative order and P(down) > tau gets one probe by the retailer with the smallest loss
  support when P(up) kappa mu_hub > 10 q.
* Final choice per cell between the fit output and the CMA output by TRAIN evaluation. Selection never used test data; see the
  Deviations entry P3r3 on what val was visible during development.
* Optional learned residual (item 3): not run.


## Diagnostics

* N = 2 separability test (out/n2_separability.json, val, exact DP V as input): joint_kn6_pass2 802.6; joint_kn6_pass3 802.7; joint_kn6_pass5 802.7; joint_kn12_pass2 802.4; joint_kn12_pass3 802.5; joint_kn12_pass5 802.6; separable_projection_kern3 801.7; separable_projection_kern8 801.8; separable_projection_kern15 801.9.
* CMA refit (train eval = fixed train set, seed 900000):

| run | x0 train | x0 val | mean train | mean val | taken (by train) |
|---|---|---|---|---|---|
| cma_N2_full_ir2 | 795.1 | 799.1 | 797.6 | 801.5 | mean |
| cma_N2_full_proj | 798.1 | 801.9 | 799.7 | 803.9 | mean |
| cma_N2_hidden_c | 652.4 | 657.1 | 657.2 | 662.7 | mean |
| cma_N10_full_c | 4622.3 | 4597.5 | 4645.7 | 4619.2 | mean |
| cma_N10_hidden_c | 4127.5 | 4096.0 | 4160.8 | 4124.8 | mean |
| cma_N20_full_c | 9812.6 | 9793.8 | 9843.2 | 9825.2 | mean |
| cma_N20_hidden_c | 9079.6 | 9039.5 | 9120.4 | 9086.3 | mean |
| cma_N50_full_c | 24234.0 | 24220.9 | 24256.6 | 24248.2 | mean |
| cma_N50_hidden_c | 22559.4 | 22562.1 | 22589.7 | 22589.6 | mean |
| cma_N10_full_s1 | 4622.6 | 4597.3 | 4644.8 | 4620.0 | mean |
| cma_N10_hidden_s1 | 4130.5 | 4093.9 | 4159.8 | 4124.3 | mean |

* Probe scan at N = 10 hidden on TRAIN, fixed V (out/probe_scan_N10.json): rho 0.25 lin kappa 1e+06 tau 0.0: 4006; rho 0.25 lin kappa 1e+06 tau 0.1: 4006; rho 0.25 lin kappa 1e+06 tau 0.3: 3986; rho 0.25 ent kappa 1 tau 0: 4007; rho 0.25 ent kappa 3 tau 0: 4008; rho 0.25 ent kappa 8 tau 0: 4006; rho 0.4 lin kappa 1e+06 tau 0.0: 4077; rho 0.4 lin kappa 1e+06 tau 0.1: 4082; rho 0.4 lin kappa 1e+06 tau 0.3: 4060; rho 0.4 ent kappa 1 tau 0: 4044; rho 0.4 ent kappa 3 tau 0: 4077; rho 0.4 ent kappa 8 tau 0: 4077; rho 0.55 lin kappa 1e+06 tau 0.0: 4080; rho 0.55 lin kappa 1e+06 tau 0.1: 4083; rho 0.55 lin kappa 1e+06 tau 0.3: 4068; rho 0.55 ent kappa 1 tau 0: 3989; rho 0.55 ent kappa 3 tau 0: 4079; rho 0.55 ent kappa 8 tau 0: 4079; no probe: 3727.
* Transport step versus the LP on the concave majorant of K (an upper bound; out/lpcheck.json, states with at least one hub down): N10: mean gap 18.6, max 78.0 per period over 60 states; N20: mean gap 84.0, max 269.8 per period over 40 states. The gap is a bound on the loss (K is not concave because of the supply loss on small orders); six chunk ladders change the train reward by at most 9.0 (N10) and 17.4 (N20) (out/chunks.json).

## What failed or was rejected

* The raw bounds2 V used as a policy is good at N = 2 and N = 10 but bad at N = 20 and 50 (val 9168 and 22556; out/fit_*_a.json iteration 0),
  below S-HDPO v2. The train refit repairs it (likely because the relaxation lets a retailer buy at path prices that a real policy
  cannot get; not tested separately).
* The first refit (wide kernel 0.5 mu, w0 = 0.02) is a little worse than the narrow one (0.2 mu) at N = 10 and 20.
* At N = 2 the refit lowers the value (799.1 to about 790 to 792): likely because price-taking is wrong when a retailer is half the network
  (not isolated; starting from the exact projection it drifts 801.9 -> 792 as well, TD(1) 795). The unrefitted ir2 V plus CMA scales is used for N = 2 full.
* Is separability the bottleneck? N = 2: the best separable projection of the exact V, plugged into the planner, gets 801.9 against 805.7 for
  the exact policy on the same episodes, and the joint V through the same planner (deterministic forecast of the other retailer's stock) 802.7.
  So separability costs at most about 0.5% there, not the bottleneck. N = 10: V with a pooled-stock context (5 knots on the others' total
  stock, fitted in the same way) did not improve train or val (fit_N10_full_ctx3: val 4597 -> 4562), so it was not used. This tests the
  fitted version only; it does not show that no pairwise feature could help.
* TD(1) correction of the marginal values (fit3.py --td 1): noisier, not better at N = 10; no gain at N = 2. Not used.
* At N = 2 hidden the gain over B3-belief is small (+2.1%), and the full-information bound is not reachable there.
* Not exploited: the approximations in the transport values (q < LS_i ignored in K_i), V linear in the belief, no
  learned residual, one fit seed per cell (N = 10: two).
* Train budget per cell of the final runs (CMA generations x population x episodes): N2 full 1.12M, N2 hidden 0.84M, N10 full 0.35M, N10 hidden 0.25M,
  N20 full 0.14M, N20 hidden 0.10M, N50 full 0.033M, N50 hidden 0.014M, plus the refits. The registered 2E is 0.4M (N <= 10), 0.2M, 0.1M: the two N = 2
  cells EXCEED it; pilots and probe scans are in the total below and are not split per cell.


## Episodes (out/episodes.jsonl; killed fits from their json)

```
{"val": 1025500, "train": 5642208}
```
Not included: episodes of killed runs after their last json dump (first N10 GPU val attempts, the probe-grid, q2 and h10-grid runs at the moment of the kill) and short profiling rollouts; a few thousand at most (estimate, not counted).
