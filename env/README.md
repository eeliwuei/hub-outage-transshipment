# KimNet(N, obs, kfrac) environment (`env/`)

The environment family of `../docs/DESIGN_MAIN.md` Section 1. Built 2026-11-29. Interpretations of the design are
listed under "Deviations" in the design file (D1). Every number below was read from a file in `out/` written by the
scripts of this folder. Of those output files only `out/nets.json` is in the repository; the scripts regenerate the rest.

Run the scripts from this folder. `dp2.py`, `dp2_hidden.py` and `test_nesting.py` import `env_kim2024.py`, a separate
reimplementation of the Kim, Kim & Lee (2024) environment that is not part of this repository (see the top README).

## Files

| file | content |
|---|---|
| `core.py` | frozen constants, seeded networks (`net(N)`), exogenous sampler `gen`, numpy `VecEnv`, `rollout`, Kim action wrapper `kim_action`, episode counter `EPISODES` |
| `env_torch.py` | float64 differentiable twin `TorchEnv`, `rollout_torch` |
| `verify_twin.py` | twin == numpy env -> `out/verify_twin.json` |
| `test_nesting.py` | N=2 nesting of Kim's env and of `stress.py` -> `out/test_nesting.json` |
| `evaluate.py` | `evaluate`, `run`, `metrics`, `paired_bootstrap`, `paired_bootstrap_cvar`, `holm` |
| `dp2.py` | exact average-reward DP at N=2, full obs -> `out/dp2_*.json`, policy tables `out/dp2_*_tables.npz` |
| `dp2_hidden.py` | hidden-obs bounds at N=2 -> `out/dp2_hidden_*.json` |
| `timing.py` | throughput -> `out/timing.json` |
| `out/nets.json` | the seeded networks (locations, sizes, hubs, caps) and stationary outage occupancy |

## Interface

```python
import core as C
from evaluate import evaluate
ex = C.gen(N, B, seed, split='train')            # exogenous paths; split in train / val / test / dev
out = C.rollout(policy_fn, ex, kfrac, obs)       # per-episode arrays
m = evaluate(policy_fn, N, obs, kfrac)           # 20,000 CRN test episodes; use split='val' for selection
m, arr = evaluate(policy_fn, N, obs, kfrac, split='val', n=2000, return_arrays=True)
```

`policy_fn(state) -> q` or `(q, X)`, batched numpy (leading dimension B). If the policy has a method
`reset(B, N)` it is called at the start of each rollout (for belief filters).

- `q` (B, N) >= 0: orders. No upper limit.
- `X`: `None`, dense (B, N, N) with `X[b, i, j]` = units i -> j, or sparse
  `{'src': (E,), 'dst': (E,), 'x': (B, E)}` (use this at N = 50). Shipments are cut proportionally to the
  beginning on-hand stock.

`state` fields (always): `t`, `I` (B, N) beginning on-hand, `N`, `mu` (N,), `CT` (N, N), `kfrac`, `obs`,
`hub_of` (N,). `obs='full'` adds `down` (B, G) bool, `down_i` (B, N) bool (own hub down), `reg` (B,) in
{0, 1, 2}. `obs='hidden'` adds `last_r` (B, N) delivered last period and `last_q` (B, N) own order last
period (zeros at t = 0). `state.vec()` is a flat normalised observation.

`rollout` returns per-episode means per scored period: `reward`, `rev`, `order`, `hold`, `pen`, `trans`,
`demand`; `unmet` (B, 260) network unmet demand per scored period; `wmax` (B,) largest spell loss.
`rollout_torch` returns the same as differentiable torch tensors (pathwise gradients through min / max).

`evaluate` returns: `reward`, `reward_se`, the five components, `fill_rate`, `cvar95_unmet20_over_mu`,
`mean_unmet20_over_mu`, `p_spell_loss_gt_mu`, `p_spell_se`, `mu_net`, `wall_s`, `episodes_counter`.
With `return_arrays=True` also the per-episode arrays and `windows` (n, 13) unmet per 20-period window, for
`paired_bootstrap(a, b)` (reward), `paired_bootstrap_cvar(wa, wb)` (CVaR) and `holm(pvals)`.

Splits use disjoint `SeedSequence` entropy (`core.SPLIT_ID`). Episodes come in fixed chunks (chunk c = seed c,
chunk size 2000 / 1000 / 500 for N <= 10 / 20 / 50). The paths do not depend on `obs` or `kfrac`, so all cells
of one N share common random numbers. `core.EPISODES` counts every simulated episode per split (numpy and
torch rollouts).

`loss=` (in `gen` and `evaluate`): `'persistent'` (the design, default), `'iid'` (Kim's original problem, no
hubs), `'stress'` (exactly the `stress.py` stream of the external Kim reproduction, N = 2 only).

## Frozen constants (core.py)

- Price 26, order cost 10 (on the full order), holding 1 on beginning stock, unmet penalty 26.
  Transshipment cost CT_ij = 2 (1 + d_ij / d_bar), N = 2: 2. Zero lead time, lost sales.
- Demand: Kim's mixture (mean ~ U{10..60}, sd ~ U{1..5}, rounded normal, >= 0), times s_i, rounded.
  Supply loss: Kim's mixture (U{0..10}, U{1..3}), times s_i. s_i log-uniform on [0.5, 2] (s = 1 at N = 2).
  mu_i = 35 s_i. Initial stock round(30 s_i).
- Hubs: G = max(1, ceil(N/5)) (N = 2: 2), seeded k-means, nearest hub. Regime: weekly GSCPI chain
  (`regimes.json` in this folder), stationary start. Hazards by new regime: own (0.01, 0.03, 0.08), common
  shock (0.001, 0.004, 0.012). Recovery 0.10. Hubs start up. Outage cap K_i = floor(kfrac mu_i).
- Stationary share of time a hub is down: 0.225 (0.119 / 0.240 / 0.466 in regimes 0 / 1 / 2). At N = 2 at
  least one hub is down 37.4% of the time, both 7.5% (`out/nets.json`).
- Episode 52 warm-up + 260 scored periods. Test 20,000 episodes. Spell tail 3 periods.
- Seeded networks: N = 5: 1 hub, mu_net 208.8; N = 10: 2 hubs, 414.9; N = 20: 4 hubs, 774.4; N = 50:
  10 hubs, 1842.1 (`out/nets.json`). Mean off-diagonal transshipment cost is 4.0 for N > 2.

## Verification

- `out/verify_twin.json`: torch twin vs numpy, 19 cases (N in {2, 5, 10, 50} x obs x kfrac, plus iid and
  stress at N = 2), random orders and random infeasible shipments (dense, and sparse at N = 50), all 312
  periods. Max abs difference 2.9e-11 (rewards are in the thousands). PASS at 1e-9. Pathwise gradient of mean
  reward in a base-stock parameter agrees with central finite differences to 3.4e-7.
- `out/test_nesting.json`: PASS.
  (a) `loss='iid'` + `kim_action` reproduces `env_kim2024.step_core` exactly (reward, unmet, next stock) on
  Kim's 10,000-period test stream and on 200 fresh paths with random discrete actions. Our sampler's demand
  and loss pmfs match `pmf_mixture` (max abs error 4e-4 and 7e-4 on 400,000 draws).
  (b) `loss='stress'`, fed `stress.py`'s own path, gives per-period rewards equal to `env_kim2024.rollout`
  with `stress.RegimeBaseStock` (max diff 2.3e-13) for three policies, e.g. 688.0371 for the tuned rule as in
  `stress.json`. `gen(2, 'stress')` gives P(up->down) 0.0198, P(down->up) 0.1003, hub correlation -0.003.
  (c) What `'persistent'` changes relative to `stress.py` is listed in the json (regime hazards, common shock,
  cap instead of the outage loss law, episode layout).

## Timing (`out/timing.json`; steps = episodes x periods per second)

| N | numpy, no X | numpy, dense X | numpy, sparse X (4 nearest) | torch forward (sparse X) | torch forward + backward |
|---|---|---|---|---|---|
| 2 | 7.9 M | 4.5 M | 6.1 M | 2.0 M | 0.90 M |
| 10 | 4.1 M | 1.2 M | 2.1 M | 1.1 M | 0.52 M |
| 50 | 1.06 M | 0.10 M | 0.49 M | 0.26 M | 0.10 M |

Sampling paths: 7.0 M / 2.3 M / 0.47 M steps/s at N = 2 / 10 / 50. A 20,000-episode test evaluation is
6.2 M steps: about 1 s at N = 2, about 13 s at N = 50 with sparse shipments (plus policy time).

## Exact DP at N = 2 (dp2.py, full observation, persistent outages)

Grid: stock 0..400 (truncated), orders up to 300 (q in {0,5,...,25} or any integer >= 30 when the hub is up;
q = 0 when down at kfrac 0; {0,5,...,45,47} when down at kfrac 0.5), shipments every integer up to 60.
Relative value iteration; the gain is bracketed by min / max of (TV - V). The fast Bellman operator equals the
single-retailer DP exactly when shipments are switched off (checked on a small grid). Simulation: the DP
table run in the env, 4,000 val episodes (column "sim"), 20,000 for the full-obs re-run in `dp2_hidden`.

| kfrac | optimal gain with transshipment [bracket] | sim (SE) | optimum without transshipment | sim (SE) | value of transshipment |
|---|---|---|---|---|---|
| 0 | 803.269 [803.259, 803.279] | 805.74 (2.14); 20k: 804.17 (0.97) | 493.640 | 493.55 (3.29) | +309.63 (+62.7%) |
| 0.5 | 878.609 [878.599, 878.619] | 879.47 (1.20); 20k: 878.87 (0.54) | 714.165 | 714.27 (1.88) | +164.44 (+23.0%) |

All simulations are within 2 SE of the DP gain (largest gap 1.16 SE). Tail metrics of the optimal policy
(sim, 4,000 val episodes): kfrac 0: fill rate 0.958, CVaR95 9.64, P(spell loss > mu_net) 0.821;
kfrac 0.5: 0.980, 4.87, 0.717. Without transshipment: kfrac 0: 0.860, 12.49, 0.999; kfrac 0.5: 0.931,
6.69, 0.994.

Grid checks: the shipment cap 60 is reached in 2.5% / 2.3% of table states; re-solving kfrac 0 with cap 120
gives 803.293 (+0.024). The order cap 300 is reached at kfrac 0 (max order used 300); for the
no-transshipment DP, cap 450 instead of 300 gives 493.985 instead of 493.640 (+0.35, 0.07%). So the true
continuous optimum may be slightly above these numbers (order of 0.1%). Stock above 400 occurs in 9e-5 of
simulated periods (kfrac 0) and never at kfrac 0.5. Solve times: 12 min (kfrac 0) and 27 min (kfrac 0.5),
4 threads.

## Hidden observation at N = 2 (dp2_hidden.py)

Upper bound: the full-observation gain (the QMDP bound equals it under average reward). Lower bound: best
simulated implementable hidden-obs policy (exact HMM filter on (regime, hub0, hub1) from last deliveries,
then the DP action of the most likely state (MLS) or the QMDP-best of the 12 DP candidate actions; a probe
order level and belief threshold, chosen on 1,000 train episodes, keeps ordering while a hub is believed
down, to see its recovery). 4,000 val episodes.

| kfrac | upper bound | MLS (probe) | QMDP-candidate (probe) | no probe (MLS / QMDP) | gap UB - LB |
|---|---|---|---|---|---|
| 0 | 803.27 | 646.13 (3.38), probe 10, thr 0.2 | 632.83 (3.62), probe 10, thr 0.2 | 441.10 / 593.65 | 157.1 (19.6%) |
| 0.5 | 878.61 | 792.46 (1.86), probe 20, thr 0.2 | 796.59 (1.90), probe 20, thr 0.2 | 776.95 / 786.51 | 82.0 (9.3%) |

The hidden optimum lies between these bounds; the gap is wide at kfrac 0. A belief-space DP (exact
POMDP) was not computed.

## What is not done

- No exact hidden-obs (POMDP) value; only the bracket above.
- The DP uses a finite action grid and a stock cap (effects quantified above); Kim's discrete action set was
  not solved here.
- The risk-constrained (CVaR) DP of the design Section 2 is not part of this task and is not computed.
- Timings will vary with the machine.
