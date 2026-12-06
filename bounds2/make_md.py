"""bounds2/make_md.py -- writes BOUND2.md; every number in a table comes from out/*.json (run collect2.py first)."""
import os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')
B = json.load(open(os.path.join(OUT, 'bounds2.json')))
ex, lg, ir, dp = B['exact_N2'], B['lagrangian_N2_grid'], B['ir2'], B['coarse_lattice_dp']
f2 = lambda x: f'{x:.2f}'
L = []


def dpnote(d):
    r = d['results'][0]
    if r['c_up'] != 'dp': return '(order-up-to rules, far from optimal, so this is a weak test)'
    return f"(first: the exact-DP table policy of env/dp2, mean penalised value {r['policy_phi_mean_per_period']:.1f} against dual mean {r['dual_best_mean_per_period']:.1f} per period; the others are order-up-to rules)"


A = L.append


def n3line():
    c3 = B['N3_k0.0']
    if not c3.get('finished'): return 'The N = 3 check is not finished.'
    return (f"At N = 3 (kfrac 0; compared with a lattice-DP approximation of the optimum, {c3['coarse_dp_gain']:.2f}) the IR mean is "
            f"{c3['slack_pct_mean_vs_coarse']:.2f}% and the 95% bound {c3['slack_pct_ub95_vs_coarse']:.2f}% above it (SE {100*c3['se_rel']:.2f}% of the mean). "
            'So the N=2 slack does not carry over to other networks, and a small slack at N >= 10 must not be assumed.')


A('# Round-2 upper bounds on the gain of KimNet(N, full obs, kfrac) (`bounds2/`)\n')
A('Built 2026-12-01/02. Every number is read from `out/*.json` (collected by `collect2.py` in `out/bounds2.json`; this file is '
  'written by `make_md.py`). Full observation; the bounds also bound the hidden-observation case. Only train / dev / val paths '
  'were used. Splits test and test2 were never used. The decisions are DESIGN_MAIN.md entries B3r2, B3r2-c and B3r2-d.\n')
A('## Result\n')
c0, c5 = ir['N2_k0.0'], ir['N2_k0.5']
A(f"The new information-relaxation (IR) bound is valid at N=2 against the converged exact optimum, but the 2% slack target is "
  f"**not met** at N=2: the reported bound (mean + 1.96 SE) is {c0['slack_pct_ub95']:.2f}% above the optimum at kfrac 0 and "
  f"{c5['slack_pct_ub95']:.2f}% at kfrac 0.5; the means alone are {c0['slack_pct_mean']:.2f}% and {c5['slack_pct_mean']:.2f}% above. "
  f"The round-1 Lagrangian bound is {lg['0.0']['slack_pct']:.2f}% and {lg['0.5']['slack_pct']:.2f}% above. "
  'For N = 10, 20, 50 the true optimum is unknown, so their slack is not measured: at N >= 10 this is a valid upper bound with UNKNOWN slack, and the gap of a policy to it is NOT an optimality gap (finding B2-1; the pre-set 2% target failed in every cell where the slack could be measured). In hidden-observation cells it is a full-information bound, which a hidden-observation policy need not reach. ' + n3line() + '\n')
A('## Exact optimum at N=2 and the Lagrangian grid (internal checks F3 / F1)\n')
A('`dp2g.py` is a GPU port of `env/dp2.py` with every integer order 0..QMAX and every integer shipment up to SMAX '
  '(tolerance 0.01 on the Odoni bracket). One Bellman step equals `dp2.Joint` on a small grid: max abs difference '
  f"{ex['0.0']['bellman_check_vs_env_dp2_maxabs']} (kfrac 0) and {ex['0.5']['bellman_check_vs_env_dp2_maxabs']} (kfrac 0.5).\n")
A('| kfrac | gain (NMAX,QMAX,SMAX = 400,450,100) | (550,600,140) | (700,800,180) = reported | change of last step | bracket | states shipping at the cap |')
A('|---|---|---|---|---|---|---|')
for k in ('0.0', '0.5'):
    e = ex[k]; A(f"| {k} | {e['ladder'][0][3]:.4f} | {e['ladder'][1][3]:.4f} | **{e['gain']:.4f}** | {e['change_last_step']:+.4f} | [{e['lo']:.4f}, {e['hi']:.4f}] | {100*e['ship_cap_share']:.2f}% of states |")
A('')
A('Lagrangian bound at the round-1 multipliers, grid factors 1, 2, 4, 8, 16, 32 (certify_grid.py copy, tolerance 1e-6 relative; '
  'this longer ladder was left by the first round-2 attempt; entries B3r2 / B3r2-c say "not recomputed", which is inaccurate in wording):\n')
A('| kfrac | ladder | last step | converged | slack vs exact |')
A('|---|---|---|---|---|')
for k in ('0.0', '0.5'):
    g = lg[k]; A(f"| {k} | " + ', '.join(f'{int(x)}x {v:.4f}' for x, v in g['ladder']) + f" | {g['steps'][-1]:.1e} | {g['converged']} | {g['slack_pct']:.2f}% |")
A('')
A('## The new bound: information relaxation with a dual penalty\n')
A('### Proof sketch of validity\n')
A('Model: full state s = (I, e), e the exact exogenous Markov chain (regime, hub state), integer stock; a stationary optimal policy pi '
  '(a policy with infinite mean stock has reward -infinity because of holding costs, so finite mean stock can be assumed). '
  'Let V(s) = sum_i v_i(I_i, e_i) be ANY function with at most linear growth, and\n')
A('    phi(s, a) = rbar(s, a) + E[V(s\') | s, a] - V(s),     rbar = expected one-period reward.\n')
A('1. With s_0 ~ the stationary law of pi, E sum_{t<T} phi(s_t, a_t) = T g_pi (the telescoping sum has zero mean because E V(s_0) = E V(s_T)). '
  'The expectation E[V(s\') | s, a] is computed exactly from the exact demand / loss / exo laws (pmfs and the exo matrix), so the penalty z_t = r_t + V(s_{t+1}) - E[...] '
  'has conditional mean zero for every non-anticipative policy. Hence g_pi <= (1/T) E max over I_0 >= 0 and all a_0..a_{T-1} of sum_t phi, where the '
  'inner maximisation knows the whole exogenous path omega (demand, loss, regime, hubs) and may start at any stock. This is (Brown, Smith & Sun 2010) and is valid for any V.')
A('2. Relaxation: the free initial stock and the knowledge of omega only increase the maximum, so the right side is >= the value under every policy started from the stationary law. '
  'It is an upper bound on the GAIN (long-run mean per period), not on the 260-period episode mean. A finite T only adds a nonnegative O(1/T) bonus (the free start).')
A('3. Per path, the coupling between retailers is shipments (x_ij >= 0, o_i = sum_j x_ij, n_j = sum_i x_ij, cost c_ij). For any prices alpha_{t,i} and beta_{t,j} = min_{i != j}(alpha_{t,i} + c_ij): '
  '-sum c_ij x_ij <= sum_i alpha_i o_i - sum_j beta_j n_j, so the joint maximum is at most the sum over retailers of 1-D dynamic programs (weak duality). Prices are optimised per path by subgradient steps; any prices are valid.')
A('4. Stock grid. Each retailer is solved on a common integer grid 0..NCY with the value extended linearly beyond the top (slope from the round-1 no-arbitrage function W, '
  'prices projected onto the set where a stored unit cannot earn a profit). The linear continuation is exact when the check below holds; the numerical checks are in the next section and are **not a proof of the tail**.')
A('5. Statistical part: paths are drawn from the stationary law (env sampler after 1500 discarded periods; TV distance to the exact stationary exo law 1.0e-11 (start_tv in the logs)), '
  'V is chosen on dev paths, and the reported bound is mean + 1.96 SE over val paths, plus the increase of the mean (if any) on the doubled grid. This is a 95% confidence statement, not a deterministic bound.\n')
A('### Numerical checks and their limits\n')
A('* V tables: piecewise linear (knots every 5 s_i) on 0..400 s_i, trained on TRAIN paths (convex objective), one- and two-stage (V_a, then V_b / V_c). Pricing iterations per path: 150-400 Adam subgradient steps.')
A('* "lin_err" is the largest deviation of the top 10 increments of the per-retailer value from the assumed tail slope. It is not small (column below): the linear tail is not exact at the grid top for some (t, path), so the tail is a numerical approximation. '
  'The check that matters is the ladder: at the final prices the per-path problem is re-solved on a grid twice as large; the mean changes by at most the amount in the column "ladder increase" (added to the bound).')
A('* N=2 joint (undecomposed) perfect-information DP on the same penalty (`jointdp2.py`): on 32 dev paths of T=260 the joint mean is '
  + f"{json.load(open(glob.glob(os.path.join(OUT,'jointdp2_dev_k0.0_v2_N2_k0.0_np64_it300_T260_k5_a_np32_T260_d1.json'))[0]))['mean']:.2f}"
  + ' and the decomposed bound on the same V and paths is '
  + f"{json.load(open(glob.glob(os.path.join(OUT,'ir2_dev_N2_k0.0_v2_N2_k0.0_np64_it300_T260_k5_a_np32_it200_T260_nb2.2_d1.json'))[0]))['mean']:.2f}"
  + ' (restriction at the joint grid top; diagnostic only). So at N=2 the decomposition costs little and most of the N=2 slack comes from the separable V and the path information.\n')
for fn in sorted(glob.glob(os.path.join(OUT, 'domcheck_N*.json'))):
    d = json.load(open(fn))
    A(f"* Pathwise domination test (`domcheck.py`, N={d['N']}, kfrac 0, {d['paths']} dev paths, T={d['T']}): the penalised value of {len(d['results'])} policies {dpnote(d)}, recomputed by independent numpy code from the pmfs, is below the per-path dual on every path: violations " + str([r['violations'] for r in d['results']]) + ', smallest gap (total over the path) ' + str([round(r['min_gap_best'], 1) for r in d['results']]) + '.')
A('')
A('## Table (reported bound = mean + 1.96 SE + ladder increase; gain per period)\n')
A('| N | kfrac | V | val paths | T | mean | SE (% of mean) | IR UB 95% | control-variate mean | ladder increase | lin_err max | round-1 Lagrangian | IR vs Lagrangian | finished |')
A('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for N in (2, 10, 20, 50):
    for kf in ('0.0', '0.5'):
        c = ir[f'N{N}_k{kf}']
        if not c.get('finished'): A(f'| {N} | {kf} | - | not finished | | | | | | | | | | no |'); continue
        A(f"| {N} | {kf} | `{c['V']}` | {c['n_paths']} | {c['T']} | {c['mean']:.2f} | {c['se']:.2f} ({100*c['se_rel']:.3f}%) | **{c['ub95']:.2f}** | "
          + (f"{c['cv_mean']:.2f}" if c['cv_mean'] is not None else '-') + f" | {c['ladder_mean_increase']:.4f} (max per-path change {c['ladder_max_abs_path_diff']:.3g}) | {c['lin_err_max']:.2f} | "
          f"{c['round1_lagrangian_gain_UB']:.2f} | {-c['tighter_than_round1_pct']:+.2f}% | yes |")
A('')
A('SE target (<= 0.3% of the mean) is met in every finished cell of this table (not in the N = 3 check). The control-variate column regresses the path values on 5 exogenous features with known stationary means; '
  'the reported bound is the larger of the plain and the control-variate estimate (rule in B3r2-c). At N=2 kfrac 0 the val paths had less outage time than the stationary law.\n')
from scipy.stats import t as tdist
A('With few val paths the normal 1.96 is too small; the same bound with the Student-t quantile (plain mean): ' + ', '.join(
  f"{k} (n={c['n_paths']}): {c['mean'] + tdist.ppf(0.975, c['n_paths'] - 1) * c['se'] + c['ladder_mean_increase']:.2f}" for k, c in ir.items() if c.get('finished') and c['n_paths'] < 40) + '. The reported column uses 1.96 as the protocol prescribes.\n')
A('### Validation at N=2 (exact optimum of the first table)\n')
A('| kfrac | exact | IR mean | IR UB 95% | valid (UB and mean >= exact) | slack of mean | slack of UB | target <= 2% |')
A('|---|---|---|---|---|---|---|---|')
for kf, k in (('0.0', 'N2_k0.0'), ('0.5', 'N2_k0.5')):
    c = ir[k]; A(f"| {kf} | {c['exact_gain']:.3f} | {c['mean']:.2f} | {c['ub95']:.2f} | {c['valid_vs_exact']} | {c['slack_pct_mean']:.2f}% | {c['slack_pct_ub95']:.2f}% | {'met' if c['slack_target_2pct_met'] else 'NOT met'} |")
A('')
A('## Second validation point: N = 3, kfrac 0 (one hub, sizes ' + ', '.join(f"{x}" for x in (1.163, 1.997, 0.845)) + ')\n')
A('N = 3 has one hub and 6 exogenous states, so a DP on a coarse stock lattice is affordable (`dp_coarse.py`): orders, shipments and stocks are multiples of DL, demand and loss are the exact integer laws, '
  'the next stock is rounded to the two neighbouring lattice points with mean-preserving random rounding (linear interpolation of V), cap 400 s_i, shipments <= 100. It is an approximation, not an exact DP and not a bound; its error is measured at N=2 (all lattice errors are negative there and shrink with DL).\n')
A('| lattice DP | gain | bracket | N=2 exact (dp2g) | error |')
A('|---|---|---|---|---|')
for k in sorted((k for k in dp if k.startswith('N2_DL')), key=lambda k: -int(k[5:])):
    d = dp[k]; A(f"| {k} | {d['gain_mid']:.3f} | [{d['lo']:.3f}, {d['hi']:.3f}] | {ex['0.0']['gain']:.3f} | {dp['error_at_N2_vs_exact'][k]:+.3f} ({100*dp['error_at_N2_vs_exact'][k]/ex['0.0']['gain']:+.3f}%) |")
for k in sorted((k for k in dp if k.startswith('N3_DL')), key=lambda k: -int(k[5:])):
    d = dp[k]; A(f"| {k} | {d['gain_mid']:.3f} | [{d['lo']:.3f}, {d['hi']:.3f}] | (no exact) | - |")
A('')
A('Sensitivity of the lattice DP to its caps (DL = 10; run names hold cap and shipment cap): ' + ', '.join(f'{k}: {v:.3f}' for k, v in dp['sensitivity_checks'].items()) + '.\n')
c3 = B['N3_k0.0']
if c3.get('finished'):
    A(f"IR bound at N=3 (V `{c3['V']}`, {c3['n_paths']} val paths): mean {c3['mean']:.2f} (SE {c3['se']:.2f}), UB 95% {c3['ub95']:.2f}; "
      f"against the DL=4 lattice optimum {c3['coarse_dp_gain']:.2f}: slack of the mean {c3['slack_pct_mean_vs_coarse']:.2f}%, slack of the UB {c3['slack_pct_ub95_vs_coarse']:.2f}%. "
      + (f"Lagrangian UB (1x / 1.5x grid, no larger ladder) {c3['lagrangian_UB']:.2f}, slack {c3['lagrangian_slack_pct_vs_coarse']:.2f}%. " if 'lagrangian_UB' in c3 else '')
      + 'If the lattice error at N=3 is like that at N=2 (first table: negative, shrinking with DL), these slacks are slightly overstated. N=3 is not a cell of the design; it is used only for this check.')
else:
    A('IR bound at N=3: not finished.')
A('')
A('N = 4 (also 6 exogenous states) was not attempted. A rough estimate for the same code at DL=10 is 2.4 million lattice points per exo state and several thousand shipment vectors, which is probably affordable but needs a general transport-cost routine; so N=4 is not shown to be infeasible. An EXACT integer-stock DP at N=3 (about 125 million stock points per exo state at cap 400 s_i, with a joint order maximisation) was not attempted either.')
A('')
A('## All IR evaluation runs (every val / dev run of ir2, nothing dropped)\n')
A('| run | split | paths | T | mean | SE | used in the table |')
A('|---|---|---|---|---|---|---|')
used = {x for k in ir for x in ir[k].get('runs', [])} | set(B['N3_k0.0'].get('runs', []))
for fn in sorted(glob.glob(os.path.join(OUT, 'ir2_val_*.json')) + glob.glob(os.path.join(OUT, 'ir2_dev_*.json'))):
    d = json.load(open(fn)); b = os.path.basename(fn)
    A(f"| `{b[:-5]}` | {d['split']} | {d['n_paths']} | {d['T']} | {d['mean']:.2f} | {d['se']:.2f} | {'yes' if b in used else ('dev comparison / diagnostic' if d['split'] == 'dev' else 'no (superseded V_a)')} |")
for k in ('N10', 'N20', 'N50', 'N3', ''):
    p = os.path.join(OUT, f'pick_{k}_k00.txt') if k else os.path.join(OUT, 'pick_k05.txt')
    if os.path.exists(p): A(f"\nV choice on dev, {k or 'N2 kfrac 0.5'}: {open(p).read().strip()}")
if os.path.exists(os.path.join(OUT, 'pick_k00.txt')): A('\nV choice on dev, N2 kfrac 0: ' + open(os.path.join(OUT, 'pick_k00.txt')).read().strip())
A('')
A('## Path accounting\n')
pp = B['paths']
A('| split | paths generated | path-periods incl. burn-in |')
A('|---|---|---|')
for k, v in sorted(pp['by_split'].items()): A(f"| {k} | {v['paths']} | {v['periods']:,} |")
A(f"\n{pp['n_logs']} run logs. {pp['note']}. Every run uses exogenous paths only: the only simulated policies are those of domcheck.py (custom loop); the episode counter of the env is not used.\n")
A('## Not done / limits\n')
L.append('* The per-path price iterations are stopped at 200-250 steps, not converged: e.g. in the first N=10 kfrac 0 val batch the mean still fell by 2.4 (0.05%) over the last 20 steps (log). More steps would lower the bounds a little; any stopping point is valid.')
L.append('* N = 3 slack is far above 2% (see Result); the cause was not isolated. The separable penalty V cannot represent the joint value of the network stock during an outage of the only hub; this is a hypothesis, not tested.')
L.extend([
 '* Slack <= 2% is **not** met at N=2 (kfrac 0: {:.2f}%, kfrac 0.5: {:.2f}% by the 95% bound).'.format(c0['slack_pct_ub95'], c5['slack_pct_ub95']),
 '* The tail of the per-path stock grid is checked by a x2 ladder, not proved (see lin_err).',
 '* The slack at N = 10, 20, 50 is not known; the only validated cells are N=2 (exact) and N=3 (lattice DP). Whether the N>=10 bounds are tight is not established here.',
 '* State-dependent Lagrange multipliers (indexed by exo state and network stock): not done (B3r2-c). A network-stock index would break the per-retailer split; not tried.',
 '* kfrac 0.5 (secondary) for N >= 10 uses V_a only, one val batch; N = 50 kfrac 0.5 has 8 val paths.',
 '* V_c / V_b continuations use more training paths, chosen on dev; no test or test2 path was used anywhere.',
 '* IR bounds are on the gain. They are not bounds on the 260-period episode mean; see bounds/BOUND.md for the warm-up loophole.',
 '* Superseded first-attempt code (irp.py, irpo.py, irpn.py) and its outputs are not reported (DESIGN_MAIN.md B3r2).'])
open(os.path.join(HERE, 'BOUND2.md'), 'w').write('\n'.join(L) + '\n')
print('BOUND2.md written', len(L), 'lines')
