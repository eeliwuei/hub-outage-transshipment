"""Collect all bound results into out/bounds.json and print a markdown table. Reads only out/*.json."""
import os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')
ENV = os.path.join(HERE, '..', 'env', 'out')
L = lambda p: json.load(open(p)) if os.path.exists(p) else None
rows = {}
for N in (2, 5, 10, 20, 50):
    for kf in (0.0, 0.5):
        r = dict(N=N, kfrac=kf)
        lg = L(os.path.join(OUT, f'lagr_N{N}_k{kf}.json'))
        sg = L(os.path.join(OUT, f'lagr_N{N}_k{kf}_surrogate.json'))
        if lg:
            runs = [x for x in (lg, sg) if x]
            for x in runs: x['_cert'] = x.get('UB_certified', x['UB'])
            bestrun = min(runs, key=lambda x: x['_cert'])
            r['lagrangian_runs'] = {('surrogate' if x is sg else 'main'): dict(UB=x['UB'], UB_big_grid=x.get('UB_big_grid'),
                                    UB_certified=x['_cert'], hoard_max_viol=x.get('hoard_max_viol'),
                                    opt_subset=x.get('opt_subset'), iters=len(x['hist']),
                                    last_pred_decrease=x['hist'][-1]['pred_decrease']) for x in runs}
            lg = bestrun
            r['lagrangian_gain_UB_old_max_rule'] = lg['_cert']; r['lagrangian_finished'] = lg.get('finished', False)
            # fix bounds-F1: max(UB, UB_1.5x) is not a certificate; use the grid ladder at the same multipliers
            gl = L(os.path.join(OUT, f'grid_N{N}_k{kf}_lagr_N{N}_k{kf}.json'))
            if gl and gl.get('finished'):
                r['lagrangian_gain_UB'] = gl['UB_largest_grid']; r['grid_converged'] = gl['converged']
                r['grid_ladder'] = [(x['factor'], x['UB']) for x in gl['ladder']]; r['grid_steps'] = gl['steps']
                r['grid_tol'] = gl['tol']
            else:
                r['lagrangian_gain_UB'] = lg['_cert']; r['grid_converged'] = None
            r['hoard_max_viol'] = lg.get('hoard_max_viol')
            r['lagrangian_iters'] = len(lg['hist']); r['lagrangian_last_pred_decrease'] = lg['hist'][-1]['pred_decrease']
            r['lagrangian_mass_top5_max'] = max(e['mass_I_top5'] for e in lg['edge'])
            r['no_outage_UB'] = lg['no_outage']['UB']
            r['no_transship_gain'] = lg['no_transship']['gain_hi']; r['mu_net'] = lg['mu_net']
        ir = L(os.path.join(OUT, f'ir_N{N}_k{kf}.json'))
        if ir:
            r['IR_mean'] = ir['IR_mean']; r['IR_se'] = ir['IR_se']; r['IR_ucb95'] = ir['IR_ucb95']; r['IR_npaths'] = ir['npaths']
            r['IR_n_time_limit'] = ir['n_hit_time_limit']
        h = L(os.path.join(OUT, f'heur_N{N}_k{kf}.json'))
        if h:
            r['sim_NT'] = [h['NT']['reward'], h['NT']['reward_se']]; r['sim_LAG'] = [h['LAG']['reward'], h['LAG']['reward_se']]
            r['sim_n'] = h['n']
        pl = L(os.path.join(OUT, f'pool_N{N}_k{kf}.json'))
        if pl: r['sim_POOL'] = [pl['val']['reward'], pl['val']['reward_se']]; r['POOL_params'] = pl['chosen']
        sims = [r[k] for k in ('sim_NT', 'sim_LAG', 'sim_POOL') if k in r]
        if h and 'LAGD' in h: sims.append([h['LAGD']['reward'], h['LAGD']['reward_se']])
        if sims: r['best_sim'] = max(sims, key=lambda x: x[0])
        if N == 2:
            d = L(os.path.join(ENV, f'dp2_k{kf}_N400_Q300_S60.json'))
            r['exact_gain'] = d['transship']['gain']; r['exact_gain_hi'] = d['transship']['hi']
            r['exact_sim'] = [d['transship']['sim_val']['reward'], d['transship']['sim_val']['reward_se']]
            if 'lagrangian_gain_UB' in r:
                r['lagrangian_slack'] = r['lagrangian_gain_UB'] - r['exact_gain_hi']
                r['lagrangian_slack_rel'] = r['lagrangian_slack'] / r['exact_gain']
            if 'IR_mean' in r:
                r['IR_slack'] = r['IR_mean'] - r['exact_gain_hi']; r['IR_slack_rel'] = r['IR_slack'] / r['exact_gain']
        for k in ('lagrangian_gain_UB', 'IR_mean'):
            if k in r and 'best_sim' in r: r[k + '_gap_to_best_sim_rel'] = (r[k] - r['best_sim'][0]) / r[k]
        if 'lagrangian_gain_UB' in r and 'best_sim' in r:
            # gain bound vs 260-period episodic simulations of clock-free policies: a consistency check only
            # (fix bounds-F2; the episodic-vs-long-run difference is measured in verdict/out/longrun/)
            r['check_bound_above_best_sim'] = bool(r['lagrangian_gain_UB'] >= r['best_sim'][0])
            if 'IR_mean' in r: r['check_IR_above_best_sim'] = bool(r['IR_mean'] >= r['best_sim'][0])
        ep = L(os.path.join(OUT, f'episodic_N{N}_k{kf}.json'))
        if ep: r['episodic_lagrangian_ladder'] = [(x['factor'], x['free_start'], x['start30'], x['argmax_at_grid_top_any']) for x in ep['ladder']]
        if 'lagrangian_gain_UB' in r and 'no_transship_gain' in r:
            r['lagr_gap_to_NT_rel'] = (r['lagrangian_gain_UB'] - r['no_transship_gain']) / r['lagrangian_gain_UB']
        sens = sorted(glob.glob(os.path.join(OUT, f'lagr_N{N}_k{kf}_n*_q*.json')))
        if sens: r['grid_sensitivity'] = {os.path.basename(p): L(p)['UB'] for p in sens}
        rows[f'N{N}_k{kf}'] = r
chk = {}
for q in (300, 450):
    d = L(os.path.join(ENV, f'dp2_single_N400_Q{q}_S60.json'))
    if d: chk[f'dp2_single_Q{q}'] = {k: d[k]['gain'] for k in ('k0.0', 'k0.5')}
chk['this_no_transship_N2'] = {f'k{kf}': rows[f'N2_k{kf}'].get('no_transship_gain') for kf in (0.0, 0.5)}
rows['N2_single_retailer_check'] = chk
wl = L(os.path.join(OUT, 'warmup_loophole.json'))
if wl: rows['warmup_loophole_N2_k0'] = wl
json.dump(rows, open(os.path.join(OUT, 'bounds.json'), 'w'), indent=1)
f = lambda x, d=1: '-' if x is None else (f'{x:.{d}f}')
print('| N | kfrac | Lagrangian UB (gain) | IR UB (mean, SE) | no-outage UB | no-transship optimum | best policy sim (SE) | exact |')
print('|---|---|---|---|---|---|---|---|')
for k, r in rows.items():
    if 'N' not in r: continue
    ir = f"{f(r.get('IR_mean'))} ({f(r.get('IR_se'),2)})" if 'IR_mean' in r else 'not run'
    lag = f"{f(r['best_sim'][0])} ({f(r['best_sim'][1],2)})" if 'best_sim' in r else '-'
    print(f"| {r['N']} | {r['kfrac']} | {f(r.get('lagrangian_gain_UB'))} | {ir} | {f(r.get('no_outage_UB'))} | {f(r.get('no_transship_gain'))} | {lag} | {f(r.get('exact_gain'),3) if 'exact_gain' in r else '-'} |")
