"""Recompute the reported figures of the follow-up experiments from the files in this folder. Needs only NumPy.

usage: python check_tables.py            (run from anywhere)

test4          held-out split of 20,000 episodes on the original networks (arrays in test4/arrays)
environments   14 one-parameter environments at 10 stores, 2,000 validation episodes each
topologies     10 resampled networks at 10 and at 20 stores, 2,000 test4 episodes each
"""
import os, glob, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, 'test4', 'arrays')

def L(tag): return np.load(os.path.join(A, tag + '.npz'))['reward'].astype(float)
def learned(N, obs, suf=''): return np.mean([L(f'N{N}_{obs}_shdpo2{suf}_s{s}') for s in range(5)], axis=0)
def diff(a, b, name):
    d = a - b; m = d.mean(); s = d.std(ddof=1) / np.sqrt(len(d))
    print(f'   {name:46s} {m:9.1f}  [{m - 1.96 * s:8.1f}, {m + 1.96 * s:8.1f}]')

print('== test4: mean reward per period (normal-approximation 95% intervals for paired differences)')
for N in (10, 20, 50):
    R = {'visible planner': L(f'N{N}_full_policy3'), 'visible learned': learned(N, 'full'),
         'visible B6': L(f'N{N}_full_B6'), 'visible B5': L(f'N{N}_full_B5'),
         'hidden planner': L(f'N{N}_hidden_policy3'), 'hidden planner, probe off': L(f'N{N}_hidden_P3_no_probe'),
         'hidden learned with probe': learned(N, 'hidden', '_probe'), 'hidden learned': learned(N, 'hidden')}
    for k in ('B6-belief', 'B5-belief-r1', 'B5-belief', 'B4-belief'): R['hidden ' + k] = L(f'N{N}_hidden_{k}')
    if N < 50:
        R['hidden planner refit with probe'] = L(f'N{N}_hidden_P3_refit'); R['hidden planner refit without probe'] = L(f'N{N}_hidden_P3_refit_no_probe')
    print(f' N = {N}')
    for k, v in R.items(): print(f'   {k:46s} {v.mean():9.1f}')
    diff(R['hidden planner'], R['hidden planner, probe off'], 'probe gain, planner, tables not refitted')
    if N < 50:
        diff(R['hidden planner refit with probe'], R['hidden planner refit without probe'], 'probe gain, planner, both arms refitted')
        diff(R['hidden learned'], R['hidden planner refit without probe'], 'learned - planner first refit, no probe')
        diff(R['hidden planner refit without probe'], R['hidden B6-belief'], 'planner first refit, no probe - B6-belief')
        def tr(f): d = json.load(open(os.path.join(HERE, f))); return d['rec'][d['selected']]['train_eval']
        first = {10: 'topologies/base', 20: 'topologies/b20'}[N]; fits = {}
        for arm, suf, old in (('p', '', 'c'), ('n', '_no_probe', 'n')):
            fits[arm] = {'first': (tr(f'{first}/cma_N{N}_hidden_{old}.json'), L(f'N{N}_hidden_P3_refit{suf}'))}
            for s in 'RV':
                for k in '01': fits[arm][s + k] = (tr(f'refits/cma_N{N}_hidden_{s}{arm}{k}.json'), L(f'N{N}_hidden_neutral_{s}{arm}{k}'))
        for k in fits['p']: diff(fits['p'][k][1], fits['n'][k][1], f'probe gain, refitted pair {k}')
        bp, bn = (max(fits[a].values(), key=lambda v: v[0])[1] for a in 'pn')
        diff(bp, bn, 'probe gain, best training score of each arm')
        diff(learned(N, 'hidden'), bn, 'learned - planner best refit, no probe'); diff(bn, R['hidden B6-belief'], 'planner best refit, no probe - B6-belief')
        t2 = max(('A8', 'A5'), key=lambda t: tr(f'priced/cma_N{N}_hidden_{t}.json')); p1 = L(f'N{N}_hidden_priced_P1'); p2 = L(f'N{N}_hidden_priced_{t2}'); rule = R['hidden planner refit with probe']
        print(f'   model-based probe {p1.mean():.1f}, hub resumption ({t2}) {p2.mean():.1f}')
        diff(rule, p1, 'probe rule - model-based probe'); diff(rule, p2, 'probe rule - hub resumption'); diff(p2, bn, 'hub resumption - best refit, no probe'); diff(p1, bn, 'model-based probe - best refit, no probe')
    diff(R['hidden learned with probe'], R['hidden learned'], 'probe gain, learned policy')
    diff(R['hidden learned'], R['hidden B6-belief'], 'learned without probe - B6-belief')

print('== ways of testing a suspected hub (first refit with the rule minus each alternative; hybrid is the FIRST share-of-order fit, not the policy reported in the paper, see check_paper_tables.py)')
for N in (10, 20):
    rule = L(f'N{N}_hidden_P3_refit'); nop = L(f'N{N}_hidden_' + {10: 'P3_refit_no_probe', 20: 'neutral_Rn0'}[N]); best = L(f'N{N}_hidden_' + {10: 'neutral_Vp1', 20: 'neutral_Rp0'}[N])
    print(f' N = {N}')
    for t in ('hybrid', 'ext_one_mu', 'ext_one_full', 'ext_all_small', 'ext_all_mu', 'ext_all_full', 'priced_P1', 'ext_dpsim'):
        x = L(f'N{N}_hidden_{t}'); diff(rule, x, f'rule - {t} ({x.mean():.1f})')
    h = L(f'N{N}_hidden_hybrid'); diff(h, nop, 'scaled ordering - best refit, no probe'); diff(h, L(f'N{N}_hidden_B6-belief'), 'scaled ordering - B6-belief'); diff(best, h, 'best probe fit - scaled ordering'); diff(best, L(f'N{N}_hidden_B6-belief'), 'best probe fit - B6-belief')
    for m, k in (('recovery 0.05', 'rec0.05'), ('recovery 0.20', 'rec0.20'), ('hazards x0.5', 'haz0.5'), ('hazards x2', 'haz2')): diff(L(f'N{N}_hidden_ext_mis{k}p'), L(f'N{N}_hidden_ext_mis{k}n'), 'probe gain, wrong filter, true ' + m)
    F = lambda t: np.load(os.path.join(HERE, 'noship', f'N{N}_{t}.npz'))['reward'].astype(float)
    for s in '01':
        g0 = F('Rp' + s) - F('Rn' + s); g1 = L(f'N{N}_hidden_neutral_Rp{s}') - L(f'N{N}_hidden_neutral_Rn{s}')
        diff(F('Rp' + s), F('Rn' + s), f'probe gain without shipments, seed {s}'); diff(g1, g0, f'gain with minus gain without shipments, seed {s}')
        c = json.load(open(os.path.join(HERE, 'noship', f'wait_N{N}_seed{s}.json')))['cells']['noprobe_refit']; print(f"   wait without shipments and probes, seed {s}: {c['resume_delay_mean']:.2f}")
    c = json.load(open(os.path.join(HERE, 'mechanism', f'wait_exp34_N{N}.json')))['cells']
    for t in ('probe_orig', 'hybrid', 'P1', 'noprobe_best', 'archived_noprobe'): print('   wait %-18s mean %.2f, restricted mean %.2f, censored %d, paid to closed hubs %.1f' % (t, c[t]['wait_mean'], c[t]['wait_km52'], c[t]['censored'], c[t]['order_down']))
print('== scaled ordering: fits and selected policy in the original networks')
for N in (10, 20):
    d = json.load(open(os.path.join(HERE, 'scaled_ordering', f'stats_scaled_N{N}.json'))); sel = d['selected']; rule = L(f'N{N}_hidden_P3_refit'); tr0 = json.load(open(os.path.join(HERE, 'scaled_ordering', f'sel_orig_{N}.json')))['train']
    print(f'   N = {N}, selected {sel}, highest training reward: {max(tr0, key=tr0.get) == sel}')
    for t in dict.fromkeys(list(d['fits']) + [sel]):
        x = L(f'N{N}_hidden_hybrid' + ('' if t == 'H' else '_' + t)); diff(rule, x, f'rule - scaled fit {t} ({x.mean():.1f})')
    x = L(f'N{N}_hidden_hybrid' + ('' if sel == 'H' else '_' + sel)); diff(x, L(f'N{N}_hidden_' + {10: 'P3_refit_no_probe', 20: 'neutral_Rn0'}[N]), 'selected - best refit, no probe'); diff(L(f'N{N}_hidden_ext_one_mu'), x, 'one store, mean demand - selected')
    c = json.load(open(os.path.join(HERE, 'mechanism', f'wait_scaled_N{N}.json')))['cells']['scaled_selected']; print('   wait mean %.2f, restricted mean %.2f, censored %d, paid to closed hubs %.1f' % (c['wait_mean'], c['wait_km52'], c['censored'], c['order_down']))
print('== scaled ordering in the environments and topologies')
for f in sorted(glob.glob(os.path.join(HERE, 'environments', '*', 'scaled_ordering.npz')) + glob.glob(os.path.join(HERE, 'topologies', '*', 'scaled_ordering.npz'))):
    z = np.load(f); a, b, c = z['rule'], z['scaled'], z['noprobe']; diff(a, b, 'rule - scaled, %s (share recovered %.0f%%)' % (os.path.basename(os.path.dirname(f)), 100 * (b - c).mean() / (a - c).mean()))
print('== rollout policy, first 400 episodes at 10 stores')
for b in ('noprobe', 'rule'):
    x = np.load(os.path.join(HERE, 'rollout', f'rollout_N10_{b}_test4_M100_H25.npz'))['reward'].astype(float)
    for t in ('P3_refit', 'P3_refit_no_probe'): diff(x, L('N10_hidden_' + t)[:len(x)], f'rollout on {b} - {t}')

print('== mechanism: wait after a hub recovery, probe gain and payments to closed hubs (validation episodes)')
for N in (10, 20):
    c = json.load(open(os.path.join(HERE, 'mechanism', f'exp3_N{N}_val.json')))['cells']; p, q = c['probe_ship'], c['noprobe_ship']
    print('   N = %d planner   wait without probe %.2f, with %.2f; gain %.1f; paid to closed hubs %.1f' % (
        N, q['resume_delay_mean'], p['resume_delay_mean'], p['reward'] - q['reward'], p['order_down']))
    c = json.load(open(os.path.join(HERE, 'mechanism', f'exp3c_N{N}_val.json')))['cells']
    p = [c[f'learned_s{s}|probe|ship'] for s in range(5)]; q = [c[f'learned_s{s}|noprobe|ship'] for s in range(5)]
    r = lambda v, d: f'{min(v):.{d}f} to {max(v):.{d}f}'
    print('   N = %d learned   wait without probe %s, with %s; gain %s; paid to closed hubs %s' % (
        N, r([x['resume_delay_mean'] for x in q], 2), r([x['resume_delay_mean'] for x in p], 2),
        r([x['reward'] - y['reward'] for x, y in zip(p, q)], 0), r([x['order_down'] for x in p], 0)))
    b = c['B6bel|noprobe|ship']; print('   N = %d B6-belief wait %.2f; paid to closed hubs %.1f' % (N, b['resume_delay_mean'], b['order_down']))

print('== environments: probe gain against the planner refitted without the probe')
for e in sorted(glob.glob(os.path.join(HERE, 'environments', '*'))):
    d = json.load(open(os.path.join(e, 'exp1.json'))); b = d['gain_vs_noprobe_refit']; c = d['cells']
    print('   %-7s gain %7.1f [%6.1f, %6.1f]   wait after recovery, periods: with probe %.2f, without %.2f' % (
        os.path.basename(e), b['mean'], b['ci95'][0], b['ci95'][1], c['probe']['resume_delay_mean'], c['noprobe_refit']['resume_delay_mean']))

G = lambda e: (lambda z: z['probe|reward'] - z['noprobe_refit|reward'])(np.load(os.path.join(HERE, 'environments', e, 'arrays.npz')))
diff(G('loss4'), G('base'), 'prediction 7: gain at loss sd x4 minus x1, paired')
print('== topologies: probe gain and planner without probe minus retuned B6-belief')
for N in (10, 20):
    g, h = [], []
    for e in sorted(glob.glob(os.path.join(HERE, 'topologies', f't{N}_*'))):
        d = json.load(open(os.path.join(e, 'exp_test4.json'))); g.append(d['gain_vs_noprobe_refit']['mean']); h.append(d['noprobe_refit_minus_b6']['mean'])
    g = np.array(g); h = np.array(h)
    print('   N = %d, %d networks: gain mean %.1f, sd %.1f, range %.1f to %.1f; planner without probe - B6-belief mean %.1f' % (
        N, len(g), g.mean(), g.std(ddof=1), g.min(), g.max(), h.mean()))
