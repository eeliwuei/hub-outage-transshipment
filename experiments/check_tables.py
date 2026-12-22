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
        diff(R['hidden learned'], R['hidden planner refit without probe'], 'learned - planner, both without probe')
        diff(R['hidden planner refit without probe'], R['hidden B6-belief'], 'planner without probe - B6-belief')
    diff(R['hidden learned with probe'], R['hidden learned'], 'probe gain, learned policy')
    diff(R['hidden learned'], R['hidden B6-belief'], 'learned without probe - B6-belief')

print('== mechanism: wait after a hub recovery, probe gain and payments to closed hubs (validation episodes)')
for N in (10, 20):
    c = json.load(open(os.path.join(HERE, 'mechanism', f'exp3_N{N}_val.json')))['cells']; p, q = c['probe_ship'], c['noprobe_ship']
    print('   N = %d planner   wait without probe %.2f, with %.2f; gain %.1f; paid to closed hubs %.1f' % (
        N, q['resume_delay_mean'], p['resume_delay_mean'], p['reward'] - q['reward'], p['order_down']))
    c = json.load(open(os.path.join(HERE, 'mechanism', f'exp3b_N{N}_val.json')))['cells']
    p = [c[f'learned_s{s}|probe|ship'] for s in range(5)]; q = [c[f'learned_s{s}|noprobe|ship'] for s in range(5)]
    r = lambda v, d: f'{min(v):.{d}f} to {max(v):.{d}f}'
    print('   N = %d learned   wait without probe %s, with %s; gain %s; paid to closed hubs %s' % (
        N, r([x['resume_delay_mean'] for x in q], 2), r([x['resume_delay_mean'] for x in p], 2),
        r([x['reward'] - y['reward'] for x, y in zip(p, q)], 0), r([x['order_down'] for x in p], 0)))
    b = c['B6bel|probe|ship']; print('   N = %d B6-belief wait %.2f; paid to closed hubs %.1f' % (N, b['resume_delay_mean'], b['order_down']))

print('== environments: probe gain against the planner refitted without the probe')
for e in sorted(glob.glob(os.path.join(HERE, 'environments', '*'))):
    d = json.load(open(os.path.join(e, 'exp1.json'))); b = d['gain_vs_noprobe_refit']; c = d['cells']
    print('   %-7s gain %7.1f [%6.1f, %6.1f]   wait after recovery, periods: with probe %.2f, without %.2f' % (
        os.path.basename(e), b['mean'], b['ci95'][0], b['ci95'][1], c['probe']['resume_delay_mean'], c['noprobe_refit']['resume_delay_mean']))

print('== topologies: probe gain and planner without probe minus retuned B6-belief')
for N in (10, 20):
    g, h = [], []
    for e in sorted(glob.glob(os.path.join(HERE, 'topologies', f't{N}_*'))):
        d = json.load(open(os.path.join(e, 'exp_test4.json'))); g.append(d['gain_vs_noprobe_refit']['mean']); h.append(d['noprobe_refit_minus_b6']['mean'])
    g = np.array(g); h = np.array(h)
    print('   N = %d, %d networks: gain mean %.1f, sd %.1f, range %.1f to %.1f; planner without probe - B6-belief mean %.1f' % (
        N, len(g), g.mean(), g.std(ddof=1), g.min(), g.max(), h.mean()))
