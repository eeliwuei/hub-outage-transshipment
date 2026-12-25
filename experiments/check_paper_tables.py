"""Recompute Tables 2 to 8 of the paper, with a pointer for Table 9, and Tables S5 and S6 of Online Resource 1 from the stored files. Needs only NumPy.
Not covered here: Table 1 (run single_hub_model/hub_structure.py, about 20 s with 6 processes), and in Online Resource 1 the held-out tables of all policies, the archived planner,
the repeated refits and the wrong filter (check_tables.py), the CVaR columns and the numerical upper estimates (../results/)."""
import os, json, glob
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); P = lambda *a: os.path.join(H, *a); J = lambda *a: json.load(open(P(*a)))
def ci(d, R=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(d); m = np.concatenate([d[rng.integers(0, n, (40, n))].mean(1) for _ in range(R // 40)]); return '%8.1f [%.1f, %.1f]' % (d.mean(), *np.percentile(m, [2.5, 97.5]))
print('Table 2 and Online Resource 1, further cases: small instance (shortfall in % of the optimal reward)')
for f in ('results.jsonl.txt', 'results_no_penalty.jsonl.txt'):
    for l in open(P('small_instance', f)):
        if l.startswith('{'):
            d = json.loads(l); o = d['optimal']; print('  n=%d freight=%s %s%s beliefs=%d  optimal %.1f silent %.0f%% wait %.1f |' % (d['n'], d['f'], 'prepaid' if d['prepaid'] else 'fee waiver', ' no penalty' if 'no_pen' in f else '', d['P'], o['value'], 100 * o['no_order_when_suspected'], o['wait']), *('%s %.1f' % (k, d[k]['below_opt_pct']) for k in ('one_step', 'probe_rule', 'scaled', 'floor')))
A = lambda t: np.load(P('test4', 'arrays', t + '.npz'))['reward'].astype(float)
print('Table 3: rewards and paired differences on 20,000 held-out episodes')
for N, best, so, sd, none in ((10, 'neutral_Vp1', 'hybrid_HVp1', 'floor_Fb0.8', 'P3_refit_no_probe'), (20, 'neutral_Rp0', 'hybrid_HRp0', 'floor_Fb0.4', 'neutral_Rn0')):
    h = f'N{N}_hidden_'; r = A(h + best); f = A(h + 'P3_refit'); print(f'  N={N} probe rule {r.mean():.1f}; first fit {f.mean():.1f}')
    for n, t in (('share of order', so), ('share of demand', sd), ('no tests', none)): x = A(h + t); print(f'    {n:28s} {x.mean():9.1f}', ci(r - x), 'recovered %.0f%%' % (100 * (x - A(h + none)).mean() / (r - A(h + none)).mean()))
    for n, t in (('one store, mean demand', 'ext_one_mu'), ('one store, open-hub order', 'ext_one_full'), ('every store, probe size', 'ext_all_small'), ('every store, mean demand', 'ext_all_mu'), ('single-hub model', 'ext_dpsim')): x = A(h + t); print(f'    {n:28s} {x.mean():9.1f}', ci(f - x))
def pair(d):
    a = np.load(P(d, 'scaled_ordering.npz')); q = os.path.join(d, 'share_of_demand_fit.npz'); b = np.load(P(q if os.path.exists(P(q)) else os.path.join(d, 'share_of_demand.npz'))); return a['rule'], a['noprobe'], a['scaled'], b['floor']
print('Table 4: fixed total quantity M, probe rule minus one store / divided, and by hub size')
FT = {k: np.load(P('fixed_total', k + '.npz')) for k in ('N10', 'N20', 'hub2', 'h2_21', 'h2_22', 'h2_23', 'h2_24', 'h2_25')}
for k, a in FT.items():
    print(f'  {k:6s}', J('fixed_total', k + '.json')['stores_per_hub'], ' '.join('M=%s %.1f/%.1f' % (m, (a['one_1'] - a['one_' + m]).mean(), (a['one_1'] - a['split_' + m]).mean()) for m in ('0.5', '1', '2', '3', '4', '6')), 'random %.1f' % (a['one_1'] - a['rand_1']).mean())
for m in (1, 2, 3, 4):
    x = [((a['one_1'] - a[f'dem_{m}']).mean(), J('fixed_total', k + '.json')['stores_per_hub'].count(m)) for k, a in FT.items() if k[0] == 'h' and m in J('fixed_total', k + '.json')['stores_per_hub']]; print('  hubs with %d stores: %d, probe rule minus share of demand per hub %.1f' % (m, sum(c for _, c in x), sum(v for v, _ in x) / sum(c for _, c in x)))
print('Table 5: environments (probe rule minus no tests, share of order, share of demand)')
for e in ('base', 'rec005', 'rec020', 'rec030', 'hub1', 'hub2', 'hub10', 'cost5', 'cost20', 'loss2', 'loss4', 'fr05', 'fr2', 'fr4'):
    r, n, s, d = pair('environments/' + e); print(f'  {e:7s} no tests {n.mean():8.1f}', ci(r - n), ci(r - s), ci(r - d), 'recovered %.0f%% %.0f%%' % (100 * (s - n).mean() / (r - n).mean(), 100 * (d - n).mean() / (r - n).mean()), 'wait %.2f' % J('environments', e, 'scaled_ordering.json')['wait']['noprobe'])
print('Table 6 and Table S5: topologies')
for t in ('t10', 't20'):
    M = []
    for i in range(1, 11): r, n, s, d = pair(f'topologies/{t}_{i:02d}'); M.append([(r - n).mean(), (r - s).mean(), (r - d).mean()]); print(f'  {t}_{i:02d}', ci(r - n), ci(r - s), ci(r - d))
    M = np.array(M); print('   ', t, 'mean', M.mean(0).round(1), 'min', M.min(0).round(1), 'max', M.max(0).round(1))
print('Table 7: further networks (probe rule minus no tests, share of order, share of demand)')
for k in ('h2_21', 'h2_22', 'h2_23', 'h2_24', 'h2_25', 'h1_21', 'h1_22', 'h1_23', 'pen0', 'pod'):
    a = np.load(P('further_networks', k, 'result.npz')); r = a['rule']; print(f'  {k:6s} no tests {a["noprobe"].mean():8.1f}', ci(r - a['noprobe']), ci(r - a['order']), ci(r - a['demand']), 'wait %.2f' % J('further_networks', k, 'result.json')['wait']['noprobe'])
print('Table 8: waits')
for N in (10, 20):
    for k, c in J('mechanism', f'wait_ci_N{N}.json')['cells'].items(): print(f'  N={N} {k:16s} mean {c["wait_mean"]:.2f} restricted {c["wait_km52"]:.2f} [{c["km_ci"][0]:.2f}, {c["km_ci"][1]:.2f}] paid to closed hubs {c["order_down"]:.1f}')
print('Table 9: see the section "ways of testing a suspected hub" and "mechanism" of check_tables.py')
