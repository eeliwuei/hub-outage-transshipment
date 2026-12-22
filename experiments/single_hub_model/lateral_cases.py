"""Post hoc comparison: probe gain of the single-hub model with lateral supply against the simulated networks.

The model is solved with and without the probe action at the parameters of each of the 14 environments. A store that does
not order from its hub is supplied laterally at freight f = 4 per unit, the mean unit freight of the networks, times the
freight multiplier. The gain per period is (1 - beta) times the difference in value at belief h, times the number of hubs.
With 10 stores per hub the 10-store network has a single hub, so that case is solved without lateral supply.
usage: python lateral_cases.py      (about 20 s, writes out_lateral.json)
"""
import os, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from probe_dp import solve, loss_pmf
HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [('base', {}, 1, 2), ('rec005', dict(r=0.05), 1, 2), ('rec020', dict(r=0.20), 1, 2), ('rec030', dict(r=0.30), 1, 2),
         ('hub1', dict(n=1), 1, 10), ('hub2', dict(n=2), 1, 5), ('hub10', dict(n=10, f=None), 1, 1), ('cost5', dict(c=5), 1, 2),
         ('cost20', dict(c=20), 1, 2), ('loss2', {}, 2, 2), ('loss4', {}, 4, 2), ('fr05', dict(f=2.0), 1, 2), ('fr2', dict(f=8.0), 1, 2), ('fr4', dict(f=16.0), 1, 2)]

def wait_without_probe(f, r=0.10, h=0.03, c=10, mu=35, n=5, beta=0.99, G=2001):
    """periods after a confirmed outage until the optimal policy without a probe orders again, and the one-step (myopic) count"""
    a = f * mu; b = c * mu; p = np.linspace(0, 1, G); V = np.zeros(G); ph = p * (1 - r) + (1 - p) * h
    while True:
        F = n * ((1 - p) * a - p * b) + beta * ((1 - p) * np.interp(h, p, V) + p * np.interp(1 - r, p, V)); W = np.maximum(F, beta * np.interp(ph, p, V))
        if np.abs(W - V).max() < 1e-9 * max(1, np.abs(W).max()): break
        V = W
    out = []
    for thr in (p[F >= beta * np.interp(ph, p, V)].max(), a / (a + b)):
        x, t = 1 - r, 0
        while x > thr and t < 1000: x = x * (1 - r) + (1 - x) * h; t += 1
        out.append(t if t < 1000 else None)
    return out

def run(case):
    name, kw, sd, hubs = case; k = dict(f=4.0); k.update(kw); pmf = loss_pmf(sdmult=sd)
    A = solve(pmf=pmf, probe=True, **k); B = solve(pmf=pmf, probe=False, **k)
    return dict(name=name, hubs=hubs, f=k['f'], gain_per_hub=A['V_h'] - B['V_h'], gain_network=hubs * (A['V_h'] - B['V_h']))

if __name__ == '__main__':
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as ex: R = list(ex.map(run, CASES))
    for x in R:
        d = json.load(open(os.path.join(HERE, '..', 'environments', x['name'], 'exp1.json'))); x['observed'] = d['gain_vs_noprobe_refit']['mean']
        x['model_pct'] = 100 * x['gain_network'] / R[0]['gain_network']; x['observed_pct'] = 100 * x['observed'] / R[0].get('observed', x['observed'])
        print('%-7s hubs %2d  model %6.1f (%4.0f%% of base)   observed %6.1f (%4.0f%% of base)' % (x['name'], x['hubs'], x['gain_network'], x['model_pct'], x['observed'], x['observed_pct']))
    rk = lambda v: np.argsort(np.argsort(v)); rho = float(np.corrcoef(rk([x['model_pct'] for x in R]), rk([x['observed_pct'] for x in R]))[0, 1])
    w = {str(f): wait_without_probe(f) for f in (2.0, 4.0, 8.0, 16.0)}
    print('Spearman rank correlation over 14 environments %.2f' % rho); print('periods to resume ordering without a probe, freight: [optimal, one-step]', w)
    json.dump(dict(cases=R, spearman=rho, resume_without_probe=w), open(os.path.join(HERE, 'out_lateral.json'), 'w'), indent=1)
