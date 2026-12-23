"""Original networks: paired contrasts of every scaled-ordering fit and of the selected policy with the probe rule (20,000 test4 episodes)."""
import json, os, sys
import numpy as np
R = os.path.expanduser('~/scv_route_a/'); T = R + 'work/main/route_a/out/test4/'; rw = lambda t: np.load(T + 'arr/' + t + '.npz')['reward'].astype(float)
def ci(d, reps=10000, seed=20261224):
    n = len(d); rng = np.random.default_rng(seed); m = np.empty(reps)
    for i in range(0, reps, 40): b = min(40, reps - i); m[i:i + b] = d[rng.integers(0, n, size=(b, n))].mean(1)
    return np.percentile(m, [2.5, 97.5]).round(1).tolist()
BP = {10: 'neutral_Vp1', 20: 'neutral_Rp0'}; BN = {10: 'P3_refit_no_probe', 20: 'neutral_Rn0'}; F = {10: ['H', 'HRn0', 'HRn1', 'HVn0', 'HVn1', 'HVp1'], 20: ['H', 'Hn', 'HRn1', 'HVn0', 'HVn1', 'HRp0']}
n = int(sys.argv[1]); h = f'N{n}_hidden_'; sel = json.load(open(R + f'envs/hybrid{n}/work/main/route_a/out/sel_orig_{n}.json')); S = sel['selected']; g = lambda t: rw(h + 'hybrid' + ('' if t == 'H' else '_' + t)); s = g(S)
Z = np.load(R + f'envs/hybrid{n}/work/main/policy3/out/cma_N{n}_hidden_{S}.npz'); out = dict(N=n, selected=S, probe=json.loads(str(Z['probe'])), reward=s.mean(), fits={t: g(t).mean() for t in F[n]})
rule = rw(h + 'P3_refit'); best = rw(h + BP[n]); nop = rw(h + BN[n]); b6 = rw(h + 'B6-belief')
for k, x, y in (('first rule - selected', rule, s), ('best rule - selected', best, s), ('selected - best no-probe', s, nop), ('selected - B6-belief', s, b6), ('one store mean demand - selected', rw(h + 'ext_one_mu'), s), ('model-based with recourse - selected', rw(h + 'priced_P1'), s), ('selected - first scaled fit', s, g('H'))):
    d = x - y; out[k] = dict(diff=round(d.mean(), 1), ci=ci(d), pct=round(100 * d.mean() / y.mean(), 2))
json.dump(out, open(T + f'stats_scaled_N{n}.json', 'w'), indent=1); print(json.dumps(out))
