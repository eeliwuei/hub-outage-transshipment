"""Original networks: pick the scaled-ordering policy with the highest training reward among the six fits and a share grid on three stored tables
(best no-probe fit, first probe fit, best probe fit). The grid policies are written as cma files so that eval_hybrid_fits.py can score them on test4. usage: sel_orig.py N 2000 val"""
import os, sys, json, shutil
import numpy as np
import sel_hy as S
N = S.N; T = os.path.expanduser('~/scv_route_a/envs/'); P = '/work/main/policy3/out/'
SRC = {10: dict(n='base' + P + 'cma_N10_hidden_n', c='base' + P + 'cma_N10_hidden_c', b='neutral10' + P + 'cma_N10_hidden_Vp1'),
       20: dict(n='neutral20' + P + 'cma_N20_hidden_Rn0', c='b20' + P + 'cma_N20_hidden_c', b='neutral20' + P + 'cma_N20_hidden_Rp0')}[N]
H = {t: S.load(f'cma_N{N}_hidden_{t}', True)[0] for t in {10: ('H', 'HRn0', 'HRn1', 'HVn0', 'HVn1', 'HVp1'), 20: ('H', 'Hn', 'HRn1', 'HVn0', 'HVn1', 'HRp0')}[N]}
for a, f in SRC.items():
    z = dict(np.load(T + f + '.npz'))
    for c in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6):
        t = f'G{a}{c}'; z['probe'] = np.array(json.dumps(dict(rho=c, kappa=1.0, tau=0.1, form='scaled'))); np.savez_compressed(os.path.join(S.OUT, f'cma_N{N}_hidden_{t}.npz'), **z); H[t] = S.load(f'cma_N{N}_hidden_{t}', True)[0]
tr = {t: float(v['reward'].mean()) for t, v in S.evaluate_all(H, 'train', S.NE).items()}; best = max(tr, key=tr.get)
json.dump(dict(N=N, train=tr, selected=best, sources=SRC), open(os.path.join(S.HERE0, 'out', f'sel_orig_{N}.json'), 'w'), indent=1); print(N, best, {k: round(v, 1) for k, v in sorted(tr.items(), key=lambda x: -x[1])})
