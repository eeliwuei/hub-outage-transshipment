"""units added to the plan per hub and period in which the trigger acts: probe rule against scaled ordering (validation episodes, inside the envs tree of scaled ordering)"""
import os, sys, json; import numpy as np
N = int(sys.argv[1]); R = os.path.expanduser('~/scv_route_a/envs/'); sys.path.insert(0, R + f'hybrid{N}/work/main/policy3')
from planner3 import *
from common2 import NoClock
from evaluate import chunk_size
SEL = json.load(open(R + f"hybrid{N}/work/main/route_a/out/sel_orig_{N}.json"))["selected"]
ex0 = C.gen(N, chunk_size(N), 0, 'val'); n = 100; sl_ = slice(0, n); F = {'rule': R + ('base' if N == 10 else 'b20') + f'/work/main/policy3/out/cma_N{N}_hidden_c.npz', 'scaled': R + f'hybrid{N}/work/main/policy3/out/cma_N{N}_hidden_{SEL}.npz'}
for t, f in F.items():
    z = np.load(f); sl = z['sl'].astype(float); kit = Kit(N, bool(z['lump'])); v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
    pol = Planner(kit, v, 'hidden', probe=json.loads(str(z['probe']))); pol.ctm = float(z['ctm']); units = []; stores = []; o = pol.add_probe
    def wrap(q, *a):
        q0 = q.copy(); q1 = o(q, *a)
        for g, (m, j) in enumerate(pol.pj):
            d = (q1 - q0)[:, m]; k = (d > 0).any(1); units.extend(d[k].sum(1)); stores.extend((q1[:, m][k] > 0).sum(1))
        return q1
    pol.add_probe = wrap
    ex = C.Exo(ex0.N, ex0.loss, ex0.D[sl_], ex0.L[sl_], ex0.reg[sl_], ex0.down[sl_], None, ex0.split, ex0.Tw, ex0.Ts); env = C.VecEnv(ex, 0.0, 'hidden'); pf = NoClock(pol); pf.reset(n, N)
    for _ in range(ex.T): q, X = pf(env.state()); env.step(q, X)
    print(N, t, 'units %.1f stores %.2f hub-periods %d' % (np.mean(units), np.mean(stores), len(units)), flush=True)
