"""Primal policies built from the bound tables, simulated in the env (val split) as lower references.

usage: python heur.py N KFRAC [n_episodes] -> out/heur_N{N}_k{KFRAC}.json
  NT  : no-transshipment optimum (each retailer runs its exact single-retailer DP table).
  LAGD: as LAG, but only retailers whose own hub is down receive and only retailers whose hub is up send.
  LAG : Lagrangian heuristic. Each retailer asks for its post-trade stock y_i from its subproblem table at the
        best multipliers; surpluses I_i - y_i > 0 are sent to deficits y_j - I_j > 0, split by weight
        B_j exp(-(CT_ij - 2)), columns cut to the deficit; orders from the table at the realised post-trade stock.
"""
import os, sys, json, time
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(k, '2')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model as M, core as C
from evaluate import run, metrics
OUT = os.path.join(HERE, 'out')


class TabPolicy:
    def __init__(self, N, kf, tabs, trade=True, down_only=False):
        self.ex = M.Exo(N); self.N = N; nt = C.net(N)
        self.NM = np.array([int(np.ceil(400 * s)) for s in nt.size])
        self.Y = [tabs[f'Y{i}'] for i in range(N)] if trade else None
        self.Q = [tabs[f'Q{i}'] if trade else tabs[f'NTQ{i}'] for i in range(N)]
        W = np.exp(-(nt.CT - 2.0)); np.fill_diagonal(W, 0.0); self.W = W
        self.trade = trade; self.down_only = down_only; self.over = 0; self.n = 0

    def __call__(self, s):
        e = self.ex.e_of_state(s); B, N = s.I.shape
        I = np.minimum(np.round(s.I).astype(int), self.NM[None]); self.over += int((s.I > self.NM[None]).sum()); self.n += B * N
        X = None; y = s.I
        if self.trade:
            yd = np.stack([self.Y[i][e[:, i], I[:, i]] for i in range(N)], 1).astype(float)
            Sx = np.maximum(s.I - yd, 0.0); Bd = np.maximum(yd - s.I, 0.0)
            if self.down_only:                                       # only retailers whose own hub is down receive
                Bd = Bd * s.down_i; Sx = Sx * (~s.down_i)
            w = self.W[None] * Bd[:, None, :]                       # (B, i, j)
            ws = w.sum(2, keepdims=True)
            X = np.where(ws > 0, Sx[:, :, None] * w / np.maximum(ws, 1e-12), 0.0)
            col = X.sum(1); sc = np.where(col > Bd, Bd / np.maximum(col, 1e-12), 1.0)
            X = X * sc[:, None, :]
            y = s.I - X.sum(2) + X.sum(1)
        yi = np.minimum(np.round(y).astype(int), self.NM[None])
        q = np.stack([self.Q[i][e[:, i], yi[:, i]] for i in range(N)], 1).astype(float)
        return q, X


def main(N, kf, n):
    t0 = time.time()
    tabs = np.load(os.path.join(OUT, f'lagr_N{N}_k{kf}_tables.npz'))
    res = dict(N=N, kfrac=kf, split='val', n=n)
    for name, trade, dn in (('NT', False, False), ('LAG', True, False), ('LAGD', True, True)):
        pol = TabPolicy(N, kf, tabs, trade, dn)
        t1 = time.time(); m = metrics(run(pol, N, 'full', kf, 'val', n), N); m['wall_s'] = round(time.time() - t1, 1)
        m['frac_stock_above_table'] = pol.over / max(pol.n, 1)
        res[name] = m
    res['wall_s'] = round(time.time() - t0, 1); res['finished'] = True
    json.dump(res, open(os.path.join(OUT, f'heur_N{N}_k{kf}.json'), 'w'), indent=1)
    print(json.dumps({k: (v['reward'], v['reward_se']) for k, v in res.items() if isinstance(v, dict)}))


if __name__ == '__main__':
    main(int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 2000)
