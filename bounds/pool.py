"""POOL: a simple tuned transshipment rule on top of the exact no-transshipment tables (a primal lower reference).

usage: python pool.py N KFRAC -> out/pool_N{N}_k{KFRAC}.json
Rule (full obs). Down retailers j (own hub down) want stock cd * mu_j; up retailers i keep ck * mu_i and send the
rest; shipments split by deficit x exp(-(CT_ij - 2)), columns cut to the deficit. Orders: the exact single-retailer
table at the post-shipment stock, plus, for up retailers, cx * (sum of down mu) * mu_i / (sum of up mu) to refill
what they ship. (cd, ck, cx) chosen on a 60-point grid on the TRAIN split; reported on VAL.
"""
import os, sys, json, time, itertools
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(k, '2')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model as M, core as C
from evaluate import run, metrics
OUT = os.path.join(HERE, 'out')


class Pool:
    def __init__(self, N, tabs, cd, ck, cx):
        self.ex = M.Exo(N); nt = C.net(N); self.mu = nt.mu
        self.NM = np.array([int(np.ceil(400 * s)) for s in nt.size])
        self.Q = [tabs[f'NTQ{i}'] for i in range(N)]
        W = np.exp(-(nt.CT - 2.0)); np.fill_diagonal(W, 0.0); self.W = W
        self.cd, self.ck, self.cx = cd, ck, cx

    def __call__(self, s):
        e = self.ex.e_of_state(s); B, N = s.I.shape; dn = s.down_i; up = ~dn
        Sx = np.maximum(s.I - self.ck * self.mu[None], 0.0) * up
        Dd = np.maximum(self.cd * self.mu[None] - s.I, 0.0) * dn
        w = self.W[None] * Dd[:, None, :]; ws = w.sum(2, keepdims=True)
        X = np.where(ws > 0, Sx[:, :, None] * w / np.maximum(ws, 1e-12), 0.0)
        col = X.sum(1); X = X * np.where(col > Dd, Dd / np.maximum(col, 1e-12), 1.0)[:, None, :]
        y = s.I - X.sum(2) + X.sum(1)
        yi = np.minimum(np.round(y).astype(int), self.NM[None])
        q = np.stack([self.Q[i][e[:, i], yi[:, i]] for i in range(N)], 1).astype(float)
        mdn = (dn * self.mu[None]).sum(1, keepdims=True); mup = np.maximum((up * self.mu[None]).sum(1, keepdims=True), 1e-9)
        q = q + up * self.cx * mdn * self.mu[None] / mup
        return q, X


def main(N, kf):
    t0 = time.time()
    tabs = np.load(os.path.join(OUT, f'lagr_N{N}_k{kf}_tables.npz'))
    ntr = 400 if N <= 10 else 250
    grid = list(itertools.product((1.5, 2.0, 3.0, 4.0, 5.0), (0.25, 0.5, 1.0), (0.25, 0.5, 1.0, 1.5)))
    tr = []
    for cd, ck, cx in grid:
        m = metrics(run(Pool(N, tabs, cd, ck, cx), N, 'full', kf, 'train', ntr), N)
        tr.append(dict(cd=cd, ck=ck, cx=cx, reward=m['reward'], se=m['reward_se']))
    b = max(tr, key=lambda r: r['reward'])
    nval = 2000 if N <= 10 else 1000
    mv = metrics(run(Pool(N, tabs, b['cd'], b['ck'], b['cx']), N, 'full', kf, 'val', nval), N)
    res = dict(N=N, kfrac=kf, train_n=ntr, grid=tr, chosen=b, val_n=nval, val=mv, wall_s=round(time.time() - t0, 1),
               episodes=dict(C.EPISODES), finished=True)
    json.dump(res, open(os.path.join(OUT, f'pool_N{N}_k{kf}.json'), 'w'), indent=1)
    print(N, kf, b, mv['reward'], mv['reward_se'])


if __name__ == '__main__':
    main(int(sys.argv[1]), float(sys.argv[2]))
