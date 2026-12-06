"""Torch twin == numpy env to 1e-9 on random rollouts, N in {2,5,10,50}, both obs, both kfrac, all loss modes
at N=2. Random state feedback orders + random (often infeasible) transshipments, dense and sparse.
-> out/verify_twin.json"""
import json, os, time, numpy as np, torch
torch.set_num_threads(2)
import core as C
from env_torch import TorchEnv, rollout_torch

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)
res = {'cases': []}
worst_all = 0.0
cases = [(N, 'persistent', obs, k) for N in (2, 5, 10, 50) for obs in ('full', 'hidden') for k in C.KFRACS]
cases += [(2, 'iid', 'full', 0.0), (2, 'stress', 'full', 0.0), (2, 'stress', 'hidden', 0.0)]
for (N, loss, obs, kf) in cases:
    B = 64 if N < 50 else 32
    ex = C.gen(N, B, 7, 'dev', loss)
    e1 = C.VecEnv(ex, kf, obs); e2 = TorchEnv(ex, kf, obs)
    nt = ex.net; worst = 0.0
    sparse = N == 50
    if sparse:
        k = 4
        nb = np.argsort(nt.dist, 1)[:, 1:k + 1]
        src = np.repeat(np.arange(N), k); dst = nb.ravel()
    for t in range(ex.T):
        s1, s2 = e1.state(), e2.state()
        worst = max(worst, float(np.abs(s1.vec() - s2.vec().numpy()).max()))
        q = np.maximum(rng.uniform(0.5, 4.0, (B, N)) * nt.mu - s1.I, 0) * (rng.random((B, N)) < 0.85)
        q = q + rng.normal(0, 3, (B, N))             # some negative requests to exercise the clamp
        if t % 4 == 0:
            X = None; X2 = None
        elif sparse:
            x = rng.exponential(1.0, (B, len(src))) * nt.mu[src][None] * (rng.random((B, len(src))) < 0.3)
            X = dict(src=src, dst=dst, x=x); X2 = dict(src=src, dst=dst, x=torch.as_tensor(x))
        else:
            X = rng.exponential(1.0, (B, N, N)) * nt.mu[None, :, None] * (rng.random((B, N, N)) < 0.3)
            X2 = torch.as_tensor(X)
        r1 = e1.step(q, X); r2 = e2.step(torch.as_tensor(q), X2)
        for kk in ('reward',) + C.COMPS + ('unmet', 'deliv', 'q'):
            worst = max(worst, float(np.abs(r1[kk] - r2[kk].numpy()).max()))
        worst = max(worst, float(np.abs(e1.I - e2.I.numpy()).max()), float(np.abs(e1.W - e2.W.numpy()).max()))
    worst = max(worst, float(np.abs(e1.wmax - e2.wmax.numpy()).max()))
    worst_all = max(worst_all, worst)
    res['cases'].append(dict(N=N, loss=loss, obs=obs, kfrac=kf, B=B, periods=ex.T, sparse_X=sparse, max_abs_diff=worst))
    print(N, loss, obs, kf, 'max abs diff', worst, flush=True)

# full rollout() vs rollout_torch() with a smooth parametric policy, plus a gradient check
N = 10; ex = C.gen(N, 64, 11, 'dev')
nt = C.net(N)
w = torch.full((N,), 2.0, dtype=torch.float64, requires_grad=True)
mut = torch.as_tensor(nt.mu)
def pol_t(s): return (w * mut - s.I).clamp(min=0)
def pol_n(s): return np.maximum(2.0 * nt.mu - s.I, 0)
o1 = C.rollout(pol_n, ex, 0.5, 'full'); o2 = rollout_torch(pol_t, ex, 0.5, 'full')
d_roll = max(float(np.abs(o1[k] - o2[k].detach().numpy()).max()) for k in ('reward', 'unmet', 'wmax') + C.COMPS)
o2['reward'].mean().backward()
g = w.grad.numpy().copy()
eps = 1e-5
def J(v):
    out = C.rollout(lambda s: np.maximum(v * nt.mu - s.I, 0), ex, 0.5, 'full'); return out['reward'].mean()
fd = np.array([(J(np.where(np.arange(N) == i, 2.0 + eps, 2.0)) - J(np.where(np.arange(N) == i, 2.0 - eps, 2.0))) / (2 * eps)
               for i in range(N)])
worst_all = max(worst_all, d_roll)
res.update(rollout_max_abs_diff=d_roll, grad_pathwise=g.tolist(), grad_finite_diff=fd.tolist(),
           grad_max_abs_diff=float(np.abs(g - fd).max()), tol=1e-9, max_abs_diff=worst_all,
           **{'pass': bool(worst_all < 1e-9)})
print('rollout diff', d_roll, 'grad', g.round(4), 'fd', fd.round(4))
json.dump(res, open(os.path.join(HERE, 'out', 'verify_twin.json'), 'w'), indent=1)
print('PASS' if res['pass'] else 'FAIL', worst_all)
