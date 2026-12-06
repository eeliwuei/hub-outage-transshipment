"""Throughput of the numpy env and the torch twin -> out/timing.json.
steps/s = episodes x periods simulated per second (policy time included; exogenous sampling timed separately)."""
import json, os, time, numpy as np, torch
torch.set_num_threads(2)
import core as C
from env_torch import rollout_torch
HERE = os.path.dirname(os.path.abspath(__file__))
res = {}
for N in (2, 10, 50):
    nt = C.net(N); B = 2000 if N <= 10 else 500
    t = time.time(); ex = C.gen(N, B, 0, 'dev'); tg = time.time() - t
    k = min(4, N - 1); nb = np.argsort(nt.dist, 1)[:, 1:k + 1]; src = np.repeat(np.arange(N), k); dst = nb.ravel()
    def pol_none(s): return np.maximum(2.0 * nt.mu - s.I, 0)
    def pol_dense(s):
        X = np.zeros((s.I.shape[0], N, N)); X[:, src, dst] = 0.1 * s.I[:, src]
        return np.maximum(2.0 * nt.mu - s.I, 0), X
    def pol_sparse(s): return np.maximum(2.0 * nt.mu - s.I, 0), dict(src=src, dst=dst, x=0.1 * s.I[:, src])
    r = dict(B=B, gen_s=round(tg, 3), gen_steps_per_s=round(B * C.T / tg))
    for name, p in (('no_X', pol_none), ('dense_X', pol_dense), ('sparse_X', pol_sparse)):
        t = time.time(); C.rollout(p, ex, 0.0, 'full'); dt = time.time() - t
        r['numpy_' + name] = round(B * C.T / dt)
    mut = torch.as_tensor(nt.mu); w = torch.full((N,), 2.0, dtype=torch.float64, requires_grad=True)
    Bt = min(B, 500); ex2 = C.gen(N, Bt, 1, 'dev')
    t = time.time(); o = rollout_torch(lambda s: ((w * mut - s.I).clamp(min=0), dict(src=src, dst=dst, x=0.1 * s.I[:, src])), ex2, 0.0); tf = time.time() - t
    t = time.time(); o['reward'].mean().backward(); tb = time.time() - t
    r.update(torch_B=Bt, torch_forward_steps_per_s=round(Bt * C.T / tf), torch_fwd_bwd_steps_per_s=round(Bt * C.T / (tf + tb)))
    res[f'N{N}'] = r; print(N, r, flush=True)
res['threads'] = dict(torch=2, omp=os.environ.get('OMP_NUM_THREADS')); res['load_at_start'] = os.getloadavg()
json.dump(res, open(os.path.join(HERE, 'out', 'timing.json'), 'w'), indent=1)
