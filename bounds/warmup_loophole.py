"""Size of the warm-up loophole of the episodic metric: orders placed in the unscored warm-up are free.
Policy: exact N=2 DP table (env/out/dp2_k0.0_N400_Q300_S60_tables.npz) plus an extra order of x units per
retailer at t = T_WARM - 1. Val split, 4000 episodes -> out/warmup_loophole.json"""
import os, sys, json
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(k, '2')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'env'))
os.chdir(os.path.join(HERE, '..', 'env'))
import core as C
from dp2 import TablePolicy
from evaluate import run, metrics, paired_bootstrap
tabs = dict(np.load('out/dp2_k0.0_N400_Q300_S60_tables.npz'))
class Extra:
    def __init__(self, x): self.p = TablePolicy(tabs); self.x = x
    def __call__(self, s):
        q, X = self.p(s)
        if s.t == C.T_WARM - 1: q = q + self.x
        return q, X
res = {}; base = None
for x in (0, 50, 100, 200, 400):
    a = run(Extra(x), 2, 'full', 0.0, 'val', 4000); m = metrics(a, 2)
    res[str(x)] = dict(reward=m['reward'], se=m['reward_se'])
    if base is None: base = a['reward']
    else: res[str(x)]['diff_vs_0'] = float((a['reward'] - base).mean()); res[str(x)]['diff_se'] = float((a['reward'] - base).std(ddof=1) / np.sqrt(4000))
json.dump(res, open(os.path.join(HERE, 'out', 'warmup_loophole.json'), 'w'), indent=1)
print(json.dumps(res))
