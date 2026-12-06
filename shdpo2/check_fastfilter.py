"""FastHMMFilter (model2.py) == baselines HMMFilter on N = 50 hidden val paths driven by the B5-belief anchor.
-> out/check_fastfilter.json"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model2 as M
import core as C
from filter import HMMFilter
from policies import Heur

class Both:
    def __init__(self, ref):
        self.ref = ref; self.f2 = M.FastHMMFilter(ref.N, ref.kfrac); self.md = 0.0; self.mdpd = 0.0; self.steps = 0
    def reset(self, B, N):
        self.ref.reset(B, N); self.f2.reset(B)
    def __call__(self, s):
        out = self.ref(s)          # ref steps its own filter (state.t used only inside the baseline reference)
        if s.t > 0:
            post = self.f2.update(self.f2.prior, s.last_q, s.last_r); self.f2.prior = self.f2.predict(post)
        self.md = max(self.md, float(np.abs(self.f2.prior - self.ref.filt.prior).max()))
        self.mdpd = max(self.mdpd, float(np.abs(self.f2.p_down() - self.ref.filt.p_down()).max())); self.steps += 1
        return out

t0 = time.time(); res = {}
for N in (50, 20):
    th, p = M.anchor_params(N, 'hidden', 0.0)
    b = Both(Heur('B5', N, 0.0, 'belief', p, th))
    ex = C.gen(N, 200, 0, 'val')
    C.rollout(b, ex, 0.0, 'hidden')
    res[f'N{N}'] = dict(episodes=200, steps=b.steps, max_abs_diff_prior=b.md, max_abs_diff_p_down=b.mdpd)
res['pass_1e-9'] = all(v['max_abs_diff_prior'] < 1e-9 for v in res.values() if isinstance(v, dict))
res['wall_s'] = time.time() - t0
json.dump(res, open(os.path.join(HERE, 'out', 'check_fastfilter.json'), 'w'), indent=1); print(res)
