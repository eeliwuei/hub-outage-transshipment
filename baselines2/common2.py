"""Shared round-2 helpers for baselines2 (round-1 code in ../baselines is imported, never edited).

* NoClock(policy): passes the policy a copy of the state WITHOUT the attribute t (DESIGN_MAIN R2: no policy may read
  the clock). Any access to state.t raises AttributeError, so a policy that runs under NoClock provably ignores t.
* Filter2: the exact HMM filter of ../baselines/filter.py whose step() counts its own calls instead of reading
  state.t (the round-1 filter used `state.t > 0` only to skip the update at the first period; same output).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
BL = os.path.join(HERE, '..', 'baselines'); ENV = os.path.join(HERE, '..', 'env')
for p in (ENV, BL):
    if p not in sys.path: sys.path.insert(0, p)
import numpy as np
import core as C
from filter import HMMFilter

OUT = os.path.join(HERE, 'out')
CELLS_N = (2, 10, 20, 50)


def strip_t(s):
    s2 = s.__class__.__new__(s.__class__)
    s2.__dict__.update({k: v for k, v in s.__dict__.items() if k != 't'})
    return s2


class NoClock:
    def __init__(self, pol): self.pol = pol

    def reset(self, B, N):
        if hasattr(self.pol, 'reset'): self.pol.reset(B, N)

    def __call__(self, s): return self.pol(strip_t(s))


class Filter2(HMMFilter):
    def reset(self, B):
        super().reset(B); self.k = 0

    def step(self, state):
        if self.k > 0:
            post = self.update(self.prior, np.asarray(state.last_q, float), np.asarray(state.last_r, float))
            self.prior = self.predict(post)
        self.k += 1
        return self.prior
