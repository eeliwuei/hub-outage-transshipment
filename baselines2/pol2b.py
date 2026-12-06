"""Round-2 review repair (DESIGN_MAIN F2R): hidden-observation B6 ('B6-belief') = B6 rule on the exact filter belief, plus probe.

x = (y0, y1, y2, ps, keep, tau_r, tau_d, pr, dnw).  Rule:
  exact filter (Filter2) -> pd_i = P(own hub down), pu_i = 1 - pd_i, regime probabilities p_r.
  receiver iff pd_i > tau_r; donor-eligible iff pd_j < tau_d and not a receiver; round-1 greedy LP transport with donor
  protection keep mu_j (pol2.Heur2._lp_keep).
  S_up = nv + ps * (receiver targets pooled at the nearest donor) + (sum_r p_r y_r) mu_i;  T = receiver target.
  q_i = ceil( pu_i (S_up_i - pos_i)^+ + dnw pd_i (T_i - pos_i)^+ + pr mu_i 1{receiver} ).
pr is a probe at believed-down retailers (it uses no information of the regime); pr = dnw = 0, ps = 1, keep = 0, y = theory is the
B5-belief rule of round 1 apart from the regime weighting. Nothing reads state.t.
"""
import numpy as np
from pol2 import Heur2, iceil

LO = np.array([0, 0, 0, 0, 0, .01, .01, 0, 0.])
HI = np.array([8, 8, 8, 3, 4, .99, .99, 1.5, 1.5])
SC = np.array([.3, .3, .3, .3, .3, .15, .15, .1, .1])          # CMA-ES coordinate scales


class B6Bel(Heur2):
    def __init__(self, N, kfrac, x, theory):
        super().__init__('B5', N, kfrac, 'belief2', {'tau_r': x[5], 'tau_d': x[6]}, theory)
        self.x = np.asarray(x, float)

    def __call__(self, s):
        ni = self.ni; I = s.I; B, N = I.shape; x = self.x
        self.filt.step(s)
        pd = np.clip(self.filt.p_down()[:, ni.hub_of], 0.0, 1.0); pu = 1.0 - pd
        d = pd > x[5]; up = (pd < x[6]) & ~d
        q0 = np.where(d, np.minimum(iceil(ni.nv[None] - I), ni.qcap_dn), iceil(ni.nv[None] - I))
        X, donor1, has1, T = self._lp_keep(I, d, up, q0, x[4])
        ex = np.zeros((B, N)); np.add.at(ex, (np.repeat(np.arange(B), N), donor1.ravel()), (d * has1 * T).ravel())
        S_up = ni.nv[None] + x[3] * ex + (self.filt.p_reg() @ x[:3])[:, None] * ni.mu[None]
        pos = I - X.sum(2) + X.sum(1)
        return iceil(pu * np.maximum(S_up - pos, 0) + x[8] * pd * np.maximum(T - pos, 0) + x[7] * ni.mu * d), X
