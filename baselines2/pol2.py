"""Round-2 heuristic policies (subclass of ../baselines/policies.Heur; round-1 rules unchanged).

New information mode info='belief2' (hidden obs; '-belief' in the round-2 tables; differs from the round-1 internal
'belief' variant, which used the argmax regime and a separate probe size):
  exact HMM filter (Filter2) -> P(hub g down) and P(regime r) at the start of the period, before acting.
  pd_i = P(own hub of i down), pu_i = 1 - pd_i, p_r = regime probabilities.
  B2-B4: belief-weighted levels  S_up_i = mu_i sum_r p_r a[r,0],  S_dn_i = mu_i sum_r p_r a[r,1];
         order  q_i = ceil( pu_i (S_up_i - pos_i)^+ + pd_i (S_dn_i - pos_i)^+ )   (no cap: S_dn also probes).
  B3, B4, B5: receiver if pd_i > tau_r, donor-eligible if pd_j < tau_d and not a receiver (tau_r, tau_d tuned).
         B3 = nearest-neighbour rule of round 1 on these sets; B4/B5 = round-1 greedy LP transport on these sets.
  B5: theory levels; S_up = nv + pooled receiver targets + (sum_r p_r Y_r) mu_i / mu_net, S_dn = receiver target T;
      same belief-weighted order. Tuned: tau_r, tau_d only.
  Parameter vectors: B2 a(6); B3 a(6), b, keep, tau_r, tau_d; B4 a(6), tau_r, tau_d; B5 tau_r, tau_d.
B6 (full obs): B5 with its free scalars tuned: buffer per regime y_r (S_up gets y_r mu_i instead of
  Y_r mu_i / mu_net; initial y_r = Y_r / mu_net, i.e. B5), pooling share ps (multiplies the receiver targets added
  to the up level of each receiver's nearest up donor; initial 1), donor protection level keep (a donor ships only
  from (I_j - keep mu_j)^+; initial 0). x = (y_0, y_1, y_2, ps, keep); x0 reproduces B5 exactly.
Nothing here reads state.t (all evaluation runs under common2.NoClock).
"""
import numpy as np
from common2 import Filter2, C
from policies import Heur, iceil, make_params as mp1


class Heur2(Heur):
    def __init__(self, kind, N, kfrac, info, params=None, theory=None):
        super().__init__(kind, N, kfrac, 'filter' if info == 'belief2' else info, params, theory)
        self.info = info
        if self.filt is not None or (info == 'belief2' and kind != 'B1'):
            self.filt = Filter2(N, kfrac)
        if info == 'belief2': self.capdn = np.full(N, np.inf)

    # detector without the clock (at the first period last_q = 0, so no retailer is informative: same as round 1)
    def _beliefs(self, s):
        ni = self.ni; B = s.I.shape[0]
        if self.info != 'detect': return super()._beliefs(s)
        inf = s.last_q > ni.K + ni.Lmax
        dn = inf & (s.last_r <= ni.K + 1e-6); upo = inf & (s.last_r > ni.K + 1e-6)
        Hd = np.zeros((B, ni.G), bool); Hu = np.zeros((B, ni.G), bool)
        for g in range(ni.G):
            m = ni.hub_of == g; Hd[:, g] = dn[:, m].any(1); Hu[:, g] = upo[:, m].any(1)
        age = np.where(Hd, 0, self.age + 1)
        flag = np.where(Hd, True, np.where(Hu, False, self.flag)) & (age < 7)
        self.flag, self.age = flag, np.where(flag, age, 0)
        return np.zeros(B, int), self.flag[:, ni.hub_of], self.flag

    def _lp_keep(self, I, d, up, q0, keep):
        """Round-1 greedy LP transport (policies.Heur._lp_rule) with donor protection level keep mu_j."""
        ni = self.ni; B, N = I.shape
        R = self._ranks(up)
        X = np.zeros((B, N, N)); avail = up * np.maximum(I - keep * ni.mu, 0.0)
        bi = np.arange(B)
        first = np.argmax(R == 1, 2); has1 = (R == 1).any(2)
        donor1 = ni.order[np.arange(N)[None], first]
        T = ni.Ttab[donor1, np.arange(N)[None]]
        qi = np.minimum(q0, ni.qcap_dn).astype(int)
        rhat = np.take_along_axis(np.broadcast_to(ni.ER, (B,) + ni.ER.shape), qi[..., None], 2)[..., 0]
        need = d * has1 * np.maximum(T - I - rhat, 0.0)
        for m in range(1, min(4, N - 1) + 1):
            idx = np.argmax(R == m, 2); ok = (R == m).any(2)
            dj = ni.order[np.arange(N)[None], idx]
            for i in range(N):
                act = ok[:, i] & (need[:, i] > 0)
                if not act.any(): continue
                j = dj[:, i]
                x = np.where(act, np.minimum(need[:, i], avail[bi, j]), 0.0)
                avail[bi, j] -= x; need[:, i] -= x; X[bi, j, i] += x
        return X, donor1, has1, T

    def __call__(self, s):
        if self.kind == 'B6': return self._b6(s)
        if self.info == 'belief2' and self.kind != 'B1': return self._belief2(s)
        return super().__call__(s)

    def _b6(self, s):
        ni = self.ni; I = s.I; B, N = I.shape; p = self.p
        reg, d = s.reg, s.down_i.astype(bool); up = ~d
        y = np.asarray(p['y'], float)[reg]
        q0 = np.minimum(iceil(ni.nv[None] - I), np.where(d, self.capdn, np.inf))
        X, donor1, has1, T = self._lp_keep(I, d, up, q0, float(p['keep']))
        extra = np.zeros((B, N))
        np.add.at(extra, (np.repeat(np.arange(B), N), donor1.ravel()), (d * has1 * T).ravel())
        S_up = ni.nv[None] + float(p['ps']) * extra + y[:, None] * ni.mu[None]
        S = np.where(d, T, S_up)
        pos = I - X.sum(2) + X.sum(1)
        return np.minimum(iceil(S - pos), np.where(d, self.capdn, np.inf)), X

    def _belief2(self, s):
        ni = self.ni; I = s.I; B, N = I.shape; kind = self.kind; p = self.p
        self.filt.step(s)
        pdg = self.filt.p_down(); preg = self.filt.p_reg()            # (B, G), (B, 3)
        pd = np.clip(pdg[:, ni.hub_of], 0.0, 1.0); pu = 1.0 - pd
        X = None
        if kind != 'B2' and N > 1:
            d = pd > float(p['tau_r']); up = (pd < float(p['tau_d'])) & ~d
        if kind == 'B5':
            Y = preg @ np.asarray(self.theory['Y'], float)              # (B,)
            q0 = np.where(d, np.minimum(iceil(ni.nv[None] - I), ni.qcap_dn), iceil(ni.nv[None] - I))
            X, donor1, has1, T = self._lp_rule(I, d, up, q0)
            extra = np.zeros((B, N))
            np.add.at(extra, (np.repeat(np.arange(B), N), donor1.ravel()), (d * has1 * T).ravel())
            S_up = ni.nv[None] + extra + Y[:, None] * ni.mu[None] / ni.mu.sum()
            S_dn = T
        else:
            a = np.asarray(p['a'], float)                                # (3, 2)
            lv = preg @ a                                                # (B, 2)
            S_up = lv[:, 0:1] * ni.mu[None]; S_dn = lv[:, 1:2] * ni.mu[None]
            if kind == 'B3' and N > 1:
                X = self._nn_rule(I, d, up)
            elif kind == 'B4' and N > 1:
                q0 = iceil(pu * np.maximum(S_up - I, 0) + pd * np.maximum(S_dn - I, 0))
                X, _, _, _ = self._lp_rule(I, d, up, q0)
        pos = I if X is None else I - X.sum(2) + X.sum(1)
        q = iceil(pu * np.maximum(S_up - pos, 0.0) + pd * np.maximum(S_dn - pos, 0.0))
        return q if X is None else (q, X)


# ---------------------------------------------------------------------------- parameter vectors
def dims2(kind, info):
    if kind == 'B6': return 5
    if info == 'belief2': return {'B2': 6, 'B3': 10, 'B4': 8, 'B5': 2}[kind]
    from policies import dims
    return dims(kind, info)


def make_params2(kind, info, x):
    x = np.asarray(x, float)
    if kind == 'B6': return {'y': x[:3], 'ps': x[3], 'keep': x[4]}
    if info == 'belief2':
        p = {}
        if kind != 'B5': p['a'] = x[:6].reshape(3, 2)
        if kind == 'B3': p['b'] = x[6]; p['keep'] = x[7]
        if kind != 'B2': p['tau_r'] = x[-2]; p['tau_d'] = x[-1]
        return p
    return mp1(kind, info, x)


def bounds2(kind, info):
    n = dims2(kind, info)
    if kind == 'B6':
        return np.array([0, 0, 0, 0, 0.0]), np.array([8, 8, 8, 3, 4.0])
    lo = np.zeros(n); hi = np.full(n, 12.0)
    if info == 'belief2' and kind != 'B2':
        lo[-2:] = 0.01; hi[-2:] = 0.99
    return lo, hi
