"""Heuristic baselines B1-B5 for KimNet(N, obs, kfrac) (DESIGN_MAIN.md Sec. 3).

All levels are multiples of the retailer's mean demand mu_i (so one parameter serves retailers of every size).
Orders are integers (ceil), so the filter's integer likelihoods stay exact.

Information modes (`info`):
  'full'   : true regime and hub states (obs='full').
  'filter' : obs='hidden'; regime and hub states = MAP state of the exact HMM filter (filter.py).
  'detect' : obs='hidden', no filter; per-hub last-delivery detector: a hub is flagged down when an informative
             retailer of it (last order > K_i + Lmax_i) received <= K_i, flagged up when one received more;
             a down flag expires after DET_EXPIRE periods (then the hub is treated as up, which probes it).
             The regime is unknown in this mode, so the levels have no regime index.
  'belief' : obs='hidden'; exact HMM filter, acting on the belief probabilities (added 2026-11-30, fix F1/F4,
             same belief information as S-HDPO): a hub counts as down when P(down) > tau (tuned); the regime is
             the argmax of the marginal regime belief; the order is gated like S-HDPO's order head,
             q_i = P(up_i) (S_up_i - pos_i)^+ + P(down_i) min((S_dn_i - pos_i)^+, K_i + ceil(E L_i)) 1{K_i>0}
                   + pr mu_i 1{believed down}   (pr = tuned probe size),
             then rounded up. Two extra tuned parameters (tau, pr), also for B5 (B5-belief = theory levels with
             tuned tau and probe, so it is no longer untuned).

B1 regime-blind base stock: S_i = a mu_i, orders every period, ignores all disruption information
   (identical in every info mode).
B2 regime-aware base stock: S_i = a[r, d_i] mu_i, d_i = own hub (believed) down. While the hub is (believed)
   down the order is capped at K_i + ceil(E L_i) (0 at kfrac = 0) when obs='full'. In the hidden modes there is
   no cap: the down level a[r, 1] then also sets how hard a believed-down hub is probed (a capped version that
   never probes was run first and is kept in out/superseded_capped_hidden/).
B3 B2 + nearest-neighbour rule: a (believed) down retailer with I_i < b mu_i asks its k nearest (believed) up
   retailers (k = 1 at N = 2, else 2) for (b mu_i - I_i)^+ in equal shares; donors give at most
   (I_j - keep mu_j)^+ (proportional cut). Orders are placed on the position after shipments.
B4 B2 + myopic LP transshipment: one-period expected-shortage balancing. A (believed) down receiver i is filled
   up to T_i = F_i^{-1}(1 - (c + 1) / 53) (lost sale 52 vs transport c + one period of holding) from its nearest
   up donors in order of cost (4 nearest), net of its expected own delivery; up donors give from all their stock
   (they re-order the same period, zero lead). Solved greedily receiver by receiver (exact when donors do not
   bind). Orders are placed on the position after shipments.
B5 theory-only (no tuning): B4 transport; up level = newsvendor quantile F_j^{-1}(42/43) + the targets of the
   receivers for which j is the nearest up donor (next period's shipments leave beginning stock)
   + the network buffer Y_r share (mu_j / mu_net) from theory.py (Lundberg gamma, Perron prefactor, cost-balanced
   eps); down level = T_i with the capped order.
"""
import numpy as np
from filter import HMMFilter, mixture_pmf, C

DET_EXPIRE = 7     # periods; = smallest k with 0.9^k < 0.5 (a known outage is then more likely over than not)
PEN_LOST = C.PRICE + C.PEN          # 52: revenue lost + penalty per unit of unmet demand


class NetInfo:
    _cache = {}

    def __new__(cls, N, kfrac):
        key = (N, kfrac)
        if key in cls._cache: return cls._cache[key]
        self = super().__new__(cls); cls._cache[key] = self
        nt = C.net(N); self.N = N; self.nt = nt; self.mu = nt.mu; self.CT = nt.CT; self.hub_of = nt.hub_of
        self.G = nt.G; self.K = nt.caps(kfrac); self.kfrac = kfrac
        self.pD = [mixture_pmf(s, C.DEM) for s in nt.size]
        self.pL = [mixture_pmf(s, C.LOSS) for s in nt.size]
        self.EL = np.array([np.arange(len(p)) @ p for p in self.pL])
        self.Lmax = np.array([np.nonzero(np.cumsum(p) < 1 - 1e-6)[0].max() + 1 if (np.cumsum(p) < 1 - 1e-6).any() else 0 for p in self.pL])
        self.qcap_dn = np.where(self.K > 0, self.K + np.ceil(self.EL), 0.0)
        self.cdfD = [np.cumsum(p) for p in self.pD]
        self.quant = lambda i, p: float(np.searchsorted(self.cdfD[i], p))
        self.nv = np.array([self.quant(i, 42.0 / 43.0) for i in range(N)])
        # receiver targets T[j, i] for donor j -> receiver i
        self.Ttab = np.array([[self.quant(i, 1 - (self.CT[j, i] + 1) / 53.0) for i in range(N)] for j in range(N)])
        # expected delivery while down for integer order q
        qm = int(self.qcap_dn.max()) + 1
        self.ER = np.zeros((N, qm + 1))
        for i in range(N):
            p = self.pL[i]; l = np.arange(len(p))
            for q in range(qm + 1):
                self.ER[i, q] = p @ np.minimum(np.maximum(q - l, 0), self.K[i])
        if N > 1:
            self.order = np.array([[j for j in np.argsort(self.CT[i], kind='stable') if j != i] for i in range(N)])   # (N, N-1)
        else:
            self.order = np.zeros((1, 0), int)
        return self


def iceil(x):
    return np.ceil(np.maximum(x, 0.0) - 1e-9)


class Heur:
    """kind in B1..B5; params: dict of arrays (see make_params)."""

    def __init__(self, kind, N, kfrac, info, params=None, theory=None):
        self.kind, self.N, self.kfrac, self.info = kind, N, kfrac, info
        self.ni = NetInfo(N, kfrac); self.p = params or {}
        self.theory = theory
        self.filt = HMMFilter(N, kfrac) if info in ('filter', 'belief') and kind != 'B1' else None
        # order cap while (believed) down: only with full observation. In the hidden modes the order while the
        # hub is believed down is not capped, so the tuned down level also acts as a probe of the recovery.
        self.capdn = self.ni.qcap_dn if info == 'full' else np.full(N, np.inf)

    def reset(self, B, N):
        if self.filt is not None: self.filt.reset(B)
        if self.info == 'detect':
            self.flag = np.zeros((B, self.ni.G), bool); self.age = np.zeros((B, self.ni.G), int)

    # ------------------------------------------------------------------ information
    def _beliefs(self, s):
        ni = self.ni; B = s.I.shape[0]
        if self.info == 'full':
            return s.reg, s.down_i.astype(bool), s.down.astype(bool)
        if self.info == 'filter':
            self.filt.step(s); reg, dg = self.filt.map_state()
            return reg, dg[:, ni.hub_of], dg
        # detector
        if s.t > 0:
            inf = s.last_q > ni.K + ni.Lmax
            dn = inf & (s.last_r <= ni.K + 1e-6); upo = inf & (s.last_r > ni.K + 1e-6)
            Hd = np.zeros((B, ni.G), bool); Hu = np.zeros((B, ni.G), bool)
            for g in range(ni.G):
                m = ni.hub_of == g; Hd[:, g] = dn[:, m].any(1); Hu[:, g] = upo[:, m].any(1)
            age = np.where(Hd, 0, self.age + 1)
            flag = np.where(Hd, True, np.where(Hu, False, self.flag)) & (age < DET_EXPIRE)
            self.flag, self.age = flag, np.where(flag, age, 0)
        return np.zeros(B, int), self.flag[:, ni.hub_of], self.flag

    # ------------------------------------------------------------------ transport rules
    def _ranks(self, up):
        ni = self.ni
        U = up[:, ni.order]                                          # (B, N, N-1) donor up?
        return np.cumsum(U, 2) * U

    def _nn_rule(self, I, d, up):
        ni = self.ni; B, N = I.shape
        b, keep = float(self.p['b']), float(self.p['keep'])
        k = 1 if N == 2 else 2
        R = self._ranks(up); sel = (R >= 1) & (R <= k)
        nsel = sel.sum(2)
        deficit = d * np.maximum(b * ni.mu - I, 0.0)
        req = sel * (deficit / np.maximum(nsel, 1))[:, :, None]       # (B, recv i, m)
        X = np.zeros((B, N, N))
        X[:, ni.order, np.arange(N)[:, None]] = req                   # X[b, donor, recv]
        avail = up * np.maximum(I - keep * ni.mu, 0.0)
        outr = X.sum(2); sc = np.minimum(1.0, avail / np.maximum(outr, 1e-12))
        return X * sc[:, :, None]

    def _lp_rule(self, I, d, up, q0):
        ni = self.ni; B, N = I.shape
        R = self._ranks(up)
        X = np.zeros((B, N, N)); avail = up * I.copy()
        bi = np.arange(B)
        first = np.argmax(R == 1, 2); has1 = (R == 1).any(2)
        donor1 = ni.order[np.arange(N)[None], first]                  # (B, N)
        T = ni.Ttab[donor1, np.arange(N)[None]]
        qi = np.minimum(q0, ni.qcap_dn).astype(int)
        rhat = np.take_along_axis(np.broadcast_to(ni.ER, (B,) + ni.ER.shape), qi[..., None], 2)[..., 0]
        need = d * has1 * np.maximum(T - I - rhat, 0.0)
        for m in range(1, min(4, N - 1) + 1):
            idx = np.argmax(R == m, 2); ok = (R == m).any(2)
            dj = ni.order[np.arange(N)[None], idx]                     # (B, N) m-th nearest up donor of i
            for i in range(N):
                act = ok[:, i] & (need[:, i] > 0)
                if not act.any(): continue
                j = dj[:, i]
                x = np.where(act, np.minimum(need[:, i], avail[bi, j]), 0.0)
                avail[bi, j] -= x; need[:, i] -= x; X[bi, j, i] += x
        return X, donor1, has1, T

    # ------------------------------------------------------------------ policy
    def __call__(self, s):
        ni = self.ni; I = s.I; B, N = I.shape
        kind = self.kind
        if kind == 'B1':
            return iceil(float(self.p['a']) * ni.mu - I)
        if self.info == 'belief':
            return self._belief_act(s)
        reg, d, dg = self._beliefs(s)
        up = ~d
        if kind == 'B5':
            return self._b5(I, reg, d, up)
        a = np.asarray(self.p['a'], float)                            # (nreg, 2)
        S = a[np.minimum(reg, a.shape[0] - 1)][:, None, :]            # (B, 1, 2)
        S = np.where(d, S[..., 1], S[..., 0]) * ni.mu
        cap = np.where(d, self.capdn, np.inf)
        if kind == 'B2' or N == 1:
            return np.minimum(iceil(S - I), cap)
        if kind == 'B3':
            X = self._nn_rule(I, d, up)
        else:
            q0 = np.minimum(iceil(S - I), cap)
            X, _, _, _ = self._lp_rule(I, d, up, q0)
        pos = I - X.sum(2) + X.sum(1)
        return np.minimum(iceil(S - pos), cap), X

    def _b5(self, I, reg, d, up):
        ni = self.ni; B, N = I.shape; th = self.theory
        Y = np.asarray(th['Y'])[reg]                                  # (B,) network buffer by (believed) regime
        Tself = ni.nv[None].repeat(B, 0)
        q0 = np.minimum(iceil(Tself - I), np.where(d, self.capdn, np.inf))
        X, donor1, has1, T = self._lp_rule(I, d, up, q0)
        extra = np.zeros((B, N))
        np.add.at(extra, (np.repeat(np.arange(B), N), donor1.ravel()), (d * has1 * T).ravel())
        S_up = ni.nv[None] + extra + Y[:, None] * ni.mu[None] / ni.mu.sum()
        S = np.where(d, T, S_up)
        cap = np.where(d, self.capdn, np.inf)
        pos = I - X.sum(2) + X.sum(1)
        return np.minimum(iceil(S - pos), cap), X


    def _belief_act(self, s):
        ni = self.ni; I = s.I; B, N = I.shape; kind = self.kind
        self.filt.step(s)
        pdg = self.filt.p_down(); dg = pdg > float(self.p['tau'])
        reg = self.filt.p_reg().argmax(1)
        pdi = pdg[:, ni.hub_of]; d = dg[:, ni.hub_of]; up = ~d; pu = 1.0 - pdi
        X = None
        if kind == 'B5':
            th = self.theory; Y = np.asarray(th['Y'])[reg]
            Tself = ni.nv[None].repeat(B, 0)
            q0 = np.where(d, np.minimum(iceil(Tself - I), ni.qcap_dn), iceil(Tself - I))
            X, donor1, has1, T = self._lp_rule(I, d, up, q0)
            extra = np.zeros((B, N))
            np.add.at(extra, (np.repeat(np.arange(B), N), donor1.ravel()), (d * has1 * T).ravel())
            S_up = ni.nv[None] + extra + Y[:, None] * ni.mu[None] / ni.mu.sum()
            S_dn = T
        else:
            a = np.asarray(self.p['a'], float)
            Sa = a[np.minimum(reg, a.shape[0] - 1)]                    # (B, 2)
            S_up = Sa[:, None, 0] * ni.mu[None]; S_dn = Sa[:, None, 1] * ni.mu[None]
            S_up = np.broadcast_to(S_up, (B, N)); S_dn = np.broadcast_to(S_dn, (B, N))
            if kind == 'B3' and N > 1:
                X = self._nn_rule(I, d, up)
            elif kind == 'B4' and N > 1:
                q0 = np.where(d, np.minimum(iceil(S_dn - I), ni.qcap_dn), iceil(S_up - I))
                X, _, _, _ = self._lp_rule(I, d, up, q0)
        pos = I if X is None else I - X.sum(2) + X.sum(1)
        Qu = np.maximum(S_up - pos, 0.0); Qd = np.minimum(np.maximum(S_dn - pos, 0.0), ni.qcap_dn)
        q = iceil(pu * Qu + (1.0 - pu) * Qd + float(self.p['pr']) * ni.mu * d)
        return q if X is None else (q, X)


# ---------------------------------------------------------------------- parameter vectors for the tuner
def dims(kind, info):
    nreg = 1 if info == 'detect' else 3
    if info == 'belief': return {'B2': 2 * nreg, 'B3': 2 * nreg + 2, 'B4': 2 * nreg, 'B5': 0}[kind] + 2
    return {'B1': 1, 'B2': 2 * nreg, 'B3': 2 * nreg + 2, 'B4': 2 * nreg}[kind]


def make_params(kind, info, x):
    x = np.asarray(x, float)
    nreg = 1 if info == 'detect' else 3
    if kind == 'B1': return {'a': x[0]}
    if info == 'belief':
        p = {'tau': x[-2], 'pr': x[-1]}
        if kind != 'B5':
            p.update(make_params(kind, 'filter', x[:-2]))
        return p
    p = {'a': x[:2 * nreg].reshape(nreg, 2)}
    if kind == 'B3': p['b'] = x[2 * nreg]; p['keep'] = x[2 * nreg + 1]
    return p


def x0(kind, info):
    nreg = 1 if info == 'detect' else 3
    if kind == 'B1': return np.array([2.0])
    a = np.tile([1.8, 1.0], nreg)
    if kind == 'B3': return np.r_[a, 1.5, 1.0]
    return a


def bounds(kind, info):
    n = dims(kind, info)
    lo = np.zeros(n); hi = np.full(n, 12.0)
    if info == 'belief':
        lo[-2], hi[-2] = 0.02, 0.98          # tau
        lo[-1], hi[-1] = 0.0, 1.5            # probe size / mu_i
    return lo, hi
