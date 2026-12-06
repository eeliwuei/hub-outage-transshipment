"""Exact HMM filter over the exogenous state e = (regime r, hub-down vector z) of KimNet(N, 'hidden', kfrac).

Shared by the baselines (B2-B5 hidden) and available to the new method.

Observation model (core.VecEnv.step, loss='persistent'): retailer i orders q_i, receives
    up:   r_i = max(q_i - L_i, 0)
    down: r_i = min(max(q_i - L_i, 0), K_i),  K_i = floor(kfrac * mu_i)
with L_i = max(round(s_i Z), 0), Z Kim's loss mixture (independent of everything). Demand carries no
information on e. So the likelihood of e_{t-1} given (q_{t-1}, r_{t-1}) factorises over hubs.

Transition (core.gen): r' ~ P_REG[r]; given r', with prob HC[r'] a common shock takes every up hub down,
otherwise each up hub fails with prob HI[r']; each down hub recovers with prob REC (also in a shock period).
e_0: regime ~ PI_REG, all hubs up.

The belief is kept as a dense tensor b[B, 3, 2^G] (bit g of the hub index = hub g down), exact. The hub
transition is applied axis by axis (2x2 kernels), so one step costs O(B 3 2^G G).

    f = HMMFilter(N, kfrac); f.reset(B)
    at each period t: post = f.step(state)   # state.last_q, state.last_r from the env (hidden obs)
    f.prior          -> P(e_t | deliveries up to t-1), shape (B, 3, 2^G)
    f.map_state()    -> (reg (B,), down (B, G) bool) most likely joint state under the prior of e_t
    f.p_down()       -> (B, G) marginal P(hub g down at t)
"""
import os, sys
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'env'))
import core as C


def mixture_pmf(size, law, kmax=None):
    """Exact pmf on 0..kmax of max(round(size * Z), 0), Z ~ N(m, s), m ~ U{lo..hi}, s ~ U{slo..shi}."""
    kmax = kmax or int(np.ceil(size * (law['hi'] + 7 * law['shi']))) + 2
    k = np.arange(kmax + 1)
    cdf = np.zeros(kmax + 1)
    n = 0
    for m in range(law['lo'], law['hi'] + 1):
        for s in range(law['slo'], law['shi'] + 1):
            cdf += norm.cdf(((k + 0.5) / size - m) / s); n += 1
    cdf /= n
    pmf = np.diff(np.concatenate([[0.0], cdf]))
    pmf[-1] += 1 - pmf.sum()
    return pmf


class HMMFilter:
    def __init__(self, N, kfrac):
        self.nt = C.net(N); self.N = N; self.G = self.nt.G; self.kfrac = kfrac
        self.cap = self.nt.caps(kfrac)
        self.hub_of = self.nt.hub_of
        self.pL = [mixture_pmf(s, C.LOSS) for s in self.nt.size]
        self.LMAX = max(len(p) for p in self.pL)
        self.PL = np.zeros((N, self.LMAX + 1)); self.CL = np.ones((N, self.LMAX + 1))   # pmf, cdf (padded)
        for i, p in enumerate(self.pL):
            self.PL[i, :len(p)] = p; self.CL[i, :len(p)] = np.cumsum(p)
        self.nst = 2 ** self.G
        bits = (np.arange(self.nst)[:, None] >> np.arange(self.G)[None]) & 1
        self.bits = bits.astype(bool)                                   # (2^G, G)
        self.Kns = np.array([[[1 - C.HI[r], C.HI[r]], [C.REC, 1 - C.REC]] for r in range(3)])   # [r', from, to]
        self.Ks = np.array([[0.0, 1.0], [C.REC, 1 - C.REC]])

    # ------------------------------------------------------------------ helpers
    def _pmf(self, l):          # P(L_i = l), l (B,N) int
        l = np.clip(l, -1, self.LMAX)
        v = np.take_along_axis(np.broadcast_to(self.PL, (l.shape[0],) + self.PL.shape), np.clip(l, 0, self.LMAX)[..., None], 2)[..., 0]
        return np.where(l < 0, 0.0, v)

    def _cdf(self, l):          # P(L_i <= l)
        lc = np.clip(l, 0, self.LMAX)
        v = np.take_along_axis(np.broadcast_to(self.CL, (l.shape[0],) + self.CL.shape), lc[..., None], 2)[..., 0]
        return np.where(l < 0, 0.0, v)

    def lik(self, q, r):
        """Per-retailer likelihoods (B,N) of the delivery r given order q: (up, down)."""
        tol = 1e-6
        q = np.asarray(q, float); r = np.asarray(r, float)
        pos = r > tol
        l_eq = np.rint(q - r).astype(np.int64)                         # L = q - r when 0 < r (< K when down)
        ge_q = 1.0 - self._cdf(np.ceil(q - tol).astype(np.int64) - 1)  # P(L >= q)
        up = np.where(pos, self._pmf(l_eq), ge_q)
        up = np.where(q <= tol, np.where(pos, 0.0, 1.0), up)
        K = self.cap[None, :]
        if self.kfrac == 0:
            dn = np.where(pos, 0.0, 1.0)
        else:
            atK = np.abs(r - K) <= tol
            p_atK = self._cdf(np.floor(q - K + tol).astype(np.int64))     # P(L <= q - K)
            dn = np.where(atK & (K > 0), p_atK, np.where(pos, np.where(r < K - tol, self._pmf(l_eq), 0.0), ge_q))
            dn = np.where(q <= tol, np.where(pos, 0.0, 1.0), dn)
        return up, dn

    # ------------------------------------------------------------------ filter
    def reset(self, B):
        self.B = B
        b = np.zeros((B, 3, self.nst)); b[:, :, 0] = C.PI_REG[None]
        self.prior = b; self.t = 0

    def _hub_apply(self, x, K):
        """x (M, 2^G); K (M, 2, 2) or (2, 2) [from, to] applied independently to every hub axis."""
        M = x.shape[0]
        for g in range(self.G):
            y = x.reshape(M, 2 ** (self.G - 1 - g), 2, 2 ** g)
            y0, y1 = y[:, :, 0, :], y[:, :, 1, :]
            if K.ndim == 2:
                n0 = K[0, 0] * y0 + K[1, 0] * y1; n1 = K[0, 1] * y0 + K[1, 1] * y1
            else:
                k = K[:, None, None]
                n0 = k[..., 0, 0] * y0 + k[..., 1, 0] * y1; n1 = k[..., 0, 1] * y0 + k[..., 1, 1] * y1
            x = np.stack([n0, n1], 2).reshape(M, -1)
        return x

    def predict(self, post):
        B = post.shape[0]
        c = np.einsum('brz,rs->bsz', post, C.P_REG)                   # regime step (B, 3, 2^G)
        out = np.empty_like(c)
        for r2 in range(3):
            x = c[:, r2]
            out[:, r2] = (1 - C.HC[r2]) * self._hub_apply(x, self.Kns[r2]) + C.HC[r2] * self._hub_apply(x, self.Ks)
        return out

    def update(self, prior, q, r):
        up, dn = self.lik(q, r)
        G = self.G
        lu = np.ones((prior.shape[0], G)); ld = np.ones((prior.shape[0], G))
        for g in range(G):
            m = self.hub_of == g
            lu[:, g] = np.prod(up[:, m], 1); ld[:, g] = np.prod(dn[:, m], 1)
        s = np.maximum(np.maximum(lu, ld), 1e-300)
        lu, ld = lu / s, ld / s
        L = np.where(self.bits[None], ld[:, None, :], lu[:, None, :]).prod(2)    # (B, 2^G)
        post = prior * L[:, None, :]
        tot = post.sum((1, 2), keepdims=True)
        bad = tot[:, 0, 0] <= 0
        if bad.any():   # numerically impossible observation: keep prior (never seen in tests)
            post[bad] = prior[bad]; tot[bad] = 1.0
        return post / tot

    def step(self, state):
        """Call once per period with the env state (hidden obs) BEFORE acting; returns prior of e_t."""
        if state.t > 0:
            post = self.update(self.prior, state.last_q, state.last_r)
            self.prior = self.predict(post)
        self.t = state.t
        return self.prior

    def map_state(self):
        B = self.prior.shape[0]
        k = self.prior.reshape(B, -1).argmax(1)
        reg = k // self.nst; z = k % self.nst
        return reg, self.bits[z]

    def p_down(self):
        pz = self.prior.sum(1)                       # (B, 2^G)
        return pz @ self.bits.astype(float)

    def p_reg(self):
        return self.prior.sum(2)
