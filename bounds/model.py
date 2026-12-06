"""Shared pieces for the bounds: per-retailer pmfs, exogenous state spaces, potentials (prices).

Exogenous space (class Exo):
  G <= 4 : full pattern e = r * 2^G + u (u bit g = hub g down), transition core.exo_matrix(G) (exact).
  G  > 4 : lumped e = (r, m, z) with m = number of down hubs, z = own hub down. The hubs are exchangeable
           (same hazards), so (r, m_other, z_own) is an exact Markov chain (strong lumpability); it is built
           here from binomials and checked against the full chain for G = 4 (check_lumped).
  Each retailer i needs z_own(i, e); the multiplier index is lamidx(e) (full: e itself; lumped: (r, m)).
"""
import os, sys, itertools
import numpy as np
from scipy.stats import norm, binom
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'env'))
import core as C

TOLP = 1e-14


def pmf_scaled(s, law):
    """Exact pmf of max(round(s * Z), 0), Z ~ Kim's normal mixture (m ~ U{lo..hi}, sd ~ U{slo..shi}).
    Support truncated where the upper tail is < 1e-14 (remainder added to the last point)."""
    kmax = int(np.ceil(s * (law['hi'] + 9 * law['shi']))) + 2
    k = np.arange(kmax + 1)
    cdf = np.zeros(kmax + 1)
    n = 0
    for m in range(law['lo'], law['hi'] + 1):
        for sd in range(law['slo'], law['shi'] + 1):
            cdf += norm.cdf(((k + 0.5) / s - m) / sd); n += 1
    cdf /= n
    p = np.diff(np.r_[0.0, cdf])
    last = np.nonzero(1 - cdf > TOLP)[0]
    kk = last.max() + 1 if len(last) else kmax
    p = p[:kk + 1].copy(); p[-1] += 1 - p.sum()
    return p


class Exo:
    def __init__(self, N):
        self.N = N; nt = C.net(N); self.nt = nt; G = nt.G; self.G = G
        p0r = C.PI_REG
        if G <= 4:
            self.kind = 'full'
            nst = 2 ** G
            self.T = C.exo_matrix(G, 'persistent')
            self.nE = 3 * nst
            self.r = np.repeat(np.arange(3), nst); u = np.tile(np.arange(nst), 3)
            self.m = np.array([bin(x).count('1') for x in u])
            self.zown = np.stack([(u >> nt.hub_of[i]) & 1 for i in range(N)])      # (N, nE)
            self.lamidx = np.arange(self.nE)
            self.p0 = np.zeros(self.nE); self.p0[np.arange(3) * nst] = p0r
            self.u = u
        else:
            self.kind = 'lumped'
            st = [(r, m, z) for r in range(3) for m in range(G + 1) for z in (0, 1) if (z <= m and m - z <= G - 1)]
            self.st = st; self.nE = len(st); idx = {s: k for k, s in enumerate(st)}
            self.r = np.array([s[0] for s in st]); self.m = np.array([s[1] for s in st])
            z = np.array([s[2] for s in st]); self.zown = np.tile(z, (N, 1))
            lam_keys = sorted(set((s[0], s[1]) for s in st)); lk = {k: j for j, k in enumerate(lam_keys)}
            self.lam_keys = lam_keys
            self.lamidx = np.array([lk[(s[0], s[1])] for s in st])
            self.T = np.zeros((self.nE, self.nE))
            for a, (r, m, zo) in enumerate(st):
                mo = m - zo                         # other hubs down (out of G-1)
                for r2 in range(3):
                    hi, hc, rec = C.HI[r2], C.HC[r2], C.REC
                    # own hub
                    def own(shock):
                        if zo: return np.array([rec, 1 - rec])
                        return np.array([0.0, 1.0]) if shock else np.array([1 - hi, hi])
                    def oth(shock):
                        nu = G - 1 - mo
                        # down others that stay down ~ Bin(mo, 1-rec); up others that fail ~ Bin(nu, hi) or all if shock
                        pd = binom.pmf(np.arange(mo + 1), mo, 1 - rec)
                        pu = np.zeros(nu + 1); pu[nu] = 1.0
                        if not shock: pu = binom.pmf(np.arange(nu + 1), nu, hi)
                        return np.convolve(pd, pu)         # number of other hubs down next period
                    for shock, ps in ((0, 1 - hc), (1, hc)):
                        po = own(shock); pq = oth(shock)
                        for z2 in (0, 1):
                            for mo2 in range(G):
                                pr = C.P_REG[r, r2] * ps * po[z2] * pq[mo2]
                                if pr > 0: self.T[a, idx[(r2, mo2 + z2, z2)]] += pr
            self.p0 = np.zeros(self.nE)
            for r in range(3): self.p0[idx[(r, 0, 0)]] = p0r[r]
        assert np.allclose(self.T.sum(1), 1)
        self.nlam = int(self.lamidx.max()) + 1
        self.p52 = self.p0 @ np.linalg.matrix_power(self.T, C.T_WARM)

    def e_of_state(self, s):
        """(B, N) exo index of each retailer from an env State (obs='full')."""
        B = s.I.shape[0]
        if self.kind == 'full':
            u = (s.down.astype(np.int64) * (1 << np.arange(self.G))).sum(1)
            e = s.reg * (2 ** self.G) + u
            return np.repeat(e[:, None], self.N, 1)
        m = s.down.sum(1); z = s.down_i.astype(int)
        key = (s.reg[:, None] * (self.G + 1) + m[:, None]) * 2 + z
        tab = np.full(3 * (self.G + 1) * 2, -1)
        for k, (r, mm, zz) in enumerate(self.st): tab[(r * (self.G + 1) + mm) * 2 + zz] = k
        return tab[key]


def check_lumped(G=4):
    """Aggregate the full chain for G hubs onto (r, m, z_own of hub 0) and compare with the lumped chain."""
    class F: pass
    Tf = C.exo_matrix(G, 'persistent'); nst = 2 ** G
    # build lumped with same G via a fake object
    ex = Exo.__new__(Exo)
    N = 50; ex.N = N
    nt = C.net(50)
    # reuse lumped construction by temporarily faking G
    st = [(r, m, z) for r in range(3) for m in range(G + 1) for z in (0, 1) if (z <= m and m - z <= G - 1)]
    idx = {s: k for k, s in enumerate(st)}
    L = np.zeros((len(st), len(st)))
    for a, (r, m, zo) in enumerate(st):
        mo = m - zo
        for r2 in range(3):
            hi, hc, rec = C.HI[r2], C.HC[r2], C.REC
            for shock, ps in ((0, 1 - hc), (1, hc)):
                po = np.array([rec, 1 - rec]) if zo else (np.array([0.0, 1.0]) if shock else np.array([1 - hi, hi]))
                nu = G - 1 - mo
                pd = binom.pmf(np.arange(mo + 1), mo, 1 - rec)
                pu = np.zeros(nu + 1); pu[nu] = 1.0
                if not shock: pu = binom.pmf(np.arange(nu + 1), nu, hi)
                pq = np.convolve(pd, pu)
                for z2 in (0, 1):
                    for mo2 in range(G):
                        pr = C.P_REG[r, r2] * ps * po[z2] * pq[mo2]
                        if pr > 0: L[a, idx[(r2, mo2 + z2, z2)]] += pr
    agg = np.zeros((3 * nst, len(st)))
    for e in range(3 * nst):
        r, u = e // nst, e % nst; m = bin(u).count('1'); z = u & 1
        agg[e, idx[(r, m, z)]] = 1
    lhs = Tf @ agg                       # P(full e -> lumped class)
    rhs = agg @ L                        # lumped transition of e's class
    return float(np.abs(lhs - rhs).max())


class Retailer:
    """One retailer's laws and grids. NMAX_i = ceil(NBASE s_i), AMAX_i = NMAX_i + ceil(QBASE s_i)."""

    def __init__(self, N, i, kfrac, nbase=400, qbase=300):
        nt = C.net(N); s = float(nt.size[i]); self.s = s; self.i = i
        self.pD = pmf_scaled(s, C.DEM); self.pL = pmf_scaled(s, C.LOSS)
        self.LS = len(self.pL) - 1
        self.K = int(nt.caps(kfrac)[i]); self.kfrac = kfrac
        self.NMAX = int(np.ceil(nbase * s)); self.AMAX = self.NMAX + int(np.ceil(qbase * s))
        self.mu = float(nt.mu[i])
        if N == 2: self.CT_min = 2.0
        else:
            c = nt.CT[i].copy(); c[i] = np.inf; self.CT_min = float(c.min())
        A = self.AMAX + 1; NI = self.NMAX + 1
        d = np.arange(len(self.pD)); a = np.arange(A)
        self.Gv = (self.pD[None] * (C.PRICE * np.minimum(d[None], a[:, None]) - C.PEN * np.maximum(d[None] - a[:, None], 0))).sum(1)
        Pa = np.zeros((A, NI))
        for dd, p in enumerate(self.pD):
            np.add.at(Pa, (a, np.minimum(np.maximum(a - dd, 0), self.NMAX)), p)
        self.Pa = Pa
        # up-case small-q kernel: delivery u = (q - l)^+ ; Wu[q, u] for q = 0..LS-1
        LS = self.LS
        self.Wu = np.zeros((LS, LS))
        for q in range(LS):
            for l, p in enumerate(self.pL): self.Wu[q, max(q - l, 0)] += p
        # down-case (kfrac > 0): u = min((q-l)^+, K), q = 0..K+LS
        K = self.K
        self.qdn = np.arange(K + LS + 1)
        self.Wd = np.zeros((len(self.qdn), K + 1))
        for q in self.qdn:
            for l, p in enumerate(self.pL): self.Wd[q, min(max(q - l, 0), K)] += p
