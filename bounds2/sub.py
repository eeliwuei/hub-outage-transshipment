"""Single-retailer relaxed DP (the Lagrangian subproblem) on (I, e), I = 0..NMAX_i, e in an Exo space.

Period (same order as core.VecEnv):  beginning stock I, exo state e (observed).
  1. trade with the pool: post-trade stock y >= 0; buy (y > I) at v(e) per unit, sell (y < I, from beginning
     stock) at u(e) per unit. (market=False: y = I.)
  2. order q >= 0; delivery del = (q - L)^+, capped at K if the own hub is down (K = 0: q = 0 is optimal).
  3. a = y + del; optional free disposal a' <= a (only used for the no-outage bound); revenue/penalty
     G(a) = E[26 min(D, a) - 26 (D - a)^+]; next stock min((a - D)^+, NMAX).
  reward = G(a) - 10 q - 1 * I + (trade value).
Exact over all integer q with y + q <= AMAX (q < LS by explicit kernels, q >= LS by a suffix max) and all
integer y in 0..NMAX. Bellman operator `bellman(Vn)`; episodic values `episodic()`; average reward `rvi()`.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
import core as C


def suffix_argmax(P):
    """For each column I (last axis): max_{y >= I} P[..., y] and its argmax (ties -> smallest y)."""
    R = P[..., ::-1]
    run = np.maximum.accumulate(R, -1)
    n = P.shape[-1]; k = np.arange(n)
    prev = np.concatenate([np.full(R.shape[:-1] + (1,), -np.inf), run[..., :-1]], -1)
    rec = R >= prev
    jr = np.maximum.accumulate(np.where(rec, k, -1), -1)
    return run[..., ::-1], (n - 1 - jr)[..., ::-1]


def prefix_argmax(P):
    """max_{y <= I} P[..., y] and its argmax (ties -> largest y)."""
    run = np.maximum.accumulate(P, -1)
    n = P.shape[-1]; k = np.arange(n)
    prev = np.concatenate([np.full(P.shape[:-1] + (1,), -np.inf), run[..., :-1]], -1)
    rec = P >= prev
    j = np.maximum.accumulate(np.where(rec, k, -1), -1)
    return run, j


class Sub:
    def __init__(self, R, ex, i, u=None, v=None, market=True, disposal=False, noout=False):
        self.R, self.ex = R, ex
        self.T = ex.T
        self.z = np.zeros(ex.nE, int) if noout else ex.zown[i].astype(int)
        self.up = np.nonzero(self.z == 0)[0]; self.dn = np.nonzero(self.z == 1)[0]
        self.market, self.disposal = market, disposal
        self.set_prices(u, v)
        self.NI = R.NMAX + 1; self.A = R.AMAX + 1
        self.Iv = np.arange(self.NI, dtype=float)
        self.PaT = np.ascontiguousarray(R.Pa.T)

    def set_prices(self, u, v):
        self.u = None if u is None else np.asarray(u, float)
        self.v = None if v is None else np.asarray(v, float)

    def bellman(self, Vn, want=False):
        R = self.R; NI, A, LS, K = self.NI, self.A, R.LS, R.K
        EV = self.T @ Vn                                    # (nE, NI)
        H = R.Gv[None] + EV @ self.PaT                      # (nE, A)
        if self.disposal: H = np.maximum.accumulate(H, 1)
        nE = H.shape[0]
        M = np.empty((nE, NI)); Q = np.zeros((nE, NI), np.int32) if want else None
        yv = np.arange(NI)
        if len(self.up):
            Hu = H[self.up]
            W = swv(Hu, LS, axis=1)[:, :NI, :]               # (nu, NI, LS): H[y+u], u < LS
            Es = W @ R.Wu.T - C.COST * np.arange(LS)[None, None, :]   # q = 0..LS-1
            Hc = swv(Hu, LS + 1, axis=1) @ R.pL[::-1]       # Hc[k] = E H(k + LS - L), i.e. b = k + LS
            Rb = Hc - C.COST * (np.arange(Hc.shape[1]) + LS)[None]
            S, jb = suffix_argmax(Rb)                       # over b' >= b; index k = b - LS
            Ml = S[:, :NI] + C.COST * yv[None]              # b >= y + LS  <=>  k >= y
            ms = Es.max(-1)
            M[self.up] = np.maximum(ms, Ml)
            if want:
                qs = Es.argmax(-1); ql = jb[:, :NI] + LS - yv[None] + 0 * yv[None]
                ql = (jb[:, :NI] + LS) - yv[None]
                Q[self.up] = np.where(ms >= Ml, qs, ql)
        if len(self.dn):
            Hd = H[self.dn]
            if K == 0:
                M[self.dn] = Hd[:, :NI]
            else:
                W = swv(Hd, K + 1, axis=1)[:, :NI, :]
                Ed = W @ R.Wd.T - C.COST * R.qdn[None, None, :]
                M[self.dn] = Ed.max(-1)
                if want: Q[self.dn] = R.qdn[Ed.argmax(-1)]
        if self.market:
            u = self.u[:, None]; v = self.v[:, None]
            S1, j1 = suffix_argmax(M - v * yv[None])        # buy: y >= I
            S2, j2 = prefix_argmax(M - u * yv[None])        # sell: y <= I
            b1 = S1 + v * self.Iv[None]; b2 = S2 + u * self.Iv[None]
            V = np.maximum(b1, b2) - C.HOLD * self.Iv[None]
            Y = np.where(b1 >= b2, j1, j2) if want else None
        else:
            V = M - C.HOLD * self.Iv[None]
            Y = np.tile(yv, (nE, 1)) if want else None
        if want: return V, Y.astype(np.int32), Q
        return V

    def episodic(self, T=C.T_SCORE, want=False):
        """Finite horizon T scored periods, terminal value 0. Returns V_0 (nE, NI) and policies if want."""
        V = np.zeros((self.ex.nE, self.NI)); pols = []
        for t in range(T):
            if want:
                V, Y, Q = self.bellman(V, True); pols.append((Y.astype(np.int16), Q.astype(np.int16)))
            else:
                V = self.bellman(V)
        if want: pols = pols[::-1]                         # pols[t] = policy at scored period t
        return V, pols

    def forward(self, pols, rho0):
        """Distribution over (e, I) through the episodic policies. Returns per-t expected (I - y) by e
        (T, nE), expected stock above NMAX-10 share, and the mean of y==NMAX."""
        R = self.R; NI, A = self.NI, self.A; nE = self.ex.nE
        rho = rho0.copy(); ex_t = np.zeros((len(pols), nE)); edge = 0.0
        eidx = np.repeat(np.arange(nE), NI)
        for t, (Y, Q) in enumerate(pols):
            ex_t[t] = (rho * (self.Iv[None] - Y)).sum(1)
            edge += rho[:, -5:].sum()
            ry = np.bincount(eidx * NI + Y.ravel(), weights=rho.ravel(), minlength=nE * NI).reshape(nE, NI)
            q = np.take_along_axis(Q, np.tile(np.arange(NI), (nE, 1)), 1).astype(np.int64)  # q at y
            ra = np.zeros(nE * A)
            cap = np.where(self.z == 1, R.K, 10 ** 9)[:, None]
            yy = np.tile(np.arange(NI), (nE, 1))
            for l, p in enumerate(R.pL):
                a = yy + np.minimum(np.maximum(q - l, 0), cap)
                ra += np.bincount((np.arange(nE)[:, None] * A + a).ravel(), weights=(ry * p).ravel(), minlength=nE * A)
            rI = ra.reshape(nE, A) @ R.Pa
            rho = self.T.T @ rI
        return ex_t, edge / len(pols)

    def rvi(self, V0, tol=1e-3, maxit=5000):
        V = V0 - V0[0, 0]; lo = -np.inf; hi = np.inf
        for it in range(maxit):
            TV = self.bellman(V); d = TV - V; lo, hi = float(d.min()), float(d.max())
            V = TV - TV[0, 0]
            if hi - lo < tol: break
        return dict(lo=lo, hi=hi, iters=it + 1, V=V)


def stationary(sb, Y, Q, rho=None, steps=400, tol=1e-10):
    """Power iteration of the (e, I) distribution under the stationary policy (Y, Q); returns rho and the
    expected net sale to the pool (I - y) per exo state e."""
    nE, NI = sb.ex.nE, sb.NI
    if rho is None:
        pe = np.linalg.matrix_power(sb.T.T, 2000) @ np.ones(nE) / nE
        rho = np.zeros((nE, NI)); rho[:, min(int(3 * sb.R.mu), NI - 1)] = pe
    for k in range(steps):
        _, _, rho2 = _step(sb, Y, Q, rho)
        d = np.abs(rho2 - rho).sum(); rho = rho2
        if d < tol: break
    ex = (rho * (sb.Iv[None] - Y)).sum(1)
    return rho, ex, k + 1, d


def _step(sb, Y, Q, rho):
    R = sb.R; NI, A = sb.NI, sb.A; nE = sb.ex.nE
    eidx = np.repeat(np.arange(nE), NI)
    ry = np.bincount(eidx * NI + Y.ravel(), weights=rho.ravel(), minlength=nE * NI).reshape(nE, NI)
    q = Q.astype(np.int64)
    cap = np.where(sb.z == 1, R.K, 10 ** 9)[:, None]
    yy = np.arange(NI)[None]
    base = (np.arange(nE)[:, None] * A)
    ra = np.zeros(nE * A)
    for l, p in enumerate(R.pL):
        a = yy + np.minimum(np.maximum(q - l, 0), cap)
        ra += np.bincount((base + a).ravel(), weights=(ry * p).ravel(), minlength=nE * A)
    rI = ra.reshape(nE, A) @ R.Pa
    return ry, ra, sb.T.T @ rI
