"""policy3/planner3.py -- dual-to-primal planner for KimNet (kfrac = 0).

V(s) = sum_i v_i(I_i, e_i), e = exogenous state (bounds2/model.Exo: full (r, hub pattern) for G <= 4, lumped (r, m, z_own) for
G = 10). One planner step at (I, belief b over e; one-hot under full obs; exact HMM filter under hidden obs):
  H_i(A, e)  = E_D[26 min(D,A) - 26 (D-A)^+] + E_D sum_e' T(e,e') v_i((A-D)^+, e')           exact tables
  D_i(y)     = sum_{e: own hub down} b(e) H_i(y, e),  U_i(y) = sum_{e: own hub up} b(e) H_i(y, e)
  K_i(y)     = D_i(y) + max{ U_i(y), max_{q >= LS_i} E_L U_i(y+q-L) - 10 q }                  (order cost paid in both cases)
  transport  = max sum_i K_i(I_i - out_i + in_i) - sum c_ij x_ij, out_i <= I_i, integer: successive best augmenting
               paths on the residual graph with a chunk ladder (plan3.c)
  order      = best of 0, every q < LS_i (exact E_L), every q >= LS_i (exact), at the post-transport y_i.
Marginal value of one unit of I_i (envelope): lam_i = -1 + clip(K_i'(I_i), alpha_i, beta_i), alpha_i / beta_i = best sale / purchase
price of a unit at the planner's own solution (others). V is refitted on TRAIN rollouts by matching v_i'(I, .) to E[lam_i | ...]
(dual value iteration, fit3.py). No clock: filters count their own calls. kfrac = 0 only.
"""
import os, sys, json, time, ctypes
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); MAIN = os.path.join(HERE, '..'); OUT = os.path.join(HERE, 'out')
for p in ('env', 'bounds2', 'baselines', 'baselines2', 'shdpo2'): sys.path.insert(0, os.path.join(MAIN, p))
import numpy as np
import core as C, model as M
from common2 import NoClock, Filter2
NVAL = {2: 4000, 10: 2000, 20: 2000, 50: 1000}
VF = {2: 'v2_N2_k0.0_np64_it400_T520_k5_b.npz', 10: 'v2_N10_k0.0_np128_it200_T260_k5_c.npz',
      20: 'v2_N20_k0.0_np128_it200_T260_k5_c.npz', 50: 'v2_N50_k0.0_np64_it150_T260_k5_c.npz'}
LIB = ctypes.CDLL(os.path.join(HERE, 'libplan3.so')); LIB.plan.restype = ctypes.c_longlong
_p = lambda a: a.ctypes.data_as(ctypes.c_void_p)


class Kit:
    """Exact per-retailer tables that do not depend on V. kind: 'full' / 'lumped' exo index; lump=True forces the lumped
    chain (r, m, z_own) also for G <= 4."""

    def __init__(self, N, lump=False, ymul=1.0, knots=None):
        """knots: pooled-stock context. Every exo state e is split in len(knots) levels of c_i = sum_{j != i} I_j / sum_{j != i} mu_j
        (piecewise-linear interpolation), i.e. V gets pairwise terms through the others' total stock (exact joint V at N = 2)."""
        self.knots = None if knots is None else np.asarray(knots, float); self.nc = 1 if knots is None else len(knots)
        self.N = N; nt = C.net(N); self.nt = nt; self.s = nt.size.astype(float); self.G = nt.G
        self.ex = M.Exo(N) if not lump or nt.G > 4 else lumped_exo(N)
        ex = self.ex; self.nE = ex.nE
        pD = [M.pmf_scaled(x, C.DEM) for x in self.s]; pL = [M.pmf_scaled(x, C.LOSS) for x in self.s]
        self.LS = np.array([int(np.nonzero(1 - np.cumsum(p) < 1e-9)[0][0]) for p in pL], np.int32)
        self.LSm = int(self.LS.max()); self.Yi = (np.ceil(ymul * 400 * self.s)).astype(np.int32) + 1; self.Y = int(self.Yi.max())
        Y = self.Y; a = np.arange(Y); self.pD, self.Gv = pD, np.zeros((N, Y)); self.pL = []
        self.Wu = np.zeros((N, self.LSm, self.LSm))
        for i in range(N):
            d = np.arange(len(pD[i]))
            self.Gv[i] = (pD[i][None] * (C.PRICE * np.minimum(d[None], a[:, None]) - C.PEN * np.maximum(d[None] - a[:, None], 0))).sum(1)
            p = pL[i][:self.LS[i] + 1]; p = p / p.sum(); self.pL.append(p)
            for q in range(self.LSm):
                for l in range(len(p)): self.Wu[i, q, max(q - l, 0)] += p[l]
        self.zown = ex.zown.astype(np.int8).copy()
        nst = 2 ** self.G; bits = (np.arange(nst)[:, None] >> np.arange(self.G)[None]) & 1
        if ex.kind == 'full':
            self.emap = np.arange(3 * nst)[None].copy(); self.gidx = np.zeros(N, np.int32)
        else:
            idx = {s: k for k, s in enumerate(ex.st)}; m = bits.sum(1)
            self.emap = np.array([[idx[(r, int(m[u]), int(bits[u, g]))] for r in range(3) for u in range(nst)] for g in range(self.G)])
            self.gidx = nt.hub_of.astype(np.int32).copy()
        self.NG = self.emap.shape[0]
        self.nE0 = self.nE; self.hg = self.gidx.copy()
        self.ER = np.stack([np.array([(self.pD[i][:a + 1] * (a - np.arange(len(self.pD[i][:a + 1])))).sum() for a in range(Y)]) for i in range(N)])
        self.Lbar = np.array([(p * np.arange(len(p))).sum() for p in self.pL])
        if self.nc > 1:
            self.nE = self.nE0 * self.nc; self.zown = np.repeat(self.zown, self.nc, axis=1).copy(); self.NGp = N; self.gp = np.arange(N, dtype=np.int32)
        else: self.NGp, self.gp = self.NG, self.gidx

    def cw(self, c):
        """c (B,N) -> interpolation weights (B,N,nc)"""
        k = self.knots; j = np.clip(np.searchsorted(k, c, side='right') - 1, 0, self.nc - 2)
        w = np.clip((c - k[j]) / (k[j + 1] - k[j]), 0, 1); o = np.zeros(c.shape + (self.nc,))
        np.put_along_axis(o, j[..., None], (1 - w)[..., None], 2); np.put_along_axis(o, (j + 1)[..., None], w[..., None], 2)
        return o

    def ctx(self, I):
        mu = self.nt.mu; return (I.sum(1, keepdims=True) - I) / (mu.sum() - mu)

    def tables(self, v):
        """v (N, nE, Y): value of beginning stock I in exo state e -> H, Hc (N, nE, Y)."""
        Y = self.Y
        if self.nc > 1: EV = np.einsum('ef,ifka->ieka', self.ex.T, v.reshape(self.N, self.nE0, self.nc, Y)).reshape(self.N, self.nE, Y)
        else: EV = np.einsum('ef,ifa->iea', self.ex.T, v)
        H = np.empty_like(EV); Hc = np.empty_like(EV)
        for i in range(self.N):
            p = self.pD[i]; n = len(p)
            X = np.concatenate([np.repeat(EV[i, :, :1], n - 1, 1), EV[i]], 1)
            H[i] = conv(X, p)[:, n - 1:n - 1 + Y] + self.Gv[i]
            p = self.pL[i]; n = len(p)
            X = np.concatenate([np.repeat(H[i, :, :1], n - 1, 1), H[i]], 1)
            Hc[i] = conv(X, p)[:, n - 1:n - 1 + Y]
        return H, Hc


def conv(X, p):
    from scipy.signal import fftconvolve
    c = X[:, :1]  # shift to keep FFT rounding small
    return fftconvolve(X - c, p[None], axes=1) + 0 * c + c * np.r_[np.cumsum(p), np.full(X.shape[1] - 1, p.sum())][None, :]


def lumped_exo(N):
    class O: pass
    from scipy.stats import binom
    nt = C.net(N); G = nt.G; o = O(); o.kind = 'lumped'; o.N = N; o.G = G; o.nt = nt
    st = [(r, m, z) for r in range(3) for m in range(G + 1) for z in (0, 1) if (z <= m and m - z <= G - 1)]
    o.st = st; o.nE = len(st); idx = {s: k for k, s in enumerate(st)}
    o.r = np.array([s[0] for s in st]); o.m = np.array([s[1] for s in st]); o.zown = np.tile(np.array([s[2] for s in st]), (N, 1))
    T = np.zeros((o.nE, o.nE))
    for a, (r, m, zo) in enumerate(st):
        mo = m - zo
        for r2 in range(3):
            hi, hc, rec = C.HI[r2], C.HC[r2], C.REC
            for shock, ps in ((0, 1 - hc), (1, hc)):
                po = np.array([rec, 1 - rec]) if zo else (np.array([0.0, 1.0]) if shock else np.array([1 - hi, hi]))
                nu = G - 1 - mo; pd = binom.pmf(np.arange(mo + 1), mo, 1 - rec)
                pu = np.zeros(nu + 1); pu[nu] = 1.0
                if not shock: pu = binom.pmf(np.arange(nu + 1), nu, hi)
                pq = np.convolve(pd, pu)
                for z2 in (0, 1):
                    for mo2 in range(G):
                        pr = C.P_REG[r, r2] * ps * po[z2] * pq[mo2]
                        if pr > 0: T[a, idx[(r2, mo2 + z2, z2)]] += pr
    o.T = T; assert np.allclose(T.sum(1), 1)
    return o


def load_ir2(kit):
    f = os.path.join(OUT, f'v_ir2_N{kit.N}.npy')
    if os.path.exists(f): return np.load(f)
    import torch, ir2
    tb = ir2.Tab(kit.N, 0.0, 2.2, 1.0, torch.device('cpu'), 5.0)
    th, _ = ir2.load_theta(tb, os.path.join(MAIN, 'bounds2', 'out', VF[kit.N]))
    v = tb.vfull(th)[..., :kit.Y].numpy()
    np.save(f, v); return v


class Planner:
    """obs full/hidden. probe = dict(rho, kappa, tau) or None (hidden only)."""

    def __init__(self, kit, v, obs='full', chunks=None, probe=None, tabs=None):
        self.kit, self.obs, self.probe = kit, obs, probe
        self.H, self.Hc = kit.tables(v) if tabs is None else tabs
        self.ch = np.array(chunks or ((8, 2, 1) if kit.N <= 10 else (16, 4, 1)), np.int32)
        if obs == 'hidden':
            if kit.G >= 10:
                import model2
                class FF(Filter2): _hub_apply = model2.FastHMMFilter._hub_apply; update = model2.FastHMMFilter.update
                self.filt = FF(kit.N, 0.0)
            else: self.filt = Filter2(kit.N, 0.0)
        self.acc = None; self.npass = 3; self.ctm = 1.0
        bits = (np.arange(2 ** kit.G)[:, None] >> np.arange(kit.G)[None]) & 1; self.bits = bits.astype(float)
        self.pj = []
        for g in range(kit.G):
            m = np.nonzero(kit.nt.hub_of == g)[0]; self.pj.append((m, m[np.argmin(kit.LS[m])]))

    def reset(self, B, N=None):
        if self.obs == 'hidden': self.filt.reset(B)

    def start_acc(self, sl, hw, w0):
        self.acc = dict(sl=sl, num=np.zeros_like(sl), den=np.zeros_like(sl), hw=hw, w0=w0)

    def belief(self, s):
        kit = self.kit; B = s.I.shape[0]; nst = 2 ** kit.G
        if self.obs == 'full':
            full = s.reg * nst + (s.down.astype(np.int64) * (1 << np.arange(kit.G))).sum(1)
            b = np.zeros((B, kit.NG, kit.nE0))
            for g in range(kit.NG): b[np.arange(B), g, kit.emap[g][full]] = 1.0
            self.pdh = s.down.astype(float); return b
        f = np.asarray(self.filt.step(s)); self.pdh = f.sum(1) @ self.bits
        f = f.reshape(B, -1)
        if kit.ex.kind == 'full': return f[:, None, :].copy()
        b = np.zeros((B, kit.NG, kit.nE0))
        for g in range(kit.NG): b[:, g] = f @ self._emat(g)
        return b

    def _emat(self, g):
        if not hasattr(self, '_em'): self._em = {}
        if g not in self._em:
            A = np.zeros((self.kit.emap.shape[1], self.kit.nE0)); A[np.arange(A.shape[0]), self.kit.emap[g]] = 1.0; self._em[g] = A
        return self._em[g]

    def _plan(self, I32, b, bacc, acc):
        kit = self.kit; B, N = I32.shape
        q = np.empty((B, N)); X = np.empty((B, N, N)); lam = np.empty((B, N)); attr = np.empty((B, N), np.int32); orf = np.empty((B, N), np.int32); b = np.ascontiguousarray(b)
        a = self.acc if acc else None; nul = ctypes.c_void_p(None); CT = np.ascontiguousarray(kit.nt.CT * self.ctm)
        bacc = None if a is None else (b if bacc is None else np.ascontiguousarray(bacc))
        LIB.plan(B, N, kit.nE, kit.Y, kit.NGp, _p(kit.gp), _p(I32), _p(b), _p(self.H), _p(self.Hc), _p(kit.zown), _p(CT), _p(kit.LS),
                 _p(kit.Yi), _p(kit.Wu), kit.LSm, nul, _p(self.ch), len(self.ch), _p(q), _p(X), _p(lam), int(a is not None),
                 _p(a['sl']) if a else nul, _p(a['num']) if a else nul, _p(a['den']) if a else nul, _p(a['hw']) if a else nul,
                 ctypes.c_double(a['w0'] if a else 0.0), _p(bacc) if a else nul, _p(attr), _p(orf))
        self.lam, self.attr, self.orf = lam, attr, orf
        return q, X

    def forecast(self, I, q, X, b):
        """expected next stock of each retailer under (q, X) and belief b (B,NG,nE0)."""
        kit = self.kit; z = kit.zown[:, ::kit.nc].astype(float)
        pd = np.einsum('bne,ne->bn', b[:, kit.hg], z)
        y = I - X.sum(2) + X.sum(1); n = np.arange(kit.N)[None]
        A = np.clip(np.rint(np.maximum(y + np.maximum(q - kit.Lbar, 0), 0)).astype(int), 0, kit.Y - 1); y0 = np.clip(np.rint(y).astype(int), 0, kit.Y - 1)
        return (1 - pd) * kit.ER[n, A] + pd * kit.ER[n, y0]

    def act(self, I, b):
        kit = self.kit; B, N = I.shape
        I32 = np.ascontiguousarray(np.rint(I).astype(np.int32))
        if kit.nc == 1:
            self.bfit = b; return self._plan(I32, b, None, True)
        bn = b[:, kit.hg]                                                        # (B,N,nE0)
        ext = lambda c: (bn[:, :, :, None] * kit.cw(c)[:, :, None, :]).reshape(B, N, kit.nE)
        c0 = kit.ctx(I); c = c0; self.bfit = ext(c0)
        for k in range(self.npass):
            last = k == self.npass - 1
            q, X = self._plan(I32, ext(c), ext(c0) if last else None, last)
            if not last: c = kit.ctx(self.forecast(I, q, X, b))
        return q, X

    def add_probe(self, q):
        """Information value: hub g with no informative order placed and P(down) > tau: the retailer with the smallest loss support
        orders a probe ceil(rho LS) when P(up) kappa mu_hub > 10 q_probe."""
        p = self.probe; kit = self.kit
        if not p: return q
        if p.get('form') == 'dp': return self.priced_probe(q)
        if p.get('form') == 'all': return self.priced_resume(q)
        if p.get('form') == 'scaled': return self.scaled_orders(q)
        if p.get('form') == 'floor': return self.floor_orders(q)
        for g, (m, j) in enumerate(self.pj):
            qp = float(np.ceil(p['rho'] * kit.LS[j])); pd = self.pdh[:, g]
            inf = (q[:, m] >= np.ceil(p['rho'] * kit.LS[m])[None]).any(1)
            iv = (4 * pd * (1 - pd) if p.get('form') == 'ent' else (1 - pd)) * p['kappa'] * kit.nt.mu[m].sum()
            go = (~inf) & (pd > p.get('tau', 0.0)) & (iv > C.COST * qp)
            q[:, j] = np.where(go, np.maximum(q[:, j], qp), q[:, j])
        return q

    def priced_probe(self, q):
        """a probe is placed only at beliefs where the single-hub model with lateral supply does not prefer to wait"""
        kit = self.kit; p = self.probe
        if not hasattr(self, 'dp'):
            self.dp = [hub_dp(kit, m, j) for m, j in self.pj]
        for g, (m, j) in enumerate(self.pj):
            pd = self.pdh[:, g]; act, qs = self.dp[g]; k = np.clip(np.rint(pd * (len(act) - 1)).astype(int), 0, len(act) - 1)
            inf = (q[:, m] >= np.ceil(p['rho'] * kit.LS[m])[None]).any(1); go = ~inf & (pd > p['tau']) & (act[k] != 1)
            q[:, j] = np.where(go, np.maximum(q[:, j], qs[k]), q[:, j])
        return q

    def scaled_orders(self, q):
        kit = self.kit; p = self.probe; q0 = q.copy(); keep = (self.lam, self.attr, self.orf, self.acc); self.acc = None
        for g, (m, j) in enumerate(self.pj):
            pd = self.pdh[:, g]; go = np.nonzero(~(q0[:, m] >= np.ceil(0.5 * kit.LS[m])[None]).any(1) & (pd > p['tau']))[0]
            if not len(go): continue
            up = 1.0 - self.bits[np.arange(kit.nE0) % (2 ** kit.G), g]; b = self.bfit[go] * up[None, None]; b = b / b.sum(2, keepdims=True)
            qo, _ = self._plan(np.ascontiguousarray(np.rint(self.Icur[go]).astype(np.int32)), b, None, False)
            q[np.ix_(go, m)] = np.maximum(q[np.ix_(go, m)], np.ceil(p['rho'] * (1 - pd[go])[:, None] * qo[:, m]))
        self.lam, self.attr, self.orf, self.acc = keep
        return q

    def floor_orders(self, q):
        """no separate probe: every store on a suspected hub orders at least a share rho (1 - P(down)) of its mean demand"""
        kit = self.kit; p = self.probe; q0 = q.copy(); mu = np.asarray(kit.nt.mu, float)
        for g, (m, j) in enumerate(self.pj):
            pd = self.pdh[:, g]; go = np.nonzero(~(q0[:, m] >= np.ceil(0.5 * kit.LS[m])[None]).any(1) & (pd > p['tau']))[0]
            if len(go): q[np.ix_(go, m)] = np.maximum(q[np.ix_(go, m)], np.ceil(p['rho'] * (1 - pd[go])[:, None] * mu[m][None]))
        return q

    def priced_resume(self, q):
        """no probe: when no informative order is placed and tau < P(down) <= rho, every store on the hub orders as if the hub were open"""
        kit = self.kit; p = self.probe; q0 = q.copy(); keep = (self.lam, self.attr, self.orf, self.acc); self.acc = None
        for g, (m, j) in enumerate(self.pj):
            pd = self.pdh[:, g]; inf = (q0[:, m] >= np.ceil(0.5 * kit.LS[m])[None]).any(1)
            go = np.nonzero(~inf & (pd > p['tau']) & (pd <= p['rho']))[0]
            if not len(go): continue
            up = 1.0 - self.bits[np.arange(kit.nE0) % (2 ** kit.G), g]; b = self.bfit[go] * up[None, None]; b = b / b.sum(2, keepdims=True)
            qo, _ = self._plan(np.ascontiguousarray(np.rint(self.Icur[go]).astype(np.int32)), b, None, False)
            q[np.ix_(go, m)] = np.maximum(q[np.ix_(go, m)], qo[:, m])
        self.lam, self.attr, self.orf, self.acc = keep
        return q

    def __call__(self, s):
        b = self.belief(s); self.Icur = s.I
        q, X = self.act(s.I, b)
        if self.obs == 'hidden': q = self.add_probe(q)
        return q, X


def hub_dp(kit, m, j, beta=0.99, G=2001):
    """single-hub model with lateral supply for the stores m of one hub; probe at store j. returns action (0 full, 1 wait, 2 probe) and probe size on a belief grid"""
    nt = kit.nt; r = C.REC; h = float((C.PI_REG * (C.HC + (1 - C.HC) * C.HI)).sum()); c = C.COST; w = 9.0
    oth = [i for i in range(kit.N) if i not in set(m.tolist())]; f = float(nt.CT[np.ix_(oth, m)].mean()); M_ = float(nt.mu[m].sum())
    pmf = kit.pL[j]; ks = np.arange(len(pmf)); cdf = np.cumsum(pmf); qs = np.arange(1, int(kit.LS[j]) + 1)
    eps = np.array([1 - cdf[x - 1] for x in qs]).clip(0, 1); aq = np.array([w * (np.maximum(x - ks, 0) * pmf).sum() - c * x for x in qs])
    p = np.linspace(0, 1, G); phi = lambda x: x * (1 - r) + (1 - x) * h; V = np.zeros(G)
    pz = p[:, None] + (1 - p[:, None]) * eps[None]; pt = np.where(pz > 0, p[:, None] / np.maximum(pz, 1e-300), 0.0)
    for _ in range(5000):
        QF = M_ * ((1 - p) * f - p * c) + beta * ((1 - p) * np.interp(h, p, V) + p * np.interp(1 - r, p, V)); QN = beta * np.interp(phi(p), p, V)
        QP = (1 - p[:, None]) * aq[None] - p[:, None] * c * qs[None] + beta * ((1 - p[:, None]) * (1 - eps[None]) * np.interp(h, p, V) + pz * np.interp(phi(pt), p, V))
        k = QP.argmax(1); Q = np.stack([QF, QN, QP.max(1)]); Vn = Q.max(0); d = np.abs(Vn - V).max(); V = Vn
        if d < 1e-6 * max(1, np.abs(V).max()): break
    return Q.argmax(0), qs[k].astype(float)
