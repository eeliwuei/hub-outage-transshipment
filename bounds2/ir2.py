"""bounds2/ir2.py -- dual-penalty information relaxation (Brown, Smith & Sun 2010) for the GAIN of KimNet(N, full, kfrac).
Round 2 (2026-12-02). Replaces irp.py / irpo.py / irpn.py of the first round-2 attempt (kept for the record only:
their per-path stock grid was a restriction and the per-path problem could be unbounded at their prices).

BOUND (proof sketch in BOUND2.md). V(s) = sum_i v_i(I_i, e_i) is ANY function (e_i = retailer exo index, exact
Markov), phi(s,a) = rbar(s,a) + E[V(s')|s,a] - V(s). For an optimal stationary policy started from its stationary
law, T g* = E sum_{t<T} phi(s_t, a_t) (penalty mean 0, E V(s_0) = E V(s_T)), hence
    g* <= (1/T) E_{e_0 ~ stationary, omega} max_{I_0 >= 0, a_0..a_{T-1}} sum_t phi(s_t, a_t)       (*)
The inner max is bounded above (weak duality) for ANY path prices alpha_{t,i} by
    sum_i max_{I_0, trajectory of retailer i alone} sum_t [phi_i + alpha_{t,i} o_{t,i} - beta_{t,i} n_{t,i}],
    beta_{t,i} = min_{j != i} (alpha_{t,j} + c_ji)                (o = units shipped out, n = units received).
Each retailer problem is a 1-D deterministic DP over the path, solved EXACTLY on the half line I >= 0:
  * v_i(., e) is a table on 0..VNC_i extended LINEARLY with slope sigma_i(e) (round-1 no-arbitrage function
    W_i(e) = -1 + max(lam(e) - a_i, (T W_i)(e)));
  * alpha is projected onto the set where no unit in the linear region can earn a profit (exact recursion, see
    project()); then J_t is eventually linear with slope x_t (tail recursion) and the DP uses J_{t+1}(I) =
    J_{t+1}(top) + x_{t+1} (I - top) beyond the grid; the linearity of J_t at the top of the grid is checked
    (lin_err) at every t, so the grid is not a restriction (up to that check).
Integer actions (data integer; Step 5 of bounds/BOUND.md).

usage: python ir2.py eval  N KF [--vfile F] [--split val] [--np 256] [--pb 32] [--it 200] [--T 260] [--nb 2.2 --vnb 1.6]
       python ir2.py train N KF [--np 64] [--it 300] [--lrv 1.0] ...
       python ir2.py check N KF
"""
import os, sys, json, time, argparse
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '2')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'env'))
import numpy as np, torch
import model as M, core as C
torch.set_num_threads(2)
OUT = os.path.join(HERE, 'out')
NINF = -1e300
BURN = 1500                                                           # TV(start, stationary) ~1e-11


def lam_of(N, kf):
    return np.array(json.load(open(os.path.join(HERE, '..', 'bounds', 'out', f'lagr_N{N}_k{kf}.json')))['lam'])


def ahalf(N):
    if N == 2: return np.ones(2)
    c = C.net(N).CT.copy(); np.fill_diagonal(c, np.inf); return c.min(1) / 2


def stationary(T):
    w, vec = np.linalg.eig(T.T); pi = np.real(vec[:, np.argmin(np.abs(w - 1))]); return np.abs(pi) / np.abs(pi).sum()


def tail_sigma(T, u, tol=1e-13, maxit=10 ** 6):
    """W = -1 + max(u, T W) (per retailer row), monotone value iteration from u - 1."""
    W = u - 1.0
    for _ in range(maxit):
        W2 = -1.0 + np.maximum(u, W @ T.T)
        if np.abs(W2 - W).max() < tol: return W2
        W = W2
    raise RuntimeError('tail_sigma did not converge')


def exo_index(ex, reg, down):
    N, G = ex.N, ex.G
    if ex.kind == 'full':
        u = (down.astype(np.int64) * (1 << np.arange(G))).sum(-1)
        return np.repeat((reg * (2 ** G) + u)[..., None], N, -1)
    m = down.sum(-1); z = down[:, :, ex.nt.hub_of].astype(int)
    tab = np.full(3 * (G + 1) * 2, -1)
    for k, (r, mm, zz) in enumerate(ex.st): tab[(r * (G + 1) + mm) * 2 + zz] = k
    e = tab[(reg[..., None] * (G + 1) + m[..., None]) * 2 + z]
    assert (e >= 0).all()
    return e


def gen_paths(ex, P, seed, split, T):
    """Exo paths: env sampler (stationary regime, hubs up) + BURN discarded periods -> start ~ stationary law."""
    g = C.gen(ex.N, P, seed, split, Tw=BURN, Ts=T)
    sl = slice(BURN, BURN + T)
    E = exo_index(ex, g.reg[:, sl], g.down[:, sl])
    Z = ex.zown[np.arange(ex.N)[None, None], E].astype(bool)
    return g.D[:, sl], g.L[:, sl], E, Z


def start_tv(ex):
    """Total-variation distance between the exo law at period BURN of C.gen and the stationary law (exact)."""
    p = ex.p0 @ np.linalg.matrix_power(ex.T, BURN)
    return float(0.5 * np.abs(p - stationary(ex.T)).sum())


# ----------------------------------------------------------------------------- tables
class Tab:
    def __init__(self, N, kf, nb, vnb, dev, kstep=5.0):
        ex = M.Exo(N); nt = C.net(N); self.ex = ex
        self.N, self.kf, self.dev, self.nE = N, kf, dev, ex.nE
        self.sz = nt.size.astype(float)
        CT = nt.CT.copy(); np.fill_diagonal(CT, np.inf); self.CT = CT
        self.K = nt.caps(kf).astype(int); self.Kmax = int(self.K.max())
        self.pD = [M.pmf_scaled(x, C.DEM) for x in self.sz]; self.pL = [M.pmf_scaled(x, C.LOSS) for x in self.sz]
        self.LS = np.array([len(p) - 1 for p in self.pL]); self.LSm = int(self.LS.max())
        self.Dm = max(len(p) for p in self.pD); self.Lm = max(len(p) for p in self.pL)
        self.VNC = np.ceil(vnb * 400 * self.sz).astype(int)                # v table domain 0..VNC_i
        self.NCY = int(np.ceil(nb * 400 * self.sz.max())) + 1             # common DP grid 0..NCY-1
        assert self.NCY - 1 >= self.VNC.max() + self.Dm + 10, 'grid too small for the V domain'
        self.BCY = self.NCY + self.Dm + self.Lm + 2
        self.AY = self.BCY + self.Kmax + self.Lm + 2
        self.QDm = int((self.K + self.LS).max()) + 1 if kf > 0 else 1
        self.lam = lam_of(N, kf); self.a = ahalf(N)
        self.u0 = self.lam[ex.lamidx][None, :] - self.a[:, None]          # round-1 sale price (N, nE)
        self.sig = tail_sigma(ex.T, self.u0)                              # (N, nE)
        self.Esig = self.sig @ ex.T.T
        buy = self.lam[ex.lamidx][None, :] + self.a[:, None]
        acq = np.where(ex.zown == 1, buy, np.minimum(buy, C.COST))
        self.noarb_viol_lagr = float((self.Esig - acq).max())             # <= 0 needed (round-1 constraint)
        t = lambda x, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=dev)
        AY = self.AY; a = np.arange(AY)
        Gv = np.zeros((N, AY)); pLm = np.zeros((N, self.Lm)); pDm = np.zeros((N, self.Dm))
        Wu = np.zeros((N, self.LSm, self.LSm)); Wd = np.zeros((N, self.QDm, self.Kmax + 1))
        for i in range(N):
            d = np.arange(len(self.pD[i]))
            Gv[i] = (self.pD[i][None] * (C.PRICE * np.minimum(d[None], a[:, None]) - C.PEN * np.maximum(d[None] - a[:, None], 0))).sum(1)
            pLm[i, :len(self.pL[i])] = self.pL[i]; pDm[i, :len(self.pD[i])] = self.pD[i]
            for q in range(self.LS[i]):
                for l, p in enumerate(self.pL[i]): Wu[i, q, max(q - l, 0)] += p
            if kf > 0:
                for q in range(self.K[i] + self.LS[i] + 1):
                    for l, p in enumerate(self.pL[i]): Wd[i, q, min(max(q - l, 0), self.K[i])] += p
        self.Gv, self.pLm, self.pDm, self.Wu, self.Wd = t(Gv), t(pLm), t(pDm), t(Wu), t(Wd)
        self.Tm = t(ex.T); self.sig_t = t(self.sig); self.Esig_t = t(self.Esig)
        self.zown = ex.zown.astype(int)
        self.LS_t = t(self.LS, torch.int64); self.K_t = t(self.K, torch.int64)
        self.CT_t = t(np.where(np.isinf(CT), 1e9, CT))
        self.qmask = t(np.where(np.arange(self.LSm)[None] < self.LS[:, None], 0.0, NINF))
        if kf > 0: self.qdmask = t(np.where(np.arange(self.QDm)[None] <= (self.K + self.LS)[:, None], 0.0, NINF))
        # piecewise-linear basis of v_i(e, .) on 0..VNC_i (knots every kstep*s_i), evaluated at min(I, VNC_i), I < AY
        kss = [np.unique(np.r_[np.round(np.arange(0, self.VNC[i], kstep * self.sz[i])), self.VNC[i]]).astype(int) for i in range(N)]
        self.nK = max(len(k) for k in kss); self.kss = kss
        Bm = np.zeros((N, self.nK, AY))
        for i, ks in enumerate(kss):
            Ic = np.minimum(a, self.VNC[i])
            j = np.clip(np.searchsorted(ks, Ic, side='right') - 1, 0, len(ks) - 2)
            w = (Ic - ks[j]) / (ks[j + 1] - ks[j])
            np.add.at(Bm[i], (j, a), 1 - w); np.add.at(Bm[i], (j + 1, a), w)
        self.Bm = t(Bm)
        self.tailI = t(np.maximum(a[None, :] - self.VNC[:, None], 0).astype(float))     # (N, AY)

    def theta_from_tables(self, vs):
        """Least squares knot values for tables vs[i] (nE, NV_i+1) on 0..min(NV_i, VNC_i)."""
        th = np.zeros((self.N, self.nE, self.nK))
        Bm = self.Bm.cpu().numpy()
        for i in range(self.N):
            m = min(vs[i].shape[1] - 1, self.VNC[i]) + 1
            nk = len(self.kss[i])
            sol = np.linalg.lstsq(Bm[i, :nk, :m].T, vs[i][:, :m].T, rcond=None)[0].T
            th[i, :, :nk] = sol
            if nk < self.nK: th[i, :, nk:] = sol[:, -1:]
        return torch.as_tensor(th, dtype=torch.float64, device=self.dev)

    def vfull(self, th):
        """v_i(e, I) for I < AY: knots on 0..VNC_i, linear tail with slope sigma_i(e)."""
        return torch.einsum('iek,ika->iea', th, self.Bm) + self.sig_t[:, :, None] * self.tailI[:, None, :]

    def build(self, th, grad=False):
        """V-dependent tables. Returns dict (differentiable in th if grad)."""
        N, nE, NCY, AY, dev = self.N, self.nE, self.NCY, self.AY, self.dev
        v = self.vfull(th)                                                  # (N,nE,AY)
        EV = torch.einsum('ef,ifa->iea', self.Tm, v)
        a = torch.arange(AY, device=dev)
        H = self.Gv[:, None, :].expand(N, nE, AY).clone()
        for d in range(self.Dm):
            H = H + self.pDm[:, d][:, None, None] * EV[..., (a - d).clamp(min=0)]
        y = torch.arange(NCY, device=dev)
        Hs = H[..., (y[:, None] + torch.arange(self.LSm, device=dev)[None]).clamp(max=AY - 1)]
        qv = torch.arange(self.LSm, device=dev, dtype=torch.float64)
        Es = torch.einsum('ieyu,iqu->ieyq', Hs, self.Wu) - C.COST * qv + self.qmask[:, None, None, :]
        b = torch.arange(self.BCY, device=dev); l = torch.arange(self.Lm, device=dev)
        Hc = torch.einsum('iebl,il->ieb', H[..., (b[:, None] - l[None]).clamp(min=0)], self.pLm)
        Rb = torch.where(b[None, None, :] >= self.LS_t[:, None, None], Hc - C.COST * b.double(), torch.full_like(Hc, NINF))
        out = dict(Es=Es, Rb=Rb, H0=H[..., :NCY], Vv=v[..., :NCY])
        if self.kf > 0:
            Hd = H[..., (y[:, None] + torch.arange(self.Kmax + 1, device=dev)[None]).clamp(max=AY - 1)]
            qd = torch.arange(self.QDm, device=dev, dtype=torch.float64)
            out['Ed'] = torch.einsum('ieyu,iqu->ieyq', Hd, self.Wd) - C.COST * qd + self.qdmask[:, None, None, :]
        return out


# ----------------------------------------------------------------------------- prices
def beta_of(tb, al):
    tot = al[..., :, None] + tb.CT_t[None, None]                            # (P,T,i,j): i sells to j
    return tot.min(-2)


def tail_x(tb, al, E):
    """x_t: value of one linear-region unit at the start of t (incl. its own period-t terms); x_T = 0."""
    P, T, N = al.shape; ii = torch.arange(N, device=al.device)[None, None]
    sg = tb.sig_t[ii, E]; es = tb.Esig_t[ii, E]
    x = torch.zeros((P, T + 1, N), dtype=torch.float64, device=al.device)
    for t in range(T - 1, -1, -1):
        x[:, t] = -1.0 - sg[:, t] + torch.maximum(al[:, t], es[:, t] + x[:, t + 1])
    return x, sg, es


def project(tb, al, E, Z, iters=200):
    """Largest alpha' <= alpha (elementwise, fixed point) with: free start unit x_0 <= 0; a unit bought (beta) or
    ordered (10, own hub up) and kept in the linear region never pays. Exact condition: alpha_t <= B_t + 1 + sigma_t
    with B_0 = 0, B_{t+1} = min(U_t - Esig_t, B_t + 1 + sigma_t - Esig_t), and B_T >= 0 (U_t = acquisition price).
    Returns alpha', feasible (P,) bool."""
    P, T, N = al.shape; ii = torch.arange(N, device=al.device)[None, None]
    sg = tb.sig_t[ii, E]; es = tb.Esig_t[ii, E]
    dlt = 1.0 + sg - es                                                     # >= 0
    Dc = torch.cat([torch.zeros_like(dlt[:, :1]), dlt.cumsum(1)], 1)       # Dc[t] = sum_{r<t} dlt_r  (P,T+1,N)
    for _ in range(iters):
        be = beta_of(tb, al).values
        U = torch.where(Z, be, torch.minimum(be, torch.full_like(be, C.COST)))
        c = U - es                                                          # B_{s+1} <= c_s
        w = c - Dc[:, 1:]                                                   # c_s - Dc[s+1]
        cm = torch.cummin(w, 1).values                                      # min_{s<=t}
        Bn = Dc[:, 1:] + torch.minimum(cm, torch.zeros_like(cm))           # B_{t+1}, t = 0..T-1
        B = torch.cat([torch.zeros_like(Bn[:, :1]), Bn], 1)                 # B_0..B_T
        A = B[:, :T] + 1.0 + sg
        new = torch.minimum(al, A)
        if torch.equal(new, al): break
        al = new
    feas = (B[:, T] >= -1e-9).all(-1)
    return al, feas


def project_safe(tb, al, al0, E, Z):
    """Project; paths that end infeasible are pulled toward the round-1 prices al0 (feasible) by bisection steps."""
    alp, feas = project(tb, al, E, Z)
    th = 1.0
    while not bool(feas.all()):
        th *= 0.5
        if th < 1e-3:
            alp = torch.where(feas[:, None, None], alp, al0); break
        cand = al0 + th * (al - al0)
        ap2, f2 = project(tb, cand, E, Z)
        alp = torch.where(feas[:, None, None], alp, ap2); feas = feas | f2
    return alp


# ----------------------------------------------------------------------------- per-path dual
class PathDual:
    def __init__(self, tb, D, L, E, Z):
        dv = tb.dev; self.tb = tb
        self.D = torch.as_tensor(D, dtype=torch.int64, device=dv); self.L = torch.as_tensor(L, dtype=torch.int64, device=dv)
        self.E = torch.as_tensor(E, dtype=torch.int64, device=dv); self.Z = torch.as_tensor(Z, dtype=torch.bool, device=dv)
        self.P, self.T, self.N = D.shape
        ii = np.arange(self.N)[None, None]
        self.alpha0 = torch.as_tensor(tb.u0[ii, E], dtype=torch.float64, device=dv)

    def solve(self, tabs, alpha, want=True):
        tb = self.tb; P, T, N = self.P, self.T, self.N; dv = tb.dev
        NCY, BCY, LSm = tb.NCY, tb.BCY, tb.LSm; top = NCY - 1
        beta, barg = beta_of(tb, alpha)
        xt, _, _ = tail_x(tb, alpha, self.E)
        yv = torch.arange(NCY, device=dv); bv = torch.arange(BCY, device=dv); qv = torch.arange(LSm, device=dv)
        ii = torch.arange(N, device=dv)[None, :]
        Iv = yv.to(torch.float64)
        J = torch.zeros((P, N, NCY), dtype=torch.float64, device=dv)
        lin_err = torch.zeros((), dtype=torch.float64, device=dv)
        if want:
            Yst = torch.empty((T, P, N, NCY), dtype=torch.int16, device=dv)
            Xst = torch.empty((T, P, N, NCY), dtype=torch.int32, device=dv)
            Qst = torch.empty((T, P, N, NCY), dtype=torch.int16, device=dv)
            Lst = torch.empty((T, P, N, NCY), dtype=torch.bool, device=dv)
            Bst = torch.empty((T, P, N, NCY), dtype=torch.bool, device=dv)
        Es_all, Rb_all, H0_all, Vv_all = tabs['Es'], tabs['Rb'], tabs['H0'], tabs['Vv']
        for t in range(T - 1, -1, -1):
            e = self.E[:, t]; d = self.D[:, t]; l = self.L[:, t]; z = self.Z[:, t]
            mx = xt[:, t + 1]; Jtop = J[..., top]

            def Jx(x):
                sh = x.shape; xf = x.reshape(P, N, -1)
                g = torch.gather(J, 2, xf.clamp(max=top))
                ext = Jtop[..., None] + mx[..., None] * (xf - top).to(torch.float64)
                return torch.where(xf <= top, g, ext).reshape(sh)
            Es = Es_all[ii, e]
            xs = (yv[None, None, :, None] + (qv[None, None, None, :] - l[..., None, None]).clamp(min=0) - d[..., None, None]).clamp(min=0)
            vs = Es + Jx(xs)
            sm, sq = vs.max(-1)
            xsm = torch.gather(xs, 3, sq[..., None])[..., 0]
            xb = (bv[None, None, :] - l[..., None] - d[..., None]).clamp(min=0)
            vb = Rb_all[ii, e] + Jx(xb)
            cm = torch.cummax(vb.flip(-1), -1)
            SMv = cm.values.flip(-1); SMa = (BCY - 1 - cm.indices).flip(-1)
            idx = (yv[None, None, :] + tb.LS_t[None, :, None]).expand(P, N, NCY)
            lg = torch.gather(SMv, 2, idx.clamp(max=BCY - 1)) + C.COST * Iv
            bst = torch.gather(SMa, 2, idx.clamp(max=BCY - 1))
            xlg = (bst - l[..., None] - d[..., None]).clamp(min=0)
            upK = torch.maximum(sm, lg); useL = lg > sm
            upX = torch.where(useL, xlg, xsm); upQ = torch.where(useL, bst - yv[None, None, :], sq)
            if tb.kf == 0:
                xd = (yv[None, None, :] - d[..., None]).clamp(min=0)
                dnK = H0_all[ii, e] + Jx(xd); dnX = xd; dnQ = torch.zeros_like(xd)
            else:
                qd = torch.arange(tb.QDm, device=dv)
                uu = torch.minimum((qd[None, None, None, :] - l[..., None, None]).clamp(min=0), tb.K_t[None, :, None, None])
                xd = (yv[None, None, :, None] + uu - d[..., None, None]).clamp(min=0)
                vd = tabs['Ed'][ii, e] + Jx(xd)
                dnK, dq = vd.max(-1); dnX = torch.gather(xd, 3, dq[..., None])[..., 0]; dnQ = dq
            Kt = torch.where(z[..., None], dnK, upK)
            Xt = torch.where(z[..., None], dnX, upX); Qt = torch.where(z[..., None], dnQ, upQ)
            Lt = (~z[..., None]) & useL
            al = alpha[:, t][..., None]; be = beta[:, t][..., None]
            c1 = torch.cummax((Kt - be * Iv).flip(-1), -1)
            S1 = c1.values.flip(-1); j1 = (NCY - 1 - c1.indices).flip(-1)
            b1 = S1 + be * Iv
            c2 = torch.cummax(Kt - al * Iv, -1)
            b2 = c2.values + al * Iv; j2 = c2.indices
            b3 = al * Iv + S1[..., :1]; j3 = j1[..., :1].expand(P, N, NCY)
            best = torch.maximum(torch.maximum(b1, b2), b3)
            ych = torch.where(b1 >= torch.maximum(b2, b3), j1, torch.where(b2 >= b3, j2, j3))
            br3 = (b3 > torch.maximum(b1, b2))
            J = best - C.HOLD * Iv - Vv_all[ii, e]
            sl = J[..., -11:].diff(dim=-1)                                     # top 10 increments
            lin_err = torch.maximum(lin_err, (sl - xt[:, t][..., None]).abs().max())
            if want:
                Yst[t] = ych.to(torch.int16); Xst[t] = Xt.to(torch.int32); Qst[t] = Qt.to(torch.int16)
                Lst[t] = Lt; Bst[t] = br3
        val_i, I0 = J.max(-1)
        dual = val_i.sum(-1)
        x0max = float(xt[:, 0].max())
        info = dict(lin_err=float(lin_err), x0max=x0max)
        if not want: return dual, None, None, info
        I = I0.clone(); o = torch.zeros((P, T, N), dtype=torch.float64, device=dv); n = torch.zeros_like(o)
        tr = dict(I=torch.zeros((P, T + 1, N), dtype=torch.int64, device=dv), y=torch.zeros((P, T, N), dtype=torch.int64, device=dv),
                  q=torch.zeros((P, T, N), dtype=torch.int64, device=dv), big=torch.zeros((P, T, N), dtype=torch.bool, device=dv))
        tr['I'][:, 0] = I; over = 0
        for t in range(T):
            y = torch.gather(Yst[t].long(), 2, I[..., None])[..., 0]
            b3 = torch.gather(Bst[t], 2, I[..., None])[..., 0]
            o[:, t] = torch.where(b3, I, (I - y).clamp(min=0)).double()
            n[:, t] = torch.where(b3, y, (y - I).clamp(min=0)).double()
            tr['y'][:, t] = y; tr['q'][:, t] = torch.gather(Qst[t].long(), 2, y[..., None])[..., 0]
            tr['big'][:, t] = torch.gather(Lst[t], 2, y[..., None])[..., 0]
            I = torch.gather(Xst[t].long(), 2, y[..., None])[..., 0]
            over += int((I > top).sum()); I = I.clamp(max=top)
            tr['I'][:, t + 1] = I
        g = o - torch.zeros_like(o).scatter_add_(2, barg, n)
        info['traj_over_top'] = over
        info['maxI'] = int(tr['I'].max())
        return dual, g, dict(o=o, n=n, val_i=val_i, **tr), info

    def vobj(self, tabs, tr):
        """Sum over the given trajectories of the V-dependent table entries (Danskin: its gradient in th is a
        subgradient of the dual in th at fixed alpha)."""
        tb = self.tb; P, T, N = self.P, self.T, self.N; dv = tb.dev
        ii = torch.arange(N, device=dv)[None, None].expand(P, T, N)
        E, Z = self.E, self.Z
        y, q, I, big = tr['y'], tr['q'], tr['I'][:, :T], tr['big']
        tot = -tabs['Vv'][ii, E, I].sum()
        qs = q.clamp(max=tb.LSm - 1)
        vs = tabs['Es'][ii, E, y, qs]
        vb = tabs['Rb'][ii, E, (y + q).clamp(max=tb.BCY - 1)] + C.COST * y.double()
        if tb.kf == 0: vd = tabs['H0'][ii, E, y]
        else: vd = tabs['Ed'][ii, E, y, q.clamp(max=tb.QDm - 1)]
        up = torch.where(big, vb, vs)
        return tot + torch.where(Z, vd, up).sum()


# ----------------------------------------------------------------------------- optimisation of alpha per path
class Adam:
    def __init__(self, x, lr, b1=0.9, b2=0.999):
        self.m = torch.zeros_like(x); self.v = torch.zeros_like(x); self.k = 0; self.lr, self.b1, self.b2 = lr, b1, b2

    def step(self, x, g, lr=None):
        self.k += 1; lr = self.lr if lr is None else lr
        self.m = self.b1 * self.m + (1 - self.b1) * g; self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.k); vh = self.v / (1 - self.b2 ** self.k)
        return x - lr * mh / (vh.sqrt() + 1e-8)


def opt_alpha(pdl, tabs, iters, lra, log=None, tag=''):
    tb = pdl.tb
    al0 = pdl.alpha0
    al = project_safe(tb, al0.clone(), al0, pdl.E, pdl.Z)
    opa = Adam(al, lra); best = None; best_al = al.clone(); first = None; infos = []
    for k in range(iters + 1):
        dual, g, tr, info = pdl.solve(tabs, al, want=k < iters)
        infos.append(info)
        if first is None: first = dual.clone()
        if best is None: best = dual.clone()
        better = dual < best
        best = torch.where(better, dual, best); best_al[better] = al[better]
        if log is not None and (k % 20 == 0 or k == iters):
            print(f'  {tag} it {k} mean best/T {float(best.mean()) / pdl.T:.4f} cur {float(dual.mean()) / pdl.T:.4f} lin_err {info["lin_err"]:.2e} x0max {info["x0max"]:.3f}', file=log, flush=True)
        if k == iters: break
        al = project_safe(tb, opa.step(al, g, lra / (1 + k / 50) ** 0.5), al0, pdl.E, pdl.Z)
    return best, first, best_al, infos


def exo_feats(ex, E0):
    m = ex.m[E0]; r = ex.r[E0]
    X = np.stack([(m >= 1).mean(1), (m >= 2).mean(1), m.mean(1), (r == 2).mean(1), (r == 1).mean(1)], 1)
    pi = stationary(ex.T)
    mu = np.array([pi[ex.m >= 1].sum(), pi[ex.m >= 2].sum(), (pi * ex.m).sum(), pi[ex.r == 2].sum(), pi[ex.r == 1].sum()])
    return X, mu


def load_theta(tb, vfile):
    if vfile in ('', 'lagr'):
        z = np.load(os.path.join(OUT, f'vtab_N{tb.N}_k{tb.kf}.npz'))
        return tb.theta_from_tables([z[f'l{i}'] for i in range(tb.N)]), 'lagr'
    z = np.load(vfile)
    return torch.as_tensor(z['theta'], dtype=torch.float64, device=tb.dev), os.path.basename(vfile).replace('.npz', '')


# ----------------------------------------------------------------------------- modes
def evaluate(a):
    dev = torch.device(a.dev); t0 = time.time()
    tb = Tab(a.N, a.kf, a.nb, a.vnb, dev, a.kstep)
    th, vname = load_theta(tb, a.vfile)
    tabs = {k: v.detach() for k, v in tb.build(th).items()}
    name = f'ir2_{a.split}_N{a.N}_k{a.kf}_{vname}_np{a.np}_it{a.it}_T{a.T}_nb{a.nb:g}{a.tag}'
    log = open(os.path.join(OUT, name + '.log'), 'w')
    print(vars(a), dict(NCY=tb.NCY, VNC=tb.VNC.tolist()[:5], noarb_viol_lagr=tb.noarb_viol_lagr, start_tv=start_tv(tb.ex)), file=log, flush=True)
    vals, firsts, feats, infos = [], [], [], []
    keep = []
    for b in range(0, a.np, a.pb):
        P = min(a.pb, a.np - b)
        D, L, E, Z = gen_paths(tb.ex, P, a.seed0 + b // a.pb, a.split, a.T)
        pdl = PathDual(tb, D, L, E, Z)
        best, first, best_al, inf = opt_alpha(pdl, tabs, a.it, a.lra, log, f'b{b // a.pb}')
        vals.append((best / a.T).cpu().numpy()); firsts.append((first / a.T).cpu().numpy())
        feats.append(exo_feats(tb.ex, E[:, :, 0])[0])
        infos.append(dict(lin_err_max=max(x['lin_err'] for x in inf), x0max=max(x['x0max'] for x in inf),
                          over_top=max(x.get('traj_over_top', 0) for x in inf), maxI=max(x.get('maxI', 0) for x in inf)))
        if a.ladder > 0: keep.append((D, L, E, Z, best_al.cpu()))
        v = np.concatenate(vals)
        print(f'batch {b // a.pb} n {len(v)} mean {v.mean():.4f} se {v.std(ddof=1) / np.sqrt(max(len(v) - 1, 1)) * np.sqrt(max(len(v) - 1, 1) / len(v)) if len(v) > 1 else 0:.4f} '
              f'first {np.concatenate(firsts).mean():.4f} {infos[-1]} {time.time() - t0:.0f}s', file=log, flush=True)
        del pdl; torch.cuda.empty_cache()
    v = np.concatenate(vals); f = np.concatenate(firsts); X = np.concatenate(feats); _, mu = exo_feats(tb.ex, E[:, :1, 0])
    lad = None
    if a.ladder > 0:                                                     # re-solve at the best prices on a larger grid
        del tabs; torch.cuda.empty_cache()
        tb2 = Tab(a.N, a.kf, a.nb * a.ladder, a.vnb, dev, a.kstep)
        tabs2 = {k: x.detach() for k, x in tb2.build(th).items()}
        big = []; le = 0.0
        for (D, L, E, Z, al) in keep:
            pdl = PathDual(tb2, D, L, E, Z)
            dual, _, _, inf = pdl.solve(tabs2, al.to(dev), want=False)
            big.append((dual / a.T).cpu().numpy()); le = max(le, inf['lin_err'])
            del pdl
        vb = np.concatenate(big)
        lad = dict(factor=a.ladder, mean_big=float(vb.mean()), max_abs_diff=float(np.abs(vb - v).max()), lin_err_big=le)
    se = float(v.std(ddof=1) / np.sqrt(len(v)))
    res = dict(N=a.N, kfrac=a.kf, V=vname, split=a.split, seed0=a.seed0, n_paths=int(len(v)), T=a.T, burn=BURN,
               start_tv=start_tv(tb.ex), nb=a.nb, vnb=a.vnb, NCY=tb.NCY, alpha_iters=a.it, lra=a.lra,
               mean=float(v.mean()), se=se, se_rel=se / float(v.mean()), ub95=float(v.mean() + 1.96 * se),
               mean_round1_prices=float(f.mean()), se_round1_prices=float(f.std(ddof=1) / np.sqrt(len(f))),
               noarb_viol_lagr=tb.noarb_viol_lagr, checks=infos, ladder=lad,
               lin_err_max=max(x['lin_err_max'] for x in infos), x0_max=max(x['x0max'] for x in infos),
               cv_X=X.tolist(), cv_mu=mu.tolist(), per_path=v.tolist(), per_path_round1=f.tolist(),
               paths=int(len(v)), wall_s=round(time.time() - t0, 1), finished=True)
    json.dump(res, open(os.path.join(OUT, name + '.json'), 'w'), indent=1)
    print('done', json.dumps({k: res[k] for k in ('mean', 'se', 'ub95', 'mean_round1_prices', 'lin_err_max', 'x0_max', 'ladder')}), file=log, flush=True)


def train(a):
    """Minimise the mean per-path dual over (V knots, per-path alpha) on TRAIN paths (jointly convex)."""
    dev = torch.device(a.dev); t0 = time.time()
    tb = Tab(a.N, a.kf, a.nb, a.vnb, dev, a.kstep)
    th, vname0 = load_theta(tb, a.vfile)
    name = f'v2_N{a.N}_k{a.kf}_np{a.np}_it{a.it}_T{a.T}_k{a.kstep:g}{a.tag}'
    log = open(os.path.join(OUT, name + '.log'), 'w'); print(vars(a), file=log, flush=True)
    batches = []
    for b in range(0, a.np, a.pb):
        D, L, E, Z = gen_paths(tb.ex, min(a.pb, a.np - b), 10_000 + a.seed0 + b // a.pb, 'train', a.T)
        pdl = PathDual(tb, D, L, E, Z)
        al = project_safe(tb, pdl.alpha0.clone(), pdl.alpha0, pdl.E, pdl.Z)
        batches.append([pdl, al, Adam(al, a.lra)])
    optv = Adam(th, a.lrv); hist = []; best_th, best_val = th.clone(), np.inf
    for k in range(a.it + 1):
        thr = th.detach().requires_grad_(True)
        tabs = tb.build(thr)
        tabs_d = {kk: vv.detach() for kk, vv in tabs.items()}
        tot = 0.0; n = 0; obj = 0.0; lin = 0.0
        for bt in batches:
            pdl, al, opa = bt
            dual, g, tr, info = pdl.solve(tabs_d, al)
            tot += float(dual.sum()); n += pdl.P; lin = max(lin, info['lin_err'])
            obj = obj + pdl.vobj(tabs, tr)
            bt[1] = project_safe(tb, opa.step(al, g, a.lra / (1 + k / 50) ** 0.5), pdl.alpha0, pdl.E, pdl.Z)
        gth = torch.autograd.grad(obj, thr)[0]
        val = tot / n / a.T; hist.append(val)
        if val < best_val: best_val, best_th = val, th.clone()
        if k % 10 == 0: print(f'it {k} train mean dual/T {val:.4f} best {best_val:.4f} lin_err {lin:.1e} {time.time() - t0:.0f}s', file=log, flush=True)
        del tabs, tabs_d, obj
        if k == a.it: break
        th = optv.step(th, gth / (n * a.T), a.lrv / (1 + k / 100) ** 0.5).detach()
        if k % 50 == 0:
            np.savez_compressed(os.path.join(OUT, name + '.npz'), theta=best_th.cpu().numpy(), nb=a.nb, vnb=a.vnb, kstep=a.kstep)
    np.savez_compressed(os.path.join(OUT, name + '.npz'), theta=best_th.cpu().numpy(), nb=a.nb, vnb=a.vnb, kstep=a.kstep)
    json.dump(dict(vars(a), init=vname0, train_hist=hist, best_train=best_val, train_paths=a.np, wall_s=round(time.time() - t0, 1),
                   finished=True), open(os.path.join(OUT, name + '.json'), 'w'), indent=1)
    print('done', best_val, file=log, flush=True)


def check(a):
    """(1) DP value of each retailer = independent numpy re-evaluation of its optimal trajectory (phi + trade);
    (2) realised transitions consistent; (3) alpha0 is feasible (projection leaves it unchanged)."""
    dev = torch.device(a.dev); tb = Tab(a.N, a.kf, a.nb, a.vnb, dev, a.kstep)
    th, _ = load_theta(tb, a.vfile); tabs = {k: v.detach() for k, v in tb.build(th).items()}
    D, L, E, Z = gen_paths(tb.ex, 3, 777, 'dev', 60)
    pdl = PathDual(tb, D, L, E, Z)
    ap, feas = project(tb, pdl.alpha0.clone(), pdl.E, pdl.Z)
    out = dict(alpha0_feasible=bool(feas.all()), alpha0_moved=float((pdl.alpha0 - ap).abs().max()))
    rng = np.random.default_rng(0)
    al = project_safe(tb, pdl.alpha0 + torch.as_tensor(rng.normal(0, 2, E.shape), device=dev), pdl.alpha0, pdl.E, pdl.Z)
    dual, g, tr, info = pdl.solve(tabs, al)
    beta, _ = beta_of(tb, al)
    v = tb.vfull(th).cpu().numpy(); T = tb.ex.T
    errs = []
    for p in range(3):
        for i in range(tb.N):
            tot = 0.0
            for t in range(60):
                I = int(tr['I'][p, t, i]); y = int(tr['y'][p, t, i]); q = int(tr['q'][p, t, i]); e = int(E[p, t, i]); z = bool(Z[p, t, i])
                o = float(tr['o'][p, t, i]); nn = float(tr['n'][p, t, i])
                assert abs(y - (I - o + nn)) < 1e-9
                EVe = T[e] @ v[i]
                s = 0.0
                for l, pl in enumerate(tb.pL[i]):
                    uu = max(q - l, 0)
                    if z: uu = min(uu, int(tb.K[i]))
                    aa = y + uu
                    for d, pd in enumerate(tb.pD[i]):
                        s += pl * pd * (C.PRICE * min(d, aa) - C.PEN * max(d - aa, 0) + EVe[max(aa - d, 0)])
                tot += s - C.COST * q - C.HOLD * I - v[i, e, I] + float(al[p, t, i]) * o - float(beta[p, t, i]) * nn
                uu = max(q - int(L[p, t, i]), 0)
                if z: uu = min(uu, int(tb.K[i]))
                assert max(y + uu - int(D[p, t, i]), 0) == int(tr['I'][p, t + 1, i]) or int(tr['I'][p, t + 1, i]) == tb.NCY - 1
            hit = bool((tr['I'][p, :, i] >= tb.NCY - 1).any())
            errs.append((abs(tot - float(tr['val_i'][p, i])), hit))
    out.update(traj_reeval_max_abs_err=max(e for e, h in errs if not h), traj_reeval_err_top_hit=[e for e, h in errs if h], lin_err=info['lin_err'], x0max=info['x0max'], over_top=info['traj_over_top'],
               noarb_viol_lagr=tb.noarb_viol_lagr, start_tv=start_tv(tb.ex))
    print(json.dumps(out))
    json.dump(out, open(os.path.join(OUT, f'ir2_check_N{a.N}_k{a.kf}.json'), 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('N', type=int); ap.add_argument('kf', type=float)
    ap.add_argument('--vfile', default=''); ap.add_argument('--split', default='val')
    ap.add_argument('--np', type=int, default=64); ap.add_argument('--pb', type=int, default=16)
    ap.add_argument('--it', type=int, default=200); ap.add_argument('--lra', type=float, default=0.3)
    ap.add_argument('--lrv', type=float, default=1.0); ap.add_argument('--kstep', type=float, default=5.0)
    ap.add_argument('--T', type=int, default=260); ap.add_argument('--nb', type=float, default=2.2)
    ap.add_argument('--vnb', type=float, default=1.0); ap.add_argument('--ladder', type=float, default=0.0)
    ap.add_argument('--seed0', type=int, default=0); ap.add_argument('--tag', default=''); ap.add_argument('--dev', default='cuda:1')
    a = ap.parse_args()
    {'eval': evaluate, 'train': train, 'check': check}[a.mode](a)


if __name__ == '__main__':
    main()
