"""hbound/lagh.py -- Lagrangian (price) bounds on the gain of hidden-observation policies, KimNet(N, hidden, kfrac).

Retailer subproblems on (I, x), x = information state. Modes:
  full   x = e_t observed before acting (must reproduce ../bounds/lagr.py at the same prices: sanity case)
  d1     x = e_{t-1} (hub states and regime revealed with delay 1)
  belief x = (o, p): o = (regime, other hubs)_{t-1} revealed with delay 1, p = P(own hub down at t-1); the own hub's
         state is revealed iff some retailer of the hub reveals it by an order (event {L_k <= q_k - K_k}) ; for hubs with
         several retailers the link is dualised with information prices nu_{g,z} >= 0. p interpolated (Lovejoy).
Proof: HBOUND.md. usage: python lagh.py MODE N KFRAC [--it 60] [--wall 90] ...
"""
import os, sys, json, time, argparse
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '2')
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')
sys.path.insert(0, os.path.join(HERE, '..', 'env')); sys.path.insert(0, os.path.join(HERE, '..', 'bounds2'))
import numpy as np, torch
import core as C, model as M
torch.set_num_threads(2)
PG = {'c': [0, .035, .12, .4, .73, .9, 1], 'm': [0, .015, .04, .1, .2, .4, .6, .73, .81, .9, 1],
      'f': [0, .011, .022, .035, .06, .095, .14, .2, .3, .4, .5, .6, .66, .73, .81, .855, .9, .95, 1]}


def a_half(N):
    if N == 2: return np.ones(2)
    c = C.net(N).CT.copy(); np.fill_diagonal(c, np.inf); return c.min(1) / 2


def info_space(ex, mode, P, hub):
    """returns X states: R0, R1, Nk (X,X) kernels, p0, p1 (X,), Plam (X, nlam)."""
    T = ex.T; nE = ex.nE; i = int(np.nonzero(ex.nt.hub_of == hub)[0][0]); z = ex.zown[i].astype(int)
    L = np.zeros((nE, ex.nlam)); L[np.arange(nE), ex.lamidx] = 1.0
    if mode in ('full', 'd1'):
        R = [np.zeros((nE, nE)) for _ in range(2)]
        for zz in (0, 1): R[zz] = T * (z[:, None] == zz) if mode == 'full' else T * (z[None] == zz)
        return R[0], R[1], R[0] + R[1], L, np.zeros((nE, 4))
    # belief: group e by (everything except own hub)
    key = {}
    for e in range(nE):
        k = (int(ex.r[e]), int(ex.u[e]) & ~(1 << hub)) if ex.kind == 'full' else (int(ex.r[e]), int(ex.m[e] - z[e]))
        key.setdefault(k, {})[z[e]] = e
    ks = sorted(key); nO = len(ks); nP = len(P); X = nO * nP
    eo = np.array([[key[k][0], key[k][1]] for k in ks])              # (nO, 2)
    R = [np.zeros((X, X)) for _ in range(2)]; Nk = np.zeros((X, X)); Lx = np.zeros((X, ex.nlam)); Z4 = np.zeros((X, 4))
    for o in range(nO):
        for j, p in enumerate(P):
            s = o * nP + j; b = np.array([1 - p, p])
            Lx[s] = b @ L[eo[o]]
            Jz = b[:, None, None] * T[eo[o]][:, eo]; J = Jz.sum(0)          # (nO, 2): P(o', z')
            Z4[s] = Jz.sum(1).reshape(4)                                    # P(z_{t-1}, z_t | x), index 2 z_{t-1} + z_t
            assert abs(J.sum() - 1) < 1e-9
            for o2 in range(nO):
                R[0][s, o2 * nP] = J[o2, 0]; R[1][s, o2 * nP + nP - 1] = J[o2, 1]
                m = J[o2].sum()
                if m > 0:
                    pp = J[o2, 1] / m; k = int(np.clip(np.searchsorted(P, pp, side='right') - 1, 0, nP - 2))
                    w = min(max((pp - P[k]) / (P[k + 1] - P[k]), 0.0), 1.0)
                    Nk[s, o2 * nP + k] += m * (1 - w); Nk[s, o2 * nP + k + 1] += m * w
    return R[0], R[1], Nk, Lx, Z4


class LagH:
    def __init__(self, N, kf, mode, P, dev, nbase=400, qbase=300, chunk=10):
        self.N, self.kf, self.mode, self.dev, self.chunk = N, kf, mode, dev, chunk
        ex = M.Exo(N); nt = C.net(N); self.ex, self.nt = ex, nt; G = nt.G
        s = nt.size.astype(float); self.a = a_half(N)
        self.K = nt.caps(kf).astype(int)
        pD = [M.pmf_scaled(x, C.DEM) for x in s]; pL = [M.pmf_scaled(x, C.LOSS) for x in s]
        Lm = np.array([len(p) - 1 for p in pL]); self.LS = Lm + self.K; W = int(self.LS.max()); self.W = W
        NI = int(np.ceil(nbase * s.max())) + 1; A = NI + int(np.ceil(qbase * s.max())) + W + 1; self.NI, self.A = NI, A
        a = np.arange(A); t = lambda x, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=dev)
        Gv = np.zeros((N, A)); ku = np.zeros((N, W, W)); k0 = np.zeros((N, W, W)); pb = np.zeros((N, W))
        Dm = max(len(p) for p in pD); self.Dm = Dm; pDm = np.zeros((N, Dm)); Lmx = int(Lm.max()) + 1; pLm = np.zeros((N, Lmx)); self.Lmx = Lmx
        for i in range(N):
            d = np.arange(len(pD[i])); pDm[i, :len(d)] = pD[i]; pLm[i, :len(pL[i])] = pL[i]
            Gv[i] = (pD[i][None] * (C.PRICE * np.minimum(d[None], a[:, None]) - C.PEN * np.maximum(d[None] - a[:, None], 0))).sum(1)
            for q in range(W):
                for l, p in enumerate(pL[i]):
                    if l <= q - self.K[i]: ku[i, q, q - l] += p; pb[i, q] += p
                    else: k0[i, q, max(q - l, 0)] += p
        Pa = np.zeros((N, A, NI), np.float64)
        for i in range(N):
            for dd, p in enumerate(pD[i]): np.add.at(Pa[i], (a, np.clip(a - dd, 0, NI - 1)), p)
        Pl = np.zeros((N, A, A)) if N <= 10 else None
        self.PaT = t(Pa.transpose(0, 2, 1)); del Pa
        self.Gv, self.ku, self.k0, self.pb, self.pLm = t(Gv), t(ku), t(k0), t(pb), t(pLm)
        self.LS_t = t(self.LS, torch.int64); self.K_t = t(self.K, torch.int64)
        self.qs = torch.arange(W, device=dev, dtype=torch.float64) * C.COST
        # rows q >= W are handled by the suffix max; q in [LS_i, W) are in both sets (harmless)
        sp = [info_space(ex, mode, P, g) for g in range(G)]; self.X = sp[0][0].shape[0]
        self.R0 = t(np.stack([x[0] for x in sp])); self.R1 = t(np.stack([x[1] for x in sp])); self.Nk = t(np.stack([x[2] for x in sp]))
        self.Lx = t(np.stack([x[3] for x in sp])); self.Z4 = t(np.stack([x[4] for x in sp]))
        self.hub = t(nt.hub_of, torch.int64); self.G = G
        gs = np.bincount(nt.hub_of, minlength=G); self.gsize = gs
        tot = np.zeros(G); np.add.at(tot, nt.hub_of, s); self.w = t(s / tot[nt.hub_of]); self.multi = bool(gs.max() > 1)
        self.single = t((gs[nt.hub_of] == 1).astype(float))
        self.nlam = ex.nlam; self.nnu = 4 * G if (mode == 'belief' and self.multi) else 0
        self.at = t(self.a); self.Iv = torch.arange(NI, device=dev, dtype=torch.float64)
        self.info = dict(X=self.X, NI=NI, A=A, W=W, nlam=self.nlam, nnu=self.nnu)

    def bell(self, ii, V, lam, nu):
        """Bellman for retailers ii (slice), V (n, X, NI) -> TV (n, X, NI)."""
        NI, W, A = self.NI, self.W, self.A
        h = self.hub[ii]; n = V.shape[0]; X = self.X
        R0, R1 = self.R0[h], self.R1[h]
        E0 = R0 @ V; E1 = R1 @ V; PaT = self.PaT[ii]; Gv = self.Gv[ii][:, None]
        P0 = R0.sum(2)[..., None]; P1 = R1.sum(2)[..., None]
        H0 = P0 * Gv + E0 @ PaT; H1 = P1 * Gv + E1 @ PaT
        Hb = H0 + H1; bonus = None
        if self.mode == 'belief':
            Hn = Gv + (self.Nk[h] @ V) @ PaT
            if self.nnu:
                En = torch.einsum('nxk,nk->nx', self.Z4[h], nu.reshape(self.G, 4)[h])     # E[nu(z_{t-1}, z_t) | x]
                wi = self.w[ii][:, None]; single = self.single[ii][:, None]
                look = Hb - (En * wi)[..., None] - 1e12 * single[..., None]
                Hb = torch.maximum(Hn, look); bonus = En * (1 - wi)
            else: Hb = Hn
        Kt = self.K_t[ii]
        idx = (torch.arange(NI, device=self.dev)[None] + Kt[:, None])[:, None].expand(n, X, NI)
        H1K = torch.gather(H1, 2, idx)
        if bonus is not None: H1K = H1K + bonus[..., None]
        # big orders
        b = torch.arange(A, device=self.dev); Hc = torch.zeros_like(H0)
        for l in range(self.Lmx):
            Hc = Hc + self.pLm[ii, l][:, None, None] * H0[..., (b - l).clamp(min=0)]
        Hc = Hc - C.COST * b
        S = torch.cummax(Hc.flip(-1), -1).values.flip(-1)
        idl = (torch.arange(NI, device=self.dev)[None] + self.LS_t[ii][:, None])[:, None].expand(n, X, NI)
        Mx = torch.gather(S, 2, idl) + H1K + C.COST * self.Iv
        # small orders (q < W)
        o = H0.unfold(2, W, 1)[:, :, :NI] @ self.ku[ii].transpose(1, 2)[:, None] + Hb.unfold(2, W, 1)[:, :, :NI] @ self.k0[ii].transpose(1, 2)[:, None]
        o = o + H1K[..., None] * self.pb[ii][:, None, None] - self.qs
        Mx = torch.maximum(Mx, o.amax(-1)); del o
        lx = self.Lx[h] @ lam                                                        # (n, X)
        u = (lx - self.at[ii][:, None])[..., None]; v = (lx + self.at[ii][:, None])[..., None]
        S1 = torch.cummax((Mx - v * self.Iv).flip(-1), -1).values.flip(-1) + v * self.Iv
        S2 = torch.cummax(Mx - u * self.Iv, -1).values + u * self.Iv
        return torch.maximum(S1, S2) - C.HOLD * self.Iv

    def slices(self):
        for c in range(0, self.N, self.chunk): yield slice(c, min(c + self.chunk, self.N))

    def rvi(self, V, lam, nu, tol, maxit):
        lam_t = torch.as_tensor(lam, device=self.dev); nu_t = torch.as_tensor(nu, device=self.dev)
        with torch.no_grad():
            best = np.full(self.N, np.inf)
            for it in range(maxit):
                lo = np.zeros(self.N); hi = np.zeros(self.N)
                for sl in self.slices():
                    TV = self.bell(sl, V[sl], lam_t, nu_t); d = TV - V[sl]
                    lo[sl] = d.amin((1, 2)).cpu().numpy(); hi[sl] = d.amax((1, 2)).cpu().numpy()
                    V[sl] = TV - TV[:, :1, :1]
                best = np.minimum(best, hi)
                if (hi - lo).sum() < tol: break
        return best, lo, it + 1

    def grad(self, V, rho, lam, nu, steps, tol=1e-5):
        lam_t = torch.as_tensor(lam, device=self.dev).requires_grad_(True); nu_t = torch.as_tensor(nu, device=self.dev).requires_grad_(True)
        gl = torch.zeros_like(lam_t); gn = torch.zeros_like(nu_t)
        for sl in self.slices():
            r = rho[sl]
            for k in range(steps + 1):
                v = V[sl].clone().requires_grad_(True)
                out = self.bell(sl, v, lam_t, nu_t)
                want = [v] + ([lam_t] + ([nu_t] if self.nnu else []) if k == steps else [])
                gr = torch.autograd.grad(out, want, r)
                if k == steps:
                    gl += gr[1]
                    if self.nnu: gn += gr[2]
                else:
                    d = float((gr[0] - r).abs().sum(dim=(1, 2)).max()); r = gr[0]
                    if d < tol and k < steps - 1:
                        v = V[sl].clone().requires_grad_(True); out = self.bell(sl, v, lam_t, nu_t)
                        gr = torch.autograd.grad(out, [v, lam_t] + ([nu_t] if self.nnu else []), r)
                        gl += gr[1]
                        if self.nnu: gn += gr[2]
                        break
            rho[sl] = r / r.sum((1, 2), keepdim=True)
        return gl.detach().cpu().numpy(), gn.detach().cpu().numpy(), d


def hoard(H, lam):
    """No-arbitrage conditions (HBOUND.md, Step 'tail'): violations (<= 0 needed) and gradients in lam."""
    ex = H.ex; T = ex.T; nE = ex.nE; u = lam[ex.lamidx] - H.a.min(); v = lam[ex.lamidx] + H.a.min()
    W = u - 1.0
    for _ in range(200000):
        W2 = -1.0 + np.maximum(u, T @ W)
        if np.abs(W2 - W).max() < 1e-11: W = W2; break
        W = W2
    stop = u >= T @ W; Pst = np.zeros((nE, nE)); Pst[stop, stop] = 1.0
    Pst = np.diag(stop.astype(float))
    for _ in range(200000):
        P2 = np.where(stop[:, None], np.diag(stop.astype(float)), T @ Pst)
        if np.abs(P2 - Pst).max() < 1e-12: Pst = P2; break
        Pst = P2
    E = np.zeros((nE, ex.nlam)); E[np.arange(nE), ex.lamidx] = 1.0
    viol = [T @ W - v]; dv = [T @ Pst @ E - E]
    if H.mode == 'full':
        can = (ex.zown == 0).any(0); viol.append(np.where(can, T @ W - C.COST, -1.0)); dv.append(T @ Pst @ E)
    else:
        for g in range(H.G):
            i = int(np.nonzero(H.nt.hub_of == g)[0][0]); Tu = T * (ex.zown[i][None] == 0)
            viol.append(Tu @ W - C.COST); dv.append(Tu @ Pst @ E)
            if ex.kind != 'full': break
    return np.concatenate(viol), np.concatenate(dv)


def kelley(cuts, c, Delta, hi_b, hcuts, hm=1e-3):
    from scipy.optimize import linprog
    n = len(c)
    A = [np.r_[g, -1.0] for (x, f, g) in cuts]; b = [g @ x - f for (x, f, g) in cuts]
    for (x, viol, dg) in hcuts: A.append(np.r_[dg, 0.0]); b.append(dg @ x - viol - hm)
    bounds = [(max(0.0, c[k] - Delta), min(hi_b, c[k] + Delta)) for k in range(n)] + [(None, None)]
    r = linprog(np.r_[np.zeros(n), 1.0], A_ub=np.array(A), b_ub=np.array(b), bounds=bounds, method='highs')
    if r.status != 0: return c.copy(), cuts[-1][1]
    return r.x[:n], float(r.x[n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('N', type=int); ap.add_argument('kf', type=float)
    ap.add_argument('--grid', default='c'); ap.add_argument('--nbase', type=int, default=400); ap.add_argument('--qbase', type=int, default=300)
    ap.add_argument('--it', type=int, default=60); ap.add_argument('--wall', type=float, default=90)
    ap.add_argument('--tol', type=float, default=0.0); ap.add_argument('--steps', type=int, default=150)
    ap.add_argument('--lam0', default='full'); ap.add_argument('--nu0', type=float, default=40.0); ap.add_argument('--delta0', type=float, default=2.0)
    ap.add_argument('--eval', action='store_true', help='evaluate at lam0 only'); ap.add_argument('--chunk', type=int, default=10)
    ap.add_argument('--dev', default='cuda:1'); ap.add_argument('--tag', default=''); ap.add_argument('--saveV', action='store_true')
    a = ap.parse_args(); dev = torch.device(a.dev); t0 = time.time()
    P = PG[a.grid]; H = LagH(a.N, a.kf, a.mode, P, dev, a.nbase, a.qbase, a.chunk)
    name = f'lagh_{a.mode}_N{a.N}_k{a.kf}_{a.grid}{a.tag}'; log = open(os.path.join(OUT, name + '.log'), 'w')
    pr = lambda *x: print(*x, file=log, flush=True)
    tol = a.tol if a.tol > 0 else 2e-5 * 35 * 12 * a.N
    if a.lam0 == 'full': lam = np.array(json.load(open(os.path.join(HERE, '..', 'bounds', 'out', f'lagr_N{a.N}_k{a.kf}.json')))['lam'])
    else:
        lam = np.array(json.load(open(a.lam0))['lam'])
    nu = np.zeros(H.nnu)
    if H.nnu:
        nu[2::4] = a.nu0; nu[3::4] = a.nu0
        if a.lam0 != 'full':
            nn = json.load(open(a.lam0)).get('nu') or []
            if len(nn) == H.nnu: nu = np.array(nn)
    nl = H.nlam; NS = 10.0                                # nu is scaled by NS in the master problem
    pr(vars(a), H.info, 'tol', tol)
    rho = torch.zeros((a.N, H.X, H.NI), dtype=torch.float64, device=dev); rho[:, :, min(80, H.NI - 1)] = 1.0 / H.X
    cuts, hcuts, hist = [], [], []; best = None; Delta = a.delta0
    # make the starting price feasible: pull toward a constant price 10.5 (feasible) until no-arbitrage holds
    viol, dv = hoard(H, lam); th = 1.0
    lam_in = lam.copy()
    while viol.max() > 0 and not a.eval:
        th *= 0.9; lam = 10.5 + th * (lam_in - 10.5); viol, dv = hoard(H, lam)
        if th < 1e-3: break
    V = torch.zeros((a.N, H.X, H.NI), dtype=torch.float64, device=dev)
    if H.nnu and not a.eval and a.lam0 != 'full' and a.nu0 > 0:    # coarse scan of a common nu level at fixed lam (any nu is valid)
        sc = {}
        for m in (0.0, 0.5, 1.0, 1.5, 2.0):
            hi, lo, nit = H.rvi(V, lam, nu * m, tol * 5, 6000); sc[m] = float(hi.sum()); pr('nu scan', a.nu0 * m, sc[m], nit)
        nu = nu * min(sc, key=sc.get)
    x = np.r_[lam, nu / NS]
    for it in range(1 if a.eval else a.it):
        lam, nu = x[:nl], x[nl:] * NS
        hi, lo, nit = H.rvi(V, lam, nu, tol, 6000 if it == 0 else 1500)
        ub = float(hi.sum()); viol, dv = hoard(H, lam); feas = viol.max() <= 1e-9
        if a.eval: best = dict(ub=ub, lo=float(lo.sum()), x=x.copy(), g=None, hi=hi.tolist()); hist.append(dict(it=0, ub=ub, rvi=nit)); pr('eval', ub, lo.sum(), nit, 'viol', viol.max()); break
        gl, gn, gd = H.grad(V, rho, lam, nu, a.steps if it else 4 * a.steps)
        g = np.r_[gl, gn * NS]; cuts.append((x.copy(), ub, g))
        for e in np.nonzero(viol > -1e-2)[0]: hcuts.append((x.copy(), viol[e], np.r_[dv[e], np.zeros(len(nu))]))
        serious = feas and (best is None or ub < best['ub'] - 0.1 * max(best.get('pred', 0), 0))
        if feas and (best is None or ub < best['ub']): best = dict(ub=ub, lo=float(lo.sum()), x=x.copy(), g=g.copy(), hi=hi.tolist(), it=it)
        Delta = min(Delta * 1.5, 20.0) if serious else max(Delta * 0.6, 1e-3)
        if best is None: pr('no feasible start', viol.max()); break
        xn, theta = kelley(cuts, best['x'], Delta, 300.0, hcuts); best['pred'] = best['ub'] - theta
        hist.append(dict(it=it, ub=ub, best=best['ub'], pred=best['pred'], Delta=Delta, viol=float(viol.max()), rvi=nit, gnorm=float(np.abs(g).sum()), wall=round(time.time() - t0)))
        pr('it', it, 'UB %.3f (lo %.3f)' % (ub, lo.sum()), 'best %.3f' % best['ub'], 'pred %.3f' % best['pred'], 'D %.3f' % Delta, 'viol %.3f' % viol.max(), 'rvi', nit, '|g| %.2f drho %.1e' % (np.abs(g).sum(), gd), 'nu', np.round(nu, 1).tolist()[:6], '%ds' % (time.time() - t0))
        x = xn
        res = dict(mode=a.mode, N=a.N, kfrac=a.kf, grid=a.grid, P=P, UB=best['ub'], lo=best['lo'], per_retailer_hi=best['hi'], lam=best['x'][:nl].tolist(), nu=(best['x'][nl:] * NS).tolist(),
                   pred_decrease=best['pred'], hist=hist, info=H.info, args=vars(a), wall_s=round(time.time() - t0, 1), finished=False)
        json.dump(res, open(os.path.join(OUT, name + '.json'), 'w'), indent=1)
        if best['pred'] < 1e-5 * ub: pr('converged'); break
        if (time.time() - t0) / 60 > a.wall: pr('wall limit'); break
    if not a.eval:                                       # final tight evaluation at the best multipliers
        lam, nu = best['x'][:nl], best['x'][nl:] * NS
        hi, lo, nit = H.rvi(V, lam, nu, tol / 10, 8000); best.update(ub=float(hi.sum()), lo=float(lo.sum()), hi=hi.tolist())
    viol, _ = hoard(H, best['x'][:nl])
    res = dict(mode=a.mode, N=a.N, kfrac=a.kf, grid=a.grid, P=P, UB=best['ub'], lo=best['lo'], per_retailer_hi=best['hi'], lam=best['x'][:nl].tolist(), nu=(best['x'][nl:] * NS).tolist(),
               pred_decrease=best.get('pred'), noarb_max_viol=float(viol.max()), hist=hist, info=H.info, args=vars(a), wall_s=round(time.time() - t0, 1), finished=True)
    json.dump(res, open(os.path.join(OUT, name + '.json'), 'w'), indent=1)
    if a.saveV: np.savez_compressed(os.path.join(OUT, name + '_V.npz'), V=V.cpu().numpy().astype(np.float32), lam=best['x'][:nl], nu=best['x'][nl:] * NS)
    pr('done', best['ub'], best['lo'], 'viol', viol.max())


if __name__ == '__main__': main()
