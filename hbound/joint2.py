"""hbound/joint2.py -- upper bounds on the gain of hidden-observation policies of KimNet(2, hidden, kfrac) by JOINT DPs.

Generic belief MDP on (I1, I2, beta). Modes (information structure; each one contains the hidden information):
  full : beta = e_t observed before acting (must reproduce the exact full-obs gain of bounds2/dp2g: sanity case)
  d1   : e_{t-1} = (regime, z1, z2) observed (delay 1), exact DP of the delayed problem
  belief: r_{t-1} and the losses L observed; hub i's state at t-1 is revealed iff the order of retailer i reveals it
         (event B_i = {L_i <= q_i - K}); beta = (r_{t-1}, joint law of (z1, z2)_{t-1}) interpolated from above on the
         grid P x P (Lovejoy). Proof: HBOUND.md.
usage: python joint2.py MODE KFRAC [--grid g] [--NMAX 400] [--BMAX 500] [--SMAX 120] [--tol .05] [--it 400] [--warm f] [--dev cuda:1]
"""
import os, sys, json, time, argparse
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(k, '2')
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')
sys.path.insert(0, os.path.join(HERE, '..', 'env')); sys.path.insert(0, os.path.join(HERE, '..', 'bounds2'))
import numpy as np, torch
import core as C, model as M
torch.set_num_threads(2)
GRIDS = {'v': [0, 1], 'c': [0, .035, .12, .4, .73, .9, 1], 'm': [0, .015, .04, .1, .2, .4, .6, .73, .81, .9, 1],
         'f': [0, .011, .022, .035, .06, .095, .14, .2, .3, .4, .5, .6, .66, .73, .81, .855, .9, .95, 1]}


def exo():
    T = C.exo_matrix(2, 'persistent')                     # e = r*4 + z1 + 2 z2
    return T.reshape(3, 4, 3, 4)                           # [r, z, r', z']


def interp1(P, p):
    """weights over grid P (list) of a scalar p in [0,1]: dict idx -> weight."""
    j = int(np.clip(np.searchsorted(P, p, side='right') - 1, 0, len(P) - 2))
    w = (p - P[j]) / (P[j + 1] - P[j]); w = min(max(w, 0.0), 1.0)
    return {j: 1 - w, j + 1: w}


def decompose(P, b):
    """b = law over (z1, z2) as [b00, b10, b01, b11] (index z1 + 2 z2). Returns {(i,j): w} with
    sum_w P[i] x P[j] (product laws) = b EXACTLY, all w >= 0 (checked)."""
    b = np.maximum(np.asarray(b, float), 0); b = b / b.sum(); out = {}
    n = len(P); top = n - 1; vert = {0: (0, 0), 1: (top, 0), 2: (0, top), 3: (top, top)}
    def add(k, w): out[k] = out.get(k, 0.0) + w
    det = b[0] * b[3] - b[1] * b[2]
    if abs(det) > 1e-15:
        if det > 0: a, c, x, y = 0, 3, b[1], b[2]
        else: a, c, x, y = 1, 2, b[0], b[3]
        # peel mass from the larger of the two excess corners so that the rest is a product law
        cand = []
        for k, o in ((a, c), (c, a)):
            if b[o] > 0:
                m = b[k] - x * y / b[o]
                if m >= -1e-16: cand.append((m, k))
        m, k = min(cand); m = max(m, 0.0)
        if m > 0: add(vert[k], m)
        rest = b.copy(); rest[k] -= m
    else: rest = b.copy()
    s = rest.sum()
    if s > 1e-15:
        p1 = (rest[1] + rest[3]) / s; p2 = (rest[2] + rest[3]) / s
        for i, wi in interp1(P, p1).items():
            for j, wj in interp1(P, p2).items():
                if wi * wj > 0: add((i, j), s * wi * wj)
    # check
    chk = np.zeros(4)
    for (i, j), w in out.items():
        chk += w * np.array([(1 - P[i]) * (1 - P[j]), P[i] * (1 - P[j]), (1 - P[i]) * P[j], P[i] * P[j]])
    assert np.abs(chk - b).max() < 1e-10, (b, chk)
    assert min(out.values()) >= 0
    return out


def build_kappa(mode, P):
    """kappa[m1][m2] (nb, nb): table F_{m1,m2}^beta = sum_beta' kappa V[beta']; m: 0 = revealed up, 1 = revealed down,
    2 = not revealed. Rows of kappa sum to the probability of the revealed outcome."""
    Tm = exo(); n = len(P); nb = 3 * n * n; idx = lambda r, i, j: (r * n + i) * n + j
    top = n - 1; vi = {0: 0, 1: top}
    K = [[np.zeros((nb, nb)) for _ in range(3)] for _ in range(3)]
    for r in range(3):
        for i in range(n):
            for j in range(n):
                s = idx(r, i, j)
                b = np.array([(1 - P[i]) * (1 - P[j]), P[i] * (1 - P[j]), (1 - P[i]) * P[j], P[i] * P[j]])
                if mode == 'full':
                    z = b.argmax(); z1, z2 = z & 1, z >> 1
                    row = np.zeros(nb)
                    for r2 in range(3):
                        for z_ in range(4): row[idx(r2, vi[z_ & 1], vi[z_ >> 1])] += Tm[r, z, r2, z_]
                    K[z1][z2][s] = row; K[z1][2][s] = row; K[2][z2][s] = row; K[2][2][s] = row
                    continue
                W = np.einsum('z,zab->ab', b, Tm[r])           # [r', z']
                for r2 in range(3):
                    w = W[r2]
                    for z_ in range(4):
                        z1, z2 = z_ & 1, z_ >> 1
                        K[z1][z2][s, idx(r2, vi[z1], vi[z2])] += w[z_]
                        if mode == 'd1':
                            t = idx(r2, vi[z1], vi[z2])
                            K[z1][2][s, t] += w[z_]; K[2][z2][s, t] += w[z_]; K[2][2][s, t] += w[z_]
                    if mode == 'belief':
                        for z1 in (0, 1):
                            m = w[z1] + w[z1 + 2]
                            if m > 0:
                                for k, ww in interp1(P, w[z1 + 2] / m).items(): K[z1][2][s, idx(r2, vi[z1], k)] += m * ww
                        for z2 in (0, 1):
                            m = w[2 * z2] + w[2 * z2 + 1]
                            if m > 0:
                                for k, ww in interp1(P, w[2 * z2 + 1] / m).items(): K[2][z2][s, idx(r2, k, vi[z2])] += m * ww
                        m = w.sum()
                        if m <= 0: continue
                        for (a, c), ww in decompose(P, w / m).items(): K[2][2][s, idx(r2, a, c)] += m * ww
    return K


class Joint2:
    def __init__(self, mode, kf, P, NMAX, BMAX, SMAX, dev, ch=1):
        self.mode, self.P, self.dev, self.kf = mode, P, dev, kf
        self.n = len(P); self.nb = 3 * self.n ** 2
        pD = M.pmf_scaled(1.0, C.DEM); pL = M.pmf_scaled(1.0, C.LOSS)
        self.K = int(C.net(2).caps(kf)[0]); Lm = len(pL) - 1; self.Lm = Lm
        self.LS = Lm + self.K                                    # q >= LS: L <= q - K surely
        Y = NMAX + 1; A = max(BMAX, NMAX + self.LS + 1) + 1; self.Y, self.A = Y, A
        t = lambda x, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=dev)
        d = np.arange(len(pD)); a = np.arange(A)
        G = (pD[None] * (C.PRICE * np.minimum(d[None], a[:, None]) - C.PEN * np.maximum(d[None] - a[:, None], 0))).sum(1)
        self.G2 = t(G[:, None] + G[None])
        Pa = np.zeros((A, Y))
        for dd, p in enumerate(pD): np.add.at(Pa, (a, np.minimum(np.maximum(a - dd, 0), NMAX)), p)
        self.Pa = t(Pa)
        Pl = np.zeros((A, A))
        for l, p in enumerate(pL): np.add.at(Pl, (a, np.maximum(a - l, 0)), p)
        self.Pl = t(Pl)
        n1 = self.LS; W = self.LS                                 # small q = 0..LS-1, u = q - L in 0..LS-1
        ku = np.zeros((n1, W)); k0 = np.zeros((n1, W)); pb = np.zeros(n1)
        for q in range(n1):
            for l, p in enumerate(pL):
                if l <= q - self.K: ku[q, q - l] += p; pb[q] += p
                else: k0[q, max(q - l, 0)] += p
        self.ku, self.k0, self.pb = t(ku), t(k0), t(pb); self.n1 = n1; self.W = W
        self.qs = torch.arange(n1, device=dev, dtype=torch.float64) * C.COST
        self.bv = torch.arange(A, device=dev, dtype=torch.float64) * C.COST
        self.yv = torch.arange(Y, device=dev)
        kap = build_kappa(mode, P)
        self.kap = []
        for s in range(self.nb):
            row = []
            for m1 in range(3):
                for m2 in range(3):
                    nz = np.nonzero(kap[m1][m2][s])[0]
                    row.append((t(nz, torch.int64), t(kap[m1][m2][s][nz])))
            self.kap.append(row)
        self.kaprow = np.stack([[kap[a][c].sum(1) for c in range(3)] for a in range(3)])
        SM = min(SMAX, NMAX); self.ks = np.arange(-SM, SM + 1)
        I1, I2 = np.meshgrid(np.arange(Y), np.arange(Y), indexing='ij')
        kk = self.ks[:, None, None]
        kcut = np.where(kk > 0, np.minimum(kk, I1[None]), np.maximum(kk, -I2[None]))
        y1 = np.minimum(I1[None] - kcut, NMAX); y2 = np.minimum(I2[None] + kcut, NMAX)
        self.flat = t(y1 * Y + y2, torch.int32)
        self.cost_k = t(-2.0 * np.abs(kcut) - (I1 + I2)[None] * C.HOLD, torch.float32)

    def F(self, s, VW):
        out = []
        for m in range(9):
            ix, w = self.kap[s][m]
            if len(ix) == 0: out.append(None)
            else: out.append(torch.einsum('b,bxy->xy', w, VW[ix]))
        return [out[0:3], out[3:6], out[6:9]]

    def action(self, s, VW):
        """max over (q1, q2) of the expected continuation, as a (Y, Y) table over post-shipment stocks."""
        Y, A, K, LS, n1, W = self.Y, self.A, self.K, self.LS, self.n1, self.W; COST = C.COST
        F = self.F(s, VW); Z = torch.zeros((A, A), dtype=torch.float64, device=self.dev)
        F = [[Z if x is None else x for x in r] for r in F]
        yf = self.yv.double() * COST
        Pl = self.Pl; bv = self.bv; yi = self.yv
        # big x big
        Auu = Pl @ F[0][0] @ Pl.T - bv[:, None]
        Bdu = (F[1][0] @ Pl.T)[K:K + Y] - bv[None]               # (y1, b2)
        Cud = (Pl @ F[0][1])[:, K:K + Y]                          # (b1, y2)
        X = Auu[None] + Cud.T[:, :, None]                         # (y2, b1, b2)
        X = torch.cummax(X.flip(1), 1).values.flip(1)[:, LS:LS + Y]   # (y2, y1, b2)
        X = X + Bdu[None]
        X = torch.cummax(X.flip(2), 2).values.flip(2)
        best = torch.gather(X, 2, (yi + LS)[:, None, None].expand(Y, Y, 1))[..., 0].T
        best = best + F[1][1][K:K + Y, K:K + Y] + yf[:, None] + yf[None]
        del X
        # side-1 small: R_{m2}[q1, y1, a2]
        def small1(G):                                            # G[m1] (A, A): first axis is side 1
            win0 = G[0].unfold(0, W, 1)[:Y]                       # (Y, A, W)
            win2 = G[2].unfold(0, W, 1)[:Y]
            R = torch.einsum('yaw,qw->qya', win0, self.ku) + torch.einsum('yaw,qw->qya', win2, self.k0)
            return R + self.pb[:, None, None] * G[1][K:K + Y][None]
        R = [small1([F[0][m], F[1][m], F[2][m]]) for m in range(3)]   # (n1, Y, A)
        v = torch.cummax((R[0] @ Pl.T - bv[None, None]).flip(-1), -1).values.flip(-1)[..., LS:LS + Y] + R[1][..., K:K + Y]
        v = (v - self.qs[:, None, None]).amax(0) + yf[None]
        best = torch.maximum(best, v)
        # side-2 small, side-1 big
        Rt = [small1([F[m][0].T, F[m][1].T, F[m][2].T]) for m in range(3)]
        v = torch.cummax((Rt[0] @ Pl.T - bv[None, None]).flip(-1), -1).values.flip(-1)[..., LS:LS + Y] + Rt[1][..., K:K + Y]
        v = (v - self.qs[:, None, None]).amax(0) + yf[None]
        best = torch.maximum(best, v.T); del Rt, v
        # small x small
        CH = 8
        for q0 in range(0, n1, CH):
            r = [x[q0:q0 + CH] for x in R]
            o = r[0].unfold(2, W, 1)[:, :, :Y] @ self.ku.T + r[2].unfold(2, W, 1)[:, :, :Y] @ self.k0.T   # (c, Y, Y, n2)
            o = o + r[1][:, :, K:K + Y, None] * self.pb - self.qs - self.qs[q0:q0 + CH][:, None, None, None]
            best = torch.maximum(best, o.amax(3).amax(0)); del o
        return best

    def bellman(self, V):
        VW = torch.empty((self.nb, self.A, self.A), dtype=torch.float64, device=self.dev)
        for b in range(self.nb): VW[b] = self.Pa @ V[b] @ self.Pa.T + self.G2
        TV = torch.empty_like(V); n = self.n
        for r in range(3):
            for i in range(n):
                for j in range(i, n):
                    s = (r * n + i) * n + j
                    Mx = self.action(s, VW)
                    v = None
                    for c in range(0, len(self.ks), 64):
                        q = Mx.reshape(-1)[self.flat[c:c + 64].long()] + self.cost_k[c:c + 64].double()
                        q = q.amax(0); v = q if v is None else torch.maximum(v, q)
                    TV[s] = v
                    if i != j: TV[(r * n + j) * n + i] = v.T
        return TV


def prolong(V_old, P_old, P, Y):
    """initial V on the new belief grid / stock grid from an old solution (bilinear in beliefs, constant-edge in stock)."""
    n0, n = len(P_old), len(P); V_old = np.asarray(V_old, np.float64)
    W1 = np.zeros((n, n0))
    for i, p in enumerate(P):
        for k, w in interp1(P_old, p).items(): W1[i, k] += w
    V0 = V_old.reshape(3, n0, n0, *V_old.shape[1:])
    V = np.einsum('ia,jb,rabxy->rijxy', W1, W1, V0).reshape(3 * n * n, *V_old.shape[1:])
    m = V.shape[1]
    if m >= Y: return V[:, :Y, :Y]
    out = np.empty((V.shape[0], Y, Y)); ix = np.minimum(np.arange(Y), m - 1)
    return V[:, ix][:, :, ix]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('kf', type=float)
    ap.add_argument('--grid', default='v'); ap.add_argument('--NMAX', type=int, default=400); ap.add_argument('--BMAX', type=int, default=500)
    ap.add_argument('--SMAX', type=int, default=120); ap.add_argument('--tol', type=float, default=0.02); ap.add_argument('--it', type=int, default=1000)
    ap.add_argument('--warm', default=''); ap.add_argument('--ext', default=''); ap.add_argument('--wgrid', default='v'); ap.add_argument('--dev', default='cuda:1'); ap.add_argument('--tag', default='')
    a = ap.parse_args()
    dev = torch.device(a.dev); P = GRIDS[a.grid] if a.mode == 'belief' else GRIDS['v']
    name = f'joint2_{a.mode}_{a.grid}_k{a.kf}_N{a.NMAX}_B{a.BMAX}_S{a.SMAX}{a.tag}'
    log = open(os.path.join(OUT, name + '.log'), 'w'); t0 = time.time()
    J = Joint2(a.mode, a.kf, P, a.NMAX, a.BMAX, a.SMAX, dev)
    print(vars(a), dict(nb=J.nb, A=J.A, LS=J.LS, K=J.K), 'kappa row sums (sum over revealed outcomes):',
          float(np.abs(J.kaprow[0, 0] + J.kaprow[0, 1] + J.kaprow[1, 0] + J.kaprow[1, 1] - 1).max()), float(np.abs(J.kaprow[2, 2] - 1).max()), file=log, flush=True)
    if a.warm:
        V0 = np.load(a.warm); m0 = V0.shape[1]; Vn = prolong(V0, GRIDS[a.wgrid], P, J.Y)
        if a.ext and m0 < J.Y:                               # beyond the old stock grid: add the increments of a larger-grid d1 solution
            D = prolong(np.load(a.ext), GRIDS['v'], P, J.Y); ix = np.minimum(np.arange(J.Y), m0 - 1); Vn = Vn + D - D[:, ix][:, :, ix]
        V = torch.as_tensor(Vn, device=dev)
    else: V = torch.zeros((J.nb, J.Y, J.Y), dtype=torch.float64, device=dev)
    hist = []; best_hi = np.inf
    for it in range(a.it):
        TV = J.bellman(V); d = TV - V; lo, hi = float(d.min()), float(d.max())
        V = TV - TV[0, 0, 0].clone(); best_hi = min(best_hi, hi)
        if it % 5 == 0 or hi - lo < a.tol:
            hist.append((it, lo, hi, round(time.time() - t0, 1)))
            print('it', it, 'gain in [%.4f, %.4f]' % (lo, hi), '%.0fs' % (time.time() - t0), file=log, flush=True)
        if it % 25 == 0: np.save(os.path.join(OUT, name + '_V.npy'), V.cpu().numpy().astype(np.float32))
        if hi - lo < a.tol: break
    np.save(os.path.join(OUT, name + '_V.npy'), V.cpu().numpy().astype(np.float32))
    res = dict(mode=a.mode, kfrac=a.kf, P=P, grid=dict(NMAX=a.NMAX, BMAX=a.BMAX, SMAX=a.SMAX), gain_lo=lo, gain_hi=hi, best_hi=best_hi,
               iters=it + 1, hist=hist, secs=round(time.time() - t0, 1), converged=bool(hi - lo < a.tol), finished=True, args=vars(a))
    json.dump(res, open(os.path.join(OUT, name + '.json'), 'w'), indent=1); print('done', json.dumps({k: res[k] for k in ('gain_lo', 'gain_hi')}), file=log, flush=True)


if __name__ == '__main__': main()
