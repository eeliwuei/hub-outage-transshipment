"""bounds2/dp_coarse.py -- average-reward DP for KimNet(N, full, kfrac 0), N in {2, 3}, on a COARSE stock lattice
I_i in {0, DL, 2 DL, ..., cap_i}. Second validation point (task item 4) + calibration of the lattice error at N = 2
(where the exact optimum is known, dp2g.py).

Model of the lattice MDP: orders, shipments and beginning stocks are multiples of DL; demand and supply loss are the
exact integer laws; the next stock (integer) is rounded to the two neighbouring lattice points with probabilities that
keep its mean (so next-stage values are linear interpolations of V). Stock above cap_i goes to cap_i. The lattice MDP
is an APPROXIMATION of the true MDP (not a bound): random rounding adds noise (lowers the value where V is concave in
I_i) and the restriction of orders and shipments to multiples of DL lowers it as well; the N = 2 runs measure the error.
Bellman step for each exo state e (z_i = own hub down, kfrac 0: a down retailer orders 0):
  M_e(y) = max_q E[ sum_i G_i(a_i) - 10 q_i + EV_e(next) ],  a_i = y_i + (q_i - L_i)^+  (up)   a_i = y_i  (down)
  TV_e(I) = -sum_i I_i + max_delta [ M_e(I + delta) - ship cost(delta) ],  sum delta = 0, delta_i >= -I_i
One-donor-two-receivers or two-donors-one-receiver at N = 3 (direct shipments are optimal: CT satisfies the triangle
inequality up to the constant 2, checked below).
usage: python dp_coarse.py N DL [--cap 400] [--smax 100] [--tol 0.05] [--warm file.npy] [--dev cuda:0] [--maxit 4000]
"""
import os, sys, json, time, argparse
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(k, '2')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'env'))
import numpy as np, torch
import model as M, core as C
torch.set_num_threads(2)
OUT = os.path.join(HERE, 'out')


def rmat(vals, w, n, DL):
    """interpolation rows: value vals (>=0 integer, shape (R,K)) with weights w (R,K) -> (R,n) lattice weights."""
    R, K = vals.shape
    v = np.minimum(vals / DL, n - 1)
    lo = np.floor(v + 1e-12).astype(int); lo = np.minimum(lo, n - 1)
    fr = v - lo
    hi = np.minimum(lo + 1, n - 1)
    out = np.zeros((R, n))
    rr = np.repeat(np.arange(R)[:, None], K, 1)
    np.add.at(out, (rr, lo), w * (1 - fr)); np.add.at(out, (rr, hi), w * fr)
    return out


class Axis:
    """Retailer i on the lattice: operators small / large / down, revenue vectors."""
    def __init__(self, N, i, DL, cap):
        nt = C.net(N); s = float(nt.size[i])
        self.n = int(np.ceil(cap * s / DL)) + 1                              # lattice points 0..(n-1)*DL
        pD = M.pmf_scaled(s, C.DEM); pL = M.pmf_scaled(s, C.LOSS)
        d = np.arange(len(pD)); l = np.arange(len(pL)); LS = len(pL) - 1
        self.mL = int(np.ceil(LS / DL)); Y = self.n; yv = np.arange(Y) * DL
        top = (Y - 1) * DL
        Amax = int(top + (self.mL + 1) * DL + 10)
        a = np.arange(Amax + 1)
        G = (pD[None] * (C.PRICE * np.minimum(d[None], a[:, None]) - C.PEN * np.maximum(d[None] - a[:, None], 0))).sum(1)

        def nxt_rows(a_int, w):                          # distribution of (a - D)^+, rows over points
            R = len(a_int)
            v = np.maximum(a_int[:, None] - d[None], 0)          # (R, D)
            return rmat(v.reshape(R, -1), (w[:, None] * pD[None]).reshape(R, -1) if False else np.tile(pD, (R, 1)), Y, DL)
        # down: a = y
        ms, rs = [], []
        dn_mat = nxt_rows(yv, None); dn_rev = G[yv]
        # small orders q = m DL < LS
        self.small = []
        for m in range(self.mL):
            q = m * DL
            u = np.maximum(q - l, 0)                              # delivery for loss l
            A = np.zeros((Y, Y)); R = np.zeros(Y)
            for ll, p in enumerate(pL):
                aa = yv + u[ll]
                # (aa - D)^+ distribution weighted p
                vv = np.maximum(aa[:, None] - d[None], 0)
                A += p * rmat(vv, np.tile(pD, (Y, 1)), Y, DL)
                R += p * G[aa]
            self.small.append((A, R - C.COST * q))
        # large: b lattice, a = b - L, next = (b - L - D)^+
        bA = np.zeros((Y, Y)); bR = np.full(Y, -np.inf)
        self.nq_small = len(self.small)
        for j in range(Y):
            b = j * DL
            if b < LS: continue
            aa = b - l                                           # (Lm,)
            vv = np.maximum(aa[:, None] - d[None], 0)            # (Lm, D)
            w = pL[:, None] * pD[None]
            bA[j] = rmat(vv.reshape(1, -1), w.reshape(1, -1), Y, DL)[0]
            bR[j] = (pL * G[aa]).sum()
        self.big_A, self.big_R = bA, bR - C.COST * np.arange(Y) * DL
        self.dn_A, self.dn_R = dn_mat, dn_rev
        self.Y = Y; self.DL = DL; self.LSup = LS
        # combined stack for an up retailer: option m=0..mL-1 small (m*DL) and large block (last)
        self.C_up = np.concatenate([s_[0] for s_ in self.small] + [bA], 0)   # ((mL+1)*Y, Y)
        self.R_up = np.concatenate([s_[1] for s_ in self.small] + [self.big_R], 0)
        self.nopt = self.mL + 1


class Lattice:
    def __init__(self, N, DL, cap, smax, dev):
        self.N, self.DL, self.dev = N, DL, dev
        self.ax = [Axis(N, i, DL, cap) for i in range(N)]
        self.ex = M.Exo(N); assert self.ex.kind == 'full'
        self.nE = self.ex.nE; self.z = self.ex.zown                          # (N, nE)
        self.T = torch.as_tensor(self.ex.T, dtype=torch.float64, device=dev)
        nt = C.net(N); CT = nt.CT.copy()
        S = int(smax // DL)
        # triangle inequality check (direct shipping optimal)
        for i in range(N):
            for j in range(N):
                for k in range(N):
                    if len({i, j, k}) == 3: assert CT[i, k] <= CT[i, j] + CT[j, k] + 1e-9
        self.shifts = []
        rng = range(-S, S + 1)
        if N == 2:
            for a in rng: self.shifts.append((a, -a))
        else:
            for a in rng:
                for b in rng:
                    c = -a - b
                    if abs(c) <= S: self.shifts.append((a, b, c))
        self.cost = []
        for sh in self.shifts:
            sh = np.array(sh)
            don = np.nonzero(sh < 0)[0]; rec = np.nonzero(sh > 0)[0]
            c = 0.0
            if len(don) and len(rec):
                if len(don) == 1:
                    for j in rec: c += sh[j] * DL * CT[don[0], j]
                elif len(rec) == 1:
                    for i in don: c += -sh[i] * DL * CT[i, rec[0]]
                else: raise RuntimeError('N>3 not supported')
            self.cost.append(c)

    def solve_M(self, EV, e):
        """M_e(y) tensor over lattice (Y1,..,YN): max over orders of expected reward + EV_e(next)."""
        dev = self.dev; N = self.N
        mats, revs, nopt = [], [], []
        for i, ax in enumerate(self.ax):
            if self.z[i, e]:
                mats.append(torch.as_tensor(ax.dn_A, device=dev)); revs.append(torch.as_tensor(ax.dn_R, device=dev)); nopt.append(1)
            else:
                mats.append(torch.as_tensor(ax.C_up, device=dev)); revs.append(torch.as_tensor(ax.R_up, device=dev)); nopt.append(ax.nopt)
        Ys = [ax.Y for ax in self.ax]

        def collapse(F, i, n):                                             # axis i: (n*Y_i) -> Y_i, max over options
            Y = Ys[i]; mL = self.ax[i].mL
            if n == 1: return F
            F = F.movedim(i, -1); F = F.reshape(F.shape[:-1] + (n, Y))
            cm = torch.flip(torch.cummax(torch.flip(F[..., -1, :], [-1]), -1).values, [-1])   # suffix max over b >= index
            ext = torch.full_like(cm, -float('inf'))
            if Y - mL > 0: ext[..., :Y - mL] = cm[..., mL:]
            yv = torch.arange(Y, device=dev, dtype=torch.float64) * self.DL
            return torch.maximum(F[..., :-1, :].amax(-2), ext + C.COST * yv).movedim(-1, i)

        # retailer 0 option block by option block (memory); the other axes in full
        Y0 = Ys[0]; parts = []
        for m in range(nopt[0]):
            F = torch.movedim(torch.tensordot(mats[0][m * Y0:(m + 1) * Y0], EV, dims=([1], [0])), 0, 0)
            for i in range(1, N):
                F = torch.movedim(torch.tensordot(mats[i], F, dims=([1], [i])), 0, i)
            F = F + revs[0][m * Y0:(m + 1) * Y0].view([-1] + [1] * (N - 1))
            for i in range(1, N):
                shp = [1] * N; shp[i] = F.shape[i]; F = F + revs[i].view(shp)
            for i in range(1, N): F = collapse(F, i, nopt[i])
            parts.append(F)
        F = collapse(torch.cat(parts, 0), 0, nopt[0])
        return F

    def bellman(self, V):
        EVs = torch.einsum('ef,f...->e...', self.T, V)
        TV = torch.empty_like(V)
        Ys = [ax.Y for ax in self.ax]
        hold = 0.0
        hold_vec = None
        for e in range(self.nE):
            Mm = self.solve_M(EVs[e], e)
            best = torch.full_like(Mm, -float('inf'))
            for sh, cst in zip(self.shifts, self.cost):
                src, dst = [], []
                ok = True
                for i in range(self.N):
                    d = sh[i]
                    if abs(d) >= Ys[i]: ok = False; break
                    src.append(slice(max(0, -d), Ys[i] - max(0, d)))       # I indices such that I+d in range
                    dst.append(slice(max(0, -d) + d, Ys[i] - max(0, d) + d))   # y = I + d
                if not ok: continue
                cand = Mm[tuple(dst)] - cst
                best[tuple(src)] = torch.maximum(best[tuple(src)], cand)
            tot = torch.zeros((1,), device=self.dev, dtype=torch.float64)
            Isum = 0
            for i in range(self.N):
                shp = [1] * self.N; shp[i] = Ys[i]
                Isum = Isum + (torch.arange(Ys[i], device=self.dev, dtype=torch.float64) * self.DL).view(shp)
            TV[e] = best - C.HOLD * Isum
        return TV

    def run(self, V0, tol, maxit, log, logf):
        V = V0.to(self.dev); t0 = time.time(); hist = []
        for it in range(maxit):
            TV = self.bellman(V)
            d = TV - V; lo, hi = float(d.min()), float(d.max())
            V = TV - TV.reshape(self.nE, -1)[0, 0]
            if it % 5 == 0 or hi - lo < tol:
                print('it', it, 'gain in [%.4f, %.4f]' % (lo, hi), '%.0fs' % (time.time() - t0), file=logf, flush=True)
                hist.append((it, lo, hi, time.time() - t0))
            if hi - lo < tol: break
        return V, lo, hi, it + 1, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('N', type=int); ap.add_argument('DL', type=int)
    ap.add_argument('--cap', type=float, default=400); ap.add_argument('--smax', type=float, default=100)
    ap.add_argument('--tol', type=float, default=0.05); ap.add_argument('--maxit', type=int, default=4000)
    ap.add_argument('--warm', default=''); ap.add_argument('--tag', default=''); ap.add_argument('--dev', default='cuda:0')
    a = ap.parse_args()
    dev = torch.device(a.dev)
    name = f'dpc_N{a.N}_k0.0_DL{a.DL}_cap{int(a.cap)}_s{int(a.smax)}{a.tag}'
    logf = open(os.path.join(OUT, name + '.log'), 'w')
    t0 = time.time()
    lat = Lattice(a.N, a.DL, a.cap, a.smax, dev)
    Ys = [ax.Y for ax in lat.ax]
    print('lattice', Ys, 'states', int(np.prod(Ys)), 'nE', lat.nE, 'shifts', len(lat.shifts), 'mL', [ax.mL for ax in lat.ax], file=logf, flush=True)
    V0 = torch.zeros((lat.nE,) + tuple(Ys), dtype=torch.float64)
    if a.warm:
        W = np.load(a.warm, allow_pickle=True)
        oDL = int(os.path.basename(a.warm).split('_DL')[1].split('_')[0])
        # resample the warm V (its lattice oDL) onto this lattice by multilinear interpolation
        Vt = torch.zeros((lat.nE,) + tuple(Ys), dtype=torch.float64)
        for e in range(lat.nE):
            X = torch.as_tensor(W[e])
            grids = []
            for i, Yi in enumerate(Ys):
                pos = np.minimum(np.arange(Yi) * a.DL / oDL, X.shape[i] - 1)
                lo = np.floor(pos + 1e-9).astype(int); lo = np.minimum(lo, X.shape[i] - 1); hi = np.minimum(lo + 1, X.shape[i] - 1); fr = pos - lo
                grids.append((lo, hi, fr))
            for i, (lo, hi, fr) in enumerate(grids):
                X = X.index_select(i, torch.as_tensor(lo)) * torch.as_tensor(1 - fr).view([-1 if j == i else 1 for j in range(a.N)]) + \
                    X.index_select(i, torch.as_tensor(hi)) * torch.as_tensor(fr).view([-1 if j == i else 1 for j in range(a.N)])
            Vt[e] = X
        V0 = Vt
    V, lo, hi, it, secs = lat.run(V0, a.tol, a.maxit, None, logf)
    np.save(os.path.join(OUT, name + '_V.npy'), V.cpu().numpy().astype(np.float32))
    res = dict(N=a.N, DL=a.DL, cap=a.cap, smax=a.smax, tol=a.tol, lattice=Ys, gain_mid=0.5 * (lo + hi), lo=lo, hi=hi, iters=it, secs=secs,
               wall_s=time.time() - t0, warm=a.warm, finished=bool(hi - lo < a.tol), states=int(np.prod(Ys)))
    json.dump(res, open(os.path.join(OUT, name + '.json'), 'w'), indent=1)
    print('done', json.dumps(res), file=logf, flush=True); print(json.dumps(res))


if __name__ == '__main__':
    main()
