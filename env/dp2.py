"""Exact average-reward DP for KimNet(N=2, obs='full', loss='persistent'), plus hidden-case bounds.

State (I1, I2, e): integer stock 0..NMAX (next stock truncated at NMAX), e = r*4 + u (u bit g = hub g down),
12 exogenous states with the exact transition core.exo_matrix(2). One-period laws are Kim's exact mixture
pmfs (s = 1 at N=2). Outage cap K = floor(kfrac*35).
Action grid (per retailer): hub up: q in {0,5,10,15,20,25} U {30,31,...,QMAX} (every integer from LSUP = 30,
the top of the supply-loss support, so above it the delivery is q - L exactly);
hub down: kfrac=0: q = 0 (anything else delivers nothing and costs 10/unit);
          kfrac=0.5: q in {0,5,...,45, K+LSUP} (q >= K+LSUP always delivers K, so larger q is dominated).
Transshipment: k units 1->2 (k>0) or 2->1 (k<0), |k| <= SMAX, every integer, cut to on-hand.

Bellman operator, with a = available stock before demand, F_e(a1,a2) = G(a1) + G(a2) + sum Pa[a1,i] EV_e[i,j] Pa[a2,j],
EV_e = sum_e' P(e,e') V_e', G(a) = E[26 min(D,a) - 26 (D-a)^+]:
  TV_e(I) = max_k [ -h(I1+I2) - 2|x_k| + M_e(y_k) ],   M_e(y) = max_{q1,q2} E[F_e(y1+u1(q1), y2+u2(q2))] - 10(q1+q2).
For q >= LSUP the delivery is b - L with b = y + q, so the expectation is the 2D correlation Fc = Pl F Pl^T at
b = y + q, and max over q in [LSUP, QMAX] is a sliding-window max (exact). Small q use explicit kernels.
Relative value iteration from the separable (no-transshipment) value; the gain is bracketed by
min / max of (TV - V) at every step.

usage: python dp2.py single            # no-transshipment optimum = 2 x single-retailer DP on (I, r, z)
       python dp2.py joint KFRAC       # joint DP + env simulation -> out/dp2_k{KFRAC}.json
       python dp2.py hidden KFRAC      # hidden-case bounds -> out/dp2_hidden_k{KFRAC}.json
"""
import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
# env_kim2024.py (reimplementation of the Kim, Kim & Lee 2024 environment) is not part of this repository; see README.md
sys.path.insert(0, os.environ.get('KIM2024_REPRO', os.path.abspath(os.path.join(HERE, '..', 'third_party', 'repro_kim2024'))))
import core as C
from env_kim2024 import pmf_mixture

OUT = os.environ.get('DP_OUT', os.path.join(HERE, 'out'))
NMAX = int(os.environ.get('DP_NMAX', 400))
QMAX = int(os.environ.get('DP_QMAX', 300))
SMAX = int(os.environ.get('DP_SMAX', 60))
TOL = float(os.environ.get('DP_TOL', 0.02))
NSIM = int(os.environ.get('DP_NSIM', 4000))
pD = pmf_mixture(C.DEM['lo'], C.DEM['hi'], C.DEM['slo'], C.DEM['shi'])
pL = pmf_mixture(C.LOSS['lo'], C.LOSS['hi'], C.LOSS['slo'], C.LOSS['shi'])
pL = pL[: np.nonzero(pL > 1e-15)[0].max() + 1]; pL = pL / pL.sum()
LSUP = len(pL) - 1
SMALL_UP = np.array([0, 5, 10, 15, 20, 25])
TAG = f'N{NMAX}_Q{QMAX}_S{SMAX}'


def cap_of(kfrac):
    return int(np.floor(kfrac * C.MU_BASE + 1e-9))


def small_set(z, kfrac):
    if z == 0: return SMALL_UP
    if kfrac == 0: return np.array([0])
    K = cap_of(kfrac)
    return np.unique(np.r_[np.arange(0, K + LSUP, 5), K + LSUP])


def has_large(z):
    return z == 0


def full_qset(z, kfrac):
    s = small_set(z, kfrac)
    return np.r_[s, np.arange(LSUP, QMAX + 1)] if has_large(z) else s


def incr_pmf(q, z, kfrac):
    """pmf of the delivered quantity u for order q under hub status z (length q+1)."""
    u = np.maximum(q - np.arange(len(pL)), 0)
    if z: u = np.minimum(u, cap_of(kfrac))
    p = np.zeros(int(q) + 1); np.add.at(p, u, pL)
    return p


def base_arrays(Y, nmax=NMAX):
    A = Y + QMAX
    k = np.arange(len(pD)); a = np.arange(A)
    G = (pD[None, :] * (C.PRICE * np.minimum(k[None], a[:, None]) - C.PEN * np.maximum(k[None] - a[:, None], 0))).sum(1)
    Pa = np.zeros((A, nmax + 1))
    for aa in a:
        np.add.at(Pa[aa], np.minimum(np.maximum(aa - k, 0), nmax), pD)
    Pl = np.zeros((A, A))
    for l, p in enumerate(pL):
        idx = np.arange(l, A); Pl[idx, idx - l] = p
    return A, G, Pa, Pl


def kernel_matrix(qs, z, kfrac, Y, A):
    """Pi[(s,y), a] = P(available = a | stock y, order qs[s])."""
    Pi = np.zeros((len(qs) * Y, A)); y = np.arange(Y)
    for s, q in enumerate(qs):
        p = incr_pmf(q, z, kfrac)
        for u in np.nonzero(p)[0]:
            Pi[s * Y + y, y + u] = p[u]
    return Pi


def winmax(X, lo, hi, n, axis=-1):
    """R[..., y] = max(X[..., y+lo : y+hi+1]) for y < n (van Herk / Gil-Werman, O(1) per entry)."""
    X = np.moveaxis(X, axis, -1)
    w = hi - lo + 1
    S = X[..., lo:lo + n - 1 + w]
    m = S.shape[-1]; nb = -(-m // w)
    pad = np.full(S.shape[:-1] + (nb * w - m,), -np.inf)
    P = np.concatenate([S, pad], -1).reshape(S.shape[:-1] + (nb, w))
    g = np.maximum.accumulate(P, -1).reshape(S.shape[:-1] + (nb * w,))
    h = np.flip(np.maximum.accumulate(np.flip(P, -1), -1), -1).reshape(S.shape[:-1] + (nb * w,))
    R = np.maximum(h[..., :n], g[..., w - 1:w - 1 + n])
    return np.moveaxis(R, -1, axis)


def winargmax(X, lo, hi, n, axis=-1):
    """Same as winmax but also returns the offset d in [lo, hi] of the maximiser (brute force)."""
    X = np.moveaxis(X, axis, -1)
    best = X[..., lo:lo + n].copy(); arg = np.full(best.shape, lo, np.int32)
    for d in range(lo + 1, hi + 1):
        v = X[..., d:d + n]; m = v > best
        best = np.where(m, v, best); arg = np.where(m, d, arg)
    return np.moveaxis(best, -1, axis), np.moveaxis(arg, -1, axis)


# ----------------------------------------------------------------------------- single retailer (no transshipment)
def solve_single(kfrac, tol=1e-6, maxit=20000):
    """One retailer on (I, r, z) (6 exogenous states; the marginal (r, z_i) chain is Markov). Same action grid."""
    Tm = C.exo_matrix(1, 'persistent')
    Y = NMAX + 1
    A, G, Pa, _ = base_arrays(Y)
    qs = [full_qset(z, kfrac) for z in (0, 1)]
    g, K = [], []
    for z in (0, 1):
        gz = np.zeros((Y, len(qs[z]))); Kz = np.zeros((Y, len(qs[z]), NMAX + 1))
        for j, q in enumerate(qs[z]):
            p = incr_pmf(q, z, kfrac); us = np.nonzero(p)[0]
            for u in us:
                gz[:, j] += p[u] * G[np.arange(Y) + u]; Kz[:, j] += p[u] * Pa[np.arange(Y) + u]
            gz[:, j] -= C.COST * q
        g.append(gz); K.append(Kz)
    I = np.arange(NMAX + 1)
    V = np.zeros((6, NMAX + 1)); t0 = time.time()
    for it in range(maxit):
        EV = Tm @ V
        Q = [g[e % 2] + K[e % 2] @ EV[e] - C.HOLD * I[:, None] for e in range(6)]
        TV = np.stack([q.max(1) for q in Q])
        d = TV - V; lo, hi = d.min(), d.max(); V = TV - TV[0, 0]
        if hi - lo < tol: break
    pol = np.stack([qs[e % 2][Q[e].argmax(1)] for e in range(6)])
    return dict(gain=0.5 * (lo + hi), lo=lo, hi=hi, iters=it + 1, secs=time.time() - t0, q=pol, V=V)


class SinglePolicy:
    """Two copies of the single-retailer table: q_i = tab[r*2 + z_i, I_i]; no transshipment."""

    def __init__(self, q):
        self.q = q; self.over = 0; self.n = 0

    def __call__(self, s):
        I = s.I.astype(int); self.over += int((I > NMAX).any(1).sum()); self.n += I.shape[0]
        I = np.minimum(I, NMAX)
        e = s.reg[:, None] * 2 + s.down_i.astype(int)
        return self.q[e, I]


# ----------------------------------------------------------------------------- joint DP
class Joint:
    def __init__(self, kfrac):
        self.kfrac = kfrac
        self.Y = NMAX + SMAX + 1
        self.A, self.G, self.Pa, self.Pl = base_arrays(self.Y)
        self.Tm = C.exo_matrix(2, 'persistent')
        self.S = [small_set(z, kfrac) for z in (0, 1)]
        self.Pi = [kernel_matrix(self.S[z], z, kfrac, self.Y, self.A) for z in (0, 1)]
        I = np.arange(NMAX + 1)
        I1, I2 = np.meshgrid(I, I, indexing='ij')
        self.ks = np.arange(-SMAX, SMAX + 1)
        x12 = np.minimum(I1[None], np.maximum(self.ks, 0)[:, None, None])
        x21 = np.minimum(I2[None], np.maximum(-self.ks, 0)[:, None, None])
        self.y1 = (I1[None] - x12 + x21).astype(np.int32); self.y2 = (I2[None] - x21 + x12).astype(np.int32)
        self.flat = self.y1.astype(np.int64) * self.Y + self.y2
        self.cost_k = -C.HOLD * (I1 + I2)[None] - C.CT_BASE * (x12 + x21)
        self.bvec = np.arange(self.A, dtype=float)

    @staticmethod
    def zs(e):
        u = e % 4; return u & 1, (u >> 1) & 1

    def Fmat(self, EVe):
        return self.G[:, None] + self.G[None, :] + self.Pa @ EVe @ self.Pa.T

    def M_of(self, e, EVe, want_arg=False):
        """M_e(y1, y2) on the Y x Y grid; with want_arg also the maximising (q1, q2)."""
        z1, z2 = self.zs(e); Y, A = self.Y, self.A
        S1, S2 = self.S[z1], self.S[z2]; n1, n2 = len(S1), len(S2)
        F = self.Fmat(EVe)
        cands = []                              # (value (Y,Y), q1 (Y,Y), q2 (Y,Y))
        R = self.Pi[z1] @ F                     # (n1 Y, A)
        SS = (R @ self.Pi[z2].T).reshape(n1, Y, n2, Y) - C.COST * (S1[:, None, None, None] + S2[None, None, :, None])
        SS = SS.transpose(1, 3, 0, 2).reshape(Y, Y, n1 * n2)
        if want_arg:
            a = SS.argmax(-1); cands.append((np.take_along_axis(SS, a[..., None], -1)[..., 0], S1[a // n2], S2[a % n2]))
        else:
            cands.append((SS.max(-1), None, None))
        del SS
        bcost = C.COST * self.bvec
        if has_large(z2) or has_large(z1):
            FPt = F @ self.Pl.T                 # (A, A): correlation over a2 -> b2
        if has_large(z2):                       # small q1, large q2
            T = (self.Pi[z1] @ FPt).reshape(n1, Y, A) - bcost[None, None, :]
            if want_arg:
                v, d = winargmax(T, LSUP, QMAX, Y, -1)
                v = v + C.COST * np.arange(Y)[None, None, :] - C.COST * S1[:, None, None]
                s = v.argmax(0); cands.append((np.take_along_axis(v, s[None], 0)[0], S1[s], np.take_along_axis(d, s[None], 0)[0]))
            else:
                v = winmax(T, LSUP, QMAX, Y, -1) + C.COST * np.arange(Y)[None, None, :] - C.COST * S1[:, None, None]
                cands.append((v.max(0), None, None))
        if has_large(z1):                       # large q1, small q2
            T = (self.Pl @ (F @ self.Pi[z2].T)).reshape(A, n2, Y) - bcost[:, None, None]
            if want_arg:
                v, d = winargmax(T, LSUP, QMAX, Y, 0)        # (Y, n2, Y)
                v = v + C.COST * np.arange(Y)[:, None, None] - C.COST * S2[None, :, None]
                s = v.argmax(1); cands.append((np.take_along_axis(v, s[:, None], 1)[:, 0], np.take_along_axis(d, s[:, None], 1)[:, 0], S2[s]))
            else:
                v = winmax(T, LSUP, QMAX, Y, 0) + C.COST * np.arange(Y)[:, None, None] - C.COST * S2[None, :, None]
                cands.append((v.max(1), None, None))
        if has_large(z1) and has_large(z2):
            Fc = self.Pl @ FPt - bcost[:, None] - bcost[None, :]
            if want_arg:
                v1, d2 = winargmax(Fc, LSUP, QMAX, Y, 1)      # (A, Y): best b2 offset for each b1
                v, d1 = winargmax(v1, LSUP, QMAX, Y, 0)       # (Y, Y)
                yy2 = np.arange(Y)[None, :]
                q2 = d2[np.arange(Y)[:, None] + d1, yy2]
                cands.append((v + C.COST * (np.arange(Y)[:, None] + np.arange(Y)[None, :]), d1, q2))
            else:
                v = winmax(winmax(Fc, LSUP, QMAX, Y, 1), LSUP, QMAX, Y, 0)
                cands.append((v + C.COST * (np.arange(Y)[:, None] + np.arange(Y)[None, :]), None, None))
        V = np.stack([c[0] for c in cands])
        if not want_arg:
            return V.max(0)
        j = V.argmax(0)
        pick = lambda i: np.choose(j, [c[i] for c in cands])
        return V.max(0), pick(1), pick(2)

    def bellman(self, V, want_policy=False):
        EV = np.tensordot(self.Tm, V, 1)
        TV = np.empty_like(V)
        pol = dict(q1=np.zeros(V.shape), q2=np.zeros(V.shape), k=np.zeros(V.shape)) if want_policy else None
        for e in range(12):
            if want_policy:
                M, Q1, Q2 = self.M_of(e, EV[e], True)
            else:
                M = self.M_of(e, EV[e])
            Qk = self.cost_k + M.ravel()[self.flat]
            kb = Qk.argmax(0)
            TV[e] = np.take_along_axis(Qk, kb[None], 0)[0]
            if want_policy:
                fl = np.take_along_axis(self.flat, kb[None], 0)[0]
                pol['q1'][e] = Q1.ravel()[fl]; pol['q2'][e] = Q2.ravel()[fl]; pol['k'][e] = self.ks[kb]
        return TV, pol

    def solve(self, V0, tol=TOL, maxit=4000, log=None):
        V = V0 - V0[0, 0, 0]; t0 = time.time(); hist = []
        for it in range(maxit):
            TV, _ = self.bellman(V)
            d = TV - V; lo, hi = float(d.min()), float(d.max())
            V = TV - TV[0, 0, 0]
            if it % 10 == 0 or hi - lo < tol:
                hist.append((it, lo, hi, round(time.time() - t0, 1)))
                if log: print('it', it, 'gain in [%.5f, %.5f]' % (lo, hi), '%.0fs' % (time.time() - t0), file=log, flush=True)
            if it % 100 == 0: np.save(os.path.join(OUT, f'dp2_V_k{self.kfrac}_{TAG}.npy'), V)
            if hi - lo < tol: break
        self.V = V
        return dict(gain=0.5 * (lo + hi), lo=lo, hi=hi, iters=it + 1, secs=time.time() - t0, hist=hist)


class TablePolicy:
    """Joint DP table as an env policy (obs='full', N=2). Stock above NMAX is looked up at NMAX."""

    def __init__(self, tabs):
        self.t = tabs; self.over = 0; self.n = 0

    def __call__(self, s):
        e = s.reg * 4 + s.down[:, 0].astype(int) + 2 * s.down[:, 1].astype(int)
        I = s.I.astype(int)
        self.over += int((I > NMAX).any(1).sum()); self.n += I.shape[0]
        i1, i2 = np.minimum(I[:, 0], NMAX), np.minimum(I[:, 1], NMAX)
        q = np.stack([self.t['q1'][e, i1, i2], self.t['q2'][e, i1, i2]], 1)
        k = self.t['k'][e, i1, i2]
        X = np.zeros((len(e), 2, 2)); X[:, 0, 1] = np.maximum(k, 0); X[:, 1, 0] = np.maximum(-k, 0)
        return q, X


def simulate(pol, kfrac, obs='full', n=NSIM, split='val'):
    from evaluate import run, metrics
    t0 = time.time()
    m = metrics(run(pol, 2, obs, kfrac, split, n), 2); m['wall_s'] = round(time.time() - t0, 1)
    return m


def single_result(kf):
    r = solve_single(kf)
    pol = SinglePolicy(r['q']); sim = simulate(pol, kf)
    out = dict(gain=2 * r['gain'], lo=2 * r['lo'], hi=2 * r['hi'], iters=r['iters'], secs=r['secs'], sim_val=sim,
               sim_frac_periods_above_NMAX=pol.over / max(pol.n, 1), max_q_used=float(r['q'].max()))
    out['sim_minus_gain_in_se'] = (sim['reward'] - out['gain']) / sim['reward_se']
    out['sim_within_2se'] = bool(abs(out['sim_minus_gain_in_se']) <= 2)
    return out, r


def main_single():
    res = {f'k{kf}': single_result(kf)[0] for kf in C.KFRACS}
    res['grid'] = dict(NMAX=NMAX, QMAX=QMAX, LSUP=LSUP, small_up=SMALL_UP.tolist())
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(OUT, f'dp2_single_{TAG}.json'), 'w'), indent=1)


def main_joint(kf):
    log = open(os.path.join(OUT, f'dp2_joint_k{kf}_{TAG}.log'), 'a')
    print('NMAX', NMAX, 'QMAX', QMAX, 'SMAX', SMAX, 'LSUP', LSUP, 'TOL', TOL, file=log, flush=True)
    t0 = time.time()
    nt, rs = single_result(kf)
    print('no-transship (single x2):', json.dumps({k: v for k, v in nt.items() if k != 'sim_val'}), file=log, flush=True)
    vs = rs['V']                                             # (6, NMAX+1), index r*2 + z
    V0 = np.zeros((12, NMAX + 1, NMAX + 1))
    for e in range(12):
        r, u = e // 4, e % 4
        V0[e] = vs[r * 2 + (u & 1)][:, None] + vs[r * 2 + ((u >> 1) & 1)][None, :]
    J = Joint(kf)
    sol = J.solve(V0, log=log)
    print('joint solved', json.dumps({k: v for k, v in sol.items() if k != 'hist'}), file=log, flush=True)
    _, tabs = J.bellman(J.V, want_policy=True)
    np.savez_compressed(os.path.join(OUT, f'dp2_k{kf}_{TAG}_tables.npz'), **tabs, V=J.V)
    pol = TablePolicy(tabs); sim = simulate(pol, kf)
    sol.update(sim_val=sim, sim_frac_periods_above_NMAX=pol.over / max(pol.n, 1),
               max_q_used=float(max(tabs['q1'].max(), tabs['q2'].max())), max_ship_used=float(np.abs(tabs['k']).max()))
    sol['sim_minus_gain_in_se'] = (sim['reward'] - sol['gain']) / sim['reward_se']
    sol['sim_within_2se'] = bool(abs(sol['sim_minus_gain_in_se']) <= 2)
    res = dict(kfrac=kf, transship=sol, no_transship=nt,
               value_of_transshipment=dict(abs=sol['gain'] - nt['gain'], rel=(sol['gain'] - nt['gain']) / nt['gain'],
                                           abs_lo=sol['lo'] - nt['hi'], abs_hi=sol['hi'] - nt['lo']),
               grid=dict(NMAX=NMAX, QMAX=QMAX, SMAX=SMAX, LSUP=LSUP, small_up=SMALL_UP.tolist(),
                         small_down=small_set(1, kf).tolist(), ship_step=1, tol=TOL),
               wall_s=round(time.time() - t0, 1))
    json.dump(res, open(os.path.join(OUT, f'dp2_k{kf}_{TAG}.json'), 'w'), indent=1)
    print('done', file=log, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'single': main_single()
    elif sys.argv[1] == 'joint': main_joint(float(sys.argv[2]))
