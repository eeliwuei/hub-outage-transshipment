"""GPU (torch float64) port of the exact N=2 average-reward DP (logic of ./dp2.py = env/dp2.py, Bellman operator
unchanged), used for the convergence ladder of the exact optimum (internal check F3).

Action grid: hub up: EVERY integer order q in 0..QMAX (q < LSUP by explicit kernels, q >= LSUP by the exact
sliding-window max of dp2.py); hub down: kfrac 0 -> q = 0 (any q delivers 0 at cost 10q, dominated);
kfrac 0.5 -> every integer q in 0..K+LSUP (q >= K+LSUP always delivers K: dominated by q = K+LSUP).
Shipments every integer |k| <= SMAX (cut to on-hand). Stock truncated at NMAX. Each cap is a restriction of the
integer MDP, so the gain can only grow with NMAX, QMAX, SMAX (ladder until it stops changing).
Relative value iteration; gain bracketed by [min, max](TV - V) (Odoni).

usage: DP_NMAX=.. DP_QMAX=.. DP_SMAX=.. DP_TOL=.. [DP_WARM=file.npy|npz] [DP_DEV=cuda:1] python dp2g.py KFRAC
   or: python dp2g.py check     (one Bellman step torch vs numpy dp2.Joint on a small grid)
"""
import os, sys, json, time
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(k, '2')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('DP_OUT', os.path.join(HERE, 'out'))
sys.path.insert(0, os.path.join(HERE, '..', 'env')); sys.path.insert(0, HERE)
import numpy as np, torch
import dp2, core as C
torch.set_num_threads(2)
DEV = torch.device(os.environ.get('DP_DEV', 'cuda:0'))
dp2.SMALL_UP = np.arange(0, dp2.LSUP)


def small_set(z, kfrac):
    if z == 0: return dp2.SMALL_UP
    if kfrac == 0: return np.array([0])
    K = dp2.cap_of(kfrac); return np.arange(0, K + dp2.LSUP + 1)


dp2.small_set = small_set


def twinmax(X, lo, hi, n, dim):
    """torch version of dp2.winmax: R[..., y] = max X[..., y+lo : y+hi+1], y < n."""
    X = X.movedim(dim, -1)
    w = hi - lo + 1
    S = X[..., lo:lo + n - 1 + w]
    m = S.shape[-1]; nb = -(-m // w)
    pad = torch.full(S.shape[:-1] + (nb * w - m,), -float('inf'), dtype=X.dtype, device=X.device)
    P = torch.cat([S, pad], -1).reshape(S.shape[:-1] + (nb, w))
    g = torch.cummax(P, -1).values.reshape(S.shape[:-1] + (nb * w,))
    h = torch.cummax(P.flip(-1), -1).values.flip(-1).reshape(S.shape[:-1] + (nb * w,))
    R = torch.maximum(h[..., :n], g[..., w - 1:w - 1 + n])
    return R.movedim(-1, dim)


class JointG:
    def __init__(self, kfrac):
        J = dp2.Joint(kfrac); self.J = J; self.kfrac = kfrac
        t = lambda a, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=DEV)
        self.Y, self.A = J.Y, J.A
        self.G, self.Pa, self.Pl, self.Tm = t(J.G), t(J.Pa), t(J.Pl), t(J.Tm)
        self.S = [t(s) for s in J.S]; self.Pi = [t(p) for p in J.Pi]
        self.flat = t(J.flat, torch.int64); self.cost_k = t(J.cost_k)
        self.bvec = t(J.bvec); self.yv = torch.arange(self.Y, dtype=torch.float64, device=DEV)
        self.ks = J.ks

    def M_of(self, e, EVe):
        z1, z2 = dp2.Joint.zs(e); Y, A = self.Y, self.A; COST = C.COST
        S1, S2 = self.S[z1], self.S[z2]; n1, n2 = len(S1), len(S2)
        F = self.G[:, None] + self.G[None, :] + self.Pa @ EVe @ self.Pa.T
        R = self.Pi[z1] @ F
        best = torch.full((Y, Y), -float('inf'), dtype=torch.float64, device=DEV)
        CH = 6
        for b0 in range(0, n2, CH):                  # small x small, chunked over q2
            P2 = self.Pi[z2].reshape(n2, Y, A)[b0:b0 + CH].reshape(-1, A)
            m2 = P2.shape[0] // Y
            SS = (R @ P2.T).reshape(n1, Y, m2, Y) - COST * (S1[:, None, None, None] + S2[b0:b0 + CH][None, None, :, None])
            best = torch.maximum(best, SS.amax((0, 2)))
            del SS
        del R
        bcost = COST * self.bvec; L = dp2.LSUP; Q = dp2.QMAX
        if z1 == 0 or z2 == 0: FPt = F @ self.Pl.T
        if z2 == 0:
            T = (self.Pi[z1] @ FPt).reshape(n1, Y, A) - bcost[None, None, :]
            v = twinmax(T, L, Q, Y, -1) + COST * self.yv[None, None, :] - COST * S1[:, None, None]
            best = torch.maximum(best, v.amax(0)); del T, v
        if z1 == 0:
            T = (self.Pl @ (F @ self.Pi[z2].T)).reshape(A, n2, Y) - bcost[:, None, None]
            v = twinmax(T, L, Q, Y, 0) + COST * self.yv[:, None, None] - COST * S2[None, :, None]
            best = torch.maximum(best, v.amax(1)); del T, v
        if z1 == 0 and z2 == 0:
            Fc = self.Pl @ FPt - bcost[:, None] - bcost[None, :]
            v = twinmax(twinmax(Fc, L, Q, Y, 1), L, Q, Y, 0)
            best = torch.maximum(best, v + COST * (self.yv[:, None] + self.yv[None, :]))
        return best

    def bellman(self, V, want_k=False):
        EV = torch.tensordot(self.Tm, V, 1)
        TV = torch.empty_like(V); K = torch.empty(V.shape, dtype=torch.int64, device=DEV) if want_k else None
        for e in range(12):
            M = self.M_of(e, EV[e])
            Qk = self.cost_k + M.reshape(-1)[self.flat]
            v, kb = Qk.max(0)
            TV[e] = v
            if want_k: K[e] = kb
        return TV, K

    def solve(self, V0, tol, maxit=20000, log=None, tag=''):
        V = V0 - V0[0, 0, 0]; t0 = time.time(); hist = []
        for it in range(maxit):
            TV, _ = self.bellman(V)
            d = TV - V; lo, hi = float(d.min()), float(d.max())
            V = TV - TV[0, 0, 0]
            if it % 10 == 0 or hi - lo < tol:
                hist.append((it, lo, hi, round(time.time() - t0, 1)))
                if log: print('it', it, 'gain in [%.5f, %.5f]' % (lo, hi), '%.0fs' % (time.time() - t0), file=log, flush=True)
            if it % 200 == 0: np.save(os.path.join(HERE, 'out', tag + '_V.npy'), V.cpu().numpy().astype(np.float32))
            if hi - lo < tol: break
        self.V = V
        return dict(gain=0.5 * (lo + hi), lo=lo, hi=hi, iters=it + 1, secs=time.time() - t0, hist=hist)


def check():
    rng = np.random.default_rng(0); out = {}
    for kf in (0.0, 0.5):
        J = dp2.Joint(kf); JG = JointG(kf)
        V = rng.normal(size=(12, dp2.NMAX + 1, dp2.NMAX + 1)).cumsum(1).cumsum(2) * 0.01
        TVn, _ = J.bellman(V)
        TVg, _ = JG.bellman(torch.as_tensor(V, device=DEV))
        out[f'k{kf}'] = float(np.abs(TVn - TVg.cpu().numpy()).max())
    out['grid'] = dict(NMAX=dp2.NMAX, QMAX=dp2.QMAX, SMAX=dp2.SMAX)
    print(json.dumps(out)); json.dump(out, open(os.path.join(HERE, 'out', 'dp2g_check.json'), 'w'), indent=1)


def main(kf):
    tag = f'dp2g_k{kf}_N{dp2.NMAX}_Q{dp2.QMAX}_S{dp2.SMAX}'
    log = open(os.path.join(HERE, 'out', tag + '.log'), 'w')
    print('NMAX', dp2.NMAX, 'QMAX', dp2.QMAX, 'SMAX', dp2.SMAX, 'LSUP', dp2.LSUP, 'TOL', dp2.TOL, 'dev', DEV,
          'small_up 0..%d' % (dp2.LSUP - 1), 'small_dn', small_set(1, kf).tolist(), file=log, flush=True)
    src = os.environ.get('DP_WARM', os.path.join(HERE, '..', 'env', 'out', f'dp2_k{kf}_N400_Q300_S60_tables.npz'))
    V_old = np.load(src)['V'] if src.endswith('.npz') else np.load(src)
    n = dp2.NMAX + 1; m = min(n, V_old.shape[1])
    V0 = np.zeros((12, n, n)); V0[:, :m, :m] = V_old[:, :m, :m]
    if n > m:
        V0[:, m:, :m] = V0[:, m - 1:m, :m]; V0[:, :, m:] = V0[:, :, m - 1:m]
    JG = JointG(kf)
    sol = JG.solve(torch.as_tensor(V0, device=DEV), dp2.TOL, log=log, tag=tag)
    print('solved', json.dumps({k: v for k, v in sol.items() if k != 'hist'}), file=log, flush=True)
    np.save(os.path.join(HERE, 'out', tag + '_V.npy'), JG.V.cpu().numpy().astype(np.float32))
    _, K = JG.bellman(JG.V, want_k=True)
    k = JG.ks[K.cpu().numpy()]
    edge = dict(max_abs_ship_used=float(np.abs(k).max()), share_states_ship_at_cap=float((np.abs(k) >= dp2.SMAX).mean()))
    res = dict(kfrac=kf, grid=dict(NMAX=dp2.NMAX, QMAX=dp2.QMAX, SMAX=dp2.SMAX, LSUP=dp2.LSUP,
               small_up='0..LSUP-1 (every integer)', small_dn=small_set(1, kf).tolist(), tol=dp2.TOL),
               warm=os.path.relpath(src, HERE), gain=sol['gain'], lo=sol['lo'], hi=sol['hi'], iters=sol['iters'],
               secs=sol['secs'], edge=edge, finished=True)
    json.dump(res, open(os.path.join(HERE, 'out', tag + '.json'), 'w'), indent=1)
    print('done', file=log, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'check': check()
    else: main(float(sys.argv[1]))
