"""Single-hub model of Section 4 with orders by k of n stores: exact policies, check of the structural result, and the numbers of the table. python hub_structure.py [rows]"""
import sys, os, json, math, numpy as np
sys.path.insert(0, os.environ.get('PDP', os.path.dirname(os.path.abspath(__file__))))
from probe_dp import loss_pmf
G = 2001; p = np.linspace(0, 1, G); ks = None; MU = 35.
def solve(n, a, b, kset, probe, c=10., h=.03, r=.1, be=.99, P=None, w=9., qmax=40):
    P = loss_pmf() if P is None else P; ks = np.arange(len(P)); cdf = np.cumsum(P); qs = np.arange(1, qmax + 1); eps = np.clip(1 - cdf[qs - 1], 0, 1); aq = np.array([w * (np.maximum(q - ks, 0) * P).sum() - c * q for q in qs])
    ph = p * (1 - r) + (1 - p) * h; pz = p[:, None] + (1 - p[:, None]) * eps; pt = p[:, None] / np.maximum(pz, 1e-300); pp = pt * (1 - r) + (1 - pt) * h; V = np.zeros(G)
    for _ in range(9000):
        Vh, Vc = np.interp([h, 1 - r], p, V); Q = [be * np.interp(ph, p, V)] + [k * ((1 - p) * a - p * b) + be * ((1 - p) * Vh + p * Vc) for k in kset]
        if probe: Qp = (1 - p[:, None]) * aq - p[:, None] * c * qs + be * ((1 - p[:, None]) * (1 - eps) * Vh + pz * np.interp(pp, p, V)); Q.append(Qp.max(1))
        W = np.max(Q, 0); d = np.abs(W - V).max(); V = W
        if d < 1e-8 * max(1, np.abs(V).max()): break
    Q = np.array(Q); act = Q.argmax(0); lab = np.array([0] + list(kset) + ([-1] if probe else []))[act]      # 0 none, k stores, -1 small probe
    q = qs[Qp.argmax(1)] if probe else None; return V, lab, q, float(np.interp(h, p, V) * (1 - be))
def wait(lab, h, r, cap=400):
    b = 1 - r
    for t in range(cap):
        if lab[int(round(b * (G - 1)))] != 0: return t
        b = b * (1 - r) + (1 - b) * h
    return 'never'
def reg(m): i = np.nonzero(m)[0]; return None if not len(i) else (round(float(p[i[0]]), 3), round(float(p[i[-1]]), 3), bool(len(i) == i[-1] - i[0] + 1))
U = 52.
def case(name, n=5, h=.03, r=.1, c=10., f=None, rec=True, u=U, sd=1.):
    if f is None: a, b = (u - c) * MU, c * MU
    else: a, b = f * MU, (c if rec else u - f) * MU
    P = loss_pmf(sdmult=sd); A = solve(n, a, b, [n], 0, c, h, r, P=P, w=c - 1); K = solve(n, a, b, range(1, n + 1), 0, c, h, r, P=P, w=c - 1); S = solve(n, a, b, range(1, n + 1), 1, c, h, r, P=P, w=c - 1); N = solve(n, a, b, [n], 1, c, h, r, P=P, w=c - 1)
    th = a / (a + b); mh = (1 - h) * a - h * b; pb = h / (h + r); bar = (a + .99 * n * mh) / (a + b + .99 * n * mh); lk = K[1]; x = 1 - r; myo = 0
    cur = 'never' if th <= pb else (0 if th >= 1 - r else math.ceil(math.log((1 - r - pb) / (th - pb)) / -math.log(1 - h - r)))
    ls = S[1]; i = int(round((1 - r) * (G - 1))); j = i if ls[i] == -1 else (np.nonzero(ls == -1)[0][len(np.nonzero(ls == -1)[0]) // 2] if (ls == -1).any() else None)
    d2 = np.diff(K[0], 2); ok = dict(convex=bool(d2.min() > -1e-4), decreasing=bool(np.diff(K[0]).max() < 1e-6), only_1_or_n=sorted(set(lk.tolist())), all_region=reg(lk == n) if n > 1 else None, one_region=reg(lk == 1), all_below_theta=bool((p[lk == n].max() if (lk == n).any() else 0) <= th + 1e-3), one_above_theta=bool(n == 1 or not (lk == 1).any() or p[lk == 1].min() >= th - 1e-3))
    return dict(name=name, theta=round(th, 3), pbar=round(pb, 3), return_bound=round(bar, 3), all_until=reg(ls == n), one=reg(ls == 1) if n > 1 else None, small=reg(ls == -1), q=None if j is None else int(S[2][j]), wait_current=cur, wait_all=wait(A[1], h, r), wait_one=wait(lk, h, r), wait_small=wait(ls, h, r), v_all=round(A[3], 1), g_one=round(K[3] - A[3], 1), g_small=round(S[3] - K[3], 1), g_old=round(N[3] - A[3], 1), check=ok)
C = [('Base', {}), ('n=1', dict(n=1)), ('n=2', dict(n=2)), ('n=10', dict(n=10)), ('r=0.05', dict(r=.05)), ('r=0.20', dict(r=.2)), ('c_o=5', dict(c=5.)), ('c_o=20', dict(c=20.)), ('no penalty', dict(u=26.)), ('loss x4', dict(sd=4.))] + [('recourse f=%d' % f, dict(f=float(f))) for f in (2, 4, 8, 16)] + [('no recourse f=%d' % f, dict(f=float(f), rec=False)) for f in (2, 4, 8, 16)] + [('no recourse f=4 n=%d' % n, dict(f=4., rec=False, n=n)) for n in (1, 2, 10)]
if __name__ == '__main__':
    from multiprocessing import Pool
    with Pool(6) as pool: R = [x.get() for x in [pool.apply_async(case, (nm,), k) for nm, k in C]]
    for x in R: print({k: v for k, v in x.items()})
    json.dump(R, open(sys.argv[1] if len(sys.argv) > 1 else 'out_structure.json', 'w'), indent=1)
