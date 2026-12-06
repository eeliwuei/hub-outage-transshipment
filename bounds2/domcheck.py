"""bounds2/domcheck.py -- pathwise domination test of ir2.py: for ANY non-anticipative policy and any start stock,
sum_t phi(s_t, a_t) - shipping cost along a path must be <= the per-path dual (at ANY prices). Policies (dev paths):
order up to c*35 s_i if own hub up, ship from the richest to the poorest retailer when it is short (several parameter values).
The independent numpy code below recomputes phi from the pmfs (no table of ir2 except the knot values of V).
usage: python domcheck.py N VFILE NPATHS T ITERS DEV
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, ir2, core as C

N, vfile, P, T, iters, dev = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
dev = torch.device(dev); t0 = time.time()
tb = ir2.Tab(N, 0.0, 2.2, 1.0, dev, 5.0); th, _ = ir2.load_theta(tb, vfile)
tabs = {k: v.detach() for k, v in tb.build(th).items()}
D, L, E, Z = ir2.gen_paths(tb.ex, P, 4321, 'dev', T)
pdl = ir2.PathDual(tb, D, L, E, Z)
best, first, _, _ = ir2.opt_alpha(pdl, tabs, iters, 0.3)
best = best.cpu().numpy(); first = first.cpu().numpy()
v = tb.vfull(th).cpu().numpy(); Tm = tb.ex.T; CT = C.net(N).CT; sz = C.net(N).size
EV = np.einsum('ef,ifa->iea', Tm, v)


def H(i, e):                               # E over demand of reward + EV(next), as a function of a
    a = np.arange(v.shape[2]); d = np.arange(len(tb.pD[i])); out = np.zeros(len(a))
    for dd, p in zip(d, tb.pD[i]): out += p * (C.PRICE * np.minimum(dd, a) - C.PEN * np.maximum(dd - a, 0) + EV[i, e][np.maximum(a - dd, 0)])
    return out


cache = {}
res = []
TABF = os.path.join(HERE, '..', 'env', 'out', 'dp2_k0.0_N400_Q300_S60_tables.npz')
tabp = {kk: vv for kk, vv in np.load(TABF).items()} if N == 2 and os.path.exists(TABF) else None
for c_up, ship in ((('dp', True),) if tabp is not None else ()) + ((5.0, False), (8.0, True), (11.0, True), (2.0, True)):
    S = np.round((8.0 if c_up == 'dp' else c_up) * 35 * sz); viol = -np.inf; sums = np.zeros(P); rew = np.zeros(P)
    for p in range(P):
        I = np.round(6 * 35 * sz).astype(int); tot = 0.0
        for t in range(T):
            e = E[p, t]; z = Z[p, t]; x = np.zeros((N, N), int)
            if ship:
                short = np.nonzero(I < 35 * sz)[0]; rich = np.nonzero(I > 3 * 35 * sz)[0]
                avail = I.copy()
                for j in short[:N]:
                    if len(rich) == 0: break
                    i = rich[np.argmax(avail[rich] / sz[rich])]
                    m = int(min(avail[i] - 35 * sz[i], 35 * sz[j]))
                    if m > 0 and i != j: x[i, j] += m; avail[i] -= m
            if c_up == 'dp':
                i1, i2 = min(I[0], 400), min(I[1], 400); k = int(tabp['k'][e[0], i1, i2]); x[:] = 0
                if k > 0: x[0, 1] = min(k, I[0])
                else: x[1, 0] = min(-k, I[1])
            o = x.sum(1); n = x.sum(0); y = I - o + n
            q = np.where(z, 0, np.maximum(S - y, 0)).astype(int)
            if c_up == 'dp': q = np.array([tabp['q1'][e[0], i1, i2], tabp['q2'][e[0], i1, i2]]).astype(int)
            tot -= float((CT * x).sum())
            for i in range(N):
                key = (i, e[i])
                if key not in cache: cache[key] = H(i, e[i])
                h = cache[key]; s = 0.0
                for l, pl in enumerate(tb.pL[i]):
                    aa = y[i] + (0 if z[i] else max(q[i] - l, 0)); s += pl * h[aa]
                tot += s - C.COST * q[i] - C.HOLD * I[i] - v[i, e[i], I[i]]
            u = np.where(z, 0, np.maximum(q - L[p, t].astype(int), 0)); A = y + u
            I = np.maximum(A - D[p, t].astype(int), 0)
        sums[p] = tot
    gap = best - sums; gapf = first - sums
    res.append(dict(c_up=c_up, ship=ship, min_gap_best=float(gap.min()), min_gap_first=float(gapf.min()), policy_phi_mean_per_period=float(sums.mean() / T),
                    dual_best_mean_per_period=float(best.mean() / T), violations=int((gap < -1e-6).sum())))
    print(res[-1], flush=True)
out = dict(N=N, V=os.path.basename(vfile), split='dev', seed=4321, paths=P, T=T, iters=iters, results=res, wall_s=round(time.time() - t0, 1),
           any_violation=any(r['violations'] for r in res))
json.dump(out, open(os.path.join(HERE, 'out', f'domcheck_N{N}.json'), 'w'), indent=1)
