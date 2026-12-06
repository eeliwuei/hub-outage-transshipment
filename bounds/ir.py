"""Information-relaxation upper bound (perfect information on demand, supply loss, regime and outage path;
zero penalty) for KimNet(N, full obs, kfrac), scored-period mean reward of one env episode.

usage: python ir.py N KFRAC NPATHS [TLIM_S] [split] -> out/ir_N{N}_k{KFRAC}.json

For one sampled path the clairvoyant problem is a deterministic fixed-charge network flow over the 260 scored
periods, solved as a MIP (scipy.milp / HiGHS). Relaxations (each only enlarges the feasible set):
  * stock at the first scored period is free (the warm-up has unscored, unlimited free orders while hubs are up,
    so any start stock reachable in the env is allowed here);
  * N >= 20: shipments routed through a virtual pool, cost a_i + b_j = (m_i + m_j)/2 <= CT_ij (m_i = min_j CT_ij);
    N <= 10: every pair i != j with its own CT_ij (exact);
  * the delivery r <= max(q - L, 0) is written q = r + L y, r <= U y, y in {0,1}; U = network demand of the next
    42 periods (a unit held 42 periods costs >= 42 + 10 > 52, so some optimum satisfies it).
Per path we take HiGHS's MIP dual bound (a valid upper bound on the clairvoyant optimum even if the solve
stops at the time limit). Bound = mean over paths; we report mean, SE and mean + 1.96 SE.
"""
import os, sys, json, time
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(k, '2')
import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model as M, core as C
OUT = os.path.join(HERE, 'out')
HMAX = 42


def solve_path(N, kf, D, L, down_i, tlim, pool):
    nt = C.net(N); T = D.shape[0]; K = nt.caps(kf)
    nv = 0; idx = {}
    def add(name, n):
        nonlocal nv; idx[name] = np.arange(nv, nv + n).reshape(-1); nv += n
    for nm in ('I', 'r', 'y', 's'): add(nm, T * N)
    add('IT', N)
    if pool:
        add('o', T * N); add('n', T * N)
        pairs = None
    else:
        pairs = [(i, j) for i in range(N) for j in range(N) if i != j]
        add('x', T * len(pairs))
    v = lambda nm, t, i: idx[nm][t * N + i]
    c = np.zeros(nv); lb = np.zeros(nv); ub = np.full(nv, np.inf); integ = np.zeros(nv)
    netD = D.sum(1); cum = np.r_[0, np.cumsum(netD)]
    rows, cols, vals, lo, hi = [], [], [], [], []
    def con(entries, l, h):
        r = len(lo)
        for (j, a) in entries: rows.append(r); cols.append(j); vals.append(a)
        lo.append(l); hi.append(h)
    a_half = None
    if pool:
        CT = nt.CT.copy(); np.fill_diagonal(CT, np.inf); m = CT.min(1) if N > 2 else np.full(N, 2.0); a_half = m / 2
    for t in range(T):
        U = cum[min(t + HMAX, T)] - cum[t]
        for i in range(N):
            I, r, y, s = v('I', t, i), v('r', t, i), v('y', t, i), v('s', t, i)
            c[s] = 52.0; c[r] = -C.COST; c[I] = -C.HOLD; c[y] = -C.COST * L[t, i]
            ub[s] = D[t, i]; ub[y] = 1.0
            if L[t, i] > 0: integ[y] = 1
            else: c[y] = 0.0
            if down_i[t, i]: ub[r] = K[i]
            con([(r, 1.0), (y, -U)], -np.inf, 0.0)                 # r <= U y
            outs, ins = [], []
            if pool:
                o, n = v('o', t, i), v('n', t, i)
                c[o] = -a_half[i]; c[n] = -a_half[i]; outs = [(o, 1.0)]; ins = [(n, 1.0)]
            else:
                for k, (a, b) in enumerate(pairs):
                    xj = idx['x'][t * len(pairs) + k]
                    if a == i: outs.append((xj, 1.0)); c[xj] = -nt.CT[a, b] if N > 2 else -C.CT_BASE
                    if b == i: ins.append((xj, 1.0))
            con([(I, -1.0)] + outs, -np.inf, 0.0)                    # out <= I
            nxt = v('I', t + 1, i) if t + 1 < T else idx['IT'][i]
            # next = I - out + in + r - s ;  s <= available is implied by next >= 0
            con([(nxt, 1.0), (I, -1.0), (r, -1.0), (s, 1.0)] + [(j, a) for j, a in outs] + [(j, -a) for j, a in ins], 0.0, 0.0)
        if pool:
            con([(v('o', t, i), 1.0) for i in range(N)] + [(v('n', t, i), -1.0) for i in range(N)], 0.0, 0.0)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(lo), nv))
    t0 = time.time()
    res = milp(-c, constraints=LinearConstraint(A, lo, hi), integrality=integ, bounds=Bounds(lb, ub),
               options=dict(time_limit=tlim, mip_rel_gap=1e-4, disp=False))
    dual = getattr(res, 'mip_dual_bound', None)
    primal = -res.fun if res.fun is not None else None
    ubnd = -dual if dual is not None and np.isfinite(dual) else None
    const = -C.PEN * D.sum()
    out = dict(status=int(res.status), primal=None if primal is None else (primal + const) / T,
               dual_ub=None if ubnd is None else (ubnd + const) / T, secs=round(time.time() - t0, 2), nvar=nv,
               nbin=int(integ.sum()))
    return out


def main(N, kf, npaths, tlim, split):
    t0 = time.time()
    ex = C.gen(N, npaths, 900, split)
    pool = N >= 20
    res = []
    log = open(os.path.join(OUT, f'ir_N{N}_k{kf}.log'), 'w')
    for b in range(npaths):
        sl = slice(C.T_WARM, C.T)
        r = solve_path(N, kf, ex.D[b, sl], ex.L[b, sl], ex.down_i[b, sl], tlim, pool)
        res.append(r)
        print(b, json.dumps(r), file=log, flush=True)
    ubs = np.array([r['dual_ub'] for r in res], float)
    prim = np.array([np.nan if r['primal'] is None else r['primal'] for r in res], float)
    n = len(ubs); m = float(np.mean(ubs)); se = float(np.std(ubs, ddof=1) / np.sqrt(n))
    out = dict(N=N, kfrac=kf, split=split, seed=900, npaths=n, pool_relaxation=pool, time_limit_s=tlim,
               IR_mean=m, IR_se=se, IR_ucb95=m + 1.96 * se, primal_mean=float(np.nanmean(prim)),
               mean_rel_gap_dual_primal=float(np.nanmean((ubs - prim) / np.abs(prim))),
               n_hit_time_limit=int(sum(r['status'] == 1 for r in res)), paths=res, wall_s=round(time.time() - t0, 1),
               finished=True)
    json.dump(out, open(os.path.join(OUT, f'ir_N{N}_k{kf}.json'), 'w'), indent=1)


if __name__ == '__main__':
    N = int(sys.argv[1]); kf = float(sys.argv[2]); npaths = int(sys.argv[3])
    tlim = float(sys.argv[4]) if len(sys.argv) > 4 else 60
    split = sys.argv[5] if len(sys.argv) > 5 else 'val'
    main(N, kf, npaths, tlim, split)
