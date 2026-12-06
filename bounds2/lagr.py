"""Lagrangian (price) relaxation upper bound on the long-run mean reward of KimNet(N, full obs, kfrac).

usage: python lagr.py N KFRAC [ITERS] [WALL_MIN]  -> out/lagr_N{N}_k{KFRAC}.json, out/lagr_N{N}_k{KFRAC}_tables.npz

Bound: UB(lambda) = sum_i g_i(lambda), g_i the optimal gain of retailer i's subproblem (sub.py) with sell price
u_i(e) = lambda(k(e)) - a_i and buy price v_i(e) = lambda(k(e)) + b_i, a_i = b_i = min_j CT_ij / 2.
Each g_i is certified from above by the Odoni bracket max(TV - V) of relative value iteration.
Multipliers: per-coordinate sign subgradient steps on the expected net pool supply (stationary law of the
subproblem policies), step halved on a sign change; the best UB seen is reported (any lambda is valid).
Also: no-transshipment optimum (exact, lower reference) and the no-outage bound.
"""
import os, sys, json, time
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(k, '2')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model as M, sub as S, core as C

OUT = os.path.join(HERE, 'out')
NBASE = int(os.environ.get('B_NBASE', 400)); QBASE = int(os.environ.get('B_QBASE', 300))
TOL = float(os.environ.get('B_TOL', 2e-3))
# no-arbitrage margin: require C(e) <= acq(e) - HMARGIN (fix bounds-F1: 1e-3 left hoarding break-even)
HMARGIN = float(os.environ.get('B_HMARGIN', 1e-3))
TAG = os.environ.get('B_TAG', '')


class NoOut:
    """Exogenous space with one state (all hubs up)."""
    def __init__(self, N):
        self.N = N; self.nE = 1; self.T = np.ones((1, 1)); self.zown = np.zeros((N, 1), int)
        self.lamidx = np.zeros(1, int); self.nlam = 1; self.p52 = np.ones(1)


def solve_all(subs, Vs, tol, maxit=4000):
    res = []
    for sb, V in zip(subs, Vs):
        res.append(sb.rvi(V, tol=tol, maxit=maxit))
    return res


def evaluate_lam(lam, subs, ex, Vs, rhos, tol, w=None):
    w = np.ones(len(subs)) if w is None else w
    for sb in subs:
        a = sb.R.CT_min / 2
        sb.set_prices(lam[ex.lamidx] - a, lam[ex.lamidx] + a)
    rs = solve_all(subs, Vs, tol)
    g = np.zeros(ex.nlam); edge = []
    for j, (sb, r) in enumerate(zip(subs, rs)):
        Vs[j] = r['V']
        _, Y, Q = sb.bellman(r['V'], True)
        rho, exe, k, d = S.stationary(sb, Y, Q, rhos[j], steps=600)
        rhos[j] = rho
        np.add.at(g, ex.lamidx, w[j] * exe)
        edge.append(dict(mass_I_top5=float(rho[:, -5:].sum()), max_y=int(Y.max()), max_b=int((Q + np.arange(sb.NI)[None]).max()),
                         AMAX=sb.R.AMAX, NMAX=sb.R.NMAX))
    ub = float(sum(wj * r['hi'] for wj, r in zip(w, rs))); lb = float(sum(wj * r['lo'] for wj, r in zip(w, rs)))
    return ub, lb, g, rs, edge


def hoard(lam, ex, a_min, kf, h=C.HOLD):
    """No-arbitrage check. W(e) = value of one unit held only to be sold to the pool later (optimal stopping:
    W = -h + max(u, T W)); C(e) = T W (value of a unit acquired in e). Requires C(e) <= acq(e), acq = cost of
    acquiring a unit in e (10 by order when some retailer can order, and the pool buy price v). If violated,
    the untruncated subproblem is unbounded and the truncated value is not a bound.
    Returns violations (nE,) and their gradients (nE, nlam)."""
    u = lam[ex.lamidx] - a_min; v = lam[ex.lamidx] + a_min
    T = ex.T; nE = ex.nE
    W = np.zeros(nE)
    for _ in range(100000):
        W2 = -h + np.maximum(u, T @ W)
        if np.abs(W2 - W).max() < 1e-11: W = W2; break
        W = W2
    stop = u >= T @ W
    Pst = np.zeros((nE, nE)); Pst[np.nonzero(stop)[0], np.nonzero(stop)[0]] = 1.0
    for _ in range(100000):
        P2 = np.where(stop[:, None], Pst, T @ Pst)
        if np.abs(P2 - Pst).max() < 1e-12: Pst = P2; break
        Pst = P2
    Cv = T @ W
    can_order = (ex.zown == 0).any(0)          # unlimited acquisition at 10 only with the own hub up (down: at most K per period)
    acq = np.where(can_order, np.minimum(C.COST, v), v)
    E = np.zeros((nE, ex.nlam)); E[np.arange(nE), ex.lamidx] = 1.0
    dC = T @ Pst @ E
    dacq = np.where((acq == v)[:, None], E, 0.0)
    return Cv - acq, dC - dacq


def kelley(cuts, c, Delta, lo=0.0, hi=200.0, hcuts=()):
    """Cutting-plane step with a box trust region around the centre c: min theta s.t. theta >= f_j + g_j (x - x_j)."""
    from scipy.optimize import linprog
    n = len(c)
    A = [np.r_[g, -1.0] for (x, f, g) in cuts]
    b = [g @ x - f for (x, f, g) in cuts]
    for (x, viol, dg) in hcuts:                 # viol + dg (lam - x) <= -1e-3
        A.append(np.r_[dg, 0.0]); b.append(dg @ x - viol - HMARGIN)
    A = np.array(A); b = np.array(b)
    bounds = [(max(lo, c[k] - Delta), min(hi, c[k] + Delta)) for k in range(n)] + [(None, None)]
    r = linprog(np.r_[np.zeros(n), 1.0], A_ub=A, b_ub=b, bounds=bounds, method='highs')
    if r.status != 0: return c.copy(), cuts[-1][1]
    return r.x[:n], float(r.x[n])


def main(N, kf, iters, wall_min):
    t0 = time.time()
    log = open(os.path.join(OUT, f'lagr_N{N}_k{kf}{TAG}.log' if NBASE == 400 and QBASE == 300 else f'lagr_N{N}_k{kf}_n{NBASE}_q{QBASE}.log'), 'w')
    P = lambda *a: print(*a, file=log, flush=True)
    ex = M.Exo(N); nt = C.net(N)
    Rs = [M.Retailer(N, i, kf, NBASE, QBASE) for i in range(N)]
    # ---- no-transshipment optimum (exact lower reference) ------------------------------------------
    nts = [S.Sub(R, ex, i, market=False) for i, R in enumerate(Rs)]
    Vs = [sb.episodic(T=60)[0] for sb in nts]
    rnt = solve_all(nts, Vs, 1e-4)
    nt_tabs = {}
    for i, (sb, r) in enumerate(zip(nts, rnt)):
        _, Y, Q = sb.bellman(r['V'], True); nt_tabs[f'Q{i}'] = Q.astype(np.int16)
    nt_res = dict(gain_lo=sum(r['lo'] for r in rnt), gain_hi=sum(r['hi'] for r in rnt),
                  per_retailer=[0.5 * (r['lo'] + r['hi']) for r in rnt])
    P('no-transship gain in', nt_res['gain_lo'], nt_res['gain_hi'], round(time.time() - t0))
    # ---- no-outage bound (one exo state, market with scalar price, free disposal) --------------------
    no = NoOut(N)
    nos = [S.Sub(R, no, i, market=True, disposal=True, noout=True) for i, R in enumerate(Rs)]
    Vn = [np.zeros((1, sb.NI)) for sb in nos]; rhn = [None] * N
    lo_, hi_ = 5.0, 15.0; best_no = None; hist_no = []
    for k in range(22):
        lam = np.array([0.5 * (lo_ + hi_)])
        ub, lb, g, _, _ = evaluate_lam(lam, nos, no, Vn, rhn, 1e-4)
        hist_no.append((float(lam[0]), ub, float(g[0])))
        if best_no is None or ub < best_no[1]: best_no = (float(lam[0]), ub, lb)
        if g[0] > 0: hi_ = lam[0]
        else: lo_ = lam[0]
    P('no-outage bound', best_no, round(time.time() - t0))
    # ---- Lagrangian bound -----------------------------------------------------------------------------
    subs_all = [S.Sub(R, ex, i) for i, R in enumerate(Rs)]
    Vs_all = [r['V'].copy() for r in rnt]
    ksub = int(os.environ.get('B_SUB', 0))
    if ksub and ksub < N:
        # optimisation surrogate: a size-stratified subset per hub, weighted by group size (certified on all later)
        sel, wsel = [], []
        for gh in range(nt.G):
            mem = [i for i in range(N) if nt.hub_of[i] == gh]
            mem = sorted(mem, key=lambda i: nt.size[i])
            kg = max(1, int(round(ksub * len(mem) / N)))
            pick = [mem[int((j + 0.5) * len(mem) // kg)] if kg == 1 else mem[int(round(x))] for j, x in enumerate(np.linspace(0, len(mem) - 1, kg))]
            pick = sorted(set(pick))
            sel += pick; wsel += [len(mem) / len(pick)] * len(pick)
        P('optimisation subset', sel, 'weights', [round(x, 3) for x in wsel])
    else:
        sel = list(range(N)); wsel = [1.0] * N
    wsel = np.array(wsel)
    subs = [subs_all[i] for i in sel]; Vs = [Vs_all[i] for i in sel]; rhos = [None] * len(sel)
    lam = np.full(ex.nlam, float(os.environ.get('B_LAMC', 10.5)))
    if os.environ.get('B_LAM0'): lam = np.array(json.load(open(os.environ['B_LAM0']))['lam'])
    a_min = min(R.CT_min for R in Rs) / 2; hcuts = []
    best = None; hist = []; cuts = []; Delta = float(os.environ.get('B_DELTA0', 2.0))
    for it in range(iters):
        ub, lb, g, rs, edge = evaluate_lam(lam, subs, ex, Vs, rhos, TOL, wsel)
        cuts.append((lam.copy(), ub, g.copy()))
        viol, dv = hoard(lam, ex, a_min, kf)
        for e in np.nonzero(viol > -HMARGIN)[0]: hcuts.append((lam.copy(), viol[e], dv[e]))
        feas = bool(viol.max() <= -(HMARGIN - 1e-3))
        serious = feas and (best is None or ub < best['ub'] - 0.1 * max(best.get('pred', 0.0), 0.0))
        if feas and (best is None or ub < best['ub']):
            best = dict(ub=ub, lb=lb, lam=lam.copy(), g=g.copy(), edge=edge, it=it)
        if serious: Delta = min(Delta * 1.5, 20.0)
        else: Delta = max(Delta * 0.6, 1e-3)
        lam, theta = kelley(cuts, best['lam'], Delta, hcuts=hcuts)
        best['pred'] = best['ub'] - theta
        hist.append(dict(it=it, ub=ub, lb=lb, feasible=feas, max_viol=float(viol.max()), best=best['ub'], pred_decrease=best['pred'], Delta=Delta,
                         gnorm=float(np.abs(g).sum()), wall=round(time.time() - t0, 1)))
        P('it', it, 'UB %.3f' % ub, 'best %.3f' % best['ub'], 'pred %.4f' % best['pred'], 'Delta %.3f' % Delta,
          'viol %.3f' % viol.max(), '|g| %.2f' % np.abs(g).sum(), '%ds' % (time.time() - t0))
        if best['pred'] < 0.005: P('converged'); break
        if (time.time() - t0) / 60 > wall_min: P('wall limit'); break
    # ---- final certified evaluation at the best lambda (tight tolerance) --------------------------------
    if len(sel) < N:
        for j, i in enumerate(sel): Vs_all[i] = Vs[j]
        P('subset optimum (surrogate) %.3f; certifying on all retailers' % best['ub'])
    subs = subs_all; Vs = Vs_all; rhos = [None] * N
    ub, lb, g, rs, edge = evaluate_lam(best['lam'], subs, ex, Vs, rhos, TOL / 4)
    tabs = {}
    for i, (sb, r) in enumerate(zip(subs, rs)):
        _, Y, Q = sb.bellman(r['V'], True); tabs[f'Y{i}'] = Y.astype(np.int16); tabs[f'Q{i}'] = Q.astype(np.int16)
    np.savez_compressed(os.path.join(OUT, f'lagr_N{N}_k{kf}{TAG}_tables.npz' if NBASE == 400 and QBASE == 300 else f'lagr_N{N}_k{kf}_n{NBASE}_q{QBASE}_tables.npz'), lam=best['lam'], **tabs,
                        **{'NT' + k: v for k, v in nt_tabs.items()})
    viol, _ = hoard(best['lam'], ex, a_min, kf)
    big = float(os.environ.get('B_BIG', 1.5))
    Rb = [M.Retailer(N, i, kf, int(NBASE * big), int(QBASE * big)) for i in range(N)]
    sbb = [S.Sub(R, ex, i) for i, R in enumerate(Rb)]
    Vb = []
    for sb, r in zip(sbb, rs):
        V0 = np.zeros((ex.nE, sb.NI)); V0[:, :r['V'].shape[1]] = r['V']; V0[:, r['V'].shape[1]:] = r['V'][:, -1:]
        Vb.append(V0)
    ub_big, lb_big, g_big, rs_big, edge_big = evaluate_lam(best['lam'], sbb, ex, Vb, [None] * N, TOL / 4)
    P('grid x%.1f UB' % big, ub_big)
    res = dict(N=N, kfrac=kf, opt_subset=sel, opt_weights=wsel.tolist(), surrogate_best=best['ub'], exo_kind=ex.kind, hoard_max_viol=float(viol.max()), UB_big_grid=ub_big, big_factor=big,
               edge_big=edge_big, UB_certified=max(ub, ub_big),  # NOTE: not a certificate (fix bounds-F1); see certify_grid.py
 n_exo=ex.nE, n_lambda=ex.nlam,
               UB=ub, UB_lo_bracket=lb, per_retailer_gain_hi=[r['hi'] for r in rs], rvi_iters=[r['iters'] for r in rs],
               lam=best['lam'].tolist(), excess_at_best=g.tolist(), edge=edge,
               no_transship=nt_res, no_outage=dict(lam=best_no[0], UB=best_no[1], lo=best_no[2], hist=hist_no),
               hist=hist, grid=dict(NBASE=NBASE, QBASE=QBASE, tol=TOL), hoard_margin=HMARGIN,
               mu_net=nt.MUTOT, wall_s=round(time.time() - t0, 1), finished=True)
    if ex.kind == 'lumped': res['lam_keys'] = [list(k) for k in ex.lam_keys]
    json.dump(res, open(os.path.join(OUT, f'lagr_N{N}_k{kf}{TAG}.json' if NBASE == 400 and QBASE == 300 else f'lagr_N{N}_k{kf}_n{NBASE}_q{QBASE}.json'), 'w'), indent=1)
    P('done UB', ub, 'wall', round(time.time() - t0))


if __name__ == '__main__':
    N = int(sys.argv[1]); kf = float(sys.argv[2])
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    wall = float(sys.argv[4]) if len(sys.argv) > 4 else 90
    main(N, kf, iters, wall)
