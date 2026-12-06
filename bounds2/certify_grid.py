"""(bounds2 copy: reads multipliers from ../bounds/out, writes to ./out; CONV_REL from B_CONV.)
Grid ladder for the Lagrangian bound (fix bounds-F1). At FIXED multipliers lam (any lam gives a valid bound
of the untruncated relaxation), re-solve every retailer's subproblem on stock/order grids NBASE*f, QBASE*f for
the factors given, report the Odoni upper bracket per factor and the change per step.
The truncated DP discards stock above NMAX, so it is a restriction of the relaxation: the value can only grow
with the grid. The reported bound is the value on the largest grid; it is called numerically converged when the
last doubling changed it by less than CONV_REL (relative). This is a numerical check, not a proof.
usage: python certify_grid.py N KFRAC SRC_JSON F1,F2,...  -> out/grid_N{N}_k{KFRAC}_{srcname}.json"""
import os, sys, json, time
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(k, '2')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model as M, sub as S, core as C
from lagr import evaluate_lam, hoard, OUT
CONV_REL = float(os.environ.get('B_CONV', 2e-5))


def main(N, kf, src, facs):
    t0 = time.time(); j = json.load(open(os.path.join(HERE, '..', 'bounds', 'out', src)))
    lam = np.array(j['lam']); ex = M.Exo(N)
    tol = float(os.environ.get('B_TOL', 5e-4))
    res = dict(N=N, kfrac=kf, src=src, lam=lam.tolist(), tol=tol, ladder=[], conv_rel=CONV_REL)
    a_min = min(M.Retailer(N, i, kf, 50, 50).CT_min for i in range(N)) / 2
    res['hoard_max_viol'] = float(hoard(lam, ex, a_min, kf)[0].max())
    Vprev = None; outp = os.path.join(OUT, f'grid_N{N}_k{kf}_{src.replace(".json", "")}.json')
    for f in facs:
        Rs = [M.Retailer(N, i, kf, int(400 * f), int(300 * f)) for i in range(N)]
        subs = [S.Sub(R, ex, i) for i, R in enumerate(Rs)]
        Vs = []
        for k, sb in enumerate(subs):
            V0 = np.zeros((ex.nE, sb.NI))
            if Vprev is not None:
                n = min(Vprev[k].shape[1], sb.NI); V0[:, :n] = Vprev[k][:, :n]; V0[:, n:] = Vprev[k][:, n - 1:n]
            Vs.append(V0)
        t1 = time.time()
        ub, lb, g, rs, edge = evaluate_lam(lam, subs, ex, Vs, [None] * N, tol)
        Vprev = [r['V'] for r in rs]
        res['ladder'].append(dict(factor=f, NBASE=int(400 * f), QBASE=int(300 * f), UB=ub, LB_bracket=lb,
                                  mass_I_top5_max=max(e['mass_I_top5'] for e in edge), max_y=max(e['max_y'] for e in edge),
                                  rvi_iters_max=max(r['iters'] for r in rs), wall_s=round(time.time() - t1, 1)))
        print(N, kf, 'factor', f, 'UB %.4f' % ub, 'wall', round(time.time() - t1), flush=True)
        L = res['ladder']
        res['UB_largest_grid'] = L[-1]['UB']
        res['steps'] = [L[k + 1]['UB'] - L[k]['UB'] for k in range(len(L) - 1)]
        res['converged'] = bool(len(L) > 1 and abs(res['steps'][-1]) < CONV_REL * abs(L[-1]['UB']))
        res['finished'] = f == facs[-1]; res['wall_s'] = round(time.time() - t0, 1)
        json.dump(res, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main(int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], [float(x) for x in sys.argv[4].split(',')])
