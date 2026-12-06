"""bounds2/ir2_n3.py -- ir2.py at N = 3 (the round-1 Lagrangian tables live in ../bounds/out only for N in 2,5,10,20,50;
the N = 3 multipliers are computed by lagr.py into ./out). Same code, only lam_of reads ./out/lagr_N3_k*.json.
usage: python ir2_n3.py vtab KF          (write out/vtab_N3_kKF.npz from the N=3 multipliers)
       python ir2_n3.py <ir2 args ...>   (e.g. train 3 0.0 ... | eval 3 0.0 ...)
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, ir2
import model as M, sub as S
ir2.lam_of = lambda N, kf: np.array(json.load(open(os.path.join(HERE, 'out', f'lagr_N{N}_k{kf}.json')))['lam'])


def vtab(kf):
    N = 3; ex = M.Exo(N); lam = ir2.lam_of(N, kf); lagr, nt = [], []
    for i in range(N):
        R = M.Retailer(N, i, kf, 400, 300); sb = S.Sub(R, ex, i); a = R.CT_min / 2
        sb.set_prices(lam[ex.lamidx] - a, lam[ex.lamidx] + a)
        lagr.append(sb.rvi(np.zeros((ex.nE, sb.NI)), tol=1e-3)['V'])
        sn = S.Sub(R, ex, i, market=False); nt.append(sn.rvi(np.zeros((ex.nE, sn.NI)), tol=1e-3)['V'])
    np.savez_compressed(os.path.join(HERE, 'out', f'vtab_N{N}_k{kf}.npz'), **{f'l{i}': lagr[i] for i in range(N)}, **{f'n{i}': nt[i] for i in range(N)})
    print('vtab written')


if __name__ == '__main__':
    if sys.argv[1] == 'vtab': vtab(float(sys.argv[2]))
    else: ir2.main()
