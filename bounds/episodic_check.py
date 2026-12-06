"""fix bounds-F2. Finite-horizon (260 scored periods, terminal value 0) Lagrangian relaxation at the stored
multipliers lam, per retailer, on grids NBASE*f. Two start laws at the first scored period (exo law p52):
  free  : start stock chosen freely per retailer and exo state (what warm-up orders allow);
  start30: stock round(30 s_i) (= I0; NOT valid for policies that order in the warm-up, given for reference).
Shows whether the free-start value is finite: if argmax I is the grid top NMAX and the value grows with f, the
relaxation is unbounded at this lam (free units are sold to the price pool).
usage: python episodic_check.py N KFRAC F1,F2,..  -> out/episodic_N{N}_k{KFRAC}.json"""
import os, sys, json, time
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(k, '2')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model as M, sub as S, core as C
from lagr import OUT


def main(N, kf, facs):
    j = json.load(open(os.path.join(OUT, f'lagr_N{N}_k{kf}.json'))); lam = np.array(j['lam'])
    ex = M.Exo(N); nt = C.net(N); res = dict(N=N, kfrac=kf, lam_src=f'lagr_N{N}_k{kf}.json', ladder=[])
    for f in facs:
        t0 = time.time(); free = 0.0; s30 = 0.0; top = []
        for i in range(N):
            R = M.Retailer(N, i, kf, int(400 * f), int(300 * f)); sb = S.Sub(R, ex, i)
            a = R.CT_min / 2; sb.set_prices(lam[ex.lamidx] - a, lam[ex.lamidx] + a)
            V, _ = sb.episodic(T=C.T_SCORE)
            free += ex.p52 @ V.max(1); i0 = int(round(30 * nt.size[i])); s30 += ex.p52 @ V[:, min(i0, sb.NI - 1)]
            top.append(bool((V.argmax(1) == sb.NI - 1).any()))
        res['ladder'].append(dict(factor=f, free_start=free / C.T_SCORE, start30=s30 / C.T_SCORE,
                                  argmax_at_grid_top_any=any(top), wall_s=round(time.time() - t0, 1)))
        print(N, kf, f, res['ladder'][-1], flush=True)
        res['finished'] = f == facs[-1]
        json.dump(res, open(os.path.join(OUT, f'episodic_N{N}_k{kf}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(int(sys.argv[1]), float(sys.argv[2]), [float(x) for x in sys.argv[3].split(',')])
