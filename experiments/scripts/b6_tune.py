"""Experiment 2: retune B6-belief inside one environment tree. CMA-ES from the archived base vector (sigma 0.3 in scaled
coordinates, EV evaluations of the fixed train set), shortlist of 5 plus the start vector scored on val, best on val kept.
usage: python b6_tune.py N NP [EV]   -> route_a/out/b6_tune.json"""
import os, sys, json, time
HERE0 = os.path.dirname(os.path.abspath(__file__))
for p in ('baselines2', 'baselines', 'env'): sys.path.insert(0, os.path.join(HERE0, '..', p))
import tune2b as T
from tune2b import *
SRC = os.path.expanduser('~/scv_route_a/work/main')
N = int(sys.argv[1]); NP = int(sys.argv[2]); EV = int(sys.argv[3]) if len(sys.argv) > 3 else 120
th = json.load(open(os.path.join(SRC, 'baselines', 'out', 'b5_theory.json')))[f'N{N}_k0.0']
x0 = np.array(json.load(open(os.path.join(SRC, 'baselines2', 'out', 'tune', f'B6_belief3_N{N}_k0.0.json')))['params'])
if __name__ == '__main__':
    t0 = time.time(); ntr = n_train(N); mk = lambda x: NoClock(pol2b.B6Bel(N, 0.0, x, th))
    T._T.update(exos=T.setup(N, ntr, max(ntr // NP, 1)), mk=mk, obs='hidden')
    pool = mp.get_context('fork').Pool(NP); lo, hi, sc = pol2b.LO, pol2b.HI, pol2b.SC
    F = lambda x: sum(pool.map(T._chunk, [(k, x) for k in range(len(T._T['exos']))], chunksize=1)) / ntr
    fz = lambda z: F(np.clip(x0 + sc * np.asarray(z), lo, hi))
    h, m = cmaes(fz, np.zeros(9), 0.3, np.full(9, -1e9), np.full(9, 1e9), EV, seed=0)
    hist = [(np.clip(x0 + sc * np.array(z), lo, hi).tolist(), f, g) for z, f, g in h]
    xm = np.clip(x0 + sc * m, lo, hi); hist.append((xm.tolist(), F(xm), -1)); pool.close()
    short = T.shortlist(hist, [(x0, 'archived base vector')]); val = Pool(N, 'val', n_val(N))
    for s in short:
        mv = metrics(val.run(mk(s['x']), 'hidden', 0.0), N); s['val'] = mv['reward']; s['val_se'] = mv['reward_se']
    best = max(short, key=lambda s: s['val'])
    json.dump(dict(N=N, variant=C.VARIANT, params=list(map(float, best['x'])), val=best['val'], start=x0.tolist(), start_val=short[-1]['val'],
                   unchanged=best.get('note') is not None, shortlist=short, evals=len(hist), n_train_set=ntr, wall_s=round(time.time() - t0, 1)),
              open(os.path.join(HERE0, 'out', 'b6_tune.json'), 'w'), indent=1)
    print('b6', N, 'val', round(best['val'], 2), 'start', round(short[-1]['val'], 2), np.round(best['x'], 3).tolist(), round(time.time() - t0), flush=True)
