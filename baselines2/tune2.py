"""Round-2 tuning (train: CMA-ES on the fixed CRN train set of ../baselines/tune_heur.Pool; val: choose among the 5
best distinct train candidates on the round-1 val set). Same budgets, train-set sizes, CMA-ES code and selection rule
as round 1 (tune_heur.py). All policies run under common2.NoClock.

usage: python tune2.py KIND N INFO [SEED]
  KIND B6,  INFO full     : B6 (full obs); start x0 = B5 (theory values), sigma 0.5.
  KIND B2-B5, INFO belief2 : '-belief' (hidden obs); warm start = the round-1 tuned '-filter' vector of the same kind and
                             cell (its own search, budget E, is counted in 'episodes_prior') + tau_r = tau_d = 0.5; sigma 0.3.
                             B5: start (0.5, 0.5), sigma 0.3.
  KIND B3/B4, INFO filter  : re-tune of a round-1 '-filter' vector (internal check F3): CMA-ES seed 1, warm start = round-1
                             vector, sigma 0.3, budget E; the round-1 vector also enters the val shortlist.
  KIND B2-B4, INFO full|filter|detect : stage-2 restart of the round-1 tuned vector (same as 'filter' above).
  KIND B6, INFO full2      : stage-2 restart of out/tune/B6_full (CMA-ES seed 1, sigma 0.3, budget E).
  KIND B5, INFO belief2r   : stage-2 restart of out/tune/B5_belief2 (CMA-ES seed 1, sigma 0.3, budget E).
  Budget rule (2026-12-02): every tuned heuristic ends with 2E train episodes = stage 1 (round-1 search, or the
  round-2 first run) + stage 2 (E); 'episodes_train_total' counts both. B1 (grid, E) and B5 full/filter/detect
  (theory, no tuning) are the exceptions.
Writes out/tune/{KIND}_{INFO}_N{N}_k0.0.json.
"""
import os, sys, json, time
from common2 import *
from evaluate import metrics
from tune_heur import Pool, cmaes, budget, n_train, n_val
from pol2 import Heur2, make_params2, dims2, bounds2

OT = os.path.join(OUT, 'tune'); os.makedirs(OT, exist_ok=True)
BLO = os.path.join(BL, 'out')
KF = 0.0


def main(kind, N, info, seed=0):
    tag = f'{kind}_{info}_N{N}_k{KF}'
    info_r = info
    info = {'belief2r': 'belief2', 'full2': 'full'}.get(info, info)
    obs = 'full' if info == 'full' else 'hidden'
    th = json.load(open(os.path.join(BLO, 'b5_theory.json')))[f'N{N}_k{KF}']
    e0 = dict(C.EPISODES); t0 = time.time()
    res = dict(kind=kind, N=N, obs=obs, kfrac=KF, info=info, stage=info_r)
    bud = budget(N); ntr = n_train(N)
    tr = Pool(N, 'train', ntr); val = Pool(N, 'val', n_val(N))
    lo, hi = bounds2(kind, info)
    pol = lambda x: NoClock(Heur2(kind, N, KF, info, make_params2(kind, info, x), th))
    f = lambda x: float(tr.run(pol(x), obs, KF)['reward'].mean())
    prior_eps = 0; extra_short = []
    if info_r in ('full2', 'belief2r'):
        rj = json.load(open(os.path.join(OT, f'{kind}_{info}_N{N}_k{KF}.json')))
        xs = np.array(rj['params']); sig = 0.3; cseed = 1
        prior_eps = int(rj['episodes'].get('train', 0)); extra_short = [list(map(float, xs))]
    elif kind == 'B6':
        xs = np.r_[th['Y_over_mu_net'], 1.0, 0.0]; sig = 0.5; cseed = seed
    elif info == 'belief2':
        if kind == 'B5':
            xw = []
        else:
            rj = json.load(open(os.path.join(BLO, 'tune', f'{kind}_filter_N{N}_k{KF}.json')))
            xw = list(rj['params']); prior_eps = int(rj['episodes'].get('train', 0))
        xs = np.r_[xw, [] if kind == 'B2' else [0.5, 0.5]]; sig = 0.3; cseed = seed
    else:
        rj = json.load(open(os.path.join(BLO, 'tune', f'{kind}_{info}_N{N}_k{KF}.json')))
        xs = np.array(rj['params']); sig = 0.3; cseed = 1
        prior_eps = int(rj['episodes'].get('train', 0)); extra_short = [list(map(float, xs))]
    res['start'] = list(map(float, xs)); res['sigma0'] = sig; res['cma_seed'] = cseed
    hist, mfin = cmaes(f, xs, sig, lo, hi, bud // ntr - 1, seed=cseed)
    hist.append((np.clip(mfin, lo, hi).tolist(), f(np.clip(mfin, lo, hi)), -1))
    order = sorted(range(len(hist)), key=lambda k: -hist[k][1])
    short = []
    for k in order:
        x = hist[k][0]
        if all(np.max(np.abs(np.array(x) - np.array(s['x']))) > 1e-3 for s in short): short.append(dict(x=x, train=hist[k][1]))
        if len(short) == 5: break
    for x in extra_short:
        short.append(dict(x=x, train=None, note='stage-1 tuned vector'))
    for s in short:
        mv = metrics(val.run(pol(s['x']), obs, KF), N); s['val'] = mv['reward']; s['val_se'] = mv['reward_se']; s['val_metrics'] = mv
    best = max(short, key=lambda s: s['val'])
    e1 = dict(C.EPISODES)
    res.update(params=best['x'], val=best['val_metrics'],
               shortlist=[{k: v for k, v in s.items() if k != 'val_metrics'} for s in short],
               history=[dict(x=h[0], train=h[1], gen=h[2]) for h in hist], budget_train=bud, n_train_set=ntr,
               episodes={k: e1[k] - e0[k] for k in e1}, episodes_prior_train=prior_eps,
               episodes_train_total=e1['train'] - e0['train'] + prior_eps, wall_s=round(time.time() - t0, 1), finished=True)
    json.dump(res, open(os.path.join(OT, tag + '.json'), 'w'), indent=1)  # tag keeps the stage name
    print(tag, 'val', round(res['val']['reward'], 2), 'params', np.round(res['params'], 3).tolist(),
          'episodes', res['episodes'], 'prior', prior_eps, 'wall', res['wall_s'], flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], int(a[1]), a[2], int(a[3]) if len(a) > 3 else 0)
