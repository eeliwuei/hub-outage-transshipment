"""Tune heuristic baselines B1-B4 by CMA-ES on train (fixed CRN train set), select on val. B5: val only.

usage: python tune_heur.py KIND N OBS KFRAC INFO [BUDGET]
  KIND B1..B5, OBS full|hidden, INFO full|filter|detect (B1 ignores it).
  BUDGET = train episodes for the whole search (default from budget()).
Writes out/tune/{KIND}_{INFO}_N{N}_k{KFRAC}.json with the chosen parameters, the search history, the val
results of the shortlisted candidates and the episode counts (train / val, from core.EPISODES).
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'env'))
import numpy as np
import core as C
from evaluate import metrics, chunk_size
from policies import Heur, make_params, x0, dims, bounds

OUT = os.path.join(HERE, 'out', 'tune'); os.makedirs(OUT, exist_ok=True)


def budget(N):
    return {2: 200_000, 5: 200_000, 10: 200_000, 20: 100_000, 50: 50_000}[N]


def n_train(N):
    return {2: 2000, 5: 2000, 10: 1000, 20: 1000, 50: 500}[N]


def n_val(N):
    return {2: 4000, 5: 4000, 10: 2000, 20: 2000, 50: 1000}[N]


class Pool:
    """Fixed CRN episode set of a split, generated once (chunks of evaluate.chunk_size)."""

    def __init__(self, N, split, n):
        cs = chunk_size(N); self.exos = []
        for c in range((n + cs - 1) // cs):
            ex = C.gen(N, cs, c, split)
            b = min(cs, n - c * cs)
            if b < cs:
                ex = C.Exo(N, 'persistent', ex.D[:b], ex.L[:b], ex.reg[:b], ex.down[:b], None, split)
            self.exos.append(ex)
        self.N = N

    def run(self, pol, obs, kfrac):
        outs = [C.rollout(pol, ex, kfrac, obs) for ex in self.exos]
        return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def cmaes(f, x0, sigma0, lo, hi, max_evals, seed=0, popsize=None):
    """Plain (mu/mu_w, lambda) CMA-ES (Hansen 2016 tutorial defaults), box handled by clipping the evaluated
    point (the unclipped sample drives the update). Maximises f. Returns history of (x_clipped, f)."""
    rng = np.random.default_rng(seed); n = len(x0)
    lam = popsize or 4 + int(3 * np.log(n)); mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); mueff = 1 / (w ** 2).sum()
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n); cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff); cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m = np.array(x0, float); sig = sigma0; Cm = np.eye(n); pc = np.zeros(n); ps = np.zeros(n)
    hist = []; ev = 0; gen = 0
    while ev + lam <= max_evals:
        Dv, B = np.linalg.eigh(Cm); Dv = np.sqrt(np.maximum(Dv, 1e-20))
        Z = rng.standard_normal((lam, n)); Y = Z * Dv @ B.T; X = m + sig * Y
        F = np.array([f(np.clip(x, lo, hi)) for x in X]); ev += lam; gen += 1
        for x, fx in zip(X, F): hist.append((np.clip(x, lo, hi).tolist(), float(fx), gen))
        idx = np.argsort(-F)[:mu]
        yw = w @ Y[idx]; m = m + sig * yw
        Cinvsqrt = B @ np.diag(1 / Dv) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * Cinvsqrt @ yw
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * gen)) / chiN < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
        Cm = (1 - c1 - cmu) * Cm + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * Cm) \
            + cmu * (Y[idx].T * w) @ Y[idx]
        sig *= np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
        sig = min(sig, 5.0)
    return hist, m


def main(kind, N, obs, kfrac, info, bud=None, seed=0):
    if kind == 'B1': info = 'full' if obs == 'full' else 'blind'
    tag = f'{kind}_{info}_N{N}_k{kfrac}'
    th = json.load(open(os.path.join(HERE, 'out', 'b5_theory.json')))[f'N{N}_k{kfrac}']
    pinfo = 'full' if info == 'blind' else info
    e0 = dict(C.EPISODES); t0 = time.time()
    res = dict(kind=kind, N=N, obs=obs, kfrac=kfrac, info=info, seed=seed)
    val = Pool(N, 'val', n_val(N))
    if kind == 'B5' and info != 'belief':
        pol = Heur(kind, N, kfrac, pinfo, None, th)
        m = metrics(val.run(pol, obs, kfrac), N)
        res.update(params=None, theory=th, val=m, shortlist=[], budget_train=0)
    else:
        bud = bud or budget(N); ntr = n_train(N)
        tr = Pool(N, 'train', ntr)
        lo, hi = bounds(kind, info)

        def f(x):
            pol = Heur(kind, N, kfrac, pinfo, make_params(kind, info, x), th)
            return float(tr.run(pol, obs, kfrac)['reward'].mean())

        if dims(kind, info) == 1:      # B1: grid on train (same budget accounting)
            ngrid = bud // ntr
            xs = np.linspace(0.5, 8.0, ngrid)
            hist = [([float(x)], f([x]), 0) for x in xs]
        else:
            if info == 'belief':
                # warm start from the tuned '-filter' levels of the same kind (their search is reported separately),
                # tau = 0.5 (MAP-like), probe 0.05 mu
                xs0 = [] if kind == 'B5' else json.load(open(os.path.join(OUT, f'{kind}_filter_N{N}_k{kfrac}.json')))['params']
                res['warm_start'] = list(xs0)
                hist, mfin = cmaes(f, np.r_[xs0, 0.5, 0.05], 0.3, lo, hi, bud // ntr - 1, seed=seed)
            else:
                hist, mfin = cmaes(f, x0(kind, info), 0.5, lo, hi, bud // ntr - 1, seed=seed)
            hist.append((np.clip(mfin, lo, hi).tolist(), f(np.clip(mfin, lo, hi)), -1))
        order = sorted(range(len(hist)), key=lambda k: -hist[k][1])
        short = []
        for k in order:
            x = hist[k][0]
            if all(np.max(np.abs(np.array(x) - np.array(s['x']))) > 1e-3 for s in short): short.append(dict(x=x, train=hist[k][1]))
            if len(short) == 5: break
        for s in short:
            pol = Heur(kind, N, kfrac, pinfo, make_params(kind, info, s['x']), th)
            mv = metrics(val.run(pol, obs, kfrac), N); s['val'] = mv['reward']; s['val_se'] = mv['reward_se']; s['val_metrics'] = mv
        best = max(short, key=lambda s: s['val'])
        res.update(params=best['x'], val=best['val_metrics'], shortlist=[{k: v for k, v in s.items() if k != 'val_metrics'} for s in short],
                   history=[dict(x=h[0], train=h[1], gen=h[2]) for h in hist], budget_train=bud, n_train_set=ntr)
    e1 = dict(C.EPISODES)
    res['episodes'] = {k: e1[k] - e0[k] for k in e1}
    res['wall_s'] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(OUT, tag + '.json'), 'w'), indent=1)
    print(tag, 'val', round(res['val']['reward'], 2), 'params', np.round(res['params'], 3).tolist() if res['params'] is not None else None,
          'episodes', res['episodes'], 'wall', res['wall_s'], flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], int(a[1]), a[2], float(a[3]), a[4], int(a[5]) if len(a) > 5 else None)
