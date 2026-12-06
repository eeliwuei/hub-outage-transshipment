"""Round-2 review repair tuning (DESIGN_MAIN F2R; findings F1, F5). Train: CMA-ES on the fixed CRN train set of tune_heur.Pool; val:
best of the shortlist on the round-1 val set (same protocol as tune2.py). NoClock.

usage: python tune2b.py b6bel N NP            stage 1 (E, seed 0, sigma 0.6 in scaled coordinates, start = theory point) + stage 2 (E, seed 1,
                                              sigma 0.3, start = best stage-1 point)  -> out/tune/B6_belief2_N{N}_k0.0.json  (2E)
       python tune2b.py b6x3 N NP             stage 3 (seed 2, sigma 0.3, warm start = 2E vector, budget = S-HDPO v2 total - used) -> B6_belief3
       python tune2b.py x3 KIND INFO N        stage 3 of a stage-2 heuristic (tune2.py vector, same options) -> out/tune/{KIND}_{INFO}x3_N..
Multiprocess episode counts are kept here (evals x n_train), not from core.EPISODES."""
import os, sys, json, time
from common2 import *
import multiprocessing as mp
from evaluate import metrics
from tune_heur import Pool, cmaes, budget, n_train, n_val, chunk_size
from pol2 import Heur2, make_params2, dims2, bounds2
import pol2b

OT = os.path.join(OUT, 'tune'); KF = 0.0
MAIN = os.path.join(HERE, '..')
TH = lambda N: json.load(open(os.path.join(BL, 'out', 'b5_theory.json')))[f'N{N}_k{KF}']
_T = {}


def shdpo_total(N, obs):
    """S-HDPO v2 per-seed train episodes: training + M1 brute force + anchor tuning (hidden)."""
    J = lambda f: json.load(open(os.path.join(MAIN, f)))
    t = J(f'shdpo2/out/runs/N{N}_{obs}_k0.0_full_s0.json')['train_episodes']
    t += J(f'shdpo2/out/m1_brute_N{N}.json')['episodes']['train'] if N in (10, 20) else 0
    t += J(f'baselines/out/tune/B5_belief_N{N}_k0.0.json')['episodes']['train'] if obs == 'hidden' else 0
    return int(t)


def _chunk(a):
    k, x = a
    ex = _T['exos'][k]
    return C.rollout(_T['mk'](x), ex, KF, _T['obs'])['reward'].sum()


def setup(N, ntr, nsub):
    """Same episodes as tune_heur.Pool(N,'train',ntr), cut into nsub-episode sub-chunks for parallel evaluation."""
    P = Pool(N, 'train', ntr); out = []
    for ex in P.exos:
        B = ex.D.shape[0]
        for a in range(0, B, nsub):
            s = slice(a, min(B, a + nsub))
            out.append(C.Exo(N, 'persistent', ex.D[s], ex.L[s], ex.reg[s], ex.down[s], None, 'train'))
    return out


def shortlist(hist, extra):
    order = sorted(range(len(hist)), key=lambda k: -hist[k][1]); short = []
    for k in order:
        x = hist[k][0]
        if all(np.max(np.abs(np.array(x) - np.array(s['x']))) > 1e-3 for s in short): short.append(dict(x=x, train=hist[k][1]))
        if len(short) == 5: break
    for x, note in extra: short.append(dict(x=list(map(float, x)), train=None, note=note))
    return short


def b6bel(N, NP, stage3=False):
    t0 = time.time(); th = TH(N); ntr = n_train(N); E = budget(N)
    mk = lambda x: NoClock(pol2b.B6Bel(N, KF, x, th))
    _T.update(exos=setup(N, ntr, max(ntr // NP, 1)), mk=mk, obs='hidden')
    e0 = dict(C.EPISODES); pool = mp.get_context('fork').Pool(NP); nev = [0]
    lo, hi, sc = pol2b.LO, pol2b.HI, pol2b.SC
    F = lambda x: (nev.__setitem__(0, nev[0] + 1), sum(pool.map(_chunk, [(k, x) for k in range(len(_T['exos']))], chunksize=1)) / ntr)[1]
    def run_cma(x0, sig, seed, evals):
        fz = lambda z: F(np.clip(x0 + sc * np.asarray(z), lo, hi))
        h, m = cmaes(fz, np.zeros(9), sig, np.full(9, -1e9), np.full(9, 1e9), evals, seed=seed)
        h = [(np.clip(x0 + sc * np.array(z), lo, hi).tolist(), f, g) for z, f, g in h]
        xm = np.clip(x0 + sc * m, lo, hi); h.append((xm.tolist(), F(xm), -1))
        print(N, 'stage seed', seed, 'best', round(max(f for _, f, _ in h), 1), 'mean pt', round(h[-1][1], 1), round(time.time() - t0), flush=True)
        return h
    prior = 0
    if not stage3:
        x0 = np.r_[th['Y_over_mu_net'], 1.0, 0.0, 0.5, 0.5, 0.05, 0.0]; start = x0.tolist()
        h1 = run_cma(x0, 0.6, 0, E // ntr - 1); b1 = np.array(max(h1, key=lambda t: t[1])[0])
        h2 = run_cma(b1, 0.3, 1, E // ntr - 1); hist = h1 + h2
        short = shortlist(hist, [(b1, 'stage-1 best')]); tag = f'B6_belief2_N{N}_k{KF}'; stage = '2E'
    else:
        rj = json.load(open(os.path.join(OT, f'B6_belief2_N{N}_k{KF}.json'))); xs = np.array(rj['params']); start = xs.tolist()
        prior = rj['episodes_train_total']; extra = shdpo_total(N, 'hidden') - prior
        hist = run_cma(xs, 0.3, 2, extra // ntr - 1)
        short = shortlist(hist, [(xs, '2E vector')]); tag = f'B6_belief3_N{N}_k{KF}'; stage = 'S-HDPO total'
    pool.close()
    val = Pool(N, 'val', n_val(N))
    for s in short:
        mv = metrics(val.run(mk(s['x']), 'hidden', KF), N); s['val'] = mv['reward']; s['val_se'] = mv['reward_se']; s['val_metrics'] = mv
    best = max(short, key=lambda s: s['val'])
    ep = dict(train=nev[0] * ntr, val=len(short) * n_val(N), test=0, test2=0)
    json.dump(dict(kind='B6', N=N, obs='hidden', kfrac=KF, info='belief', stage=stage, params=list(map(float, best['x'])), val=best['val_metrics'],
                   shortlist=[{k: v for k, v in s.items() if k != 'val_metrics'} for s in short], start=start,
                   history=[dict(x=h[0], train=h[1], gen=h[2]) for h in hist], n_train_set=ntr, episodes=ep, episodes_prior_train=prior,
                   episodes_train_total=ep['train'] + prior, unchanged=best.get('note') == '2E vector', wall_s=round(time.time() - t0, 1), finished=True),
              open(os.path.join(OT, tag + '.json'), 'w'), indent=1)
    print(tag, 'val', round(best['val'], 2), np.round(best['x'], 3).tolist(), ep, 'prior', prior, round(time.time() - t0), flush=True)


def x3(kind, info, N):
    """stage 3 of a stage-2 heuristic up to the S-HDPO v2 per-seed total at that cell"""
    t0 = time.time(); th = TH(N); ntr = n_train(N); obs = 'full' if info == 'full' else 'hidden'
    f = {('B6', 'full'): 'B6_full2', ('B5', 'belief2'): 'B5_belief2r'}.get((kind, info), f'{kind}_{info}')
    rj = json.load(open(os.path.join(OT, f'{f}_N{N}_k{KF}.json'))); xs = np.array(rj['params']); prior = rj['episodes_train_total']
    extra = shdpo_total(N, obs) - prior
    lo, hi = bounds2(kind, info); pol = lambda x: NoClock(Heur2(kind, N, KF, info, make_params2(kind, info, x), th))
    e0 = dict(C.EPISODES); tr = Pool(N, 'train', ntr); val = Pool(N, 'val', n_val(N))
    F = lambda x: float(tr.run(pol(x), obs, KF)['reward'].mean())
    hist, m = cmaes(F, xs, 0.3, lo, hi, extra // ntr - 1, seed=2)
    hist.append((np.clip(m, lo, hi).tolist(), F(np.clip(m, lo, hi)), -1))
    short = shortlist(hist, [(xs, '2E vector')])
    for s in short:
        mv = metrics(val.run(pol(s['x']), obs, KF), N); s['val'] = mv['reward']; s['val_se'] = mv['reward_se']; s['val_metrics'] = mv
    best = max(short, key=lambda s: s['val']); e1 = dict(C.EPISODES)
    tag = f'{kind}_{info}x3_N{N}_k{KF}'
    json.dump(dict(kind=kind, N=N, obs=obs, kfrac=KF, info=info, stage='S-HDPO total', params=list(map(float, best['x'])), val=best['val_metrics'],
                   shortlist=[{k: v for k, v in s.items() if k != 'val_metrics'} for s in short], start=xs.tolist(),
                   history=[dict(x=h[0], train=h[1], gen=h[2]) for h in hist], n_train_set=ntr,
                   episodes={k: e1[k] - e0[k] for k in e1}, episodes_prior_train=prior, episodes_train_total=e1['train'] - e0['train'] + prior,
                   unchanged=best.get('note') == '2E vector', val_2E=rj['val']['reward'], wall_s=round(time.time() - t0, 1), finished=True),
              open(os.path.join(OT, tag + '.json'), 'w'), indent=1)
    print(tag, 'val', round(best['val'], 2), '2E', round(rj['val']['reward'], 2), 'unchanged', best.get('note') == '2E vector', np.round(best['x'], 3).tolist(),
          round(time.time() - t0), flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'b6bel': b6bel(int(a[1]), int(a[2]))
    elif a[0] == 'b6x3': b6bel(int(a[1]), int(a[2]), True)
    else: x3(a[1], a[2], int(a[3]))
