"""Final test evaluation (once per final policy) with env/evaluate.py: 20,000 CRN test episodes.

usage: python run_test.py NAME N OBS KFRAC [SEED]
  NAME: B1 | B2 B3 B4 B5 (obs full) | B2-filter ... B5-filter, B2-detect ... B5-detect, B2-belief ... B5-belief (obs hidden)
        K1-sampled K1-greedy K2-... K3-... (N = 2, original code) | K2ind-sampled K2ind-greedy (any N)
        P1 | D1 (SEED required for K*, P1, D1)
Writes out/test/{NAME}_N{N}_{OBS}_k{KFRAC}[_s{SEED}].json and per-episode arrays
out/test_arrays/<same>.npz (reward, the components, windows (n, 13) unmet per 20-period window, wmax).
Kim and learner policies also get a val evaluation (tune_heur.n_val episodes, same val set as the heuristics).
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'env'))
import numpy as np
import core as C
from evaluate import evaluate
from policies import Heur, make_params
from tune_heur import n_val

OT = os.path.join(HERE, 'out', 'test'); OA = os.path.join(HERE, 'out', 'test_arrays')
os.makedirs(OT, exist_ok=True); os.makedirs(OA, exist_ok=True)


def build(name, N, obs, kf, seed):
    th = json.load(open(os.path.join(HERE, 'out', 'b5_theory.json')))[f'N{N}_k{kf}']
    meta = {}
    if name[0] == 'B':
        kind = name[:2]; info = name.split('-')[1] if '-' in name else ('full' if obs == 'full' else 'blind')
        if kind == 'B1': info = 'full' if obs == 'full' else 'blind'
        tj = json.load(open(os.path.join(HERE, 'out', 'tune', f'{kind}_{info}_N{N}_k{kf}.json')))
        pinfo = 'full' if info == 'blind' else info
        params = None if (kind == 'B5' and info != 'belief') else make_params(kind, info, tj['params'])
        meta = dict(params=tj['params'], tune_val=tj['val']['reward'], tune_val_se=tj['val']['reward_se'],
                    tune_episodes=tj['episodes'], budget_train=tj.get('budget_train', 0))
        return Heur(kind, N, kf, pinfo, params, th), meta
    if name[0] == 'K':
        import kim
        base, mode = name.split('-')
        typ = {'K1': 5, 'K2': 1, 'K3': 3, 'K2ind': 'ind'}[base]
        j = json.load(open(kim.tabfile(typ, N, kf, seed).replace('.npz', '.json')))
        meta = dict(train_periods=j['periods'], episode_equiv=j['episode_equiv'])
        return kim.load_policy(typ, N, kf, seed, mode == 'greedy'), meta
    import learners
    j = json.load(open(os.path.join(learners.SUM, f'{name}_N{N}_{obs}_k{kf}_s{seed}.json')))
    meta = dict(best_val_selection=j['best_val'], best_at=j['best_at'], train_episodes=j['episodes'], budget_train=j['budget_train'])
    return learners.load(name, N, obs, kf, seed), meta


if __name__ == '__main__':
    a = sys.argv[1:]
    name, N, obs, kf = a[0], int(a[1]), a[2], float(a[3]); seed = int(a[4]) if len(a) > 4 else None
    tag = f'{name}_N{N}_{obs}_k{kf}' + (f'_s{seed}' if seed is not None else '')
    pol, meta = build(name, N, obs, kf, seed)
    t0 = time.time()
    if name[0] in 'KPD':
        mv = evaluate(pol, N, obs, kf, split='val', n=n_val(N)); meta['val'] = mv['reward']; meta['val_se'] = mv['reward_se']
        meta['val_metrics'] = {k: v for k, v in mv.items() if k != 'episodes_counter'}
    e0 = C.EPISODES['test']
    m, arr = evaluate(pol, N, obs, kf, split='test', return_arrays=True)
    m['test_episodes_this_run'] = C.EPISODES['test'] - e0
    np.savez_compressed(os.path.join(OA, tag + '.npz'), reward=arr['reward'], windows=arr['windows'].astype(np.float32),
                        wmax=arr['wmax'], **{k: arr[k] for k in C.COMPS})
    json.dump(dict(name=name, N=N, obs=obs, kfrac=kf, seed=seed, test=m, meta=meta, wall_s=round(time.time() - t0, 1)),
              open(os.path.join(OT, tag + '.json'), 'w'), indent=1)
    print('done', tag, round(m['reward'], 2), round(m['reward_se'], 2), 'wall', round(time.time() - t0, 1), flush=True)
