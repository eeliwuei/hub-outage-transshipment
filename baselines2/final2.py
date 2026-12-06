"""Round-2 final evaluation of the baselines (kfrac 0).

usage: python final2.py val   NAME N OBS [SEED]   -> out/val2/{tag}.json   (selection number; tune_heur.n_val(N) val episodes)
       python final2.py test2 NAME N OBS [SEED]   -> out/test2/{tag}.json + out/test2_arrays/{tag}.npz (n = 20,000)
NAME (obs full):   B1 B2 B3 B4 B5 B6 D1 P1
NAME (obs hidden): B1 | B2-filter..B5-filter | B2-detect..B5-detect | B2-belief..B5-belief | D1 P1
  B2-B4 (full/filter/detect): stage-2 round-2 vector out/tune/{K}_{info}_N{N}_k0.0.json (2E train episodes in all).
  B2-B4 -belief: out/tune/{K}_belief2_N..; B5-belief: out/tune/B5_belief2r_N..; B6: out/tune/B6_full2_N...
  B1: round-1 vector (grid, E). B5 full/filter/detect: theory, untuned.
  D1, P1: learners2.py 2E checkpoints (MULT=2, tag _x2; best val), every seed separately (final, test2 once).
  D1e, P1e: learners2.py E checkpoints (round-1 budget): val only, never test2.
Runs only with the environment variable FINAL2_RUNNER=v2 (guard against accidental runs).
Every policy runs under common2.NoClock (no access to state.t). test2 is run only after out/selection2.json exists
(all choices fixed on train/val), once per final policy; an existing out/test2/{tag}.json is never overwritten.
"""
import os, sys, json, time
from common2 import *
from evaluate import evaluate
from tune_heur import n_val
from policies import make_params
from pol2 import Heur2, make_params2

KF = 0.0
BLO = os.path.join(BL, 'out')
OT = os.path.join(OUT, 'tune')


def build(name, N, obs, seed):
    th = json.load(open(os.path.join(BLO, 'b5_theory.json')))[f'N{N}_k{KF}']
    if name in ('D1', 'P1', 'D1e', 'P1e'):
        import learners2
        mult = 1 if name.endswith('e') else 2; base = name[:2]
        j = json.load(open(os.path.join(learners2.SUM, f'{base}_N{N}_{obs}_k{KF}_s{seed}' + ('_x2' if mult == 2 else '') + '.json')))
        meta = dict(best_val_selection=j['best_val'], best_at=j['best_at'], train_episodes=j['episodes'],
                    train_episodes_total=int(j['episodes'].get('train', 0)),
                    budget_train=j['budget_train'], budget_mult=mult, finished=j.get('finished', False))
        assert j.get('finished', False), 'learner run not finished'
        return learners2.load(base, N, obs, KF, seed, mult), meta
    kind = name[:2]
    info = name.split('-')[1] if '-' in name else ('full' if obs == 'full' else 'blind')
    if kind == 'B1':
        tj = json.load(open(os.path.join(BLO, 'tune', f'B1_{info}_N{N}_k{KF}.json')))
        pol = Heur2('B1', N, KF, 'full', make_params('B1', info, tj['params']), th)
        meta = dict(params=tj['params'], src='round-1 tune', train_episodes_total=int(tj['episodes'].get('train', 0)))
    elif kind == 'B6':
        tj = json.load(open(os.path.join(OT, f'B6_full2_N{N}_k{KF}.json')))
        pol = Heur2('B6', N, KF, 'full', make_params2('B6', 'full', tj['params']), th)
        meta = dict(params=tj['params'], src='B6_full2', train_episodes_total=tj['episodes_train_total'])
    elif kind == 'B5' and info != 'belief':
        pol = Heur2('B5', N, KF, info, None, th); meta = dict(params=None, src='theory', train_episodes_total=0)
    elif info == 'belief':
        f = f'B5_belief2r_N{N}_k{KF}.json' if kind == 'B5' else f'{kind}_belief2_N{N}_k{KF}.json'
        tj = json.load(open(os.path.join(OT, f)))
        pol = Heur2(kind, N, KF, 'belief2', make_params2(kind, 'belief2', tj['params']), th)
        meta = dict(params=tj['params'], src=f, train_episodes_total=tj['episodes_train_total'])
    else:
        f = f'{kind}_{info}_N{N}_k{KF}.json'
        tj = json.load(open(os.path.join(OT, f)))
        pol = Heur2(kind, N, KF, info, make_params2(kind, info, tj['params']), th)
        meta = dict(params=tj['params'], src=f, train_episodes_total=tj['episodes_train_total'])
    return pol, meta


def main(mode, name, N, obs, seed):
    tag = f'{name}_N{N}_{obs}_k{KF}' + (f'_s{seed}' if seed is not None else '')
    pol, meta = build(name, N, obs, seed)
    pol = NoClock(pol)
    t0 = time.time(); e0 = dict(C.EPISODES)
    if mode == 'val':
        od = os.path.join(OUT, 'val2'); os.makedirs(od, exist_ok=True)
        m = evaluate(pol, N, obs, KF, split='val', n=n_val(N))
        m = {k: v for k, v in m.items() if k != 'episodes_counter'}
        e1 = dict(C.EPISODES)
        json.dump(dict(name=name, N=N, obs=obs, kfrac=KF, seed=seed, val=m, meta=meta,
                       episodes={k: e1[k] - e0[k] for k in e1}, wall_s=round(time.time() - t0, 1)),
                  open(os.path.join(od, tag + '.json'), 'w'), indent=1)
        print('val', tag, round(m['reward'], 2), flush=True)
        return
    assert mode == 'test2'
    assert name not in ('D1e', 'P1e'), 'E-budget learners are not final policies: no test2'
    assert os.path.exists(os.path.join(OUT, 'selection2.json')), 'selection must be fixed before test2'
    od = os.path.join(OUT, 'test2'); oa = os.path.join(OUT, 'test2_arrays')
    os.makedirs(od, exist_ok=True); os.makedirs(oa, exist_ok=True)
    fo = os.path.join(od, tag + '.json')
    assert not os.path.exists(fo), 'test2 already run for ' + tag
    open(fo + '.started', 'w').write(time.ctime())
    m, arr = evaluate(pol, N, obs, KF, split='test2', n=20000, return_arrays=True)
    e1 = dict(C.EPISODES)
    m = {k: v for k, v in m.items() if k != 'episodes_counter'}
    m['test2_episodes_this_run'] = e1['test2'] - e0['test2']
    np.savez_compressed(os.path.join(oa, tag + '.npz'), reward=arr['reward'], windows=arr['windows'].astype(np.float32),
                        wmax=arr['wmax'], **{k: arr[k] for k in C.COMPS})
    json.dump(dict(name=name, N=N, obs=obs, kfrac=KF, seed=seed, test2=m, meta=meta,
                   episodes={k: e1[k] - e0[k] for k in e1}, wall_s=round(time.time() - t0, 1)),
              open(fo, 'w'), indent=1)
    os.remove(fo + '.started')
    print('test2', tag, round(m['reward'], 2), round(m['reward_se'], 2), flush=True)


if __name__ == '__main__':
    if os.environ.get('FINAL2_RUNNER') != 'v2':
        print('final2.py: refused (set FINAL2_RUNNER=v2)', file=sys.stderr); sys.exit(3)
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]), a[3], int(a[4]) if len(a) > 4 else None)
