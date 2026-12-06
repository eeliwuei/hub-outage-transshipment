"""Final evaluation of the policies added by the round-2 review repair (DESIGN_MAIN F2R). Same output files/format as final2.py.
usage: final2b.py val NAME N OBS [SEED] | final2b.py test2 NAME N OBS [SEED]
NAME: B6-belief (2E) | B6-belief-x3 | B5-belief-r1 (S-HDPO v2 anchor) | {B2,B3,B4}-{filter,detect,belief}-x3, B5-belief-x3 | {B2,B3,B4,B6}-x3 (full)
      | K1|K2|K3-{greedy,sampled} (N = 2, round-1 tables, SEED)
test2: only after out/selection2b.json exists and lists the tag in its test2 list; once per tag (existing out/test2/{tag}.json is refused)."""
import os, sys, json, time
from common2 import *
from evaluate import evaluate
from tune_heur import n_val
from policies import make_params
from pol2 import Heur2, make_params2
import pol2b
KF = 0.0; BLO = os.path.join(BL, 'out'); OT = os.path.join(OUT, 'tune')


def build(name, N, obs, seed):
    th = json.load(open(os.path.join(BLO, 'b5_theory.json')))[f'N{N}_k{KF}']
    J = lambda f: json.load(open(os.path.join(OT, f)))
    if name[0] == 'K':
        import kim
        base, mode = name.split('-'); typ = {'K1': 5, 'K2': 1, 'K3': 3}[base]
        j = json.load(open(kim.tabfile(typ, N, KF, seed).replace('.npz', '.json')))
        return kim.load_policy(typ, N, KF, seed, mode == 'greedy'), dict(src='round-1 tables', train_episodes_total=int(round(j['episode_equiv'])), train_periods=j['periods'])
    if name == 'B5-belief-r1':
        tj = json.load(open(os.path.join(BLO, 'tune', f'B5_belief_N{N}_k{KF}.json')))
        return Heur2('B5', N, KF, 'belief', make_params('B5', 'belief', tj['params']), th), dict(params=tj['params'], src='round-1 B5_belief (S-HDPO v2 anchor)', train_episodes_total=int(tj['episodes']['train']))
    if name.startswith('B6-belief'):
        tj = J(f"B6_belief{'3' if name.endswith('x3') else '2'}_N{N}_k{KF}.json")
        return pol2b.B6Bel(N, KF, np.array(tj['params']), th), dict(params=tj['params'], src=f"B6_belief{'3' if name.endswith('x3') else '2'}", train_episodes_total=tj['episodes_train_total'], unchanged=tj.get('unchanged', False))
    assert name.endswith('-x3')
    p = name[:-3].split('-'); kind = p[0]; info = p[1] if len(p) > 1 else 'full'
    i2 = 'belief2' if info == 'belief' else info
    tj = J(f'{kind}_{i2}x3_N{N}_k{KF}.json')
    return Heur2(kind, N, KF, i2, make_params2(kind, i2, tj['params']), th), dict(params=tj['params'], src=f'{kind}_{i2}x3', train_episodes_total=tj['episodes_train_total'], unchanged=tj['unchanged'])


def main(mode, name, N, obs, seed):
    tag = f'{name}_N{N}_{obs}_k{KF}' + (f'_s{seed}' if seed is not None else '')
    pol, meta = build(name, N, obs, seed)
    pol = NoClock(pol)
    t0 = time.time(); e0 = dict(C.EPISODES)
    if mode == 'val':
        m = evaluate(pol, N, obs, KF, split='val', n=n_val(N)); m = {k: v for k, v in m.items() if k != 'episodes_counter'}
        e1 = dict(C.EPISODES)
        json.dump(dict(name=name, N=N, obs=obs, kfrac=KF, seed=seed, val=m, meta=meta, episodes={k: e1[k] - e0[k] for k in e1}, wall_s=round(time.time() - t0, 1), added='F2R'),
                  open(os.path.join(OUT, 'val2', tag + '.json'), 'w'), indent=1)
        print('val', tag, round(m['reward'], 2), flush=True); return
    sel = json.load(open(os.path.join(OUT, 'selection2b.json')))
    assert tag in sel['test2_list'], 'not in the fixed test2 list: ' + tag
    fo = os.path.join(OUT, 'test2', tag + '.json')
    assert not os.path.exists(fo) and not os.path.exists(fo + '.started'), 'test2 already run/started for ' + tag
    open(fo + '.started', 'w').write(time.ctime())
    m, arr = evaluate(pol, N, obs, KF, split='test2', n=20000, return_arrays=True)
    e1 = dict(C.EPISODES); m = {k: v for k, v in m.items() if k != 'episodes_counter'}
    m['test2_episodes_this_run'] = e1['test2'] - e0['test2']
    np.savez_compressed(os.path.join(OUT, 'test2_arrays', tag + '.npz'), reward=arr['reward'], windows=arr['windows'].astype(np.float32), wmax=arr['wmax'], **{k: arr[k] for k in C.COMPS})
    json.dump(dict(name=name, N=N, obs=obs, kfrac=KF, seed=seed, test2=m, meta=meta, episodes={k: e1[k] - e0[k] for k in e1}, wall_s=round(time.time() - t0, 1), added='F2R'),
              open(fo, 'w'), indent=1)
    os.remove(fo + '.started'); print('test2', tag, round(m['reward'], 2), round(m['reward_se'], 2), flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]; main(a[0], a[1], int(a[2]), a[3], int(a[4]) if len(a) > 4 else None)
