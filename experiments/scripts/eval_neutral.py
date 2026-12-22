"""Experiment 3 evaluation: neutral-start refits on test4 (20,000 episodes paired with the stored policies).
usage: eval_neutral.py check N | run N TAG [--nw 40]    TAG = <R|V><p|n><seed>"""
import sys, os, json, time
import numpy as np
import eval_test4 as E, core as C, evaluate as EV
from common2 import NoClock
from planner3 import Kit, Planner
ROOT = os.path.expanduser('~/scv_route_a/envs/')
def load(f, N):
    z = np.load(f); sl = z['sl'].astype(float); kit = Kit(N, bool(z['lump']))
    v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
    pr = json.loads(str(z['probe'])); pol = Planner(kit, v, 'hidden', probe=pr); pol.ctm = float(z['ctm'])
    return pol, dict(src=f, probe=pr, ctm=pol.ctm)
def path(N, tag): return ROOT + f'neutral{N}/work/main/policy3/out/cma_N{N}_hidden_{tag}.npz'
E.build_policy = lambda N, obs, kind, seed=None: load(kind, N)
N = int(sys.argv[2])
if sys.argv[1] == 'check':
    env = {10: 'base', 20: 'b20'}[N]; cs = EV.chunk_size(N)
    for a, t in (('c', 'P3_refit'), ('n', 'P3_refit_no_probe')):
        pol, m = load(ROOT + f'{env}/work/main/policy3/out/cma_N{N}_hidden_{a}.npz', N)
        r = C.rollout(NoClock(pol), C.gen(N, cs, 0, split='test4', loss='persistent'), 0.0, 'hidden')['reward']
        s = np.load(E.OUT_A + f'/N{N}_hidden_{t}.npz')['reward'][:cs]
        print(N, t, 'n', cs, 'max abs diff', float(np.abs(r - s).max()), 'mean', float(r.mean()))
else:
    tag = sys.argv[3]; nw = int(sys.argv[5]) if len(sys.argv) > 5 else 40; f = path(N, tag); t = f'N{N}_hidden_neutral_{tag}'; t0 = time.time()
    if os.path.exists(f'{E.OUT_J}/{t}.json'): sys.exit('exists ' + t)
    pol, meta = load(f, N); assert (meta['probe'] is None) == (tag[1] == 'n')
    m, arr = E.run_parallel_test3(N, 'hidden', f, None, n=20000, nw=nw)
    np.savez_compressed(f'{E.OUT_A}/{t}.npz', reward=arr['reward'], windows=arr['windows'].astype(np.float32), wmax=arr['wmax'], **{k: arr[k] for k in C.COMPS})
    m = {k: v for k, v in m.items() if k != 'episodes_counter'}
    json.dump(dict(tag=t, N=N, obs='hidden', split='test4', n=20000, test3=m, meta=meta, wall_s=round(time.time() - t0, 1)), open(f'{E.OUT_J}/{t}.json', 'w'), indent=1)
    print(t, round(m['reward'], 2), round(time.time() - t0), 's', flush=True)
