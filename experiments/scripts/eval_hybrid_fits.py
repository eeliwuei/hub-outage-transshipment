"""test4 (20,000 episodes) rewards of the repeated fits of scaled ordering. usage: eval_hybrid_fits.py N TAG [--nw 40]"""
import sys, os, json, time
TAG = sys.argv.pop(2)
from eval_hybrid import *
f = ROOT + f'hybrid{N}/work/main/policy3/out/cma_N{N}_hidden_{TAG}.npz'; pol, meta = load(f); assert meta['probe']['form'] == 'scaled'
E.build_policy = lambda *a, **k: load(f); m, arr = E.run_parallel_test3(N, 'hidden', f, None, n=20000, nw=NW); t = f'N{N}_hidden_hybrid_{TAG}'
np.savez_compressed(f'{E.OUT_A}/{t}.npz', reward=arr['reward'], windows=arr['windows'].astype(np.float32), wmax=arr['wmax'], **{k: arr[k] for k in C.COMPS})
json.dump(dict(tag=t, N=N, obs='hidden', split='test4', n=20000, test3={k: v for k, v in m.items() if k != 'episodes_counter'}, meta=meta), open(f'{E.OUT_J}/{t}.json', 'w'), indent=1); print(t, m['reward'], meta, flush=True)
