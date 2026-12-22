"""Evaluation of the refits made without transshipment (freight x 1000), on test4 paths. Run from the route_a directory of envs/nosh<N>.
usage: eval_nosh.py N TAG [NW]"""
import sys, os, json, time
import numpy as np
import eval_test4 as E, core as C, evaluate as EV
from planner3 import Kit, Planner
N = int(sys.argv[1]); TAG = sys.argv[2]; NW = int(sys.argv[3]) if len(sys.argv) > 3 else 20
P3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'policy3', 'out'); OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'nosh'); os.makedirs(OUT, exist_ok=True)
assert C.VARIANT and 'nosh' in json.dumps(C.VARIANT), C.VARIANT
def load(f):
    z = np.load(f); sl = z['sl'].astype(float); kit = Kit(N, bool(z['lump'])); v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
    pr = json.loads(str(z['probe'])); pol = Planner(kit, v, 'hidden', probe=pr); pol.ctm = float(z['ctm']); return pol, dict(probe=pr)
f = f'{P3}/cma_N{N}_hidden_{TAG}.npz'; pol, meta = load(f); assert (meta['probe'] is None) == (TAG[1] == 'n')
E.build_policy = lambda *a, **k: load(f)
t0 = time.time(); m, arr = E.run_parallel_test3(N, 'hidden', f, None, n=20000, nw=NW)
np.savez_compressed(f'{OUT}/N{N}_{TAG}.npz', reward=arr['reward'], **{k: arr[k] for k in C.COMPS})
print(N, TAG, 'reward', round(float(arr['reward'].mean()), 2), 'freight', round(float(arr['trans'].mean()), 4), 'max freight', float(arr['trans'].max()), round(time.time() - t0), 's', flush=True)
