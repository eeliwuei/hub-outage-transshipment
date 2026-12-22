"""Experiment 4 evaluation: policies that price information, on test4 (20,000 episodes paired with the stored policies).
usage: eval_priced.py N P1|A8|A5 [--nw 40]"""
import sys, os, json, time, importlib.util
import numpy as np
import eval_test4 as E, core as C
ROOT = os.path.expanduser('~/scv_route_a/envs/')
N = int(sys.argv[1]); tag = sys.argv[2]; nw = int(sys.argv[4]) if len(sys.argv) > 4 else 40
sp = importlib.util.spec_from_file_location('planner3_priced', ROOT + f'priced{N}/work/main/policy3/planner3.py')
P = importlib.util.module_from_spec(sp); sys.modules['planner3_priced'] = P; sp.loader.exec_module(P)
def load(f, N):
    z = np.load(f); sl = z['sl'].astype(float); kit = P.Kit(N, bool(z['lump']))
    v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
    pr = dict(rho=.49, kappa=1., tau=.1, form='dp') if tag == 'P1' else json.loads(str(z['probe']))
    pol = P.Planner(kit, v, 'hidden', probe=pr); pol.ctm = float(z['ctm'])
    return pol, dict(src=f, probe=pr, ctm=pol.ctm)
E.build_policy = lambda N, obs, kind, seed=None: load(kind, N)
f = ROOT + (f'{ {10: "base", 20: "b20"}[N]}/work/main/policy3/out/cma_N{N}_hidden_c.npz' if tag == 'P1' else f'priced{N}/work/main/policy3/out/cma_N{N}_hidden_{tag}.npz')
t = f'N{N}_hidden_priced_{tag}'; t0 = time.time()
if os.path.exists(f'{E.OUT_J}/{t}.json'): sys.exit('exists ' + t)
pol, meta = load(f, N); assert meta['probe']['form'] == ('dp' if tag == 'P1' else 'all')
m, arr = E.run_parallel_test3(N, 'hidden', f, None, n=20000, nw=nw)
np.savez_compressed(f'{E.OUT_A}/{t}.npz', reward=arr['reward'], windows=arr['windows'].astype(np.float32), wmax=arr['wmax'], **{k: arr[k] for k in C.COMPS})
m = {k: v for k, v in m.items() if k != 'episodes_counter'}
json.dump(dict(tag=t, N=N, obs='hidden', split='test4', n=20000, test3=m, meta=meta, wall_s=round(time.time() - t0, 1)), open(f'{E.OUT_J}/{t}.json', 'w'), indent=1)
print(t, round(m['reward'], 2), round(time.time() - t0), 's', flush=True)
