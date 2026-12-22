"""Hybrid benchmark: the planner without a separate probe, where every store on a suspected hub keeps ordering a tuned share c x P(up) of its open-hub order.
Evaluated on test4 (20,000 episodes paired with the stored policies). usage: eval_hybrid.py N [--nw 40]"""
import sys, os, json, time, importlib.util
import numpy as np
import eval_test4 as E, core as C
N = int(sys.argv[1]); NW = int(sys.argv[3]) if len(sys.argv) > 3 else 40; ROOT = os.path.expanduser('~/scv_route_a/envs/')
sp = importlib.util.spec_from_file_location('planner3_hybrid', ROOT + f'hybrid{N}/work/main/policy3/planner3.py'); P = importlib.util.module_from_spec(sp); sys.modules['planner3_hybrid'] = P; sp.loader.exec_module(P)
def load(f):
    z = np.load(f); sl = z['sl'].astype(float); kit = P.Kit(N, bool(z['lump'])); v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
    pr = json.loads(str(z['probe'])); pol = P.Planner(kit, v, 'hidden', probe=pr); pol.ctm = float(z['ctm']); return pol, dict(src=os.path.basename(f), probe=pr, ctm=pol.ctm)
if __name__ == '__main__':
    f = ROOT + f'hybrid{N}/work/main/policy3/out/cma_N{N}_hidden_H.npz'; pol, meta = load(f); assert meta['probe']['form'] == 'scaled'
    E.build_policy = lambda *a, **k: load(f); t0 = time.time(); m, arr = E.run_parallel_test3(N, 'hidden', f, None, n=20000, nw=NW); t = f'N{N}_hidden_hybrid'
    np.savez_compressed(f'{E.OUT_A}/{t}.npz', reward=arr['reward'], windows=arr['windows'].astype(np.float32), wmax=arr['wmax'], **{k: arr[k] for k in C.COMPS})
    json.dump(dict(tag=t, N=N, obs='hidden', split='test4', n=20000, test3={k: v for k, v in m.items() if k != 'episodes_counter'}, meta=meta), open(f'{E.OUT_J}/{t}.json', 'w'), indent=1)
    print(t, round(m['reward'], 2), meta, round(time.time() - t0), 's', flush=True)
