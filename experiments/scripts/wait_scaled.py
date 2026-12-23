"""Wait after a hub recovery and payments to closed hubs for the refitted planners and the policies that price information (validation split, as in the mechanism experiment).
usage: wait_exp34.py N n_episodes A8|A5 BEST_PROBE BEST_NOPROBE   (fits given as orig or e.g. R1)"""
import sys, os, json, time, importlib.util, multiprocessing as mp
import numpy as np
import eval_test4 as E, core as C
from common2 import NoClock
from evaluate import chunk_size
ROOT = os.path.expanduser('~/scv_route_a/envs/')
N = int(sys.argv[1]); NE = int(sys.argv[2]); a2, bp, bn = sys.argv[3:6]; NP = 45; SPLIT = 'val'
def mod(name, f):
    sp = importlib.util.spec_from_file_location(name, f); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m
P0 = sys.modules['planner3']
P1 = mod('planner3_priced', ROOT + f'priced{N}/work/main/policy3/planner3.py')
O = ROOT + {10: 'base', 20: 'b20'}[N] + f'/work/main/policy3/out/cma_N{N}_hidden_'; Q = ROOT + f'neutral{N}/work/main/policy3/out/cma_N{N}_hidden_'; S = ROOT + f'priced{N}/work/main/policy3/out/cma_N{N}_hidden_'
def load(M, f, probe='file'):
    z = np.load(f); sl = z['sl'].astype(float); kit = M.Kit(N, bool(z['lump'])); v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
    pol = M.Planner(kit, v, 'hidden', probe=json.loads(str(z['probe'])) if probe == 'file' else probe); pol.ctm = float(z['ctm']); return pol
g = lambda k, a: O + ('c' if a == 'p' else 'n') + '.npz' if k == 'orig' else Q + k[0] + a + k[1] + '.npz'
POLS = {'archived_probe': lambda: E.build_policy(N, 'hidden', 'policy3')[0], 'archived_noprobe': lambda: E.build_policy(N, 'hidden', 'P3_no_probe')[0], 'probe_orig': lambda: load(P0, g('orig', 'p')), 'noprobe_orig': lambda: load(P0, g('orig', 'n')), 'probe_best': lambda: load(P0, g(bp, 'p')), 'noprobe_best': lambda: load(P0, g(bn, 'n')),
        'P1': lambda: load(P1, g('orig', 'p'), dict(rho=.49, kappa=1., tau=.1, form='dp')), 'P2': lambda: load(P1, S + a2 + '.npz')}
PH = mod("planner3_hybrid", ROOT + f"hybrid{N}/work/main/policy3/planner3.py")
SEL = json.load(open(ROOT + f"hybrid{N}/work/main/route_a/out/sel_orig_{N}.json"))["selected"]
POLS = {"scaled_first": lambda: load(PH, ROOT + f"hybrid{N}/work/main/policy3/out/cma_N{N}_hidden_H.npz"), "scaled_selected": lambda: load(PH, ROOT + f"hybrid{N}/work/main/policy3/out/cma_N{N}_hidden_{SEL}.npz")}
def km(d, c, H=52):
    """Kaplan-Meier mean of the wait restricted to H periods; d noticed waits, c censored waits"""
    S = 1.0; tot = 0.0
    for t in range(H):
        n = (d >= t).sum() + (c >= t).sum()
        if n: S *= 1 - (d == t).sum() / n
        tot += S
    return tot
KEYS = ('reward', 'order', 'trans', 'pen', 'order_down')
def run(job):
    tag, c, lo, hi = job; pol = POLS[tag](); ex0 = C.gen(N, chunk_size(N), c, SPLIT); sl = slice(lo, hi)
    ex = C.Exo(ex0.N, ex0.loss, ex0.D[sl], ex0.L[sl], ex0.reg[sl], ex0.down[sl], None, ex0.split, ex0.Tw, ex0.Ts)
    env = C.VecEnv(ex, 0.0, 'hidden'); B = ex.B; pf = NoClock(pol); pf.reset(B, N); hub = ex.net.hub_of; G = ex.net.G; M = np.zeros((G, N)); M[hub, np.arange(N)] = 1
    acc = {k: np.zeros(B) for k in KEYS}; wait = np.full((B, G), -1); delays = []; cens = []
    for t in range(ex.T):
        a = pf(env.state()); q, X = a if isinstance(a, tuple) else (a, None); dn = ex.down_i[:, t]; dg = ex.down[:, t]; r = env.step(q, X)
        if t > 0: wait = np.where(ex.down[:, t - 1] & ~dg, 0, wait)
        got = (r['deliv'] @ M.T) > 0; act = wait >= 0; fin = act & got & ~dg; cen = act & dg
        if t >= ex.Tw: delays.extend(wait[fin].tolist()); cens.extend(wait[cen].tolist())
        wait = np.where(fin | cen, -1, np.where(act, wait + 1, wait))
        if t >= ex.Tw:
            for k in ('reward', 'order', 'trans', 'pen'): acc[k] += r[k]
            acc['order_down'] += C.COST * (r['q'] * dn).sum(1)
    return tag, {k: v / ex.Ts for k, v in acc.items()}, np.array(delays), np.array(cens + wait[wait >= 0].tolist())
if __name__ == '__main__':
    cs = chunk_size(N); step = max(2, int(np.ceil(NE / NP))); jobs = [(tag, c, lo, min(b, lo + step)) for c in range((NE + cs - 1) // cs) for b in [min(cs, NE - c * cs)] for lo in range(0, b, step) for tag in POLS]
    with mp.get_context('fork').Pool(NP) as p: outs = p.map(run, jobs, chunksize=1)
    res = {}
    for tag in POLS:
        o = [x for x in outs if x[0] == tag]; d = np.concatenate([x[2] for x in o]); cn = np.concatenate([x[3] for x in o])
        res[tag] = dict({k: round(float(np.concatenate([x[1][k] for x in o]).mean()), 1) for k in KEYS}, wait_mean=round(float(d.mean()), 2), wait_p90=float(np.percentile(d, 90)), counted=len(d), censored=len(cn), wait_km52=round(float(km(d, cn)), 2)); print(N, tag, res[tag], flush=True)
    json.dump(dict(selected=SEL, N=N, n=NE, split=SPLIT, P2=a2, best_probe=bp, best_noprobe=bn, cells=res), open(os.path.expanduser(f'~/scv_route_a/work/main/route_a/out/test4/wait_scaled_N{N}.json'), 'w'), indent=1)
