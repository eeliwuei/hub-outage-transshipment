"""Experiment 1 evaluation inside one environment tree: planner with the probe (cma c), the same tables with the probe switched
off, and the planner refitted without the probe (cma n). Same validation episodes. usage: python exp1_eval.py N n_episodes split"""
import os, sys, json, time, multiprocessing as mp
HERE0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE0, '..', 'policy3'))
from planner3 import *
from common2 import NoClock
from evaluate import chunk_size
N = int(sys.argv[1]); NE = int(sys.argv[2]); SPLIT = sys.argv[3]; NP = int(os.environ.get('NPROC', '28'))


def load(nm, probe):
    z = np.load(os.path.join(OUT, nm + '.npz')); sl = z['sl'].astype(float)
    kit = Kit(N, bool(z['lump'])); v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
    pr = json.loads(str(z['probe'])) if probe else None
    pol = Planner(kit, v, 'hidden', probe=pr); pol.ctm = float(z['ctm']); return pol, pr


KEYS = ('reward', 'rev', 'order', 'hold', 'pen', 'trans', 'order_down', 'unmet', 'ship_units', 'hubup_periods', 'hubup_noorder', 'nprobe')


def run(job):
    tag, c, lo, hi = job; pol = POLS[tag]
    ex0 = C.gen(N, chunk_size(N), c, SPLIT); sl = slice(lo, hi)
    ex = C.Exo(ex0.N, ex0.loss, ex0.D[sl], ex0.L[sl], ex0.reg[sl], ex0.down[sl], None, ex0.split, ex0.Tw, ex0.Ts)
    env = C.VecEnv(ex, 0.0, 'hidden'); B = ex.B; pf = NoClock(pol); pf.reset(B, N)
    hub = ex.net.hub_of; G = ex.net.G; M = np.zeros((G, N)); M[hub, np.arange(N)] = 1
    acc = {k: np.zeros(B) for k in KEYS}; wait = np.full((B, G), -1); delays = []
    for t in range(ex.T):
        s = env.state(); b = pol.belief(s) if False else None
        q, X = pf(s); I = env.I.copy(); dn = ex.down_i[:, t]; dg = ex.down[:, t]
        out, inn, _ = C._ship(I, X, ex.net.CT); r = env.step(q, X); qq = r['q']
        if t > 0: wait = np.where(ex.down[:, t - 1] & ~dg, 0, wait)
        got = (r['deliv'] @ M.T) > 0; act = wait >= 0; fin = act & got & ~dg; cen = act & dg
        if t >= ex.Tw: delays.extend(wait[fin].tolist())
        wait = np.where(fin | cen, -1, np.where(act, wait + 1, wait))
        if t >= ex.Tw:
            for k in ('reward', 'rev', 'order', 'hold', 'pen', 'trans'): acc[k] += r[k]
            acc['order_down'] += C.COST * (qq * dn).sum(1); acc['unmet'] += r['unmet']; acc['ship_units'] += out.sum(1)
            oh = (qq @ M.T) > 0; acc['hubup_periods'] += (~dg).sum(1); acc['hubup_noorder'] += (~dg & ~oh).sum(1)
    for k in acc: acc[k] /= ex.Ts
    return tag, acc, np.array(delays)


def variant(nm, c):
    z = np.load(os.path.join(OUT, nm + '.npz')); sl = z['sl'].astype(float); kit = Kit(N, bool(z['lump'])); v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
    pol = Planner(kit, v, 'hidden', probe=dict(rho=c, kappa=1.0, tau=0.1, form='scaled')); pol.ctm = float(z['ctm']); return pol


def evaluate_all(pols, split, ne):
    global POLS, SPLIT
    POLS = pols; SPLIT = split; cs = chunk_size(N); jobs = []; step = max(2, int(np.ceil(ne / NP)))
    for c in range((ne + cs - 1) // cs):
        b = min(cs, ne - c * cs)
        for lo in range(0, b, step):
            for t in POLS: jobs.append((t, c, lo, min(b, lo + step)))
    with mp.get_context('fork').Pool(NP) as pool: outs = pool.map(run, jobs, chunksize=1)
    return {t: {k: np.concatenate([x[1][k] for x in outs if x[0] == t]) for k in KEYS} | {'delays': np.concatenate([x[2] for x in outs if x[0] == t])} for t in POLS}


if __name__ == '__main__':
    R = {}
    for t in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        a = load('cma_N10_hidden_c', True)[0]; a.probe = dict(a.probe, tau=t); b = load('cma_N10_hidden_H', True)[0]; b.probe = dict(b.probe, tau=t); R[f'rule_{t}'] = a; R[f'share_{t}'] = b
    o = {}
    for sp in ('train', 'val'):
        ar = evaluate_all(R, sp, NE)
        for k in ('rule', 'share'):
            for t in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5): x = ar[f'{k}_{t}']['reward'] - ar[f'{k}_0.1']['reward']; o[f'{sp}|{k}|{t}'] = [round(float(ar[f'{k}_{t}']['reward'].mean()), 1), round(float(x.mean()), 1), round(float(x.std(ddof=1) / len(x) ** .5), 1)]
    json.dump(o, open('out/tau_sweep.json', 'w'), indent=1); print(json.dumps(o))
