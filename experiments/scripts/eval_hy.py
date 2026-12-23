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


if __name__ == '__main__':
    t0 = time.time(); POLS = {}; meta = {}
    POLS['probe'], meta['probe'] = load(f'cma_N{N}_hidden_c', True)
    POLS['hybrid'], meta['hybrid'] = load(f'cma_N{N}_hidden_H', True); assert meta['hybrid']['form'] == 'scaled'
    POLS['noprobe_refit'], _ = load(f'cma_N{N}_hidden_n', False)
    cs = chunk_size(N); jobs = []; step = max(2, int(np.ceil(NE / NP)))
    for c in range((NE + cs - 1) // cs):
        b = min(cs, NE - c * cs)
        for lo in range(0, b, step):
            for tag in POLS: jobs.append((tag, c, lo, min(b, lo + step)))
    with mp.get_context('fork').Pool(NP) as pool: outs = pool.map(run, jobs, chunksize=1)
    arr = {}; res = dict(variant=C.VARIANT, N=N, n=NE, split=SPLIT, probe=meta['probe'], b6=meta.get('b6'), net=C.net(N).info(), G=int(POLS['probe'].kit.G), mutot=float(POLS['probe'].kit.nt.MUTOT), cells={})
    for tag in POLS:
        o = [x for x in outs if x[0] == tag]; a = {k: np.concatenate([x[1][k] for x in o]) for k in KEYS}; d = np.concatenate([x[2] for x in o]); arr[tag] = a
        res['cells'][tag] = dict({k: float(a[k].mean()) for k in KEYS}, resume_delay_mean=float(d.mean()) if len(d) else None,
                                 resume_delay_p90=float(np.percentile(d, 90)) if len(d) else None, resume_events=int(len(d)))
    rng = np.random.default_rng(0)
    def gain(a, b):
        x = arr[a]['reward'] - arr[b]['reward']; bs = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        return dict(mean=float(x.mean()), se=float(x.std(ddof=1) / np.sqrt(len(x))), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    res['rule_minus_scaled'] = gain('probe', 'hybrid'); res['scaled_minus_noprobe'] = gain('hybrid', 'noprobe_refit'); res['rule_minus_noprobe'] = gain('probe', 'noprobe_refit'); res['scaled_probe'] = meta['hybrid']
    old = json.load(open(os.path.join(HERE0, 'out', 'exp1.json' if SPLIT == 'val' else f'exp_{SPLIT}.json')))['cells']
    res['check'] = {t: res['cells'][t]['reward'] - old[t]['reward'] for t in ('probe', 'noprobe_refit')}
    json.dump(res, open(os.path.join(HERE0, 'out', 'exp_hy.json'), 'w'), indent=1); np.savez_compressed(os.path.join(HERE0, 'out', 'exp_hy.npz'), **{t: arr[t]['reward'] for t in arr})
    print('rule-scaled %.1f [%.1f, %.1f] scaled-noprobe %.1f rule-noprobe %.1f check %s' % (res['rule_minus_scaled']['mean'], *res['rule_minus_scaled']['ci95'], res['scaled_minus_noprobe']['mean'], res['rule_minus_noprobe']['mean'], res['check']))
