"""Experiment 3c: probe x transshipment 2x2 for the learned policy, its untrained anchor and B6-belief, transport switched off INSIDE the policy.
Replaces the no-shipment cells of exp3b, which deleted the shipments after the orders had been computed from post-shipment stock.
Waits keep the recoveries cut off by a new closure or the end of the episode, for a Kaplan-Meier mean restricted to 52 periods.
Usage: python exp3c_policies.py N n_episodes split"""
import os, sys, json, time, multiprocessing as mp
HERE0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE0)
import eval_test3_local as E
from eval_test3_local import np, C, NoClock
from evaluate import chunk_size
N = int(sys.argv[1]); NE = int(sys.argv[2]); SPLIT = sys.argv[3]; NP = int(os.environ.get('NPROC', '100'))


def noship(pol):
    """switch transport off before orders are computed"""
    m = getattr(getattr(pol, 'b', pol), 'm', None)
    if m is not None:
        f = m.lp_rule
        def g(*a, **k): X, d1, h1, T = f(*a, **k); return X * 0.0, d1, h1 & False, T
        m.lp_rule = g
    else:
        f = pol._lp_keep
        def g(*a, **k): X, d1, h1, T = f(*a, **k); return X * 0.0, d1, h1 & False, T
        pol._lp_keep = g
    return pol


def base(kind, seed=None, anchor=False):
    pol, _ = E.build_policy(N, 'hidden', kind, seed)
    if anchor: getattr(pol, 'b', pol).m.zero_residual = True
    return pol


def km(d, c, H=52):
    """Kaplan-Meier mean of the wait restricted to H periods; d noticed waits, c censored waits"""
    S = 1.0; tot = 0.0
    for t in range(H):
        n = (d >= t).sum() + (c >= t).sum()
        if n: S *= 1 - (d == t).sum() / n
        tot += S
    return tot


def build():
    P = {}
    for s in range(5):
        P[f'learned_s{s}|noprobe'] = lambda s=s: base('shdpo2', s); P[f'learned_s{s}|probe'] = lambda s=s: base('shdpo2_probe', s)
    P['anchor|noprobe'] = lambda: base('shdpo2', 0, True); P['B6bel|noprobe'] = lambda: base('B6-belief')
    return P


KEYS = ('reward', 'rev', 'order', 'hold', 'pen', 'trans', 'order_down', 'order_up', 'unmet_up', 'unmet_down', 'ship_units',
        'hubup_periods', 'hubup_noorder', 'hubdown_periods', 'hubdown_ordered')


def run(job):
    tag, ship, c, lo, hi = job; pol = POLS[tag]()
    if not ship: pol = noship(pol)
    ex0 = C.gen(N, chunk_size(N), c, SPLIT); sl = slice(lo, hi)
    ex = C.Exo(ex0.N, ex0.loss, ex0.D[sl], ex0.L[sl], ex0.reg[sl], ex0.down[sl], None, ex0.split, ex0.Tw, ex0.Ts)
    env = C.VecEnv(ex, 0.0, 'hidden'); B = ex.B; pf = NoClock(pol); pf.reset(B, N)
    hub = ex.net.hub_of; G = ex.net.G; M = np.zeros((G, N)); M[hub, np.arange(N)] = 1
    acc = {k: np.zeros(B) for k in KEYS}; wait = np.full((B, G), -1); delays = []; cens = []
    for t in range(ex.T):
        a = pf(env.state()); q, X = a if isinstance(a, tuple) else (a, None)
        I = env.I.copy(); dn = ex.down_i[:, t]; dg = ex.down[:, t]
        out, inn, _ = C._ship(I, X, ex.net.CT) if X is not None else (np.zeros_like(I), np.zeros_like(I), 0)
        r = env.step(q, X); qq = r['q']; A = I - out + inn + r['deliv']; un = np.maximum(ex.D[:, t] - A, 0)
        if t > 0: wait = np.where(ex.down[:, t - 1] & ~dg, 0, wait)
        got = (r['deliv'] @ M.T) > 0; act = wait >= 0; fin = act & got & ~dg; cen = act & dg
        if t >= ex.Tw: delays.extend(wait[fin].tolist()); cens.extend(wait[cen].tolist())
        wait = np.where(fin | cen, -1, np.where(act, wait + 1, wait))
        if t >= ex.Tw:
            for k in ('reward', 'rev', 'order', 'hold', 'pen', 'trans'): acc[k] += r[k]
            acc['order_down'] += C.COST * (qq * dn).sum(1); acc['order_up'] += C.COST * (qq * ~dn).sum(1)
            acc['unmet_up'] += (un * ~dn).sum(1); acc['unmet_down'] += (un * dn).sum(1); acc['ship_units'] += out.sum(1)
            oh = (qq @ M.T) > 0
            acc['hubup_periods'] += (~dg).sum(1); acc['hubup_noorder'] += (~dg & ~oh).sum(1)
            acc['hubdown_periods'] += dg.sum(1); acc['hubdown_ordered'] += (dg & oh).sum(1)
    cens.extend(wait[wait >= 0].tolist())
    for k in acc: acc[k] /= ex.Ts
    return (tag, ship), acc, np.array(delays), np.array(cens)


if __name__ == '__main__':
    t0 = time.time(); POLS = build(); cs = chunk_size(N); jobs = []; step = max(2, int(np.ceil(NE / NP)))
    for c in range((NE + cs - 1) // cs):
        b = min(cs, NE - c * cs)
        for lo in range(0, b, step):
            for tag in POLS:
                for ship in (1, 0): jobs.append((tag, ship, c, lo, min(b, lo + step)))
    with mp.get_context('fork').Pool(NP) as pool: outs = pool.map(run, jobs, chunksize=1)
    arr = {}; res = dict(N=N, n=NE, split=SPLIT, cells={}, gains={})
    for tag in POLS:
        for ship in (1, 0):
            o = [x for x in outs if x[0] == (tag, ship)]; a = {k: np.concatenate([x[1][k] for x in o]) for k in KEYS}; d = np.concatenate([x[2] for x in o]); cn = np.concatenate([x[3] for x in o])
            arr[(tag, ship)] = a
            res['cells'][f"{tag}|{'ship' if ship else 'noship'}"] = dict({k: float(a[k].mean()) for k in KEYS}, resume_delay_mean=float(d.mean()),
                                                                     resume_delay_p90=float(np.percentile(d, 90)), resume_events=int(len(d)), censored=int(len(cn)), wait_km52=float(km(d, cn)))
    se = lambda x: [float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))]
    for fam in sorted({t.split('|')[0] for t in POLS if t.startswith('learned')}):
        g1 = arr[(fam + '|probe', 1)]['reward'] - arr[(fam + '|noprobe', 1)]['reward']; g0 = arr[(fam + '|probe', 0)]['reward'] - arr[(fam + '|noprobe', 0)]['reward']
        res['gains'][fam] = dict(with_ship=se(g1), no_ship=se(g0))
    res['wall'] = time.time() - t0
    json.dump(res, open(os.path.join(HERE0, 'out', f'exp3c_N{N}_{SPLIT}.json'), 'w'), indent=1)
    print('wall', round(res['wall']))
    for fam, g in res['gains'].items(): print(fam, 'gain ship %.1f +- %.1f | noship %.1f +- %.1f' % (*g['with_ship'], *g['no_ship']))
    print('%-28s %9s %7s %7s %8s %8s %8s %8s' % ('cell', 'reward', 'delay', 'p90', 'ord_down', 'trans', 'pen', 'up_noord'))
    for k, v in res['cells'].items(): print('%-28s %9.1f %7.2f %7.1f %8.1f %8.1f %8.1f %8.3f' % (k, v['reward'], v['resume_delay_mean'], v['resume_delay_p90'], v['order_down'], v['trans'], v['pen'], v['hubup_noorder'] / v['hubup_periods']))
