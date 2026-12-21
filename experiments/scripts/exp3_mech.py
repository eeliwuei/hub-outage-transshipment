"""Experiment 3: where the probe gain comes from. No training. 2x2 on the same episodes:
probe on/off  x  transshipment allowed/blocked (blocked = transport cost multiplied by 1e3 inside the planner).
Usage: python exp3_mech.py N n_episodes split"""
import os, sys, json, time, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'policy3'))
from planner3 import *
from common2 import NoClock
from evaluate import chunk_size
N = int(sys.argv[1]); NE = int(sys.argv[2]); SPLIT = sys.argv[3]; NP = int(os.environ.get('NPROC', '100'))
P3 = os.path.join(HERE, '..', 'policy3', 'out')
CAND = {10: ['cma_N10_hidden_c', 'fit_N10_hidden_h'], 20: ['cma_N20_hidden_c', 'fit_N20_hidden_h'], 50: ['cma_N50_hidden_c', 'fit_N50_hidden_h']}


def info(nm):
    j = json.load(open(os.path.join(P3, nm + '.json')))
    if nm.startswith('cma'): return j['rec'][j['selected']]['train_eval'], j['rec'][j['selected']]['probe']
    h = [x for x in j['hist'] if x['it'] == j['best_it']][0]; p = j['args']['probe']
    return h['train_eval'], (json.loads(p) if p else None)


class Pol(Planner):
    def add_probe(self, q):
        q0 = q.copy(); q = super().add_probe(q); self.nprobe = (q > q0).sum(1).astype(float); self.qprobe = (q - q0).sum(1); return q


def build():
    nm = max([c for c in CAND[N] if os.path.exists(os.path.join(P3, c + '.json'))], key=lambda c: info(c)[0])
    z = np.load(os.path.join(P3, nm + '.npz')); sl = z['sl'].astype(float); kn = list(z['knots']) if 'knots' in z.files and len(z['knots']) else None
    kit = Kit(N, bool(z['lump']) if 'lump' in z.files else False, knots=kn); v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
    tabs = kit.tables(v); ctm = float(z['ctm']) if 'ctm' in z.files else 1.0; pr = info(nm)[1]; pols = {}
    for tag, probe, mult in (('probe_ship', pr, 1), ('noprobe_ship', None, 1), ('probe_noship', pr, 1e3), ('noprobe_noship', None, 1e3)):
        p = Pol(kit, v, 'hidden', probe=probe, tabs=tabs); p.ctm = ctm * mult; pols[tag] = p
    return nm, pr, pols


KEYS = ('reward', 'rev', 'order', 'hold', 'pen', 'trans', 'order_down', 'order_up', 'unmet_up', 'unmet_down', 'ship_units', 'ship_to_down',
        'ship_from_down', 'nprobe', 'qprobe', 'hubup_periods', 'hubup_noorder', 'hubdown_periods', 'hubdown_ordered')


def run(job):
    tag, c, lo, hi = job; pol = POLS[tag]
    ex0 = C.gen(N, chunk_size(N), c, SPLIT); sl = slice(lo, hi)
    ex = C.Exo(ex0.N, ex0.loss, ex0.D[sl], ex0.L[sl], ex0.reg[sl], ex0.down[sl], None, ex0.split, ex0.Tw, ex0.Ts)
    env = C.VecEnv(ex, 0.0, 'hidden'); B = ex.B; pf = NoClock(pol); pf.reset(B, N)
    hub = ex.net.hub_of; G = ex.net.G; M = np.zeros((G, N)); M[hub, np.arange(N)] = 1
    acc = {k: np.zeros(B) for k in KEYS}; pol.nprobe = np.zeros(B); pol.qprobe = np.zeros(B)
    # recovery -> first positive delivery on the hub; failure -> last period an order was paid into the down hub
    wait = np.full((B, G), -1); delays = []; pdn = []
    for t in range(ex.T):
        q, X = pf(env.state()); I = env.I.copy(); dn = ex.down_i[:, t]; dg = ex.down[:, t]
        out, inn, _ = C._ship(I, X, ex.net.CT); r = env.step(q, X); qq = r['q']; A = I - out + inn + r['deliv']; un = np.maximum(ex.D[:, t] - A, 0)
        if t > 0:
            rec = ex.down[:, t - 1] & ~dg; wait = np.where(rec, 0, wait)
        got = (r['deliv'] @ M.T) > 0; act = wait >= 0
        fin = act & got & ~dg; cen = act & dg
        if t >= ex.Tw: delays.extend(wait[fin].tolist())
        wait = np.where(fin | cen, -1, np.where(act, wait + 1, wait))
        if t >= ex.Tw:
            for k in ('reward', 'rev', 'order', 'hold', 'pen', 'trans'): acc[k] += r[k]
            acc['order_down'] += C.COST * (qq * dn).sum(1); acc['order_up'] += C.COST * (qq * ~dn).sum(1)
            acc['unmet_up'] += (un * ~dn).sum(1); acc['unmet_down'] += (un * dn).sum(1)
            acc['ship_units'] += out.sum(1); acc['ship_to_down'] += (inn * dn).sum(1); acc['ship_from_down'] += (out * dn).sum(1)
            acc['nprobe'] += pol.nprobe; acc['qprobe'] += pol.qprobe
            oh = (qq @ M.T) > 0
            acc['hubup_periods'] += (~dg).sum(1); acc['hubup_noorder'] += (~dg & ~oh).sum(1)
            acc['hubdown_periods'] += dg.sum(1); acc['hubdown_ordered'] += (dg & oh).sum(1)
            pdn.append(np.stack([pol.pdh[dg].mean() if dg.any() else np.nan, pol.pdh[~dg].mean()]))
    for k in acc: acc[k] /= ex.Ts
    return tag, acc, np.array(delays), np.nanmean(np.array(pdn), 0)


if __name__ == '__main__':
    t0 = time.time(); nm, pr, POLS = build(); cs = chunk_size(N); jobs = []
    step = max(2, int(np.ceil(NE / NP)))
    for c in range((NE + cs - 1) // cs):
        b = min(cs, NE - c * cs)
        for lo in range(0, b, step):
            for tag in POLS: jobs.append((tag, c, lo, min(b, lo + step)))
    with mp.get_context('fork').Pool(NP) as pool: outs = pool.map(run, jobs, chunksize=1)
    res = dict(N=N, n=NE, split=SPLIT, policy=nm, probe=pr, wall=None, cells={})
    arr = {}
    for tag in POLS:
        o = [x for x in outs if x[0] == tag]; a = {k: np.concatenate([x[1][k] for x in o]) for k in KEYS}; d = np.concatenate([x[2] for x in o]); arr[tag] = a
        res['cells'][tag] = dict({k: float(a[k].mean()) for k in KEYS}, reward_se=float(a['reward'].std(ddof=1) / np.sqrt(len(a['reward']))),
                                 resume_delay_mean=float(d.mean()), resume_delay_p90=float(np.percentile(d, 90)), resume_events=int(len(d)),
                                 belief_when_down=float(np.nanmean([x[3][0] for x in o])), belief_when_up=float(np.nanmean([x[3][1] for x in o])))
    def diff(a, b):
        x = arr[a]['reward'] - arr[b]['reward']; return [float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))]
    res['probe_gain_with_ship'] = diff('probe_ship', 'noprobe_ship'); res['probe_gain_no_ship'] = diff('probe_noship', 'noprobe_noship')
    x = (arr['probe_ship']['reward'] - arr['noprobe_ship']['reward']) - (arr['probe_noship']['reward'] - arr['noprobe_noship']['reward'])
    res['interaction'] = [float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))]; res['wall'] = time.time() - t0
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True); json.dump(res, open(os.path.join(HERE, 'out', f'exp3_N{N}_{SPLIT}.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))
