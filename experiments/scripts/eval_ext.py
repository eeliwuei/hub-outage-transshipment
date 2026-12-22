"""Arms added after review. usage: eval_ext.py N ARM [--n 20000] [--split test4] [--nw 40]
ARM: one_full | all_small | all_full   order size x number of stores, same trigger and tables as the probe rule (first refit)
     dpsim                             model-based probe with closed-hub loss (u - f) mu (orders and shipments decided together)
 one_mu | all_mu                       as above with an order of mean demand at one store or at every store
     scaled:C                          no probe: every store on a suspected hub orders C P(up) times its open-hub order (best no-probe tables)
     mis:KEY:ARM                       wrong filter: true process with rec0.05|rec0.20|haz2|haz0.5|none, policy unchanged, ARM p (best probe refit) | n (best no-probe refit)
     resume:T                          hub resumption at threshold T on the fixed best no-probe tables, transport multiplier kept"""
import sys, os, json, time, argparse, importlib.util
import numpy as np
import eval_test4 as E, core as C
from common2 import NoClock
ap = argparse.ArgumentParser(); ap.add_argument('N', type=int); ap.add_argument('arm'); ap.add_argument('--n', type=int, default=20000); ap.add_argument('--split', default='test4'); ap.add_argument('--nw', type=int, default=40)
a = ap.parse_args(); N = a.N; ROOT = os.path.expanduser('~/scv_route_a/envs/')
sp = importlib.util.spec_from_file_location('planner3_priced', ROOT + f'priced{N}/work/main/policy3/planner3.py'); P = importlib.util.module_from_spec(sp); sys.modules['planner3_priced'] = P; sp.loader.exec_module(P)

def dp_sim(kit, m, j, beta=0.99, G=2001):
    """as hub_dp, but a full order that meets a closed hub loses the lateral unit as well: loss (52 - f) mu instead of c mu"""
    nt = kit.nt; r = C.REC; h = float((C.PI_REG * (C.HC + (1 - C.HC) * C.HI)).sum()); c = C.COST; w = 9.0; u = C.PRICE + C.PEN
    oth = [i for i in range(kit.N) if i not in set(m.tolist())]; f = float(nt.CT[np.ix_(oth, m)].mean()); M_ = float(nt.mu[m].sum())
    pmf = kit.pL[j]; ks = np.arange(len(pmf)); cdf = np.cumsum(pmf); qs = np.arange(1, int(kit.LS[j]) + 1)
    eps = np.array([1 - cdf[x - 1] for x in qs]).clip(0, 1); aq = np.array([w * (np.maximum(x - ks, 0) * pmf).sum() - c * x for x in qs])
    p = np.linspace(0, 1, G); phi = lambda x: x * (1 - r) + (1 - x) * h; V = np.zeros(G)
    pz = p[:, None] + (1 - p[:, None]) * eps[None]; pt = np.where(pz > 0, p[:, None] / np.maximum(pz, 1e-300), 0.0)
    for _ in range(5000):
        QF = M_ * ((1 - p) * f - p * (u - f)) + beta * ((1 - p) * np.interp(h, p, V) + p * np.interp(1 - r, p, V)); QN = beta * np.interp(phi(p), p, V)
        QP = (1 - p[:, None]) * aq[None] - p[:, None] * c * qs[None] + beta * ((1 - p[:, None]) * (1 - eps[None]) * np.interp(h, p, V) + pz * np.interp(phi(pt), p, V))
        k = QP.argmax(1); Q = np.stack([QF, QN, QP.max(1)]); Vn = Q.max(0); d = np.abs(Vn - V).max(); V = Vn
        if d < 1e-6 * max(1, np.abs(V).max()): break
    return Q.argmax(0), qs[k].astype(float)

class Ext(P.Planner):
    def add_probe(self, q):
        p = self.probe; f = p.get('form') if p else None
        if f not in ('one_full', 'all_small', 'all_full', 'one_mu', 'all_mu', 'scaled'): return super().add_probe(q)
        kit = self.kit; q0 = q.copy(); keep = (self.lam, self.attr, self.orf, self.acc); self.acc = None
        for g, (m, j) in enumerate(self.pj):
            pd = self.pdh[:, g]; qp = np.ceil(p['rho'] * kit.LS[m]); go = np.nonzero(~(q0[:, m] >= qp[None]).any(1) & (pd > p['tau']))[0]
            if not len(go): continue
            add = np.tile(qp, (len(go), 1)).astype(float)
            if f in ('one_mu', 'all_mu'): add = np.maximum(add, np.ceil(kit.nt.mu[m])[None])
            if f in ('one_full', 'all_full', 'scaled'):
                up = 1.0 - self.bits[np.arange(kit.nE0) % (2 ** kit.G), g]; b = self.bfit[go] * up[None, None]; b = b / b.sum(2, keepdims=True)
                qo, _ = self._plan(np.ascontiguousarray(np.rint(self.Icur[go]).astype(np.int32)), b, None, False); add = np.maximum(add, qo[:, m]) if f != 'scaled' else np.ceil(p['c'] * (1 - pd[go])[:, None] * qo[:, m])
            if f in ('one_full', 'one_mu'): add = np.where(np.asarray(m)[None] == j, add, 0.0)
            q[np.ix_(go, m)] = np.maximum(q[np.ix_(go, m)], add)
        self.lam, self.attr, self.orf, self.acc = keep; return q

TRUE = dict(rec=C.REC, HI=C.HI.copy(), HC=C.HC.copy())
def load(kind, N):
    C.REC, C.HI, C.HC = TRUE['rec'], TRUE['HI'], TRUE['HC']; r = load_(kind, N)
    if a.arm.startswith('mis'):   # changed after the policy and its filter are built: only the simulated process differs
        k = a.arm.split(':')[1]
        if k.startswith('rec'): C.REC = float(k[3:])
        if k.startswith('haz'): C.HI = TRUE['HI'] * float(k[3:]); C.HC = TRUE['HC'] * float(k[3:])
    return r
def load_(kind, N):
    z = np.load(kind); sl = z['sl'].astype(float); kit = P.Kit(N, bool(z['lump'])); v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
    arm = a.arm
    if arm.startswith('resume'): t = float(arm.split(':')[1]); pr = dict(rho=t, kappa=1., tau=.1, form='all')
    elif arm == 'dpsim': pr = dict(rho=.49, kappa=1., tau=.1, form='dp')
    elif arm.startswith('scaled'): pr = dict(rho=.5, kappa=1., tau=.1, form='scaled', c=float(arm.split(':')[1]))
    elif arm.startswith('mis'): pr = json.loads(str(z['probe']))
    elif arm == 'rule': pr = json.loads(str(z['probe']))
    else: pr = dict(json.loads(str(z['probe'])), form=arm)
    pol = Ext(kit, v, 'hidden', probe=pr); pol.ctm = float(z['ctm'])
    if arm == 'dpsim': pol.dp = [dp_sim(kit, m, j) for m, j in pol.pj]
    return pol, dict(src=kind, probe=pr, ctm=pol.ctm)
E.build_policy = lambda N, obs, kind, seed=None: load(kind, N)
O = ROOT + {10: 'base', 20: 'b20'}[N] + f'/work/main/policy3/out/cma_N{N}_hidden_'; BN = O + 'n.npz' if N == 10 else ROOT + 'neutral20/work/main/policy3/out/cma_N20_hidden_Rn0.npz'
BP = ROOT + f'neutral{N}/work/main/policy3/out/cma_N{N}_hidden_' + {10: 'Vp1', 20: 'Rp0'}[N] + '.npz'
f = BN if a.arm.startswith(('resume', 'scaled')) or a.arm.endswith(':n') else BP if a.arm.endswith(':p') else O + 'c.npz'; t = f'N{N}_hidden_ext_{a.arm.replace(":", "")}'; t0 = time.time(); pol, meta = load(f, N)
if a.split == 'train':
    import multiprocessing as mp
    cs = 100; jobs = range((a.n + cs - 1) // cs)
    def one(k): return C.rollout(NoClock(load(f, N)[0]), C.gen(N, cs, 900000 + k, 'train'), 0.0, 'hidden')['reward']
    with mp.get_context('fork').Pool(a.nw) as pool: r = np.concatenate(pool.map(one, jobs))
    print('train', t, a.n, round(float(r.mean()), 1), round(time.time() - t0), 's', flush=True); sys.exit()
m, arr = E.run_parallel_test3(N, 'hidden', f, None, n=a.n, nw=a.nw)
np.savez_compressed(f'{E.OUT_A}/{t}.npz', reward=arr['reward'], windows=arr['windows'].astype(np.float32), wmax=arr['wmax'], **{k: arr[k] for k in C.COMPS})
json.dump(dict(tag=t, N=N, obs='hidden', split='test4', n=a.n, test3={k: v for k, v in m.items() if k != 'episodes_counter'}, meta=meta, wall_s=round(time.time() - t0, 1)), open(f'{E.OUT_J}/{t}.json', 'w'), indent=1)
print(t, round(m['reward'], 2), round(time.time() - t0), 's', flush=True)
