"""Allocation of a fixed test quantity on frozen tables. Every arm uses the tables, trigger, shipments and informative-order test of the probe rule.
one:M    the rule's store orders M times the rule's quantity
split:M  the same total, divided over all stores of the hub in proportion to mean demand (whole units, largest remainder)
rand:1   the rule's quantity at a store of the hub drawn at random each time
dem:m    hubs with exactly m stores use the share-of-demand rule (share SHARE), the others the probe rule; dem:0 switches every hub
usage, inside an environment tree: python ablate.py N n_episodes split out_name arm [arm ...]"""
import sys, os, json, time
A = sys.argv[:]; sys.argv = [A[0], A[1], A[2], A[3]]
import sel_new as S
from sel_new import np, C, mp, OUT, NoClock, chunk_size, Kit, Planner
C.SPLIT_ID.setdefault('test4', 7); C.EPISODES.setdefault('test4', 0)   # older copies of the simulator do not list the fourth test split
N, NE, SPLIT, NAME, ARMS = int(A[1]), int(A[2]), A[3], A[4], A[5:]; NP = int(os.environ.get('NPROC', '28')); SHARE = float(os.environ.get('SHARE', '0.8'))


def largest_remainder(total, w):
    x = total * w / w.sum(); k = np.floor(x + 1e-9); r = int(round(total - k.sum())); k[np.argsort(-(x - k), kind='stable')[:r]] += 1; return k


class Abl(Planner):
    kind, par = 'one', 1.0

    def add_probe(self, q):
        p = self.probe; kit = self.kit; q0 = q.copy(); mu = np.asarray(kit.nt.mu, float)
        for g, (m, j) in enumerate(self.pj):
            pd = self.pdh[:, g]; qp = float(np.ceil(p['rho'] * kit.LS[j]))
            if self.kind == 'dem' and self.par in (0, len(m)):
                go = np.nonzero(~(q0[:, m] >= np.ceil(0.5 * kit.LS[m])[None]).any(1) & (pd > p['tau']))[0]; add = np.ceil(SHARE * (1 - pd[go])[:, None] * mu[m][None])
            else:
                iv = (1 - pd) * p['kappa'] * mu[m].sum(); go = np.nonzero(~(q0[:, m] >= np.ceil(p['rho'] * kit.LS[m])[None]).any(1) & (pd > p['tau']) & (iv > C.COST * qp))[0]
                add = np.zeros((len(go), len(m)))
                if self.kind == 'split': add[:] = largest_remainder(self.par * qp, mu[m])
                elif self.kind == 'rand': add[np.arange(len(go)), self.rng.integers(0, len(m), len(go))] = qp
                else: add[:, np.nonzero(m == j)[0][0]] = qp * (self.par if self.kind == 'one' else 1.0)
            if len(go):
                new = np.maximum(q[np.ix_(go, m)], add); self.units += (new - q[np.ix_(go, m)]).sum(); self.events += len(go); q[np.ix_(go, m)] = new
        return q


def build(arm):
    pol, _ = S.load(f'cma_N{N}_hidden_c', True); pol.__class__ = Abl; k, v = arm.split(':'); pol.kind = k; pol.par = float(v); pol.units = 0.0; pol.events = 0; pol.rng = np.random.default_rng(0); return pol


def run(job):
    arm, c, lo, hi = job; pol = POLS[arm]; pol.units = 0.0; pol.events = 0; pol.rng = np.random.default_rng([c, lo]); t, a, d = S.run(job); return t, c, lo, a, d, pol.units, pol.events


if __name__ == '__main__':
    t0 = time.time(); POLS = {a: build(a) for a in ARMS}; S.POLS = POLS; S.SPLIT = SPLIT; cs = chunk_size(N); step = 50
    jobs = [(a, c, lo, min(min(cs, NE - c * cs), lo + step)) for c in range((NE + cs - 1) // cs) for lo in range(0, min(cs, NE - c * cs), step) for a in ARMS]
    with mp.get_context('fork').Pool(NP) as pool: o = pool.map(run, jobs, chunksize=1)
    o.sort(key=lambda x: (x[1], x[2])); arr = {a: {k: np.concatenate([x[3][k] for x in o if x[0] == a]) for k in S.KEYS} for a in ARMS}
    hubs = np.bincount(C.net(N).hub_of).tolist(); res = dict(N=N, n=NE, split=SPLIT, variant=C.VARIANT, stores_per_hub=hubs, share=SHARE, arms={})
    for a in ARMS:
        d = np.concatenate([x[4] for x in o if x[0] == a]); u = sum(x[5] for x in o if x[0] == a); e = sum(x[6] for x in o if x[0] == a)
        res['arms'][a] = dict(reward=float(arr[a]['reward'].mean()), wait=float(d.mean()), order_down=float(arr[a]['order_down'].mean()), units_per_trigger=float(u / max(e, 1)), triggers=int(e))
    res['wall'] = time.time() - t0; json.dump(res, open(f'out/{NAME}.json', 'w'), indent=1); np.savez_compressed(f'out/{NAME}.npz', **{a: arr[a]['reward'] for a in ARMS}); print(NAME, hubs, {a: round(v['reward'], 1) for a, v in res['arms'].items()}, round(res['wall']), 's', flush=True)
