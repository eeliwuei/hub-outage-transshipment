"""Zero open-hub orders when the trigger fires, under the reported share-of-order policy, scored periods and all periods. usage: gaps2.py (inside an environment tree); writes out/zero_orders.json"""
import os, sys, json, multiprocessing as mp
NEP = int(os.environ.get('NEP', '1000')); sys.argv = [sys.argv[0], '10', '400', 'val']
import sel_hy as S
from sel_hy import *
so = json.load(open('out/sel_hy.json'))['selected']; pol = load('cma_N10_hidden_H', True)[0] if so == 'refit' else variant('cma_N10_hidden_' + so[0], float(so[2:]))
def job(a):
    c, lo, hi = a; ex0 = C.gen(10, chunk_size(10), c, 'val'); sl = slice(lo, hi); ex = C.Exo(ex0.N, ex0.loss, ex0.D[sl], ex0.L[sl], ex0.reg[sl], ex0.down[sl], None, ex0.split, ex0.Tw, ex0.Ts)
    z = np.zeros((2, 4), int); cur = [0]; o = type(pol).add_probe
    def wrap(q, *k):
        kit = pol.kit; q0 = q.copy(); r = o(pol, q, *k); keep = (pol.lam, pol.attr, pol.orf, pol.acc); pol.acc = None
        for g, (m, j) in enumerate(pol.pj):
            pd = pol.pdh[:, g]; go = np.nonzero(~(q0[:, m] >= np.ceil(.5 * kit.LS[m])[None]).any(1) & (pd > .1))[0]
            if not len(go): continue
            up = 1.0 - pol.bits[np.arange(kit.nE0) % (2 ** kit.G), g]; b = pol.bfit[go] * up[None, None]; b = b / b.sum(2, keepdims=True)
            x = pol._plan(np.ascontiguousarray(np.rint(pol.Icur[go]).astype(np.int32)), b, None, False)[0][:, m]; z[int(cur[0] >= ex.Tw)] += [(x == 0).sum(), x.size, (x == 0).all(1).sum(), len(go)]
        pol.lam, pol.attr, pol.orf, pol.acc = keep; return r
    pol.add_probe = wrap; env = C.VecEnv(ex, 0.0, 'hidden'); pf = NoClock(pol); pf.reset(ex.B, 10)
    for t in range(ex.T): cur[0] = t; q, X = pf(env.state()); env.step(q, X)
    return z
if __name__ == '__main__':
    cs = chunk_size(10); J = [(c, lo, min(cs, NEP - c * cs, lo + 25)) for c in range((NEP + cs - 1) // cs) for lo in range(0, min(cs, NEP - c * cs), 25)]
    with mp.get_context('fork').Pool(30) as p: z = sum(p.map(job, J, chunksize=1))
    r = dict(policy=so, episodes=NEP, **{k: dict(store_zero=float(v[0] / v[1]), all_stores_zero=float(v[2] / v[3]), hub_periods=int(v[3])) for k, v in (('scored', z[1]), ('all', z.sum(0)))}); json.dump(r, open('out/zero_orders.json', 'w'), indent=1); print(os.getcwd().split('/envs/')[1].split('/')[0], r)
