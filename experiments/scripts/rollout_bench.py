"""Rollout benchmark that prices information (10 stores, hidden status), added after review.
At each period, for every hub on which the base plan places no informative order and P(down) > 0.05, the policy compares placing and not
placing a probe of the rule's size. The value of each combination is estimated by simulation: the exogenous state is drawn from the current belief,
demand, losses and hub states are drawn forward for H periods with common random numbers, the base policy acts with its own updated belief, and the
fitted tables value the final stock. The information a probe returns therefore counts through the later decisions of the base policy.
usage: rollout_bench.py BASE(noprobe|rule) EPISODES M H NPROC [split]"""
import sys, os, json, time, multiprocessing as mp
import numpy as np
import eval_test4 as E, core as C
from planner3 import Kit, Planner
BASE, NE, M, H, NP = sys.argv[1], *map(int, sys.argv[2:6]); SPLIT = sys.argv[6] if len(sys.argv) > 6 else 'test4'; N = 10
O = os.path.expanduser('~/scv_route_a/envs/base/work/main/policy3/out/cma_N10_hidden_'); NT = C.net(N); G = NT.G; NST = 2 ** G; BITS = ((np.arange(NST)[:, None] >> np.arange(G)[None]) & 1).astype(bool)
def load(f):
    z = np.load(f); sl = z['sl'].astype(float); kit = Kit(N, bool(z['lump'])); v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2); pr = json.loads(str(z['probe']))
    pol = Planner(kit, v, 'hidden', probe=pr); pol.ctm = float(z['ctm']); return pol, v
def base_act(pol, I, f):
    """action of the base policy at stock I and belief f (B,3,2^G)"""
    pol.pdh = f.sum(1) @ pol.bits; q, X = pol.act(I, f.reshape(len(I), 1, -1)); return pol.add_probe(q) if pol.probe else q, X
def filt(pol, f, q, r): return pol.filt.predict(pol.filt.update(f, q, r))
cumP = np.cumsum(C.P_REG, 1); cumP[:, -1] = 1.0
def advance(reg, dn, U):
    r2 = (U[:, 0, None] > cumP[reg]).sum(1); shock = U[:, 1] < C.HC[r2]; return r2, np.where(dn, U[:, 2:] >= C.REC, (U[:, 2:] < C.HI[r2][:, None]) | shock[:, None])
def step(I, q, X, D, L, dn):
    out, inn, tr = C._ship(I, X, NT.CT); r = np.where(dn[:, NT.hub_of], 0.0, np.maximum(q - L, 0)); A = I - out + inn + r; s = np.minimum(D, A)
    return A - s, r, C.PRICE * s.sum(1) - C.COST * q.sum(1) - C.HOLD * I.sum(1) - C.PEN * (D - s).sum(1) - tr
def job(ep):
    t0 = time.time(); pol, v = load(O + ('n' if BASE == 'noprobe' else 'c') + '.npz'); ex = EX; k = ep; rng = np.random.default_rng([20261223, ep])
    if BASE == 'rule': rho, tau = pol.probe['rho'], pol.probe['tau']; keep = pol.probe
    else: rho, tau = json.loads(str(np.load(O + 'c.npz')['probe']))['rho'], None
    pol.filt.reset(1); f = np.array(pol.filt.prior, float); I = NT.I0[None].astype(float); tot = 0.0; nd = 0; diff = 0
    for t in range(ex.T):
        pr = pol.probe; pol.probe = None; q0, X0 = base_act(pol, I, f); pol.probe = pr; pd = (f.sum(1) @ pol.bits)[0]; sus = []; dflt = 0
        for g, (m, j) in enumerate(pol.pj):
            qp = np.ceil(rho * pol.kit.LS[m])
            if not (q0[0, m] >= qp).any() and pd[g] > 0.05: sus.append((j, float(np.ceil(rho * pol.kit.LS[j])))); dflt |= int(BASE == 'rule' and pd[g] > tau) << (len(sus) - 1)
        def withp(c):
            q = q0.copy()
            for i, (j, qp) in enumerate(sus):
                if c >> i & 1: q[0, j] = max(q[0, j], qp)
            return q
        c = dflt
        if sus and M:   # M = 0 runs the base policy only, used to check the pairing
            K = 2 ** len(sus); nd += 1; e = rng.choice(3 * NST, size=M, p=f[0].reshape(-1) / f[0].sum()); reg0, dn0 = e // NST, BITS[e % NST]
            Ds = C._mixture_draw(rng, (M, H, N), NT.size, C.DEM); Ls = C._mixture_draw(rng, (M, H, N), NT.size, C.LOSS); Us = rng.random((M, H, 2 + G))
            rep = lambda a: np.tile(a, (K,) + (1,) * (a.ndim - 1)); I1 = np.repeat(I, K * M, 0); fs = np.repeat(f, K * M, 0); reg, dn = rep(reg0), rep(dn0); val = np.zeros(K * M)
            q = np.concatenate([np.repeat(withp(x), M, 0) for x in range(K)]); X = np.repeat(X0, K * M, 0)
            for h in range(H):
                I1, r, rw = step(I1, q, X, rep(Ds[:, h]), rep(Ls[:, h]), dn); val += rw; fs = filt(pol, fs, q, r); reg, dn = advance(reg, dn, rep(Us[:, h]))
                if h < H - 1: q, X = base_act(pol, I1, fs)
            u = (dn * (1 << np.arange(G))).sum(1); es = reg * NST + u; Y = v.shape[2] - 1; val += sum(v[i, es, np.clip(np.rint(I1[:, i]).astype(int), 0, Y)] for i in range(N)); vm = val.reshape(K, M)
            # keep the base action unless the estimated improvement exceeds one standard error of the paired difference
            best = dflt; gain = 0.0
            for x in range(K):
                d = vm[x] - vm[dflt]; s = d.std(ddof=1) / M ** .5 if x != dflt else 0.0
                if d.mean() > max(gain, s): best, gain = x, d.mean()
            c = best; diff += c != dflt
        q = withp(c); I2, r, rw = step(I, q, X0, ex.D[k:k + 1, t], ex.L[k:k + 1, t], ex.down[k:k + 1, t]); f = filt(pol, f, q, r); I = I2
        if t >= ex.Tw: tot += rw[0]
    return ep, tot / ex.Ts, nd, diff, time.time() - t0
if __name__ == '__main__':
    assert NE <= 2000; EX = C.gen(N, 2000, 0, SPLIT)   # one chunk, the same paths as the first 2,000 stored episodes
    t0 = time.time(); name = f'rollout_N10_{BASE}_{SPLIT}_M{M}_H{H}'; res = []
    with mp.get_context('fork').Pool(NP) as p:
        for x in p.imap_unordered(job, range(NE)): res.append(x)
    res.sort(); r = np.array([x[1] for x in res]); np.savez_compressed(f'{E.OUT_A}/{name}.npz', reward=r, decisions=[x[2] for x in res], changed=[x[3] for x in res])
    print(name, NE, 'mean', round(r.mean(), 1), 'decisions/ep', np.mean([x[2] for x in res]), 'changed', np.mean([x[3] for x in res]), 'job s', round(np.mean([x[4] for x in res]), 1), 'wall', round(time.time() - t0), flush=True)
    if SPLIT == 'test4':
        for t in ('P3_refit', 'P3_refit_no_probe'):
            d = r - np.load(f'{E.OUT_A}/N10_hidden_{t}.npz')['reward'][:NE]; print('  minus', t, round(d.mean(), 1), 'se', round(d.std(ddof=1) / NE ** .5, 1), flush=True)
