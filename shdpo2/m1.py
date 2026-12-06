"""M1 (round-2 plan Sec. 3): pooled Lundberg buffer for a pooling neighbourhood, and its brute-force check.

DERIVATION (zero supply lead, zero lateral lead, kfrac = 0, the primary cells)
Outage of hub g in regime r. Shortfall process of the neighbourhood: sum_{i in g} D_i per period, covered by the own
stock of g's retailers and by shipments of the up retailers j outside g, weighted by the spill kernel kappa_gj (T7.1,
0.708 for every cross-hub pair at lead 0, 0 within a hub; theory.py).
(i) Pooled part. An up donor ships from its beginning stock and re-orders in the same period with zero lead, so after
    the onset period the pool is refilled every period: the donors' per-period capacity (their target levels, which the
    anchor B5 raises by the receivers' targets T_i once the outage is seen) is renewed, the pooled drain has no
    cumulative part, and the Lundberg exponent of the pooled drain is infinite (ruin in the pooled walk can only happen
    in the first period). What remains of the "neighbourhood stock exhausted" event is the ONSET period: the receivers
    meet demand from their own leftover plus the donors' leftover stock of the previous (calm) period. A buffer unit is
    needed with probability lambda_g(r) (onset of an isolated outage of g next period) and then saves
    v = p + pen - c = 42 if the onset shortfall exceeds its depth, so the network buffer B_r solves
        h = v * sum_g lambda_g(r) * omega_g * P( Z_g > omega_g B_r ),      (B_r = 0 if the right side < h at B = 0)
    Z_g = sum_{i in g} D_i - sum_{i in g} I_i - sum_{j not in g} kappa_gj I_j   (onset shortfall of g, calm leftovers
    I_i = (S_i - L_i - D'_i)^+ under the anchor levels S_i = nv_i + Y_r mu_i / mu_net), omega_g = share of a buffer
    allocated by mu that reaches g = (mu_g + sum_{j not in g} kappa_gj mu_j) / mu_net.
    lambda_g(r) = sum_r' P_REG[r, r'] HI[r'] (1 - HC[r']) (isolated failure of one hub), so lambda_eff(r) =
    sum_g lambda_g omega_g is the plan's "sum_j kappa_ij lambda_j".
(ii) Common-shock part. All hubs down: no pool, the isolated (network) Lundberg buffer of the joint outage applies.
    That is exactly B5's Y_r (baselines/theory.py), which the anchor already holds, so M1 ADDS B_r to the anchor.
    The plan's mixture "isolated x P(common | outage) + pooled x rest" is the sum Y_r + B_r here, because the two
    parts protect against disjoint onset events (common shock vs isolated hub failure) with their own hazards.
Z_g has no closed form (sum of truncated differences); its law is computed by Monte Carlo from the exact pmfs
(2e5 independent draws per hub, no policy simulation).

BRUTE-FORCE CHECK: B5 (full obs) with Y_r replaced by Y_r + b_r (b_r a per-regime scalar network buffer, allocated by
mu), coordinate search over b on train paths, optimum and M1 prediction re-evaluated on val. -> out/m1_check.json.
If the empirical optimum disagrees with M1, train2.py uses the empirical buffer (out/m1_buffer.json 'used').

    python m1.py theory          -> out/m1_theory.json
    python m1.py brute N         -> out/m1_brute_N{N}.json
    python m1.py summary         -> out/m1_check.json, out/m1_buffer.json
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'env')); sys.path.insert(0, os.path.join(HERE, '..', 'baselines'))
import core as C
from policies import Heur, NetInfo
from filter import mixture_pmf
import importlib.util as _iu
_sp = _iu.spec_from_file_location("shdpo_theory", os.path.join(HERE, "theory.py")); TH = _iu.module_from_spec(_sp); _sp.loader.exec_module(TH)   # shdpo theory (baselines/theory.py is also named theory)
from evaluate import evaluate
from tune_heur import n_val

OUT = os.path.join(HERE, 'out')
V = C.PRICE + C.PEN - C.COST


def b5th(N, kf=0.0):
    return json.load(open(os.path.join(HERE, '..', 'baselines', 'out', 'b5_theory.json')))[f'N{N}_k{kf}']


def lam_isolated():
    return C.P_REG @ (C.HI * (1 - C.HC))


def m1_theory(N, kf=0.0, ndraw=200_000, seed=0):
    ni = NetInfo(N, kf); nt = ni.nt; th = b5th(N, kf)
    kap = TH.retailer_theory(N, kf)['kappa']
    rng = np.random.default_rng(seed)
    pD = [mixture_pmf(s, C.DEM) for s in nt.size]; pL = [mixture_pmf(s, C.LOSS) for s in nt.size]
    draw = lambda p: rng.choice(len(p), ndraw, p=p / p.sum()).astype(float)
    lam = lam_isolated(); out = dict(N=N, G=nt.G, lambda_isolated=lam.tolist(), kappa_cross=float(kap[kap > 0].max()) if (kap > 0).any() else 0.0)
    D = np.stack([draw(p) for p in pD], 1); Dp = np.stack([draw(p) for p in pD], 1); L = np.stack([draw(p) for p in pL], 1)
    Bs = []; info = []
    for r in range(3):
        S = ni.nv + th['Y'][r] * ni.mu / ni.mu.sum()
        I = np.maximum(S - L - Dp, 0.0)
        Zs, om = [], []
        for g in range(nt.G):
            ing = nt.hub_of == g
            kg = np.array([kap[np.where(ing)[0][0], j] for j in range(N)])     # kappa from hub g to retailer j
            Z = D[:, ing].sum(1) - I[:, ing].sum(1) - (I * kg[None]).sum(1)
            Zs.append(Z); om.append((ni.mu[ing].sum() + (kg * ni.mu).sum()) / ni.mu.sum())
        om = np.array(om)
        rhs = lambda B: V * sum(lam[r] * om[g] * (Zs[g] > om[g] * B).mean() for g in range(nt.G))
        if rhs(0.0) <= C.HOLD:
            B = 0.0
        else:
            lo, hi = 0.0, 50.0 * ni.mu.sum()
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if rhs(mid) > C.HOLD: lo = mid
                else: hi = mid
            B = 0.5 * (lo + hi)
        Bs.append(B)
        info.append(dict(r=r, lambda_eff=float(lam[r] * om.sum()), v_lambda_eff=float(V * lam[r] * om.sum()), rhs0=float(rhs(0.0)),
                         omega=om.tolist(), P_Z_pos=[float((Z > 0).mean()) for Z in Zs], EZpos=[float(np.maximum(Z, 0).mean()) for Z in Zs]))
    out.update(B=Bs, B_over_mu_net=[b / ni.mu.sum() for b in Bs], Y_B5=th['Y'], per_regime=info, mu_net=float(ni.mu.sum()))
    return out


# ------------------------------------------------------------------------------------------- brute force
def b5_with(N, b, kf=0.0):
    th = dict(b5th(N, kf)); th['Y'] = (np.asarray(th['Y']) + np.asarray(b)).tolist()
    return Heur('B5', N, kf, 'full', None, th)


class TrainSet:
    def __init__(self, N, n, seed0=9_000_000):
        cs = 1000 if N <= 20 else 500
        self.ex = [C.gen(N, cs, seed0 + c, 'train') for c in range((n + cs - 1) // cs)]

    def eval(self, pol, kf=0.0):
        return float(np.concatenate([C.rollout(pol, e, kf, 'full')['reward'] for e in self.ex]).mean())


def brute(N, kf=0.0, ntrain=2000):
    t0 = time.time(); e0 = dict(C.EPISODES)
    ts = TrainSet(N, ntrain); mu_net = C.net(N).MUTOT; Y = np.asarray(b5th(N, kf)['Y'])
    grid_pos = np.array([0, .025, .05, .075, .1, .15, .2, .25, .3, .4, .5, .6, .8, 1.0, 1.25, 1.5, 2.0]) * mu_net
    hist = []; cache = {}

    def f(b):
        k = tuple(np.round(b, 6))
        if k not in cache:
            cache[k] = ts.eval(b5_with(N, b, kf)); hist.append(dict(b=list(k), train=cache[k]))
        return cache[k]

    b = np.zeros(3); best = f(b)
    for sweep in range(3):
        changed = False
        for r in (2, 1, 0):
            grid = np.r_[-Y[r] * np.array([1.0, .75, .5, .25]), grid_pos] if Y[r] > 0 else grid_pos
            for v in grid:
                bb = b.copy(); bb[r] = v; fv = f(bb)
                if fv > best + 1e-9: best, b, changed = fv, bb, True
        # local refinement around the optimum (half steps)
        for r in (2, 1, 0):
            for dv in (-.05, -.025, .025, .05):
                bb = b.copy(); bb[r] = max(b[r] + dv * mu_net, -Y[r]); fv = f(bb)
                if fv > best + 1e-9: best, b, changed = fv, bb, True
        if not changed: break
    res = dict(N=N, kfrac=kf, ntrain=ntrain, b_opt=b.tolist(), b_opt_over_mu_net=(b / mu_net).tolist(), train_opt=best,
               train_anchor=f(np.zeros(3)), n_evals=len(cache), hist=hist, wall_s=round(time.time() - t0, 1),
               episodes={k: C.EPISODES[k] - e0[k] for k in C.EPISODES})
    th = json.load(open(os.path.join(OUT, 'm1_theory.json')))[f'N{N}_k{kf}']
    bm = np.asarray(th['B'])
    res['train_m1'] = f(bm)
    nv = n_val(N)
    for name, bb in (('anchor', np.zeros(3)), ('brute', b), ('m1', bm)):
        m = evaluate(b5_with(N, bb, kf), N, 'full', kf, split='val', n=nv, return_arrays=True)[1]['reward']
        res[f'val_{name}'] = float(m.mean()); res[f'val_{name}_arr'] = m
    for name in ('brute', 'm1'):
        d = res[f'val_{name}_arr'] - res['val_anchor_arr']
        res[f'val_{name}_minus_anchor'] = float(d.mean()); res[f'val_{name}_minus_anchor_se'] = float(d.std(ddof=1) / np.sqrt(len(d)))
    d = res['val_brute_arr'] - res['val_m1_arr']
    res['val_brute_minus_m1'] = float(d.mean()); res['val_brute_minus_m1_se'] = float(d.std(ddof=1) / np.sqrt(len(d)))
    for name in ('anchor', 'brute', 'm1'): del res[f'val_{name}_arr']
    res['episodes'] = {k: C.EPISODES[k] - e0[k] for k in C.EPISODES}; res['wall_s'] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(OUT, f'm1_brute_N{N}.json'), 'w'), indent=1)
    print({k: v for k, v in res.items() if k != 'hist'}, flush=True)


def summary():
    th = json.load(open(os.path.join(OUT, 'm1_theory.json')))
    chk = dict(theory=th, brute={}, verdict={})
    used = {}
    for N in (10, 20):
        f = os.path.join(OUT, f'm1_brute_N{N}.json')
        if not os.path.exists(f): continue
        b = json.load(open(f)); b = {k: v for k, v in b.items() if k != 'hist'}
        chk['brute'][f'N{N}'] = b
        # M1 is "right" if its val reward is within 2 SE of the brute-force optimum (paired) or better
        ok = b['val_brute_minus_m1'] <= 2 * b['val_brute_minus_m1_se']
        chk['verdict'][f'N{N}'] = dict(m1_B=th[f'N{N}_k0.0']['B'], brute_b=b['b_opt'],
                                       val_gap_brute_minus_m1=b['val_brute_minus_m1'], se=b['val_brute_minus_m1_se'],
                                       m1_ok=bool(ok))
    allok = all(v['m1_ok'] for v in chk['verdict'].values()) if chk['verdict'] else False
    chk['m1_used'] = allok
    for k, t in th.items():
        N = t['N']
        if not allok and f'N{N}' in chk['brute']:
            used[k] = dict(used=chk['brute'][f'N{N}']['b_opt'], source='empirical brute force (train), M1 rejected')
        elif not allok and chk['brute']:
            # M1 rejected: cells without a brute-force check (N = 2, 50) get the mean empirical buffer per unit of
            # network mean demand of the checked cells (N = 10, 20), times mu_net of this N
            rat = np.mean([np.asarray(v['b_opt_over_mu_net']) for v in chk['brute'].values()], 0)
            used[k] = dict(used=(rat * t['mu_net']).tolist(), source='empirical b/mu_net of N=10,20 (mean) x mu_net; M1 rejected, no brute force at this N')
        elif not allok:
            used[k] = dict(used=t['B'], source='M1 (no brute-force check available)')
        else:
            used[k] = dict(used=t['B'], source='M1')
    chk['used'] = used
    json.dump(chk, open(os.path.join(OUT, 'm1_check.json'), 'w'), indent=1)
    json.dump(used, open(os.path.join(OUT, 'm1_buffer.json'), 'w'), indent=1)
    print(json.dumps(chk['verdict'], indent=1), 'm1_used', allok)


if __name__ == '__main__':
    if sys.argv[1] == 'theory':
        res = {}
        for N in (2, 10, 20, 50):
            res[f'N{N}_k0.0'] = m1_theory(N); print(N, res[f'N{N}_k0.0']['B'], res[f'N{N}_k0.0']['B_over_mu_net'], flush=True)
            print('   ', [(x['v_lambda_eff'], x['rhs0']) for x in res[f'N{N}_k0.0']['per_regime']])
        json.dump(res, open(os.path.join(OUT, 'm1_theory.json'), 'w'), indent=1)
    elif sys.argv[1] == 'brute':
        brute(int(sys.argv[2]))
    else:
        summary()
