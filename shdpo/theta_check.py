"""Check theta against brute-force simulation of a single retailer (N = 2 network, s = 1, no transshipment,
full observation).  Train split only.  -> out/theta_check.json

(a) tail check: psi(x) = P(drain over one outage > x) by Monte Carlo (1e6 outages, N ~ Geom, P(N>=n)=rho^(n-1),
    drain X = D - K, running maximum) against the Lundberg/Cramer form C exp(-gamma x).
(b) policy check: regime base stock A-target n + b_r while the hub is up (orders while down capped at K + Lbar),
    b_r = f * theta_r for f in a grid, and a brute-force coordinate search over (b_0, b_1, b_2) on a 25-unit
    grid; compared with the exact no-transshipment DP gain (env/out/dp2_single_N400_Q300_S60.json).
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'env'))
import core as C
import theory as TH


class RegBS:
    def __init__(self, n, b, K, Lbar):
        self.n, self.b, self.K, self.Lbar = n, np.asarray(b, float), K, Lbar

    def __call__(self, s):
        S = self.n[None] + self.b[s.reg][:, None]
        q = np.maximum(S - s.I, 0.0)
        qd = np.minimum(q, np.where(self.K > 0, self.K + self.Lbar, 0.0)[None])
        return np.where(s.down_i, qd, q)


def sim(pol, exo, kf):
    return float(C.rollout(pol, exo, kf, 'full')['reward'].mean())


def main():
    t0 = time.time(); out = {}
    rng = np.random.default_rng(7)
    dp = json.load(open(os.path.join(HERE, '..', 'env', 'out', 'dp2_single_N400_Q300_S60.json')))
    exo = C.gen(2, 4000, 0, 'train')
    for kf in (0.0, 0.5):
        th = TH.retailer_theory(2, kf)
        g, Cc, K = th['gamma'][0], th['C'][0], th['K'][0]
        pD = TH.pmf_mix(1.0, C.DEM)
        # (a) Monte Carlo tail of the outage drain maximum
        M = 1_000_000
        Nn = rng.geometric(1 - TH.RHO, M)
        mx = np.zeros(M); S = np.zeros(M); alive = np.ones(M, bool); n = 0
        cdf = np.cumsum(pD)
        while alive.any():
            n += 1
            d = np.searchsorted(cdf, rng.random(alive.sum())).astype(float) - K
            S[alive] += d; mx[alive] = np.maximum(mx[alive], S[alive])
            alive[alive] = Nn[alive] > n
        xs = [100, 200, 300, 500, 700, 1000]
        tail = []
        for x in xs:
            p = float((mx > x).mean()); a = float(Cc * np.exp(-g * x))
            tail.append(dict(x=x, mc=p, mc_se=float(np.sqrt(p * (1 - p) / M)), lundberg=a, ratio=a / p if p > 0 else None))
        # (b) policies
        n_l = np.array(th['n']); Lb = np.array(th['Lbar']); Kc = th['K']
        thr = th['theta'][0]
        fgrid = {}
        for f in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
            fgrid[str(f)] = sim(RegBS(n_l, f * thr, Kc, Lb), exo, kf)
        # brute-force coordinate search over b_r (two retailers share b; separable without transshipment)
        b = np.zeros(3); best = sim(RegBS(n_l, b, Kc, Lb), exo, kf); grid = np.arange(0, 801, 25.0)
        for rnd in range(3):
            for r in range(3):
                vals = []
                for v in grid:
                    bb = b.copy(); bb[r] = v; vals.append(sim(RegBS(n_l, bb, Kc, Lb), exo, kf))
                b[r] = grid[int(np.argmax(vals))]; best = max(vals)
        key = 'k%.1f' % kf
        out[key] = dict(gamma=g, cramer_C=Cc, K=float(K), newsvendor=float(n_l[0]), theta=list(map(float, thr)),
                        tail_check=tail, reward_theta_fgrid_train4000=fgrid,
                        brute_b=b.tolist(), brute_reward_train4000=best,
                        dp_no_transship_gain=dp[key]['gain'],
                        theta_policy_over_dp=fgrid['1.0'] / dp[key]['gain'],
                        brute_over_dp=best / dp[key]['gain'])
        print(key, json.dumps(out[key])[:900], flush=True)
    out['note'] = ('single retailer = each retailer of the N=2 network without transshipment (the two are separable '
                   'given the regime path); rewards are network totals of the two retailers on 4000 train episodes')
    out['wall_s'] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, 'out', 'theta_check.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
