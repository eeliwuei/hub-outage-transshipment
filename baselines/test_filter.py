"""Checks of filter.py -> out/test_filter.json.
(1) prediction step equals the brute-force joint transition core.exo_matrix(G) for G = 1, 2 (N = 5, 10) and for
    G = 4 (N = 20) against a brute-force matrix built from core.hub_matrix.
(2) likelihood: simulated deliveries under random integer orders; the up/down likelihood of the true hub state is
    never 0, and the delivery pmf sums to 1 over r for each q (checked by enumeration).
(3) calibration on env paths (N = 10, 20, kfrac 0 and 0.5, base-stock-like random orders): mean predicted
    P(down) vs realised down share in bins."""
import json, os, sys, time
import numpy as np
from filter import HMMFilter, C
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
res = {}
rng = np.random.default_rng(0)
# (1)
for N in (5, 10, 20, 50):
    f = HMMFilter(N, 0.0); G = f.G; f.reset(7)
    x = rng.random((7, 3, 2 ** G)); x /= x.sum((1, 2), keepdims=True)
    t0 = time.time(); y = f.predict(x); dt = time.time() - t0
    if G <= 4:
        Tm = np.zeros((3 * 2 ** G, 3 * 2 ** G))
        for r in range(3):
            for r2 in range(3):
                Tm[r * 2 ** G:(r + 1) * 2 ** G, r2 * 2 ** G:(r2 + 1) * 2 ** G] = C.P_REG[r, r2] * C.hub_matrix(G, r2)
        y2 = (x.reshape(7, -1) @ Tm).reshape(y.shape)
        res[f'predict_N{N}_G{G}_maxdiff'] = float(np.abs(y - y2).max())
    res[f'predict_N{N}_G{G}_sum_err'] = float(np.abs(y.sum((1, 2)) - 1).max())
# (2)
for N in (2, 10):
    for kf in (0.0, 0.5):
        f = HMMFilter(N, kf)
        worst = 0.0
        for q in (0, 3, 10, 17, 25, 40, 60, 90):
            rs = np.arange(0, 200) * 1.0
            Q = np.full((len(rs), N), float(q)); Rr = np.repeat(rs[:, None], N, 1)
            up, dn = f.lik(Q, Rr)
            worst = max(worst, float(np.abs(up.sum(0) - 1).max()), float(np.abs(dn.sum(0) - 1).max()))
        res[f'lik_sums_N{N}_k{kf}_maxerr'] = worst
        ex = C.gen(N, 200, 0, 'dev'); env = C.VecEnv(ex, kf, 'hidden')
        zero = 0
        for t in range(60):
            q = rng.integers(0, 80, (200, N)).astype(float)
            out = env.step(q)
            up, dn = f.lik(q, out['deliv'])
            truth = ex.down_i[:, t]
            zero += int(((np.where(truth, dn, up)) <= 0).sum())
        res[f'lik_true_state_zero_N{N}_k{kf}'] = zero
# (3)
for N in (10, 20):
    for kf in (0.0, 0.5):
        f = HMMFilter(N, kf); ex = C.gen(N, 500, 1, 'dev'); env = C.VecEnv(ex, kf, 'hidden'); f.reset(500)
        P, Z = [], []
        nt = C.net(N)
        for t in range(C.T):
            s = env.state(); f.step(s)
            P.append(f.p_down()); Z.append(ex.down[:, t])
            q = np.ceil(np.maximum(1.6 * nt.mu - s.I, 0))
            env.step(q)
        P = np.concatenate(P).ravel(); Z = np.concatenate(Z).ravel()
        bins = np.array([0, .05, .2, .5, .8, .95, 1.0001]); k = np.digitize(P, bins) - 1
        res[f'calib_N{N}_k{kf}'] = [[float(P[k == j].mean()), float(Z[k == j].mean()), int((k == j).sum())] for j in range(6) if (k == j).any()]
        f2 = HMMFilter(N, kf)
        res[f'map_accuracy_N{N}_k{kf}'] = float(((P > 0.5) == Z).mean())
json.dump(res, open(os.path.join(OUT, 'test_filter.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
