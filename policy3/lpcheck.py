"""Quality of the planner's transport step (plan.c) vs the exact LP on the concave majorant of K_i (an upper bound on the integer,
non-concave problem). States sampled from TRAIN rollouts of the planner itself; full obs."""
from par3 import *
import highspy
def majorant(y, k):
    h = [0]
    for j in range(1, len(y)):
        while len(h) >= 2 and (k[h[-1]] - k[h[-2]]) * (y[j] - y[h[-1]]) <= (k[j] - k[h[-1]]) * (y[h[-1]] - y[h[-2]]): h.pop()
        h.append(j)
    return np.array(h)
def lp(I, K, Yi, CT):
    N = len(I); h = highspy.Highs(); h.setOptionValue('output_flag', False); inf = highspy.kHighsInf
    e = [(i, j) for i in range(N) for j in range(N) if i != j]; rows = {}
    nv = len(e); cost = [CT[i, j] for i, j in e]; lo = [0.0] * nv; up = [float(I[i]) for i, j in e]; const = 0.0
    segs = []
    for i in range(N):
        Y = int(min(Yi[i] - 1, max(I[i] + 400, 400))); kk = K[i, :Y + 1]; m = majorant(np.arange(Y + 1), kk); const += kk[0]
        for a, b in zip(m[:-1], m[1:]): segs.append((i, b - a, (kk[b] - kk[a]) / (b - a)))
    for i, l, s in segs: cost.append(-s); lo.append(0.0); up.append(float(l))
    for c, l, u in zip(cost, lo, up): h.addVar(l, u); 
    for k, c in enumerate(cost): h.changeColCost(k, c)
    for i in range(N):
        idx = [k for k, (a, b) in enumerate(e) if a == i]; h.addRow(-inf, float(I[i]), len(idx), np.array(idx, np.int32), np.ones(len(idx)))
        ix, vv = [], []
        for k, (a, b) in enumerate(e):
            if a == i: ix.append(k); vv.append(1.0)
            if b == i: ix.append(k); vv.append(-1.0)
        for k, (ii, l, s) in enumerate(segs):
            if ii == i: ix.append(len(e) + k); vv.append(1.0)
        h.addRow(float(I[i]), float(I[i]), len(ix), np.array(ix, np.int32), np.array(vv))
    h.run(); return const - h.getInfo().objective_function_value
res = {}
for N, f, nst in ((10, 'fit_N10_full_sep2', 60), (20, 'fit_N20_full_sep2', 40)):
    z = np.load(os.path.join(OUT, f + '.npz')); sl = z['sl'].astype(float); kit = Kit(N); v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
    pol = Planner(kit, v, 'full'); ex = C.gen(N, 4, 31, 'train', Tw=20, Ts=100); env = C.VecEnv(ex, 0.0, 'full'); pol.reset(4); C.count('train', 4); gaps = []
    for t in range(120):
        s = env.state(); q, X = pol(s)
        if t >= 20 and s.down.any(1).any():
            for b in np.nonzero(s.down.any(1))[0][:1]:
                if len(gaps) >= nst: break
                e = s.reg[b] * 2 ** kit.G + (s.down[b] * (1 << np.arange(kit.G))).sum(); K = np.empty((N, kit.Y))
                for i in range(N):
                    yy = kit.Yi[i]; H, Hc = pol.H[i, e, :yy], pol.Hc[i, e, :yy]; a = np.arange(yy)
                    if kit.zown[i, e]: K[i, :yy] = H
                    else:
                        w = np.maximum.accumulate((Hc - 10 * a)[::-1])[::-1]; o = np.full(yy, -1e30); L = kit.LS[i]; o[:yy - L] = w[L:] + 10 * a[:yy - L]; K[i, :yy] = np.maximum(H, o)
                    K[i, yy:] = K[i, yy - 1] - 5 * (np.arange(yy, kit.Y) - yy + 1)
                I = s.I[b].astype(int); y = (I - X[b].sum(1) + X[b].sum(0)).astype(int)
                val = K[np.arange(N), y].sum() - (X[b] * kit.nt.CT).sum(); gaps.append((lp(I, K, kit.Yi, kit.nt.CT) - val, float(X[b].sum())))
        env.step(q, X)
    g = np.array(gaps); res[f'N{N}'] = dict(states=len(g), gap_mean=float(g[:, 0].mean()), gap_max=float(g[:, 0].max()), gap_min=float(g[:, 0].min()), mean_units=float(g[:, 1].mean())); print(N, res[f'N{N}'], flush=True)
json.dump(res, open(os.path.join(OUT, 'lpcheck.json'), 'w'), indent=1); log_eps('lpcheck')
