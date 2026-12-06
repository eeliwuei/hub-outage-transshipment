"""Dual value iteration: refit the separable V as a PRIMAL value function on TRAIN rollouts of the planner itself.

Iteration k: B fresh train episodes (Tw + Ts periods) under planner(v_k); every visited state gives, per retailer, the price-taking
marginal-value curve lam_i(I) = -1 + clip(K_i'(I), alpha_i, beta_i); slope tables sl_i(e, I) <- sl + eta sum w b(e) (lam - sum_e b sl) /
(sum w b(e) + n0), kernel weight w = w0 + 1/(1 + ((I - I_visited)/hw)^4); then isotonic (concave) projection weighted by the kernel mass.
usage: fit.py N obs --it K --B 200 --eta 1 --w0 0.02 --hw 0.5 --init ir2|file --tag T [--lump] [--probe JSON]
val is evaluated every --ev iterations for the log; the candidate tables are kept; selection rule: best TRAIN-split reward on a fixed
train evaluation set (seed 900000), so val is only reported."""
import argparse
from par3 import *
from par3 import _G
ap = argparse.ArgumentParser(); ap.add_argument('N', type=int); ap.add_argument('obs')
ap.add_argument('--it', type=int, default=40); ap.add_argument('--B', type=int, default=160); ap.add_argument('--eta', type=float, default=1.0)
ap.add_argument('--w0', type=float, default=0.02); ap.add_argument('--hw', type=float, default=0.5); ap.add_argument('--init', default='ir2')
ap.add_argument('--tag', default='a'); ap.add_argument('--lump', action='store_true'); ap.add_argument('--probe', default='')
ap.add_argument('--ev', type=int, default=5); ap.add_argument('--Ts', type=int, default=104); ap.add_argument('--nev', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--knots', default=''); ap.add_argument('--npass', type=int, default=3); ap.add_argument('--split', default='')
ap.add_argument('--td', type=float, default=0.0)
ap.add_argument('--n0', type=float, default=5.0)
a = ap.parse_args()
N = a.N; kn = [float(x) for x in a.knots.split(',')] if a.knots else None
kit = Kit(N, a.lump, knots=kn); probe = json.loads(a.probe) if a.probe else None
name = f'fit_N{N}_{a.obs}_{a.tag}'; log = open(os.path.join(HERE, 'logs', name + '.log'), 'w')
kitF = Kit(N)
if a.init == 'ir2':
    v = load_ir2(kitF)
    if a.lump and kitF.ex.kind == 'full':                         # lump: stationary-weighted average of full-pattern tables
        import ir2 as _ir2
        pi = _ir2.stationary(kitF.ex.T); vl = np.zeros((N, kit.nE, kit.Y)); w = np.zeros((N, kit.nE, 1))
        idx = {s: k for k, s in enumerate(kit.ex.st)}
        for i in range(N):
            for e in range(kitF.nE):
                k = idx[(int(kitF.ex.r[e]), int(kitF.ex.m[e]), int(kitF.ex.zown[i, e]))]; vl[i, k] += pi[e] * v[i, e]; w[i, k] += pi[e]
        v = vl / np.maximum(w, 1e-300)
    sl = np.diff(v, axis=2, prepend=v[:, :, :1])
else:
    sl = np.load(a.init)['sl'].astype(float)
if sl.shape[1] * kit.nc == kit.nE and kit.nc > 1: sl = np.repeat(sl, kit.nc, axis=1)      # separable start: same slope at every context level
assert sl.shape[1] == kit.nE
hw = np.maximum(a.hw * kit.nt.mu, 2.0)


def pav(y, w):
    """weighted isotonic regression, nonincreasing."""
    lv = []; 
    for yy, ww in zip(y, w):
        cur = [yy, ww, 1]
        while lv and lv[-1][0] < cur[0]:
            p = lv.pop(); s = p[1] + cur[1]; cur = [(p[0] * p[1] + cur[0] * cur[1]) / s, s, p[2] + cur[2]]
        lv.append(cur)
    out = np.empty(len(y)); k = 0
    for m, _, n in lv: out[k:k + n] = m; k += n
    return out


def _tr(job):
    """One train rollout of the planner. Curve residuals are accumulated in plan.c; with --td 1 the multi-step correction
    Delta_t = td * carry * (G_{t+1} - sl_{t+1}) (G = lam + Delta) is added at the visited stock (same kernel). carry: the marginal unit at i
    sits at retailer attr (own / best donor / best buyer); it survives to t+1 iff D <= A there and, if that retailer is in its order-up-to
    region, only when the hub is down (otherwise the order absorbs it)."""
    seed, B = job; pol = _G['tr']; sl_ = _G['sl']
    pol.start_acc(sl_, hw, a.w0)
    ex = C.gen(N, B, seed, 'train', Tw=52, Ts=a.Ts)
    env = C.VecEnv(ex, 0.0, a.obs); pol.reset(B); rec = []; R = np.zeros(B); n = np.arange(N)[None]
    for t in range(ex.T):
        s = NoClockState(env.state()); I = s.I.copy()
        q, X = pol(s); y = I - X.sum(2) + X.sum(1)
        o = env.step(q, X); D = ex.D[:, t]; surv = D <= y + o['deliv'] + 1e-9
        dn = ex.down_i[:, t]
        if t >= 52: R += o['reward']
        if a.td > 0:
            bf = pol.bfit; Ii = np.clip(np.rint(I).astype(int), 1, kit.Y - 1)
            if a.obs == 'full' and kit.nc == 1:
                e = bf.argmax(2)[:, kit.gp]; ps = sl_[n, e, Ii]
            else: e = None; ps = np.zeros((B, N))
            if e is None:
                bb = bf[:, kit.gp]                                           # (B,N,nE)
                ps = np.einsum('bne,bne->bn', bb, np.stack([sl_[i][:, Ii[:, i]].T for i in range(N)], 1))
                bb = bb.astype(np.float32)
            else: bb = e.astype(np.int16)
            carry = surv & (~(pol.orf > 0) | dn)
            rec.append((pol.lam.copy(), pol.attr.copy(), carry, ps, Ii.astype(np.int16), bb))
    num = pol.acc['num']; den = pol.acc['den']
    if a.td > 0:
        G = None; ps1 = None; hist = np.zeros((N, kit.nE, kit.Y))
        for t in range(len(rec) - 1, -1, -1):
            lam, attr, carry, ps, Ii, bb = rec[t]
            if G is None: Dl = np.zeros((B, N))
            else:
                d1 = carry * (G - ps1); Dl = a.td * np.take_along_axis(d1, attr.astype(np.int64), 1)
            G = np.clip(lam + Dl, -30, 60); Dl = G - lam; ps1 = ps
            if bb.ndim == 2: np.add.at(hist, (np.broadcast_to(n, Ii.shape), bb.astype(int), Ii.astype(int)), Dl)
            else:
                bi, ni, ei = np.nonzero(bb > 1e-3); np.add.at(hist, (ni, ei, Ii[bi, ni].astype(int)), bb[bi, ni, ei] * Dl[bi, ni])
        av = np.arange(kit.Y)
        for i in range(N):
            Kw = a.w0 + 1.0 / (1.0 + ((av[:, None] - av[None]) / hw[i]) ** 4)
            num[i] += hist[i] @ Kw.T
    C.count('train', 0)
    return num.astype(np.float32), den.astype(np.float32), R / a.Ts


class NoClockState:
    def __init__(self, s): self.__dict__.update({k: v for k, v in s.__dict__.items() if k != 't'})


def _pv(job): return pav(*job)


nev = a.nev or {2: 4000, 10: 2000, 20: 1000, 50: 500}[N]
best = None; hist = []; t0 = time.time(); ntr = 0
for k in range(a.it + 1):
    v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
    pol = Planner(kit, v, a.obs, probe=probe); pol.npass = a.npass
    if k % a.ev == 0:
        m, _ = evaluate_par(pol, N, a.obs, nev, 'train', seed0=900000); mv, _ = evaluate_par(pol, N, a.obs, NVAL[N], 'val')
        rec = dict(it=k, train_eval=m['reward'], train_se=m['reward_se'], val=mv['reward'], val_se=mv['reward_se'], train_fit_episodes=ntr, wall=time.time() - t0)
        hist.append(rec); print(json.dumps(rec), file=log, flush=True)
        if best is None or m['reward'] > best[0]:
            best = (m['reward'], k); np.savez_compressed(os.path.join(OUT, name + '.npz'), sl=sl.astype(np.float32), knots=np.array(kn or []), lump=a.lump)
        json.dump(dict(args=vars(a), hist=hist, best_it=best[1], episodes=dict(C.EPISODES)), open(os.path.join(OUT, name + '.json'), 'w'), indent=1)
    if k == a.it: break
    _G['tr'] = pol; _G['sl'] = np.ascontiguousarray(sl)
    nb = NP; jobs = [(5_000_000 + a.seed * 100000 + k * 1000 + j, max(1, a.B // nb)) for j in range(nb)]
    num = np.zeros_like(sl); den = np.zeros_like(sl); R = []
    with mp.get_context('fork').Pool(NP) as pool:
        for x, y, r in pool.imap_unordered(_tr, jobs): num += x; den += y; R.append(r)
    nt_ = sum(len(x) for x in R); ntr += nt_; C.count('train', nt_)
    eta = a.eta * (1.0 if k < a.it // 2 else 0.5 if k < 3 * a.it // 4 else 0.25)
    sl = sl + eta * num / (den + a.n0)
    J = [(sl[i, e, 1:kit.Yi[i]], den[i, e, 1:kit.Yi[i]] + 1e-3 * (den[i, e].max() + 1)) for i in range(N) for e in range(kit.nE)]
    with mp.get_context('fork').Pool(NP) as pool: R2 = pool.map(_pv, J, chunksize=16)
    z = 0
    for i in range(N):
        for e in range(kit.nE):
            sl[i, e, 1:kit.Yi[i]] = R2[z]; sl[i, e, kit.Yi[i]:] = R2[z][-1]; z += 1
    print(k, 'roll R', round(float(np.concatenate(R).mean()), 2), 'mean |d| %.4f' % float((np.abs(num) / (den + a.n0)).mean()), round(time.time() - t0, 1), file=log, flush=True)
log_eps(name)
print('done', best, file=log, flush=True)
