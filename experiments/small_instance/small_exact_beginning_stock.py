"""E16. One hub with hidden status, n = 1 or 2 stores with stock: exact average-reward policy on an (inventory, belief) grid, and exact values of simple policies.
usage: small_exact.py n f|none prepaid|delivery [P]"""
import sys, json, math, numpy as np, torch
n = int(sys.argv[1]); f = None if sys.argv[2] == 'none' else float(sys.argv[2]); prepaid = sys.argv[3] == 'prepaid'; P = int(sys.argv[4]) if len(sys.argv) > 4 else 101
dv = 'cuda'; dt = torch.float64; torch.set_grad_enabled(False)
h, rr, c, price, pen, hold, m = .03, .10, 10., 26., float(__import__("os").environ.get("PEN", 26)), 1., 8.; K, QM = 30, 20; Z = K + QM
Phi = lambda x: .5 * (1 + math.erf(x / math.sqrt(2)))
def loss(scale, kmax=30):
    p = np.zeros(kmax + 1)
    for a in range(11):
        for sd in (1, 2, 3):
            for k in range(kmax + 1): p[k] += (Phi(((k + .5) / scale - a) / sd) - (0 if k == 0 else Phi(((k - .5) / scale - a) / sd))) / 33
    return p / p.sum()
L = loss(m / 35); D = np.array([math.exp(-m) * m ** k / math.factorial(k) for k in range(41)]); D /= D.sum()
M = np.zeros((Z + 1, K + 1)); rw = np.zeros(Z + 1)
for z in range(Z + 1):
    for d, pr in enumerate(D): M[z, min(max(z - d, 0), K)] += pr; rw[z] += pr * (price * min(z, d) - pen * max(d - z, 0) - hold * min(max(z - d, 0), K))
U = np.zeros((QM + 1, K + 1, Z + 1)); eps = np.zeros(QM + 1)
for q in range(QM + 1):
    for l, pr in enumerate(L):
        g = max(q - l, 0); eps[q] += pr * (g == 0)
        for y in range(K + 1): U[q, y, y + g] += pr
T = lambda a: torch.tensor(a, device=dv, dtype=dt); M, rw, U, eps = map(T, (M, rw, U, eps)); p = torch.linspace(0, 1, P, device=dv, dtype=dt); lat = None if f is None else c + f
nx = lambda b: b * (1 - rr) + (1 - b) * h
def itp(b): x = b * (P - 1); i = x.floor().long().clamp(0, P - 2); return i, x - i
yy = torch.arange(K + 1, device=dv, dtype=dt); qq = torch.arange(QM + 1, device=dv, dtype=dt)
if n == 1: e_all = eps; Qs = qq; Ys = yy
else: e_all = eps[:, None] * eps[None]; Qs = qq[:, None] + qq[None]; Ys = yy[:, None] + yy[None]
sh = (K + 1,) * n; sq = (QM + 1,) * n; ex = lambda a, k: a.reshape(a.shape + (1,) * k)
pq = p.reshape((P,) + (1,) * n); pz = pq + (1 - pq) * e_all[None]; bz = nx(torch.where(pz > 0, pq / pz.clamp_min(1e-300), torch.zeros_like(pz))); iz, wz = itp(bz); ih, wh = itp(T([h])); ih, wh = int(ih), float(wh)
def W(V):                                    # expected reward + value after demand, by stock z (all <= Z) and next belief on the grid
    return rw[None] + V @ M.T if n == 1 else rw[None, :, None] + rw[None, None, :] + torch.einsum('za,pab,wb->pzw', M, V, M)
def openpart(A): return torch.einsum('qyz,z->yq', U, A) if n == 1 else torch.einsum('qyz,zw,rxw->yxqr', U, A, U)
pay = lambda pp: c * Qs[None] * (1 if prepaid else (1 - pp))
def Qall(V):                                 # [P, y.., q..]
    w = W(V); A = (1 - wh) * w[ih] + wh * w[ih + 1]; Ay = A[(slice(0, K + 1),) * n]; wy = w[(slice(None),) + (slice(0, K + 1),) * n]
    op = openpart(A) - ex(Ay, n) * e_all; o = []
    for k in range(P):
        a = wy[iz[k]]; b = wy[iz[k] + 1]; zz = (1 - ex(wz[k], n)) * a + ex(wz[k], n) * b; zz = zz.permute(*range(n, 2 * n), *range(n))
        o.append((1 - p[k]) * op + pz[k] * zz - pay(p[k])[0])
    return torch.stack(o)
def ship(G):                                 # best stock after lateral supply; returns value by I and the chosen y (flat)
    if f is None: return G, torch.arange((K + 1) ** n, device=dv).reshape(sh).expand((P,) + sh)
    H = G - lat * Ys; V = torch.full_like(H, -1e18); Y = torch.zeros(H.shape, dtype=torch.long, device=dv)
    for t in np.ndindex(*sh):
        s = tuple(slice(i, None) for i in t); a = H[(slice(None),) + s].reshape(P, -1); v, j = a.max(1); d = [K + 1 - i for i in t]
        V[(slice(None),) + t] = v; Y[(slice(None),) + t] = (j if n == 1 else (j // d[1] + t[0]) * (K + 1) + j % d[1] + t[1]) if n == 2 else j + t[0]
    return V + lat * Ys, Y
def shipV(G):
    if f is None: return G
    H = G - lat * Ys
    for a in range(1, n + 1): H = H.flip(a).cummax(a).values.flip(a)
    return H + lat * Ys
def solve():
    V = torch.zeros((P,) + sh, device=dv, dtype=dt)
    for it in range(3000):
        N = shipV(Qall(V).reshape((P,) + sh + (-1,)).max(-1).values); d = N - V; lo, hi = d.min(), d.max(); V = N - N.reshape(-1)[0]
        if hi - lo < 1e-6: break
    G, a = Qall(V).reshape((P,) + sh + (-1,)).max(-1); _, Y = ship(G); q = a.reshape(P, -1).gather(1, Y.reshape(P, -1)).reshape((P,) + sh); return float((hi + lo) / 2), Y, q
def visible():                               # known current state: values by (state, I) and state-action values
    V = torch.zeros((2,) + sh, device=dv, dtype=dt); tr = T([[1 - h, h], [rr, 1 - rr]])
    for it in range(3000):
        w = W(torch.einsum('ab,b...->a...', tr, V)); Q0 = openpart(w[0]) - c * Qs; Q1 = ex(w[1][(slice(0, K + 1),) * n], n) - (c * Qs if prepaid else 0 * Qs)
        N = shipV(torch.stack([Q0, Q1]).reshape((2,) + sh + (-1,)).max(-1).values); d = N - V; lo, hi = d.min(), d.max(); V = N - N.reshape(-1)[0]
        if hi - lo < 1e-7: break
    return float((hi + lo) / 2), Q0, Q1
def evaluate(Y, q):
    V = torch.zeros((P,) + sh, device=dv, dtype=dt); yf = Y.reshape(P, -1); qf = q.reshape(P, -1); ship_c = 0 if f is None else lat * (Ys.reshape(-1)[yf] - Ys.reshape(-1)[None]); pi = p[:, None]; row = torch.arange(P, device=dv)[:, None]
    ef = e_all.reshape(-1)[qf]; pzf = pz.reshape(P, -1).gather(1, qf); i = iz.reshape(P, -1).gather(1, qf); a = wz.reshape(P, -1).gather(1, qf); pc = c * Qs.reshape(-1)[qf] * (1 if prepaid else (1 - pi))
    for it in range(4000):
        w = W(V); A = (1 - wh) * w[ih] + wh * w[ih + 1]; Ay = A[(slice(0, K + 1),) * n].reshape(-1); wy = w[(slice(None),) + (slice(0, K + 1),) * n].reshape(P, -1); op = openpart(A).reshape((K + 1) ** n, -1)
        N = ((1 - pi) * (op[yf, qf] - ef * Ay[yf]) + pzf * ((1 - a) * wy[i, yf] + a * wy[i + 1, yf]) - pc - ship_c).reshape((P,) + sh); d = N - V; lo, hi = d.min(), d.max(); V = N - N.reshape(-1)[0]
        if hi - lo < 1e-6: break
    return float((hi + lo) / 2)
def sim(Y, q, B=4000, TT=1500):
    g = torch.Generator(device=dv).manual_seed(1); yf = Y.reshape(P, -1); qf = q.reshape(P, -1); I = torch.full((B, n), 8, device=dv); b = torch.full((B,), h, device=dv, dtype=dt); dn = torch.zeros(B, dtype=torch.bool, device=dv); wt = torch.full((B,), -1, device=dv); tot = cnt = 0; sus = noq = 0; Lc, Dc = T(L).cumsum(0), T(D).cumsum(0); cen = 0
    for t in range(TT):
        s = I[:, 0] if n == 1 else I[:, 0] * (K + 1) + I[:, 1]; k = (b * (P - 1)).round().long(); y = yf[k, s]; a = qf[k, s]; yv = y[:, None] if n == 1 else torch.stack([y // (K + 1), y % (K + 1)], 1); av = a[:, None] if n == 1 else torch.stack([a // (QM + 1), a % (QM + 1)], 1)
        ls = torch.searchsorted(Lc, torch.rand(B, n, device=dv, dtype=dt, generator=g)).clamp(max=len(L) - 1); de = torch.where(dn[:, None], 0 * av, (av - ls).clamp(min=0)); got = de.sum(1) > 0
        if t > 200: S = b > .1; sus += int(S.sum()); noq += int((S & (av.sum(1) == 0)).sum()); fin = (wt >= 0) & got; tot += int(wt[fin].sum()); cnt += int(fin.sum()); cen += int(((wt >= 0) & dn).sum())
        wt = torch.where(got | dn, torch.full_like(wt, -1), torch.where(wt >= 0, wt + 1, wt)); e = eps[av].prod(1); post = torch.where(got, 0 * b, b / (b + (1 - b) * e)); b = nx(post); u = torch.rand(B, device=dv, dtype=dt, generator=g); nd = torch.where(dn, u >= rr, u < h); wt = torch.where(dn & ~nd, torch.zeros_like(wt), wt); dn = nd
        I = (yv + de - torch.searchsorted(Dc, torch.rand(B, n, device=dv, dtype=dt, generator=g)).clamp(max=40)).clamp(0, K)
    return dict(wait=round(tot / max(cnt, 1), 2), censored=round(cen / max(cnt + cen, 1), 3), no_order_when_suspected=round(noq / max(sus, 1), 3))
gv, Q0, Q1 = visible(); go, Yo, qo = solve(); res = dict(n=n, f=f, prepaid=prepaid, P=P, visible=round(gv, 3), optimal=dict(value=round(go, 3), **sim(Yo, qo)))
Qm = torch.stack([(1 - x) * Q0 + x * Q1 for x in p]); G, a = Qm.reshape((P,) + sh + (-1,)).max(-1); _, Yb = ship(G); qb = a.reshape(P, -1).gather(1, Yb.reshape(P, -1)).reshape((P,) + sh)
Gx, ax = torch.stack([Q0] * P).reshape((P,) + sh + (-1,)).max(-1); _, Yx = ship(Gx); qx = ax.reshape(P, -1).gather(1, Yx.reshape(P, -1)).reshape((P,) + sh)     # orders if the hub were open
split = lambda a: a[..., None] if n == 1 else torch.stack([a // (QM + 1), a % (QM + 1)], -1); join = lambda v: v[..., 0] if n == 1 else v[..., 0] * (QM + 1) + v[..., 1]
B = split(qb); X = split(qx); LS = int(np.searchsorted(np.cumsum(L), .99)); cut = math.ceil(.5 * LS); act = ((p.reshape((P,) + (1,) * n) > .1 + 1e-9) & ~(B >= cut).any(-1)); pp = p.reshape((P,) + (1,) * (n + 1)); st = torch.stack(torch.meshgrid(*[torch.arange(K + 1, device=dv)] * n, indexing='ij'), -1)[None].expand(B.shape); low = torch.nn.functional.one_hot(st.argmin(-1), n)
def run(name, Yp, cand):
    best = None
    for k, v in cand.items():
        x = evaluate(Yp, join(torch.where(act[..., None], torch.maximum(B, v.long().clamp(max=QM)), B)))
        if best is None or x > best[1]: best = (k, x, v)
    res[name] = dict(param=best[0], value=round(best[1], 3), **sim(Yp, join(torch.where(act[..., None], torch.maximum(B, best[2].long().clamp(max=QM)), B))))
run('one_step', Yb, {0: 0 * B}); run('probe_rule', Yb, {k: k * low for k in range(1, 13)})
sc = (.05, .1, .2, .3, .4, .6, .8, 1., 1.5, 2., 3.); run('scaled', Yb, {s: torch.ceil(s * (1 - pp) * X) for s in sc}); run('floor', Yb, {s: torch.ceil(s * (1 - pp) * m) * torch.ones_like(B) for s in sc})
for k in ('one_step', 'probe_rule', 'scaled', 'floor'): res[k]['below_opt_pct'] = round(100 * (go - res[k]['value']) / go, 2)
res['cut'] = cut; print(json.dumps(res), flush=True)
