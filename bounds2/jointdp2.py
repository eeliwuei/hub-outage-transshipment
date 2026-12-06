"""bounds2/jointdp2.py -- N=2 diagnostic: the penalised perfect-information problem of ir2.py solved JOINTLY over
(I_1, I_2) per path (no price decomposition), with the same separable V. Its mean is <= the decomposed bound on the
same paths (weak duality); the difference is the duality gap of the decomposition. Stock grid 0..NCY-1 per retailer,
next stock clamped at the top (a restriction: this file is a diagnostic, not a bound).
usage: python jointdp2.py KF [--vfile F] [--np 32] [--pb 8] [--T 260] [--split dev] [--nb 2.2] [--tag x] [--dev cuda:0]
"""
import os, sys, json, time, argparse
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(k, '2')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import ir2, core as C
torch.set_num_threads(2)
NINF = ir2.NINF


def kfun(tb, tabs, i, e, d, l, z, Jr):
    """Retailer i, per-path scalars e,d,l,z (P,), next-value rows Jr (P,R,n) -> K (P,R,n): max over orders of
    expected terms + Jr(realised next stock), as a function of post-trade stock y."""
    P, R, n = Jr.shape; dv = tb.dev; top = n - 1
    yv = torch.arange(n, device=dv); bv = torch.arange(tb.BCY, device=dv); qv = torch.arange(tb.LSm, device=dv)
    Iv = yv.double()

    def Jx(x):                                                   # x (P, ..., ) -> gather rows, clamp at top
        sh = x.shape; xf = x.reshape(P, 1, -1).clamp(max=top).expand(P, R, -1)
        return torch.gather(Jr, 2, xf).reshape((P, R) + sh[1:])
    Es = tabs['Es'][i, e]                                        # (P,n,LSm)
    xs = (yv[None, :, None] + (qv[None, None, :] - l[:, None, None]).clamp(min=0) - d[:, None, None]).clamp(min=0)  # (P,n,LSm)
    sm = (Es[:, None] + Jx(xs)).amax(-1)                         # (P,R,n)
    xb = (bv[None, :] - l[:, None] - d[:, None]).clamp(min=0)    # (P,BCY)
    vb = tabs['Rb'][i, e][:, None, :] + Jx(xb)                   # (P,R,BCY)
    SMv = torch.cummax(vb.flip(-1), -1).values.flip(-1)
    idx = (yv + int(tb.LS[i])).clamp(max=tb.BCY - 1)
    lg = SMv[..., idx] + C.COST * Iv
    up = torch.maximum(sm, lg)
    if tb.kf == 0:
        xd = (yv[None, :] - d[:, None]).clamp(min=0)
        dn = tabs['H0'][i, e][:, None, :] + Jx(xd)
    else:
        qd = torch.arange(tb.QDm, device=dv)
        uu = torch.minimum((qd[None, None, :] - l[:, None, None]).clamp(min=0), int(tb.K[i]))
        xd = (yv[None, :, None] + uu - d[:, None, None]).clamp(min=0)
        dn = (tabs['Ed'][i, e][:, None] + Jx(xd)).amax(-1)
    return torch.where(z[:, None, None], dn, up)


def solve(tb, tabs, D, L, E, Z):
    dv = tb.dev; P, T, _ = D.shape; n = tb.NCY
    D = torch.as_tensor(D, dtype=torch.int64, device=dv); L = torch.as_tensor(L, dtype=torch.int64, device=dv)
    E = torch.as_tensor(E, dtype=torch.int64, device=dv); Z = torch.as_tensor(Z, dtype=torch.bool, device=dv)
    J = torch.zeros((P, n, n), dtype=torch.float64, device=dv)
    S = torch.arange(2 * n - 1, device=dv); y1 = torch.arange(n, device=dv)
    y2 = S[:, None] - y1[None, :]; valid = (y2 >= 0) & (y2 <= n - 1)
    y2c = y2.clamp(0, n - 1)
    Iv = torch.arange(n, device=dv).double()
    I1g, I2g = torch.meshgrid(torch.arange(n, device=dv), torch.arange(n, device=dv), indexing='ij')
    for t in range(T - 1, -1, -1):
        e = E[:, t, 0]; d = D[:, t]; l = L[:, t]; z = Z[:, t]
        Mx = kfun(tb, tabs, 1, e, d[:, 1], l[:, 1], z[:, 1], J)                       # (P, x1, y2)
        K = kfun(tb, tabs, 0, e, d[:, 0], l[:, 0], z[:, 0], Mx.transpose(1, 2).contiguous()).transpose(1, 2)  # (P, y1, y2)
        Kd = K[:, y1[None, :].expand_as(y2c), y2c].masked_fill(~valid[None], NINF)     # (P, S, y1)
        F = torch.cummax(Kd + 2.0 * y1.double(), -1).values - 2.0 * y1.double()
        G = torch.cummax((Kd - 2.0 * y1.double()).flip(-1), -1).values.flip(-1) + 2.0 * y1.double()
        Jd = torch.maximum(F, G)
        Jp = Jd[:, I1g + I2g, I1g]                                                     # (P, I1, I2)
        J = Jp - Iv[:, None] - Iv[None, :] - tabs['Vv'][0, e][:, :, None] - tabs['Vv'][1, e][:, None, :]
    return J.reshape(P, -1).amax(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kf', type=float); ap.add_argument('--vfile', default=''); ap.add_argument('--np', type=int, default=32)
    ap.add_argument('--pb', type=int, default=8); ap.add_argument('--T', type=int, default=260); ap.add_argument('--split', default='dev')
    ap.add_argument('--nb', type=float, default=2.2); ap.add_argument('--seed0', type=int, default=0); ap.add_argument('--pbgen', type=int, default=32)
    ap.add_argument('--tag', default=''); ap.add_argument('--dev', default='cuda:0')
    a = ap.parse_args(); dv = torch.device(a.dev); t0 = time.time()
    tb = ir2.Tab(2, a.kf, a.nb, 1.0, dv, 5.0)
    th, vname = ir2.load_theta(tb, a.vfile); tabs = {k: v.detach() for k, v in tb.build(th).items()}
    vals = []
    for b in range(0, a.np, a.pbgen):                       # same path generation as ir2 eval with --pb pbgen
        D, L, E, Z = ir2.gen_paths(tb.ex, min(a.pbgen, a.np - b), a.seed0 + b // a.pbgen, a.split, a.T)
        for c in range(0, D.shape[0], a.pb):
            v = solve(tb, tabs, D[c:c + a.pb], L[c:c + a.pb], E[c:c + a.pb], Z[c:c + a.pb])
            vals.append((v / a.T).cpu().numpy())
            print(len(np.concatenate(vals)), float(np.concatenate(vals).mean()), round(time.time() - t0), flush=True)
    v = np.concatenate(vals)
    res = dict(kfrac=a.kf, V=vname, split=a.split, T=a.T, n=int(len(v)), nb=a.nb, mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))),
               per_path=v.tolist(), note='diagnostic (restriction at grid top), not a bound', wall_s=round(time.time() - t0))
    json.dump(res, open(os.path.join(ir2.OUT, f'jointdp2_{a.split}_k{a.kf}_{vname}_np{a.np}_T{a.T}{a.tag}.json'), 'w'), indent=1)
    print('done', res['mean'], res['se'])


if __name__ == '__main__':
    main()
