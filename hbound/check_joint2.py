"""Brute-force check of joint2.py: one Bellman action value at random states, random V, against direct enumeration of
(q1, q2, L1, L2, z', r') with an independent belief update (Bayes rule on the joint law, reveal events B_i). -> out/check_joint2.json"""
import os, sys, json, itertools
import numpy as np, torch
import joint2 as J2, model as M, core as C
rng = np.random.default_rng(1); out = {}
def post_value(V, P, law, r2):
    """interpolated V at (r2, joint law over (z1,z2) index z1+2 z2) -> table over stocks"""
    n = len(P); tot = 0
    for (i, j), w in J2.decompose(P, law).items(): tot = tot + w * V[(r2 * n + i) * n + j]
    return tot
for mode, kf, grid in (('belief', 0.0, 'c'), ('belief', 0.5, 'c'), ('d1', 0.5, 'v'), ('full', 0.5, 'v')):
    P = J2.GRIDS[grid]; NM = 30; J = J2.Joint2(mode, kf, P, NM, 0, 10, torch.device('cpu'))
    n = len(P); Y, A = J.Y, J.A; nb = J.nb
    V = rng.normal(size=(nb, Y, Y)).cumsum(1).cumsum(2) * 2.0
    Vt = torch.as_tensor(V); VW = torch.stack([J.Pa @ Vt[b] @ J.Pa.T + J.G2 for b in range(nb)])
    pL = M.pmf_scaled(1.0, C.LOSS); pD = M.pmf_scaled(1.0, C.DEM); K = J.K; Tm = J2.exo()
    Gv = np.array([(pD * (26 * np.minimum(np.arange(len(pD)), a) - 26 * np.maximum(np.arange(len(pD)) - a, 0))).sum() for a in range(A)])
    Pa = J.Pa.numpy(); errs = []
    for s in rng.choice(nb, 4, replace=False):
        r, i, j = s // (n * n), (s // n) % n, s % n
        b = np.array([(1 - P[i]) * (1 - P[j]), P[i] * (1 - P[j]), (1 - P[i]) * P[j], P[i] * P[j]])
        tab = J.action(int(s), VW).numpy()
        # post tables after demand, for every (r', reveal pattern, outcome)
        def W(law, r2):                                             # (A, A) E over demand of interpolated V
            return Pa @ post_value(V, P, law, r2) @ Pa.T
        if mode == 'full':
            z = int(b.argmax()); cases = {z: 1.0}
            Wfull = sum(Tm[r, z, r2, z_] * W(np.eye(4)[z_], r2) for r2 in range(3) for z_ in range(4))
        else: w = np.einsum('z,zab->ab', b, Tm[r])
        tabs = {}
        for B1 in (0, 1):
            for B2 in (0, 1):
                for z_ in range(4):
                    z1, z2 = z_ & 1, z_ >> 1
                    if mode == 'full': tabs[B1, B2, z_] = ((1.0 if z_ == z else 0.0), Wfull if z_ == z else None); continue
                    T_ = 0; pr = 0
                    for r2 in range(3):
                        pz = w[r2, z_]
                        if pz <= 0: continue
                        if mode == 'd1' : law = np.eye(4)[z_]
                        else:
                            keep = np.array([((not B1) or (x & 1) == z1) and ((not B2) or (x >> 1) == z2) for x in range(4)], float)
                            law = w[r2] * keep; law = law / law.sum()
                        T_ = T_ + pz * W(law, r2); pr += pz
                    tabs[B1, B2, z_] = (pr, T_)
        for y1, y2 in [(0, 0), (int(rng.integers(0, Y)), int(rng.integers(0, Y)))]:
            best = -1e18; Lm = len(pL) - 1; LS = J.LS; l = np.arange(Lm + 1)
            q1s = np.arange(0, A - 1 - y1 + 1); q2s = np.arange(0, A - 1 - y2 + 1)
            val = np.zeros((len(q1s), len(q2s)))
            for a1, q1 in enumerate(q1s):
                B1 = (l <= q1 - K).astype(int); d1u = np.maximum(q1 - l, 0)
                for a2, q2 in enumerate(q2s):
                    B2 = (l <= q2 - K).astype(int); d2u = np.maximum(q2 - l, 0); tot = -10.0 * (q1 + q2)
                    for z_ in range(4):
                        x1 = y1 + (np.minimum(d1u, K) if z_ & 1 else d1u); x2 = y2 + (np.minimum(d2u, K) if z_ >> 1 else d2u)
                        for b1 in (0, 1):
                            for b2 in (0, 1):
                                m1 = B1 == b1; m2 = B2 == b2
                                if not m1.any() or not m2.any(): continue
                                pr, T_ = tabs[b1, b2, z_]
                                if pr <= 0: continue
                                tot += (pL[m1][:, None] * pL[m2][None] * (pr * (Gv[x1[m1]][:, None] + Gv[x2[m2]][None]) + T_[np.ix_(x1[m1], x2[m2])])).sum()
                    val[a1, a2] = tot
            errs.append(float(abs(val.max() - tab[y1, y2])))
    out[f'{mode}_{kf}'] = dict(max_abs_err=max(errs), n=len(errs)); print(mode, kf, out[f'{mode}_{kf}'], flush=True)
json.dump(out, open(os.path.join(J2.OUT, 'check_joint2.json'), 'w'), indent=1)
