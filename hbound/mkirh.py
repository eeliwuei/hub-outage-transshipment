import os
HB = os.path.dirname(os.path.abspath(__file__)); B2 = os.path.join(HB, '..', 'bounds2')
s = open(os.path.join(B2, 'ir2.py')).read()
def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a)
    s = s.replace(a, b)
i0 = s.index('"""'); i1 = s.index('"""', i0 + 3) + 3
s = '''"""hbound/irh.py -- dual-penalty information relaxation for the DELAY-1 problem (hub states and regime of period t-1 are
revealed at the start of t, those of t are not). Every hidden-observation policy is feasible there (HBOUND.md).
Generated from ../bounds2/ir2.py by mkirh.py (which lists every change): V = sum_i v_i(I_i, e_{t-1}); the penalty averages
over e_t given e_{t-1}; the realised delivery uses the realised e_t. Same per-path price dual, projection, tail logic.
"""''' + s[i1:]
rep("HERE = os.path.dirname(os.path.abspath(__file__))\nsys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'env'))",
    "HERE = os.path.dirname(os.path.abspath(__file__))\nsys.path.insert(0, os.path.join(HERE, '..', 'bounds2')); sys.path.insert(0, os.path.join(HERE, '..', 'env'))")
rep("return np.array(json.load(open(os.path.join(HERE, '..', 'bounds', 'out', f'lagr_N{N}_k{kf}.json')))['lam'])",
    "return np.array(json.load(open(os.path.join(OUT, f'lagh_d1_N{N}_k{kf}_c.json')))['lam'])")
# paths: lagged exo index, current own-hub state
rep("""    sl = slice(BURN, BURN + T)
    E = exo_index(ex, g.reg[:, sl], g.down[:, sl])
    Z = ex.zown[np.arange(ex.N)[None, None], E].astype(bool)
""", """    sl = slice(BURN, BURN + T); sm = slice(BURN - 1, BURN + T - 1)
    E = exo_index(ex, g.reg[:, sm], g.down[:, sm])                        # e_{t-1}
    Z = g.down[:, sl][:, :, ex.nt.hub_of]                                 # own hub down at t (not observed before acting)
""")
rep("p = ex.p0 @ np.linalg.matrix_power(ex.T, BURN)", "p = ex.p0 @ np.linalg.matrix_power(ex.T, BURN - 1)")
# tables
rep("self.BCY = self.NCY + self.Dm + self.Lm + 2", "self.BCY = self.NCY + self.Dm + self.Lm + 2 + self.Kmax")
rep("        self.QDm = int((self.K + self.LS).max()) + 1 if kf > 0 else 1\n", "")
rep("self.LS = np.array([len(p) - 1 for p in self.pL]); self.LSm = int(self.LS.max())",
    "self.LS0 = np.array([len(p) - 1 for p in self.pL]); self.LS = self.LS0 + self.K; self.LSm = int(self.LS.max())   # LS = LS0 + K: q >= LS is 'big' for both hub states")
rep("acq = np.where(ex.zown == 1, buy, np.minimum(buy, C.COST))", "acq = buy")
rep("""        self.noarb_viol_lagr = float((self.Esig - acq).max())             # <= 0 needed (round-1 constraint)
""", """        self.EsigU = np.stack([(ex.T * (ex.zown[i][None] == 0)) @ self.sig[i] for i in range(N)])   # up part of E sigma(e_t)
        self.noarb_viol_lagr = float(max((self.Esig - acq).max(), (self.EsigU - C.COST).max()))   # <= 0 needed
        assert (self.EsigU - C.COST).max() <= 1e-9, 'phantom-order slope > 0'
""")
rep("Wd = np.zeros((N, self.QDm, self.Kmax + 1))", "Wd = np.zeros((N, self.LSm, self.Kmax + 1))")
rep("""            if kf > 0:
                for q in range(self.K[i] + self.LS[i] + 1):
                    for l, p in enumerate(self.pL[i]): Wd[i, q, min(max(q - l, 0), self.K[i])] += p
""", """            for q in range(self.LS[i]):
                for l, p in enumerate(self.pL[i]): Wd[i, q, min(max(q - l, 0), self.K[i])] += p
""")
rep("self.Esig_t = t(self.sig), t(self.Esig)" if False else "self.Tm = t(ex.T); self.sig_t = t(self.sig); self.Esig_t = t(self.Esig)",
    "self.Tm = t(ex.T); self.sig_t = t(self.sig); self.Esig_t = t(self.Esig); self.EsigU_t = t(self.EsigU)\n        self.TmU = t(np.stack([ex.T * (ex.zown[i][None] == 0) for i in range(N)])); self.TmD = t(np.stack([ex.T * (ex.zown[i][None] == 1) for i in range(N)]))")
rep("        if kf > 0: self.qdmask = t(np.where(np.arange(self.QDm)[None] <= (self.K + self.LS)[:, None], 0.0, NINF))\n", "")
i0 = s.index("        v = self.vfull(th)                                                  # (N,nE,AY)"); i1 = s.index("# ----------------------------------------------------------------------------- prices")
s = s[:i0] + '''        v = self.vfull(th)                                                  # (N,nE,AY)
        a = torch.arange(AY, device=dev); y = torch.arange(NCY, device=dev)
        def HT(Tz):
            EV = torch.einsum('ief,ifa->iea', Tz, v); H = self.Gv[:, None, :] * Tz.sum(2)[..., None]
            for d in range(self.Dm): H = H + self.pDm[:, d][:, None, None] * EV[..., (a - d).clamp(min=0)]
            return H
        Hu = HT(self.TmU); Hd = HT(self.TmD)                               # P(z | e) [G(a) + E v(e_t, (a - D)+)], z = up / down
        qv = torch.arange(self.LSm, device=dev, dtype=torch.float64)
        Es = torch.einsum('ieyu,iqu->ieyq', Hu[..., (y[:, None] + torch.arange(self.LSm, device=dev)[None]).clamp(max=AY - 1)], self.Wu)
        Es = Es + torch.einsum('ieyu,iqu->ieyq', Hd[..., (y[:, None] + torch.arange(self.Kmax + 1, device=dev)[None]).clamp(max=AY - 1)], self.Wd)
        Es = Es - C.COST * qv + self.qmask[:, None, None, :]
        b = torch.arange(self.BCY, device=dev); l = torch.arange(self.Lm, device=dev)
        Hc = torch.einsum('iebl,il->ieb', Hu[..., (b[:, None] - l[None]).clamp(min=0)], self.pLm)
        Rb = torch.where(b[None, None, :] >= self.LS_t[:, None, None], Hc - C.COST * b.double(), torch.full_like(Hc, NINF))
        HdK = torch.gather(Hd, 2, (y[None] + self.K_t[:, None])[:, None].expand(N, nE, NCY))
        return dict(Es=Es, Rb=Rb, HdK=HdK, Vv=v[..., :NCY])


''' + s[i1:]
# projection: ordering price of a kept unit when the path hub is up
rep("""        U = torch.where(Z, be, torch.minimum(be, torch.full_like(be, C.COST)))
""", """        U = torch.where(Z, be, torch.minimum(be, C.COST + es - eu))
""")
rep("""    dlt = 1.0 + sg - es                                                     # >= 0
""", """    eu = tb.EsigU_t[ii, E]
    dlt = 1.0 + sg - es                                                     # >= 0
""")
# solve
rep("Es_all, Rb_all, H0_all, Vv_all = tabs['Es'], tabs['Rb'], tabs['H0'], tabs['Vv']", "Es_all, Rb_all, HdK_all, Vv_all = tabs['Es'], tabs['Rb'], tabs['HdK'], tabs['Vv']")
i0 = s.index("            xs = (yv[None, None, :, None] + (qv[None, None, None, :] - l[..., None, None]).clamp(min=0) - d[..., None, None]).clamp(min=0)")
i1 = s.index("            al = alpha[:, t][..., None]; be = beta[:, t][..., None]")
s = s[:i0] + '''            uu = (qv[None, None, None, :] - l[..., None, None]).clamp(min=0)
            uu = torch.where(z[..., None, None], torch.minimum(uu, tb.K_t[None, :, None, None]), uu)
            xs = (yv[None, None, :, None] + uu - d[..., None, None]).clamp(min=0)
            vs = Es + Jx(xs)
            sm, sq = vs.max(-1)
            xsm = torch.gather(xs, 3, sq[..., None])[..., 0]
            xb = (bv[None, None, :] - l[..., None] - d[..., None]).clamp(min=0)
            vb = Rb_all[ii, e] + torch.where(z[..., None], torch.zeros_like(Jtop)[..., None], Jx(xb))   # path up: J((b-l-d)+); down: J added below
            cm = torch.cummax(vb.flip(-1), -1)
            SMv = cm.values.flip(-1); SMa = (BCY - 1 - cm.indices).flip(-1)
            idx = (yv[None, None, :] + tb.LS_t[None, :, None]).expand(P, N, NCY)
            xK = (yv[None, None, :] + tb.K_t[None, :, None] - d[..., None]).clamp(min=0)
            lg = torch.gather(SMv, 2, idx.clamp(max=BCY - 1)) + C.COST * Iv + HdK_all[ii, e] + torch.where(z[..., None], Jx(xK), torch.zeros_like(Iv))
            bst = torch.gather(SMa, 2, idx.clamp(max=BCY - 1))
            xlg = torch.where(z[..., None], xK, (bst - l[..., None] - d[..., None]).clamp(min=0))
            Lt = lg > sm
            Kt = torch.maximum(sm, lg)
            Xt = torch.where(Lt, xlg, xsm); Qt = torch.where(Lt, bst - yv[None, None, :], sq)
''' + s[i1:]
i0 = s.index("        qs = q.clamp(max=tb.LSm - 1)\n"); i1 = s.index("# ----------------------------------------------------------------------------- optimisation of alpha per path")
s = s[:i0] + '''        qs = q.clamp(max=tb.LSm - 1)
        vs = tabs['Es'][ii, E, y, qs]
        vb = tabs['Rb'][ii, E, (y + q).clamp(max=tb.BCY - 1)] + C.COST * y.double() + tabs['HdK'][ii, E, y]
        # (b at the top of the grid is clamped exactly as in solve)
        return tot + torch.where(big, vb, vs).sum()


''' + s[i1:]
rep("""        z = np.load(os.path.join(OUT, f'vtab_N{tb.N}_k{tb.kf}.npz'))
        return tb.theta_from_tables([z[f'l{i}'] for i in range(tb.N)]), 'lagr'""", """        V = np.load(os.path.join(OUT, f'lagh_d1_N{tb.N}_k{tb.kf}_c_V.npz'))['V'].astype(np.float64)
        return tb.theta_from_tables([V[i] for i in range(tb.N)]), 'lagh'""")
rep("f'ir2_{a.split}_N", "f'irh_{a.split}_N"); rep("f'v2_N{a.N}", "f'vh_N{a.N}"); rep("f'ir2_check_N", "f'irh_check_N")
# check(): phi recomputation for the delayed problem
rep("""                EVe = T[e] @ v[i]
                s = 0.0
                for l, pl in enumerate(tb.pL[i]):
                    uu = max(q - l, 0)
                    if z: uu = min(uu, int(tb.K[i]))
                    aa = y + uu
                    for d, pd in enumerate(tb.pD[i]):
                        s += pl * pd * (C.PRICE * min(d, aa) - C.PEN * max(d - aa, 0) + EVe[max(aa - d, 0)])
""", """                s = 0.0; zo = tb.ex.zown[i]
                for zz in (0, 1):
                    pz = float(T[e][zo == zz].sum()); EVe = T[e][zo == zz] @ v[i][zo == zz]
                    for l, pl in enumerate(tb.pL[i]):
                        uu = max(q - l, 0)
                        if zz: uu = min(uu, int(tb.K[i]))
                        aa = y + uu
                        for d, pd in enumerate(tb.pD[i]):
                            s += pl * pd * (pz * (C.PRICE * min(d, aa) - C.PEN * max(d - aa, 0)) + EVe[max(aa - d, 0)])
""")
open(os.path.join(HB, 'irh.py'), 'w').write(s)
