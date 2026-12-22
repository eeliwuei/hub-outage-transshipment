"""adds two probe forms to planner3.Planner: 'dp' (probe only when the single-hub model says so) and 'all' (no probe; the whole hub resumes)"""
import sys
f=sys.argv[1]; t=open(f).read()
a="""        p = self.probe; kit = self.kit
        if not p: return q
"""
assert t.count(a)==1
t=t.replace(a,a+"""        if p.get('form') == 'dp': return self.priced_probe(q)
        if p.get('form') == 'all': return self.priced_resume(q)
""")
a="""    def __call__(self, s):
        b = self.belief(s)
        q, X = self.act(s.I, b)
"""
assert t.count(a)==1
t=t.replace(a,'''    def priced_probe(self, q):
        """a probe is placed only at beliefs where the single-hub model with lateral supply does not prefer to wait"""
        kit = self.kit; p = self.probe
        if not hasattr(self, 'dp'):
            self.dp = [hub_dp(kit, m, j) for m, j in self.pj]
        for g, (m, j) in enumerate(self.pj):
            pd = self.pdh[:, g]; act, qs = self.dp[g]; k = np.clip(np.rint(pd * (len(act) - 1)).astype(int), 0, len(act) - 1)
            inf = (q[:, m] >= np.ceil(p['rho'] * kit.LS[m])[None]).any(1); go = ~inf & (pd > p['tau']) & (act[k] != 1)
            q[:, j] = np.where(go, np.maximum(q[:, j], qs[k]), q[:, j])
        return q

    def priced_resume(self, q):
        """no probe: when no informative order is placed and tau < P(down) <= rho, every store on the hub orders as if the hub were open"""
        kit = self.kit; p = self.probe; q0 = q.copy(); keep = (self.lam, self.attr, self.orf, self.acc); self.acc = None
        for g, (m, j) in enumerate(self.pj):
            pd = self.pdh[:, g]; inf = (q0[:, m] >= np.ceil(0.5 * kit.LS[m])[None]).any(1)
            go = np.nonzero(~inf & (pd > p['tau']) & (pd <= p['rho']))[0]
            if not len(go): continue
            up = 1.0 - self.bits[np.arange(kit.nE0) % (2 ** kit.G), g]; b = self.bfit[go] * up[None, None]; b = b / b.sum(2, keepdims=True)
            qo, _ = self._plan(np.ascontiguousarray(np.rint(self.Icur[go]).astype(np.int32)), b, None, False)
            q[np.ix_(go, m)] = np.maximum(q[np.ix_(go, m)], qo[:, m])
        self.lam, self.attr, self.orf, self.acc = keep
        return q

'''+a.replace("        b = self.belief(s)\n","        b = self.belief(s); self.Icur = s.I\n"))
t+='''

def hub_dp(kit, m, j, beta=0.99, G=2001):
    """single-hub model with lateral supply for the stores m of one hub; probe at store j. returns action (0 full, 1 wait, 2 probe) and probe size on a belief grid"""
    nt = kit.nt; r = C.REC; h = float((C.PI_REG * (C.HC + (1 - C.HC) * C.HI)).sum()); c = C.COST; w = 9.0
    oth = [i for i in range(kit.N) if i not in set(m.tolist())]; f = float(nt.CT[np.ix_(oth, m)].mean()); M_ = float(nt.mu[m].sum())
    pmf = kit.pL[j]; ks = np.arange(len(pmf)); cdf = np.cumsum(pmf); qs = np.arange(1, int(kit.LS[j]) + 1)
    eps = np.array([1 - cdf[x - 1] for x in qs]).clip(0, 1); aq = np.array([w * (np.maximum(x - ks, 0) * pmf).sum() - c * x for x in qs])
    p = np.linspace(0, 1, G); phi = lambda x: x * (1 - r) + (1 - x) * h; V = np.zeros(G)
    pz = p[:, None] + (1 - p[:, None]) * eps[None]; pt = np.where(pz > 0, p[:, None] / np.maximum(pz, 1e-300), 0.0)
    for _ in range(5000):
        QF = M_ * ((1 - p) * f - p * c) + beta * ((1 - p) * np.interp(h, p, V) + p * np.interp(1 - r, p, V)); QN = beta * np.interp(phi(p), p, V)
        QP = (1 - p[:, None]) * aq[None] - p[:, None] * c * qs[None] + beta * ((1 - p[:, None]) * (1 - eps[None]) * np.interp(h, p, V) + pz * np.interp(phi(pt), p, V))
        k = QP.argmax(1); Q = np.stack([QF, QN, QP.max(1)]); Vn = Q.max(0); d = np.abs(Vn - V).max(); V = Vn
        if d < 1e-6 * max(1, np.abs(V).max()): break
    return Q.argmax(0), qs[k].astype(float)
'''
open(f,'w').write(t)
