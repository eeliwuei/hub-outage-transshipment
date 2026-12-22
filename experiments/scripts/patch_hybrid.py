"""adds the 'scaled' form (no probe; stores on a suspected hub keep ordering rho * P(up) times their open-hub order) to planner3.py of a tree made
from the priced tree, and lets cma3.py keep the transport multiplier of its starting file. usage: patch_hybrid.py POLICY3_DIR"""
import sys
d = sys.argv[1]; p = d + '/planner3.py'; s = open(p).read()
a = "        if p.get('form') == 'all': return self.priced_resume(q)\n"; assert s.count(a) == 1
s = s.replace(a, a + "        if p.get('form') == 'scaled': return self.scaled_orders(q)\n")
b = "    def priced_resume(self, q):"; assert s.count(b) == 1
s = s.replace(b, '''    def scaled_orders(self, q):
        kit = self.kit; p = self.probe; q0 = q.copy(); keep = (self.lam, self.attr, self.orf, self.acc); self.acc = None
        for g, (m, j) in enumerate(self.pj):
            pd = self.pdh[:, g]; go = np.nonzero(~(q0[:, m] >= np.ceil(0.5 * kit.LS[m])[None]).any(1) & (pd > p['tau']))[0]
            if not len(go): continue
            up = 1.0 - self.bits[np.arange(kit.nE0) % (2 ** kit.G), g]; b = self.bfit[go] * up[None, None]; b = b / b.sum(2, keepdims=True)
            qo, _ = self._plan(np.ascontiguousarray(np.rint(self.Icur[go]).astype(np.int32)), b, None, False)
            q[np.ix_(go, m)] = np.maximum(q[np.ix_(go, m)], np.ceil(p['rho'] * (1 - pd[go])[:, None] * qo[:, m]))
        self.lam, self.attr, self.orf, self.acc = keep
        return q

''' + b); open(p, 'w').write(s)
c = d + '/cma3.py'; s = open(c).read(); k = "pol.ctm = float(np.exp(x[9]))"; assert s.count(k) == 1
s = s.replace(k, "pol.ctm = float(np.exp(x[9])) * CTM0").replace("G = kit.G; r = np.repeat", "CTM0 = float(z['ctm']) if 'ctm' in z.files else 1.0; G = kit.G; r = np.repeat"); assert s.count('CTM0') == 2; open(c, 'w').write(s)
