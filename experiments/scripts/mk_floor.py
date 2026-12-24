import glob,os
T=os.path.expanduser('~/scv_route_a/envs/')
for d in sorted(glob.glob(T+'hy_*')):
    p=d+'/work/main/policy3/planner3.py'; s=open(p).read()
    if "'floor'" not in s:
        a="        if p.get('form') == 'scaled': return self.scaled_orders(q)\n"; assert s.count(a)==1
        s=s.replace(a,a+"        if p.get('form') == 'floor': return self.floor_orders(q)\n")
        b="    def priced_resume(self, q):"; assert s.count(b)==1
        s=s.replace(b,'''    def floor_orders(self, q):
        """no separate probe: every store on a suspected hub orders at least a share rho (1 - P(down)) of its mean demand"""
        kit = self.kit; p = self.probe; q0 = q.copy(); mu = np.asarray(kit.nt.mu, float)
        for g, (m, j) in enumerate(self.pj):
            pd = self.pdh[:, g]; go = np.nonzero(~(q0[:, m] >= np.ceil(0.5 * kit.LS[m])[None]).any(1) & (pd > p['tau']))[0]
            if len(go): q[np.ix_(go, m)] = np.maximum(q[np.ix_(go, m)], np.ceil(p['rho'] * (1 - pd[go])[:, None] * mu[m][None]))
        return q

'''+b)
        open(p,'w').write(s)
    s=open(d+'/work/main/route_a/sel_hy.py').read()
    s=s.replace("H = {'refit': load(f'cma_N{N}_hidden_H', True)[0]}","H = {}").replace("form='scaled'","form='floor'")
    s=s.replace("'refit': H['refit'], best: H[best]}","'scaled_sel': SC, best: H[best]}").replace("rule_minus_refit=gain('rule', 'refit')","floor_minus_scaled=gain(best, 'scaled_sel')")
    s=s.replace("    tr = {t:","    so = json.load(open(os.path.join(HERE0, 'out', 'sel_hy.json')))['selected']; z = None\n    if so == 'refit': SC = load(f'cma_N{N}_hidden_H', True)[0]\n    else:\n        SC = variant(f'cma_N{N}_hidden_' + so[0], float(so[2:])); SC.probe = dict(SC.probe, form='scaled')\n    tr = {t:",1)
    s=s.replace("'sel_hy.json'), 'w')","'sel_floor.json'), 'w')").replace("'sel_hy.npz'","'sel_floor.npz'").replace("('scaled' if t == best else t)","('floor' if t == best else t)")
    s=s.replace("print('%s sel %s rule-scaled","print('%s sel %s rule-floor").replace("% (C.VARIANT.get('name')","% (os.path.basename(os.path.abspath(HERE0 + '/../../..'))",1)
    open(d+'/work/main/route_a/sel_floor.py','w').write(s)
