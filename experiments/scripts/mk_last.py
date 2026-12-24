import os
r=os.path.expanduser('~/scv_route_a/work/main/route_a/'); s=open(r+'wait_scaled.py').read()
i=s.index('SEL = json'); j=s.index('def km(')
s=s[:i]+'''FS = json.load(open(ROOT + f"hybrid{N}/work/main/route_a/out/sel_floor_{N}.json"))["selected"]; SEL = {10: "HVp1", 20: "HRp0"}[N]; HD = ROOT + f"hybrid{N}/work/main/policy3/out/cma_N{N}_hidden_"
POLS = {"rule": lambda: load(P0, g({10: "V1", 20: "R0"}[N], "p")), "share_of_order": lambda: load(PH, HD + SEL + ".npz"), "share_of_demand": lambda: load(PH, HD + FS + ".npz"), "none": lambda: load(P0, g({10: "orig", 20: "R0"}[N], "n"))}
'''+s[j:]
s=s.replace("delays = []; cens = []","delays = []; cens = []; ep = [[], []]")
s=s.replace("if t >= ex.Tw: delays.extend(wait[fin].tolist()); cens.extend(wait[cen].tolist())","if t >= ex.Tw: delays.extend(wait[fin].tolist()); cens.extend(wait[cen].tolist()); ep[0].extend(np.nonzero(fin)[0].tolist()); ep[1].extend(np.nonzero(cen)[0].tolist())")
s=s.replace("np.array(cens + wait[wait >= 0].tolist())","np.array(cens + wait[wait >= 0].tolist()), (c * 100000 + lo + np.array(ep[0], int), c * 100000 + lo + np.array(ep[1] + np.nonzero(wait >= 0)[0].tolist(), int))")
a="res[tag] = dict("; assert s.count(a)==1
s=s.replace(a,"""ed = np.concatenate([x[4][0] for x in o]); ec = np.concatenate([x[4][1] for x in o]); ids = np.arange(0)
        ids = np.array(sorted({c * 100000 + l for t_, c, lo_, hi_ in jobs if t_ == tag for l in range(lo_, hi_)})); pos = {v: i for i, v in enumerate(ids)}; H = 52; n0 = len(ids); A = np.zeros((n0, H + 1)); B = np.zeros((n0, H + 1)); Sm = np.zeros(n0); Ct = np.zeros(n0)
        for v, e in zip(d, ed): A[pos[e], min(int(v), H)] += 1; Sm[pos[e]] += v; Ct[pos[e]] += 1
        for v, e in zip(cn, ec): B[pos[e], min(int(v), H)] += 1
        rg = np.random.default_rng(0); bm = []; bk = []
        for _ in range(1000):
            w = np.bincount(rg.integers(0, n0, n0), minlength=n0).astype(float); bm.append(w @ Sm / (w @ Ct)); a = w @ A; b = w @ B; nr = (a + b)[::-1].cumsum()[::-1][:H]; bk.append(np.cumprod(1 - a[:H] / np.maximum(nr, 1)).sum())
        ci = lambda x: [round(float(y), 3) for y in np.percentile(x, [2.5, 97.5])]
        res[tag] = dict(wait_ci=ci(bm), km_ci=ci(bk), **""")
s=s.replace("wait_scaled_N{N}.json","wait_ci_N{N}.json").replace("dict(selected=SEL, N=N","dict(selected=[SEL, FS], N=N")
open(r+'wait_ci.py','w').write(s)
T=os.path.expanduser('~/scv_route_a/envs/hy_base/work/main/route_a/'); s=open(T+'sel_hy.py').read(); i=s.index("if __name__ == '__main__':")
open(T+'tau_sweep.py','w').write(s[:i]+'''if __name__ == '__main__':
    R = {}
    for t in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        a = load('cma_N10_hidden_c', True)[0]; a.probe = dict(a.probe, tau=t); b = load('cma_N10_hidden_H', True)[0]; b.probe = dict(b.probe, tau=t); R[f'rule_{t}'] = a; R[f'share_{t}'] = b
    o = {}
    for sp in ('train', 'val'):
        ar = evaluate_all(R, sp, NE)
        for k in ('rule', 'share'):
            for t in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5): x = ar[f'{k}_{t}']['reward'] - ar[f'{k}_0.1']['reward']; o[f'{sp}|{k}|{t}'] = [round(float(ar[f'{k}_{t}']['reward'].mean()), 1), round(float(x.mean()), 1), round(float(x.std(ddof=1) / len(x) ** .5), 1)]
    json.dump(o, open('out/tau_sweep.json', 'w'), indent=1); print(json.dumps(o))
''')
