"""Review-repair recomputation (F2R) -> out/strict2.json, out/strict2.md. Only saved test2 arrays, val curves, bounds2.json and tuning json.
Reuses verdict/verdict.py boot_mean (10,000 resamples), boot_cvar (2,000) and holm_adj."""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__)); M = os.path.join(HERE, '..')
sys.path.insert(0, M + '/env'); sys.path.insert(0, M + '/verdict')
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import verdict as VD
import core as C
from tune2b import shdpo_total
OUT = os.path.join(HERE, 'out'); SO = M + '/shdpo2/out'
CELLS = ['N10_full', 'N10_hidden', 'N20_full', 'N20_hidden', 'N50_full', 'N50_hidden']; ALLC = CELLS + ['N2_full', 'N2_hidden']
sel = json.load(open(OUT + '/selection2b.json'))['cells']
J = lambda f: json.load(open(f))
def sh(c, v='full', seeds=range(5)): return [np.load(f'{SO}/test2_arrays/{c}_k0.0_{v}_s{s}.npz') for s in seeds]
def ref(n, c):
    if n == 'D1': return [np.load(f'{OUT}/test2_arrays/D1_{c}_k0.0_s{s}.npz') for s in range(5)]
    if n == 'B5-belief-r1' and c == 'N2_hidden': return sh(c, seeds=[0])            # the S-HDPO v2 N2 hidden final IS the anchor (byte-identical seeds)
    nm = n
    if n.endswith('-x3') and not os.path.exists(f'{OUT}/test2_arrays/{n}_{c}_k0.0.npz'):
        assert J(f'{OUT}/val2/{n}_{c}_k0.0.json')['meta']['unchanged'], n; nm = n[:-3]   # -x3 vector equals the 2E vector: same policy
    return [np.load(f'{OUT}/test2_arrays/{nm}_{c}_k0.0.npz')]
def comp(a):
    c, n, cv = a; N = int(c.split('_')[0][1:]); mu = C.net(N).MUTOT
    S = sh(c); R = ref(n, c); sr = np.mean([s['reward'] for s in S], 0); br = np.mean([r['reward'] for r in R], 0); d = sr - br
    dem = float(max(np.abs((x['rev'] + x['pen']) / 26 - S[0]['demand']).max() for x in R))
    bs = VD.boot_mean(d); o = dict(cell=c, ref=n, shdpo=float(sr.mean()), ref_test2=float(br.mean()), diff=float(d.mean()), se=float(d.std(ddof=1) / len(d) ** .5),
        gain_pct=float(100 * d.mean() / br.mean()), ci95=np.quantile(bs, [.025, .975]).tolist(), p_one_sided=float(max((bs <= 0).mean(), 1e-4)), demand_maxdiff=dem,
        cvar_shdpo=float(np.mean([VD.cvar(s['windows']) for s in S]) / mu), cvar_ref=float(np.mean([VD.cvar(r['windows']) for r in R]) / mu))
    if cv:
        Ws = [s['windows'].astype(float) for s in S]; Wr = [r['windows'].astype(float) for r in R]
        if len(Wr) == 1: b = VD.boot_cvar(Ws, Wr[0]); o['cvar_diff_over_mu'] = {k: b[k] / mu for k in ('diff', 'lo', 'hi')}
        else:
            rng = np.random.default_rng(1); n_ = Wr[0].shape[0]; z = []
            for _ in range(2000):
                i = rng.integers(0, n_, n_); z.append(np.mean([VD.cvar(w[i]) for w in Ws]) - np.mean([VD.cvar(w[i]) for w in Wr]))
            o['cvar_diff_over_mu'] = dict(diff=o['cvar_shdpo'] - o['cvar_ref'], lo=float(np.quantile(z, .025) / mu), hi=float(np.quantile(z, .975) / mu))
        o['cvar_ok'] = o['cvar_diff_over_mu']['lo'] <= 0
    return o
def curve(c, v, seeds):
    cs = [[(x['train_episodes'], x['val_reward']) for x in J(f'{SO}/runs/{c}_k0.0_{v}_s{s}.json')['curve'] if x['which'] == 'iterate'] for s in seeds]
    L = min(map(len, cs)); return np.array([cs[0][k][0] for k in range(L)]), np.array([[x[k][1] for x in cs] for k in range(L)]).mean(1)
if __name__ == '__main__':
    fam = {'registered': lambda s: s['registered'], 'registered_x3': lambda s: s['registered_x3'], 'strict_2E': lambda s: s['strict_2E'], 'strict_x3': lambda s: s['strict_x3']}
    jobs = {(c, f(sel[c]), True) for c in ALLC for f in fam.values()}
    extra = {}
    for c in ALLC:
        o = c.split('_')[1]; L = ['B5-belief-r1', 'B6-belief', 'D1'] if o == 'hidden' else ['B5', 'B6', 'D1']
        if f'B6-belief-x3' in sel[c]['val_x3']: L.append('B6-belief-x3')
        if 'B6-x3' in sel[c]['val_x3']: L.append('B6-x3')
        for n in L:
            if (c, n, True) not in jobs: jobs.add((c, n, False))
    jobs = sorted(jobs)
    with ProcessPoolExecutor(16) as ex: R = list(ex.map(comp, jobs, chunksize=1))
    by = {(r['cell'], r['ref']): r for r in R}
    out = dict(comparisons=R, families={}, selection=sel)
    for k, f in fam.items():
        rows = [dict(by[c, f(sel[c])]) for c in CELLS]; adj = VD.holm_adj([r['p_one_sided'] for r in rows])
        for r, a in zip(rows, adj):
            r['p_holm'] = float(a); r['counts_5pct'] = bool(r['diff'] > 0 and r['gain_pct'] >= 5 and a <= .05 and r['cvar_ok']); r['counts_1pct'] = bool(r['diff'] > 0 and r['gain_pct'] >= 1 and a <= .05 and r['cvar_ok'])
        out['families'][k] = dict(rows=rows, n_5pct=sum(r['counts_5pct'] for r in rows), n_1pct=sum(r['counts_1pct'] for r in rows))
    # (b)
    B = J(M + '/bounds2/out/bounds2.json')['ir2']; out['b'] = {}
    for c in CELLS:
        ub = B[c.split('_')[0] + '_k0.0']['ub95']; s = float(np.mean([x['reward'].mean() for x in sh(c)])); out['b'][c] = dict(ub95=ub, shdpo=s, gap_pct=100 * (ub - s) / ub)
    ex2 = 803.5694
    for c in ('N2_full', 'N2_hidden'):
        s = float(np.mean([x['reward'].mean() for x in sh(c)])); out['b'][c] = dict(exact_full_obs=ex2, shdpo=s, gap_pct=100 * (ex2 - s) / ex2)
    # ablations (paired, seeds 0-2) and episode ratio
    out['abl'] = []
    for c in CELLS[:4]:
        F = np.mean([x['reward'] for x in sh(c, seeds=range(3))], 0)
        for v in ('R1', 'R2', 'R3', 'R4'):
            if not os.path.exists(f'{SO}/test2_arrays/{c}_k0.0_{v}_s0.npz'): continue
            A = np.mean([x['reward'] for x in sh(c, v, range(3))], 0); d = F - A
            eS, vS = curve(c, 'full', range(3)); eA, vA = curve(c, v, range(3)); tgt = min(vS.max(), vA.max()); fs = VD.first_reach(eS, vS, tgt); fa = VD.first_reach(eA, vA, tgt)
            out['abl'].append(dict(cell=c, abl=v, v2_s012=float(F.mean()), abl_test2=float(A.mean()), loss_pct=float(100 * d.mean() / F.mean()), se=float(d.std(ddof=1) / len(d) ** .5),
                target_val=float(tgt), episodes_v2=fs, episodes_abl=fa, episode_ratio=(float('inf') if fs == 0 else fa / fs)))
    # (d) Kim
    out['kim'] = {}
    for k in ('K1', 'K2', 'K3'):
        for m in ('greedy', 'sampled'):
            v = [float(np.load(f'{OUT}/test2_arrays/{k}-{m}_N2_full_k0.0_s{s}.npz')['reward'].mean()) for s in range(5)]; out['kim'][f'{k}-{m}'] = dict(seeds=v, mean=float(np.mean(v)))
    # budgets
    out['budget'] = {}
    for c in ALLC:
        N, o = c.split('_'); N = int(N[1:]); r = J(f'{SO}/runs/{c}_k0.0_full_s0.json'); tj = {}
        for f in glob.glob(f'{OUT}/val2/*_{c}_k0.0.json') + glob.glob(f'{OUT}/val2/D1_{c}_k0.0_s0.json') + glob.glob(f'{OUT}/val2/P1_{c}_k0.0_s0.json'):
            j = J(f); tj[j['name']] = j['meta'].get('train_episodes_total')
        out['budget'][c] = dict(shdpo_train=r['train_episodes'], shdpo_m1_brute=(J(M + f'/shdpo2/out/m1_brute_N{N}.json')['episodes']['train'] if N in (10, 20) else 0),
            shdpo_anchor_tuning=(J(M + f'/baselines/out/tune/B5_belief_N{N}_k0.0.json')['episodes']['train'] if o == 'hidden' else 0), shdpo_total=shdpo_total(N, o), shdpo_val_per_seed=r['episodes']['val'], baselines=tj)
    # anchor vs selected hidden, byte identity
    import hashlib
    out['n2_hidden_hash'] = sorted({hashlib.md5(x['reward'].tobytes()).hexdigest() for x in sh('N2_hidden')})
    json.dump(out, open(OUT + '/strict2.json', 'w'), indent=1, default=float)
    f = lambda x, d=1: f'{x:.{d}f}'
    L = ['# Review repair (F2R): S-HDPO v2 against the registered and the strict references (test2, 20,000 paired episodes, 5-seed mean)', '',
         'Val-selected references: out/selection2b.json. gain % = paired mean difference / reference mean. CVaR95 = per mu_net, difference S-HDPO minus reference (2,000 bootstrap resamples).', '']
    for k, v in out['families'].items():
        L += [f'## Reference family: {k} ({v["n_5pct"]} of 6 cells pass (a) at 5%; {v["n_1pct"]} of 6 at 1%)', '', '| cell | reference (by val) | ref test2 | S-HDPO v2 | diff (SE) | gain % | 95% CI | p Holm | CVaR diff [CI] | passes 5% |', '|---|---|---|---|---|---|---|---|---|---|']
        for r in v['rows']:
            q = r['cvar_diff_over_mu']; L.append(f"| {r['cell']} | {r['ref']} | {f(r['ref_test2'])} | {f(r['shdpo'])} | {f(r['diff'])} ({f(r['se'],2)}) | {f(r['gain_pct'],2)} | [{f(r['ci95'][0])}, {f(r['ci95'][1])}] | {f(r['p_holm'],4)} | {q['diff']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] | {'yes' if r['counts_5pct'] else 'no'} |")
        L.append('')
    L += ['## Every reference with test2 that was requested by the findings', '', '| cell | reference | ref test2 | S-HDPO v2 | diff (SE) | gain % | CVaR S-HDPO / ref |', '|---|---|---|---|---|---|---|']
    for r in sorted(R, key=lambda r: (ALLC.index(r['cell']), r['ref'])): L.append(f"| {r['cell']} | {r['ref']} | {f(r['ref_test2'])} | {f(r['shdpo'])} | {f(r['diff'])} ({f(r['se'],2)}) | {f(r['gain_pct'],2)} | {f(r['cvar_shdpo'],3)} / {f(r['cvar_ref'],3)} |")
    L += ['', '## (b) gap to the IR bound ub95 (hidden: full-information bound); slack of the bound at N >= 10 is unknown', '', '| cell | bound | S-HDPO v2 | gap % |', '|---|---|---|---|'] + [f"| {c} | {f(x.get('ub95', x.get('exact_full_obs')))} | {f(x['shdpo'])} | {f(x['gap_pct'],2)} |" for c, x in out['b'].items()]
    L += ['', '## Ablations R1-R4 (seeds 0-2, paired) and episode ratio from seed-mean val curves', '', '| cell | ablation | v2 | ablation | loss % | SE | episodes v2 | episodes abl | ratio |', '|---|---|---|---|---|---|---|---|---|'] + [f"| {r['cell']} | {r['abl']} | {f(r['v2_s012'])} | {f(r['abl_test2'])} | {f(r['loss_pct'],2)} | {f(r['se'],2)} | {r['episodes_v2']} | {r['episodes_abl']} | {f(r['episode_ratio'],2)} |" for r in out['abl']]
    L += ['', '## (d) Kim methods on test2 at N=2 (round-1 tables; policies do not read obs)', '', '| policy | mean of 5 seeds | seeds |', '|---|---|---|'] + [f"| {k} | {f(v['mean'])} | {', '.join(f(x) for x in v['seeds'])} |" for k, v in out['kim'].items()]
    L += ['', '## Train episodes per seed (S-HDPO v2: training + M1 brute force + hidden anchor tuning)', '', '| cell | S-HDPO train | M1 brute | anchor tuning | S-HDPO total | val per seed | baselines |', '|---|---|---|---|---|---|---|']
    for c, b in out['budget'].items(): L.append(f"| {c} | {b['shdpo_train']} | {b['shdpo_m1_brute']} | {b['shdpo_anchor_tuning']} | {b['shdpo_total']} | {b['shdpo_val_per_seed']} | " + ', '.join(f'{k} {v}' for k, v in sorted(b['baselines'].items()) if v is not None) + ' |')
    open(OUT + '/strict2.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
