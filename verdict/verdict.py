"""Pre-registered verdict (DESIGN_MAIN.md Sec. 4) for S-HDPO, computed from saved test arrays only (no new test runs).

(a) S-HDPO (5-seed mean per episode) vs the best tuned baseline among B1-B5 by VAL (baselines/out/baselines.json,
    all info variants incl. '-belief'), paired CRN bootstrap with 10,000 resamples. One-sided p for H1: S-HDPO >
    baseline (p = share of bootstrap means <= 0, floored at 1/10,000), Holm over the 6 primary cells at 0.05.
    A cell counts only if diff > 0, gain >= 5%, Holm rejects, and the paired CI of the CVaR95 difference
    (seed-averaged S-HDPO CVaR minus baseline CVaR, 2,000 resamples) has lower end <= 0 (contains 0 or is below 0).
    Bonferroni 95% simultaneous CIs (level 1 - 0.05/6) are also given.
(b) gap to the validated upper bound: Lagrangian gain bound at its largest numerically converged grid
    (bounds/out/grid_*.json); at N=2 the exact DP gain (env/out). Caveat: the bound is on the long-run gain,
    the policy numbers are 260-period episodic means (see verdict/out/longrun.json for the size of that difference).
(c) ablations A1 (nolund), A4 (notrans): reward loss vs S-HDPO seeds 0-2 (paired), and an episode ratio from the
    seed-mean val curves (iterates): target = the lower of the two best seed-mean val values; ratio = episodes at
    which the ablation first reaches the target / episodes at which S-HDPO first reaches it (S-HDPO at 0 episodes
    -> ratio reported as inf, i.e. reached by the untrained theory policy).
(d) N=2 kfrac 0: S-HDPO vs every Kim method (test).
-> verdict/out/verdict.json, verdict/out/verdict_tables.md"""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__)); M = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(M, 'env'))
import numpy as np
from evaluate import cvar
import core as C

BA = os.path.join(M, 'baselines', 'out'); SA = os.path.join(M, 'shdpo', 'out'); BO = os.path.join(M, 'bounds', 'out')
NB = 10_000; NBC = 2_000
PRIMARY = [(N, o) for N in (10, 20, 50) for o in ('full', 'hidden')]


def boot_mean(d, nb=NB, seed=0):
    rng = np.random.default_rng(seed); n = len(d); bs = np.empty(nb)
    for i in range(0, nb, 100):
        k = min(100, nb - i); bs[i:i + k] = d[rng.integers(0, n, (k, n))].mean(1)
    return bs


def boot_cvar(Ws, wb, nb=NBC, seed=1):
    rng = np.random.default_rng(seed); n = wb.shape[0]; bs = np.empty(nb)
    for i in range(nb):
        idx = rng.integers(0, n, n)
        bs[i] = np.mean([cvar(w[idx]) for w in Ws]) - cvar(wb[idx])
    pt = np.mean([cvar(w) for w in Ws]) - cvar(wb)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return dict(diff=float(pt), lo=float(lo), hi=float(hi))


def holm_adj(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


def shdpo_arrays(N, obs, kf, abl='full', seeds=range(5)):
    fs = [os.path.join(SA, 'test_arrays', f'N{N}_{obs}_k{kf}_{abl}_s{s}.npz') for s in seeds]
    fs = [f for f in fs if os.path.exists(f)]
    return [np.load(f) for f in fs]


def curve(N, obs, abl, seeds):
    cs = []
    for s in seeds:
        f = os.path.join(SA, 'runs', f'N{N}_{obs}_k0.0_{abl}_s{s}.json')
        if not os.path.exists(f): continue
        j = json.load(open(f)); cs.append([(c['train_episodes'], c['reward']) for c in j['curve'] if c['which'] == 'iterate'])
    L = min(len(c) for c in cs)
    ep = np.array([c[k][0] for k in range(L) for c in cs[:1]]); val = np.array([[c[k][1] for c in cs] for k in range(L)]).mean(1)
    return ep, val


def first_reach(ep, val, target):
    k = np.nonzero(val >= target - 1e-9)[0]
    return int(ep[k[0]]) if len(k) else None


def main():
    bj = json.load(open(os.path.join(BA, 'baselines.json')))
    out = dict(a={}, b={}, c={}, d={}); md = []
    # ------------------------------------------------------------------ (a)
    rows = []
    for N, obs in PRIMARY:
        cell = bj['cells'][f'N{N}_{obs}_k0.0']; best = cell['best_tuned_B1_B5_by_val']
        brow = [r for r in cell['rows'] if r['method'] == best][0]
        b = np.load(os.path.join(BA, 'test_arrays', f'{best}_N{N}_{obs}_k0.0.npz'))
        S = shdpo_arrays(N, obs, 0.0)
        sr = np.mean([s['reward'] for s in S], 0); d = sr - b['reward']
        bs = boot_mean(d)
        lo, hi = np.quantile(bs, [0.025, 0.975]); blo, bhi = np.quantile(bs, [0.05 / 12, 1 - 0.05 / 12])
        p1 = max((bs <= 0).mean(), 1.0 / NB)
        cv = boot_cvar([s['windows'].astype(float) for s in S], b['windows'].astype(float))
        mu = C.net(N).MUTOT
        rows.append(dict(cell=f'N{N}_{obs}', N=N, obs=obs, best_baseline=best, baseline_val=brow['val'], baseline_test=float(b['reward'].mean()),
                         shdpo_test=float(sr.mean()), n_seeds=len(S), diff=float(d.mean()), gain_pct=float(100 * d.mean() / b['reward'].mean()),
                         ci95=[float(lo), float(hi)], ci_bonf=[float(blo), float(bhi)], p_one_sided=float(p1),
                         corr=float(np.corrcoef(sr, b['reward'])[0, 1]),
                         cvar_diff_raw=cv, cvar_diff_over_mu=dict(diff=cv['diff'] / mu, lo=cv['lo'] / mu, hi=cv['hi'] / mu),
                         shdpo_cvar_over_mu=float(np.mean([cvar(s['windows']) for s in S]) / mu), baseline_cvar_over_mu=float(cvar(b['windows']) / mu)))
    adj = holm_adj([r['p_one_sided'] for r in rows])
    for r, a in zip(rows, adj):
        r['p_holm'] = float(a); r['holm_reject'] = bool(a <= 0.05)
        r['cvar_ok'] = bool(r['cvar_diff_raw']['lo'] <= 0)
        r['counts_for_a'] = bool(r['diff'] > 0 and r['gain_pct'] >= 5 and r['holm_reject'] and r['cvar_ok'])
        r['counts_for_useful_1_5'] = bool(r['diff'] > 0 and 1 <= r['gain_pct'] < 5 and r['holm_reject'] and r['cvar_ok'])
    na = sum(r['counts_for_a'] for r in rows)
    out['a'] = dict(rows=rows, n_cells=na, holds=na >= 4,
                    n_cells_ge1pct=sum(r['diff'] > 0 and r['gain_pct'] >= 1 and r['holm_reject'] and r['cvar_ok'] for r in rows))
    # ------------------------------------------------------------------ (b)
    brows = []
    for N, obs in PRIMARY:
        g = json.load(open(os.path.join(BO, f'grid_N{N}_k0.0_lagr_N{N}_k0.0.json')))
        sm = np.mean([s['reward'].mean() for s in shdpo_arrays(N, obs, 0.0)])
        brows.append(dict(cell=f'N{N}_{obs}', UB=g['UB_largest_grid'], UB_converged=g['converged'], shdpo=float(sm),
                          gap_pct=float(100 * (g['UB_largest_grid'] - sm) / g['UB_largest_grid'])))
    n2 = {}
    for kf in ('0.0',):
        dp = json.load(open(os.path.join(M, 'env', 'out', f'dp2_k{kf}_N400_Q300_S60.json')))
        hb = json.load(open(os.path.join(M, 'env', 'out', f'dp2_hidden_k{kf}_N400_Q300_S60.json')))
        for obs in ('full', 'hidden'):
            sm = float(np.mean([s['reward'].mean() for s in shdpo_arrays(2, obs, float(kf))]))
            n2[obs] = dict(shdpo=sm, dp_gain=dp['transship']['gain'], gap_pct_to_full_dp=100 * (dp['transship']['gain'] - sm) / dp['transship']['gain'],
                           hidden_lb_val=hb['lower_bound']['reward'] if obs == 'hidden' else None)
    nb_ = sum(r['gap_pct'] <= 5 for r in brows)
    n2_ok = n2['full']['gap_pct_to_full_dp'] <= 1 and n2['hidden']['gap_pct_to_full_dp'] <= 1
    out['b'] = dict(rows=brows, n_cells_le5=nb_, n2=n2, n2_within_1pct_both=bool(n2_ok), holds=bool(nb_ >= 4 or n2_ok),
                    note='hidden N=2: the exact POMDP optimum is not known; the full-obs DP gain is an upper bound, so the hidden gap is '
                         'measured against it (the only certified value). The (b) route at N=2 fails already under full obs.')
    # ------------------------------------------------------------------ (c)
    crows = []
    for N in (10, 20):
        for obs in ('full', 'hidden'):
            base = shdpo_arrays(N, obs, 0.0, 'full', range(3)); br = np.mean([s['reward'] for s in base], 0)
            for abl in ('nolund', 'notrans'):
                A = shdpo_arrays(N, obs, 0.0, abl, range(3))
                if not A: continue
                ar = np.mean([s['reward'] for s in A], 0); d = br - ar; bs = boot_mean(d, 2000, 3)
                eS, vS = curve(N, obs, 'full', range(3)); eA, vA = curve(N, obs, abl, range(3))
                tgt = min(vS.max(), vA.max()); fs = first_reach(eS, vS, tgt); fa = first_reach(eA, vA, tgt)
                ratio = (float('inf') if fs == 0 else fa / fs) if fa is not None else None
                crows.append(dict(cell=f'N{N}_{obs}', ablation={'nolund': 'A1', 'notrans': 'A4'}[abl], shdpo_s012=float(br.mean()), abl=float(ar.mean()),
                                  loss_pct=float(100 * d.mean() / br.mean()), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                  best_val_shdpo=float(vS.max()), best_val_abl=float(vA.max()), target=float(tgt),
                                  episodes_shdpo=fs, episodes_abl=fa, episode_ratio=ratio,
                                  qualifies=bool(100 * d.mean() / br.mean() >= 2 or (ratio is not None and ratio >= 3))))
    cells_c = sorted({r['cell'] for r in crows if r['qualifies']})
    out['c'] = dict(rows=crows, cells_qualifying=cells_c, holds=len(cells_c) >= 3,
                    note='ablations exist only at N=10 and N=20 (4 of 6 primary cells); A1/A4 at N=50 were not run.')
    # ------------------------------------------------------------------ (d)
    c2 = bj['cells']['N2_full_k0.0']; kim = [(r['method'], r['reward']) for r in c2['rows'] if r['method'][0] == 'K']
    kb = max(kim, key=lambda x: x[1])
    out['d'] = dict(kim_best=kb, shdpo_full=n2['full']['shdpo'], shdpo_hidden=n2['hidden']['shdpo'],
                    ratio_full=n2['full']['shdpo'] / kb[1], ratio_hidden=n2['hidden']['shdpo'] / kb[1],
                    holds=bool(n2['full']['shdpo'] >= 1.2 * kb[1] and n2['hidden']['shdpo'] >= 1.2 * kb[1]))
    A, B_, Cc, D = (out[k]['holds'] for k in 'abcd')
    if A and B_ and Cc and D: v = 'breakthrough'
    elif B_ and D and out['a']['n_cells_ge1pct'] >= 4 and not A: v = 'useful but not a breakthrough'
    else: v = 'no breakthrough'
    out['verdict'] = v
    lr = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, 'out', 'longrun', '*.json')))]
    out['longrun'] = [{k: x[k] for k in ('name', 'N', 'obs', 'kfrac', 'seed', 'n', 'E260', 'E260_se', 'E2600', 'E2600_se', 'diff', 'diff_se')} for x in lr]
    json.dump(out, open(os.path.join(HERE, 'out', 'verdict.json'), 'w'), indent=1, default=float)
    # ------------------------------------------------------------------ tables
    md += ['## (a) S-HDPO vs best tuned baseline (by val), paired test, 20,000 CRN episodes', '',
           '| cell | best B (val) | B test | S-HDPO test | diff | gain % | 95% CI | Bonf. CI | p one-sided | p Holm | CVaR95 diff / mu_net [CI] | counts |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        cv = r['cvar_diff_over_mu']
        md.append(f"| {r['cell']} | {r['best_baseline']} | {r['baseline_test']:.2f} | {r['shdpo_test']:.2f} | {r['diff']:.2f} | {r['gain_pct']:+.2f} | "
                  f"[{r['ci95'][0]:.1f}, {r['ci95'][1]:.1f}] | [{r['ci_bonf'][0]:.1f}, {r['ci_bonf'][1]:.1f}] | {r['p_one_sided']:.4f} | {r['p_holm']:.4f} | "
                  f"{cv['diff']:+.3f} [{cv['lo']:+.3f}, {cv['hi']:+.3f}] | {'yes' if r['counts_for_a'] else 'no'} |")
    md += ['', f"(a): {na} of 6 cells qualify; holds = {out['a']['holds']}.", '',
           '## (b) gap to the upper bound', '', '| cell | Lagrangian gain UB (largest grid) | converged | S-HDPO | gap % |', '|---|---|---|---|---|']
    for r in brows: md.append(f"| {r['cell']} | {r['UB']:.2f} | {r['UB_converged']} | {r['shdpo']:.2f} | {r['gap_pct']:.2f} |")
    md += ['', f"N=2: full {n2['full']['shdpo']:.2f} vs DP {n2['full']['dp_gain']:.3f} (gap {n2['full']['gap_pct_to_full_dp']:.2f}%); hidden "
           f"{n2['hidden']['shdpo']:.2f} (gap to the full-obs DP {n2['hidden']['gap_pct_to_full_dp']:.2f}%, hidden LB {n2['hidden']['hidden_lb_val']:.2f} val).",
           f"(b): {nb_} of 6 cells within 5%; N=2 route {n2_ok}; holds = {out['b']['holds']}.", '',
           '## (c) ablations (S-HDPO seeds 0-2 vs ablation seeds 0-2, test; episodes from seed-mean val curves)', '',
           '| cell | ablation | S-HDPO | ablation | loss % | 95% CI of diff | target val | episodes S-HDPO | episodes abl. | ratio | qualifies |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in crows:
        md.append(f"| {r['cell']} | {r['ablation']} | {r['shdpo_s012']:.2f} | {r['abl']:.2f} | {r['loss_pct']:+.2f} | [{r['ci95'][0]:.1f}, {r['ci95'][1]:.1f}] | "
                  f"{r['target']:.1f} | {r['episodes_shdpo']} | {r['episodes_abl']} | {r['episode_ratio']} | {r['qualifies']} |")
    md += ['', f"(c): qualifying cells {cells_c}; holds = {out['c']['holds']}.", '',
           f"## (d) N=2 vs Kim", '', f"Best Kim method {kb[0]} {kb[1]:.2f}; S-HDPO full {n2['full']['shdpo']:.2f} ({out['d']['ratio_full']:.2f}x), "
           f"hidden {n2['hidden']['shdpo']:.2f} ({out['d']['ratio_hidden']:.2f}x); holds = {D}.", '',
           '## Episodic (260) vs long-run (2,600 scored periods) mean, same dev paths', '',
           '| policy | cell | n | E260 (SE) | E2600 (SE) | E260 - E2600 (SE) |', '|---|---|---|---|---|---|']
    for x in out['longrun']:
        md.append(f"| {x['name']}{'' if x['seed'] is None else ' s' + str(x['seed'])} | N{x['N']} {x['obs']} | {x['n']} | {x['E260']:.2f} ({x['E260_se']:.2f}) | "
                  f"{x['E2600']:.2f} ({x['E2600_se']:.2f}) | {x['diff']:+.2f} ({x['diff_se']:.2f}) |")
    md += ['', f"## Verdict: {v}"]
    open(os.path.join(HERE, 'out', 'verdict_tables.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
