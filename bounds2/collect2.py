"""bounds2/collect2.py -- collect the round-2 bounds into out/bounds2.json (every number read from out/*.json).
Run after all val runs finished. Cells and their val runs: runs_for() (V chosen on dev, see out/pick_*.txt).
Reported bound per cell = max(plain, control-variate) estimate of the mean + 1.96 SE over val paths
+ max(0, increase of the mean when the per-path grid is doubled). Control variates: 5 exogenous path features (share of
time >= 1 / >= 2 hubs down, mean hubs down, share in regime 2 / 1) whose stationary means are known exactly."""
import os, json, glob
import numpy as np
import extras
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')
R1 = json.load(open(os.path.join(HERE, '..', 'bounds', 'out', 'bounds.json')))


def pick(N):
    f = os.path.join(OUT, f'pick_N{N}_k00.txt')
    if not os.path.exists(f): return None
    return open(f).read().split('->')[1].split()[0]


def runs_for(N, kf):
    if N == 2 and kf == 0.0:
        return sorted(glob.glob(os.path.join(OUT, 'ir2_val_N2_k0.0_v2_N2_k0.0_np64_it400_T520_k5_b_np96_it250_T1040_nb2.2_f[12].json')))
    if N == 2 and kf == 0.5:
        return sorted(glob.glob(os.path.join(OUT, 'ir2_val_N2_k0.5_v2_N2_k0.5_np64_it400_T520_k5_b_np96_it250_T1040_nb2.2_f1.json')))
    if kf == 0.0:
        v = pick(N)
        if v is None: return []
        vn = os.path.basename(v).replace('.npz', '')
        return sorted(glob.glob(os.path.join(OUT, f'ir2_val_N{N}_k0.0_{vn}_np*_it200_T1040_nb2.2_q*.json')))
    return sorted(glob.glob(os.path.join(OUT, f'ir2_val_N{N}_k0.5_v2_N{N}_k0.5_*_a_np*_it200_T1040_nb2.2_p2*.json')))


def cell(N, kf):
    fs = runs_for(N, kf)
    if not fs: return dict(finished=False, note='no finished val run')
    return pool(N, kf, fs)


def pool(N, kf, fs):
    rs = [json.load(open(f)) for f in fs]
    assert len({r['V'] for r in rs}) == 1
    seeds = [(r['seed0'], r['n_paths']) for r in rs]
    assert len({s for s, _ in seeds}) == len(seeds), 'duplicate val seeds'
    v = np.concatenate([r['per_path'] for r in rs]); f = np.concatenate([r['per_path_round1'] for r in rs])
    X = np.concatenate([np.array(r['cv_X']) for r in rs]); mu = np.array(rs[0]['cv_mu'])
    n = len(v); m = float(v.mean()); se = float(v.std(ddof=1) / np.sqrt(n))
    lad = max(max(0.0, r['ladder']['mean_big'] - r['mean']) for r in rs)
    lad_abs = max(r['ladder']['max_abs_diff'] for r in rs)
    # control variate (exo features with exactly known stationary means): supplementary only, not the reported bound
    Xc = X - mu; A = np.c_[np.ones(n), Xc]; b = np.linalg.lstsq(A, v, rcond=None)[0]
    res = v - Xc @ b[1:]
    cv_se = float(res.std(ddof=1 + Xc.shape[1]) / np.sqrt(n)) if n > 1 + Xc.shape[1] else None
    out = dict(N=N, kfrac=kf, V=rs[0]['V'], split='val', runs=[os.path.basename(x) for x in fs], seeds_npaths=seeds,
               n_paths=n, T=rs[0]['T'], alpha_iters=rs[0]['alpha_iters'], mean=m, se=se, se_rel=se / m,
               ladder_mean_increase=lad, ladder_max_abs_path_diff=lad_abs, ub95_plain=m + 1.96 * se + lad,
               mean_round1_prices=float(f.mean()), lin_err_max=max(r['lin_err_max'] for r in rs),
               x0_max=max(r['x0_max'] for r in rs), cv_mean=float(b[0]), cv_se=cv_se,
               finished=all(r['finished'] for r in rs), se_target_met=bool(se / m <= 0.003),
               wall_s=sum(r['wall_s'] for r in rs))
    out['ub95_cv'] = (out['cv_mean'] + 1.96 * cv_se + lad) if cv_se is not None else None
    # rule fixed 2026-12-02 before any N >= 10 val result of this attempt: report the larger of the two estimates
    out['ub95'] = max(out['ub95_plain'], out['ub95_cv']) if cv_se is not None else out['ub95_plain']
    k = f'N{N}_k{kf}'
    if k in R1:
        out['round1_lagrangian_gain_UB'] = R1[k]['lagrangian_gain_UB']
        out['tighter_than_round1_pct'] = 100 * (1 - out['ub95'] / R1[k]['lagrangian_gain_UB'])
    return out


def main():
    res = dict(date='2026-12-02', note='Round-2 bounds (bounds2): gain bounds, full obs (they also bound hidden obs). '
               'IR bounds on val paths only; V chosen on dev; test/test2 never used.')
    ex = {}
    for kf in (0.0, 0.5):
        d = json.load(open(os.path.join(OUT, f'dp2g_k{kf}_N700_Q800_S180.json')))
        d1 = json.load(open(os.path.join(OUT, f'dp2g_k{kf}_N550_Q600_S140.json')))
        d0 = json.load(open(os.path.join(OUT, f'dp2g_k{kf}_N400_Q450_S100.json')))
        ex[str(kf)] = dict(gain=d['gain'], lo=d['lo'], hi=d['hi'], grid=dict(NMAX=700, QMAX=800, SMAX=180),
                           ladder=[[400, 450, 100, d0['gain']], [550, 600, 140, d1['gain']], [700, 800, 180, d['gain']]],
                           change_last_step=d['gain'] - d1['gain'], ship_cap_share=d['edge']['share_states_ship_at_cap'],
                           bellman_check_vs_env_dp2_maxabs=json.load(open(os.path.join(OUT, 'dp2g_check.json')))[f'k{kf}'])
    res['exact_N2'] = ex
    lg = {}
    for kf in (0.0, 0.5):
        g = json.load(open(os.path.join(OUT, f'grid_N2_k{kf}_lagr_N2_k{kf}.json')))
        lg[str(kf)] = dict(UB=g['UB_largest_grid'], converged=g['converged'], conv_rel=g['conv_rel'],
                           ladder=[[s['factor'], s['UB']] for s in g['ladder']], steps=g['steps'],
                           slack_pct=100 * (g['UB_largest_grid'] / ex[str(kf)]['gain'] - 1))
    res['lagrangian_N2_grid'] = lg
    cells = {}
    for N in (2, 10, 20, 50):
        for kf in (0.0, 0.5):
            c = cell(N, kf); cells[f'N{N}_k{kf}'] = c
            if N == 2 and c.get('finished'):
                g = ex[str(kf)]['gain']
                c['exact_gain'] = g; c['valid_vs_exact'] = bool(c['ub95'] >= ex[str(kf)]['hi'] and c['mean'] >= ex[str(kf)]['hi'])
                c['slack_pct_ub95'] = 100 * (c['ub95'] / g - 1); c['slack_pct_mean'] = 100 * (c['mean'] / g - 1)
                c['slack_target_2pct_met'] = bool(c['slack_pct_ub95'] <= 2.0)
    res['ir2'] = cells
    res['coarse_lattice_dp'] = extras.coarse()
    res['N3_k0.0'] = extras.n3(lambda fs: pool(3, 0.0, fs))
    cd = res['coarse_lattice_dp']
    if 'N2_DL5' in cd:
        res['coarse_lattice_dp']['error_at_N2_vs_exact'] = {k: cd[k]['gain_mid'] - ex['0.0']['gain'] for k in cd if k.startswith('N2_DL')}
    if res['N3_k0.0'].get('finished') and 'N3_DL4' in cd:
        c3 = res['N3_k0.0']; g3 = cd['N3_DL4']['gain_mid']
        c3['coarse_dp_gain'] = g3
        c3['slack_pct_ub95_vs_coarse'] = 100 * (c3['ub95'] / g3 - 1)
        c3['slack_pct_mean_vs_coarse'] = 100 * (c3['mean'] / g3 - 1)
        if 'lagrangian_UB' in c3: c3['lagrangian_slack_pct_vs_coarse'] = 100 * (c3['lagrangian_UB'] / g3 - 1)
    res['paths'] = extras.paths()
    json.dump(res, open(os.path.join(OUT, 'bounds2.json'), 'w'), indent=1)
    for kf in ('0.0', '0.5'):
        print('exact', kf, ex[kf]['gain'], ex[kf]['change_last_step'], 'lagr', lg[kf]['UB'], round(lg[kf]['slack_pct'], 3))
    for k, c in cells.items():
        if c.get('finished'):
            print(k, c['V'], c['n_paths'], round(c['mean'], 2), round(c['se'], 2), f"{100*c['se_rel']:.3f}%", round(c['ub95'], 2),
                  round(c['ub95_plain'], 2), c['ub95_cv'] and round(c['ub95_cv'], 2), c.get('slack_pct_ub95'), c.get('round1_lagrangian_gain_UB'), c.get('tighter_than_round1_pct'), c['cv_mean'], c['cv_se'])
        else: print(k, 'not finished')


if __name__ == '__main__':
    main()
