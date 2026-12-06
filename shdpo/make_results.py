"""Aggregate out/runs/*.json (training, val) and out/test/*.json + out/test_arrays/*.npz (test) -> out/shdpo.json.
Pilot runs (tags starting with 'pilot' or 'p4_') are excluded from the tables; they are listed separately."""
import os, sys, json, glob, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'env'))
from evaluate import paired_bootstrap, paired_bootstrap_cvar, cvar

PAT = re.compile(r'N(\d+)_(full|hidden)_k([\d.]+)_([a-z]+)(?:_b([\d.]+))?_s(\d+)$')
ENV = os.path.join(HERE, '..', 'env', 'out')


def load():
    runs, pilots = {}, []
    for f in sorted(glob.glob(os.path.join(HERE, 'out', 'runs', '*.json'))):
        d = json.load(open(f)); tag = d['tag']
        m = PAT.match(tag)
        if not m:
            pilots.append(dict(tag=tag, status=d.get('status'), curve=[(c['it'], c['which'], round(c['reward'], 2)) for c in d['curve']]))
            continue
        N, obs, kf, abl, beta, s = m.groups()
        d['cell'] = (int(N), obs, float(kf), abl, None if beta is None else float(beta)); d['seed'] = int(s)
        tp = os.path.join(HERE, 'out', 'test', tag + '.json')
        d['test'] = json.load(open(tp)) if os.path.exists(tp) else None
        runs[tag] = d
    return runs, pilots


def cellname(c):
    N, obs, kf, abl, beta = c
    return f"N{N}_{obs}_k{kf}_{abl}" + ('' if beta is None else f"_b{beta:g}")


def arrays(tag):
    p = os.path.join(HERE, 'out', 'test_arrays', tag + '.npz')
    return np.load(p) if os.path.exists(p) else None


def main():
    runs, pilots = load()
    cells = {}
    for t, d in runs.items(): cells.setdefault(d['cell'], []).append(d)
    out = dict(cells={}, ablations=[], n2_vs_dp={}, pilots=pilots, failures=[])
    for c, ds in sorted(cells.items(), key=lambda x: (x[0][0], x[0][1], x[0][2], x[0][3], x[0][4] or 0)):
        ds = sorted(ds, key=lambda d: d['seed'])
        rows = []
        for d in ds:
            r = dict(seed=d['seed'], status=d['status'], probe=(d.get('probe') or {}).get('choice'),
                     train_episodes=d.get('train_episodes'), train_episode_periods=d.get('train_episode_periods'),
                     val_episodes=d['episodes']['val'] if 'episodes' in d else None, wall_s=round(d.get('wall_s', 0), 1),
                     init_val=d['curve'][0]['reward'] if d['curve'] else None,
                     selected=None if d.get('selected') is None else dict(it=d['selected']['it'], which=d['selected']['which'],
                                                                         val=d['selected']['reward'], val_se=d['selected']['se'],
                                                                         val_cvar=d['selected']['cvar']),
                     curve=[dict(it=x['it'], which=x['which'], train_episodes=x['train_episodes'], val=round(x['reward'], 3),
                                 cvar=round(x['cvar'], 3)) for x in d['curve']])
            if d['test'] is not None:
                T = d['test']
                r['test'] = dict(reward=T['reward'], se=T['reward_se'], cvar95=T['cvar95_unmet20_over_mu'],
                                 fill=T['fill_rate'], p_spell=T['p_spell_loss_gt_mu'], trans=T['trans'], hold=T['hold'],
                                 pen=T['pen'], wall_s=T['test_wall_s'])
            if d['status'] != 'finished':
                out['failures'].append(dict(tag=d['tag'], status=d['status'], last_curve=r['curve'][-1:] if r['curve'] else None))
            rows.append(r)
        tests = [r['test']['reward'] for r in rows if 'test' in r]
        summ = dict(n_seeds=len(rows), n_finished=sum(r['status'] == 'finished' for r in rows), n_tested=len(tests))
        if tests:
            summ.update(test_mean=float(np.mean(tests)), test_sd_seeds=float(np.std(tests, ddof=1)) if len(tests) > 1 else None,
                        test_cvar_mean=float(np.mean([r['test']['cvar95'] for r in rows if 'test' in r])),
                        test_fill_mean=float(np.mean([r['test']['fill'] for r in rows if 'test' in r])))
            # seed-averaged per-episode reward (same CRN test paths for every seed)
            A = [arrays(d['tag']) for d in ds if d['test'] is not None]
            ra = np.mean([a['reward'] for a in A], 0)
            summ['test_seedavg_reward'] = float(ra.mean()); summ['test_seedavg_se'] = float(ra.std(ddof=1) / np.sqrt(len(ra)))
        # learning curve: seed-mean val by checkpoint (iterate only, plus selected)
        its = sorted(set(x['it'] for r in rows for x in r['curve'] if x['which'] == 'iterate'))
        lc = []
        for it in its:
            v = [x for r in rows for x in r['curve'] if x['it'] == it and x['which'] == 'iterate']
            lc.append(dict(it=it, train_episodes=int(np.mean([x['train_episodes'] for x in v])), val_mean=float(np.mean([x['val'] for x in v])), n=len(v)))
        summ['learning_curve_iterate_seedmean'] = lc
        if lc:
            g0 = lc[0]['val_mean']; gb = max(x['val_mean'] for x in lc)
            e95 = next((x['train_episodes'] for x in lc if x['val_mean'] - g0 >= 0.95 * (gb - g0)), None)
            summ['episodes_to_95pct_of_best_gain'] = e95
        out['cells'][cellname(c)] = dict(summary=summ, seeds=rows)
    # ablations
    for c, ds in cells.items():
        N, obs, kf, abl, beta = c
        if abl == 'full' or beta is not None: continue
        base = cells.get((N, obs, kf, 'full', None))
        if not base: continue
        A = [arrays(d['tag']) for d in ds if d['test'] is not None]
        Bs = [arrays(d['tag']) for d in sorted(base, key=lambda d: d['seed']) if d['test'] is not None and d['seed'] < 3]
        rec = dict(cell=f"N{N}_{obs}_k{kf}", ablation=abl, n_seeds_ablation=len(A), n_seeds_full=len(Bs))
        if A and Bs:
            ra = np.mean([a['reward'] for a in A], 0); rb = np.mean([b['reward'] for b in Bs], 0)
            pb = paired_bootstrap(rb, ra)
            rec.update(full_seeds0to2=float(rb.mean()), ablation=abl, ablation_mean=float(ra.mean()),
                       diff_full_minus_abl=pb['diff'], ci=[pb['lo'], pb['hi']], p=pb['p'],
                       rel_loss_of_ablation=float((rb.mean() - ra.mean()) / abs(rb.mean())))
            rec['cvar_seedavg_windows'] = dict(
                full=float(np.mean([d['test']['cvar95_unmet20_over_mu'] for d in base if d['test'] is not None and d['seed'] < 3])),
                abl=float(np.mean([d['test']['cvar95_unmet20_over_mu'] for d in ds if d['test'] is not None])),
                note='mean over seeds of the per-seed test CVaR95 (window unmet / mu_net)')
            # sample efficiency: episodes the full method needs (seed-mean val curve) to reach the ablation's best seed-mean val
            lcf = out['cells'][cellname((N, obs, kf, 'full', None))]['summary']['learning_curve_iterate_seedmean']
            lca = out['cells'][cellname(c)]['summary']['learning_curve_iterate_seedmean']
            if lcf and lca:
                besta = max(x['val_mean'] for x in lca); bestf = max(x['val_mean'] for x in lcf)
                rec['episodes_full_to_reach_abl_best_val'] = next((x['train_episodes'] for x in lcf if x['val_mean'] >= besta), None)
                rec['episodes_abl_to_reach_full_best_val'] = next((x['train_episodes'] for x in lca if x['val_mean'] >= bestf), None)
                rec['best_val_seedmean'] = dict(full=bestf, abl=besta)
                rec['note_curve'] = 'full curve uses all its seeds (up to 5), ablation 3 seeds; checkpoints every 1/6 of training'
        out['ablations'].append(rec)
    # N=2 vs exact DP
    for obs in ('full', 'hidden'):
        k = cellname((2, obs, 0.0, 'full', None))
        if k not in out['cells']: continue
        dp = json.load(open(os.path.join(ENV, 'dp2_hidden_k0.0_N400_Q300_S60.json')))
        ub = dp['upper_bound_full_obs_gain']; lb = dp['lower_bound']['reward']
        s = out['cells'][k]['summary']
        if 'test_mean' in s:
            rec = dict(dp_gain_full_obs=ub, test_mean=s['test_mean'], test_seedavg=s['test_seedavg_reward'],
                       gap_to_dp_rel=(ub - s['test_mean']) / ub,
                       per_seed_gap_rel=[(ub - r['test']['reward']) / ub for r in out['cells'][k]['seeds'] if 'test' in r])
            if obs == 'hidden':
                rec.update(hidden_lower_bound_dp2_hidden=lb, note='hidden optimum lies in [LB, UB]; UB = full-obs DP gain; LB is a val-split simulation')
            out['n2_vs_dp'][obs] = rec
    # kfrac 0.5 at N = 2: DP
    dp = json.load(open(os.path.join(ENV, 'dp2_hidden_k0.5_N400_Q300_S60.json')))
    for obs in ('full', 'hidden'):
        k = cellname((2, obs, 0.5, 'full', None))
        if k in out['cells'] and 'test_mean' in out['cells'][k]['summary']:
            ub = dp['upper_bound_full_obs_gain']; tm = out['cells'][k]['summary']['test_mean']
            rec = dict(dp_gain_full_obs=ub, test_mean=tm, gap_to_dp_rel=(ub - tm) / ub,
                       per_seed_gap_rel=[(ub - r['test']['reward']) / ub for r in out['cells'][k]['seeds'] if 'test' in r])
            if obs == 'hidden': rec['hidden_lower_bound_dp2_hidden'] = dp['lower_bound']['reward']
            out['n2_vs_dp'][obs + '_k0.5'] = rec
    out['theta_check'] = json.load(open(os.path.join(HERE, 'out', 'theta_check.json')))
    json.dump(out, open(os.path.join(HERE, 'out', 'shdpo.json'), 'w'), indent=1, default=float)
    # console table
    for k, v in out['cells'].items():
        s = v['summary']
        print(k, s['n_finished'], s['n_tested'], 'test %.2f sd %s' % (s.get('test_mean', float('nan')), s.get('test_sd_seeds')),
              'cvar %.2f' % s.get('test_cvar_mean', float('nan')), 'e95', s.get('episodes_to_95pct_of_best_gain'))
    for a in out['ablations']: print(a)
    print(out['n2_vs_dp'])


if __name__ == '__main__':
    main()
