"""hbound/collect_h.py -- collect the hidden-observation bounds into out/hbound.json and the tables of HBOUND.md.
Every number is read from out/*.json here, ../bounds2/out/bounds2.json, ../shdpo2/out/runs, ../baselines2/out/val2."""
import os, json, glob, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out'); B = os.path.join(HERE, '..')
J = lambda f: json.load(open(f))
B2 = J(os.path.join(B, 'bounds2', 'out', 'bounds2.json'))


def joint(kf):
    out = {}
    for f in sorted(glob.glob(os.path.join(OUT, f'joint2_*_k{kf}_*.json'))):
        d = J(f); n = os.path.basename(f)
        if '_pre' in n or '_chk' in n or d['grid']['NMAX'] < 400: continue
        out[n] = dict(mode=d['mode'], belief_grid=d['args']['grid'] if d['mode'] == 'belief' else None, **d['grid'], lo=d['gain_lo'], hi=d['gain_hi'],
                      best_hi=d['best_hi'], iters=d['iters'], converged=d['converged'])
    return out


def best_joint(js, mode):
    c = {k: v for k, v in js.items() if v['mode'] == mode}
    if not c: return None
    if mode != 'belief':                                     # same MDP on growing caps: report the largest grid
        k = max(c, key=lambda k: c[k]['NMAX']); return dict(file=k, ub=c[k]['hi'], lo=c[k]['lo'], ladder=sorted([[v['NMAX'], v['lo'], v['hi']] for v in c.values()]))
    # belief: finest belief grid at NMAX = 400 + the change from the stock-grid ladder (if >= 0) of the m grid
    g = {v['belief_grid']: (k, v) for k, v in c.items() if v['NMAX'] == 400}
    order = [x for x in ('f', 'm', 'c') if x in g]; k, v = g[order[0]]
    lad = [[x, g[x][1]['lo'], g[x][1]['hi']] for x in order]
    big = [x for x in c.values() if x['NMAX'] > 400]; inc = None
    if big:
        same = g.get(big[0]['belief_grid'])
        if same: inc = max(0.0, big[0]['hi'] - same[1]['hi'])
    return dict(file=k, hi=v['hi'], lo=v['lo'], belief_grid=order[0], belief_ladder=lad, stock_ladder_increase=inc, ub=v['hi'] + (inc or 0.0), stock_ladder_done=inc is not None,
                converged=v['converged'])


def ir(N, kf):
    fs = sorted(glob.glob(os.path.join(OUT, f'irh_val_N{N}_k{kf}_vh_*_q*.json')))
    if not fs: return None
    rs = [J(f) for f in fs]; assert len({r['V'] for r in rs}) == 1 and len({r['seed0'] for r in rs}) == len(rs)
    v = np.concatenate([r['per_path'] for r in rs]); X = np.concatenate([np.array(r['cv_X']) for r in rs]); mu = np.array(rs[0]['cv_mu']); n = len(v)
    m = float(v.mean()); se = float(v.std(ddof=1) / np.sqrt(n)); lad = max(max(0.0, r['ladder']['mean_big'] - r['mean']) for r in rs)
    Xc = X - mu; b = np.linalg.lstsq(np.c_[np.ones(n), Xc], v, rcond=None)[0]; res = v - Xc @ b[1:]
    cse = float(res.std(ddof=1 + Xc.shape[1]) / np.sqrt(n)) if n > 12 else None
    o = dict(V=rs[0]['V'], runs=[os.path.basename(f) for f in fs], n_paths=n, T=rs[0]['T'], mean=m, se=se, se_rel=se / m, cv_mean=float(b[0]), cv_se=cse, ladder_mean_increase=lad,
             ub95_plain=m + 1.96 * se + lad, ub95_cv=(float(b[0]) + 1.96 * cse + lad) if cse else None, lin_err_max=max(r['lin_err_max'] for r in rs), start_tv=rs[0]['start_tv'],
             noarb_viol=rs[0]['noarb_viol_lagr'], mean_at_lagrangian_prices=float(np.mean([r['mean_round1_prices'] for r in rs])), se_target_03pct=bool(se / m <= 0.003))
    o['ub95'] = max(o['ub95_plain'], o['ub95_cv'] or -1e9); return o


def lag(N, kf):
    o = {}
    for m, gs in (('d1', ('c',)), ('belief', ('f', 'm', 'c'))):
        for g in gs:
            f = os.path.join(OUT, f'lagh_{m}_N{N}_k{kf}_{g}.json')
            if os.path.exists(f):
                d = J(f); f2 = f.replace('.json', '_x2.json'); u2 = J(f2)['UB'] if os.path.exists(f2) else None
                o[m] = dict(UB_x1=d['UB'], UB_x2_grid=u2, UB=max(d['UB'], u2 or 0.0), finished=d['finished'], pred_decrease=d['pred_decrease'], noarb=d.get('noarb_max_viol'), grid=g); break
    return o


def best_val(N, kf=0.0):
    c = {}
    if kf != 0.0:                                        # kfrac 0.5: round-1 tuned heuristics (val of the tuner)
        for f in glob.glob(os.path.join(B, 'baselines', 'out', 'tune', f'*_N{N}_k{kf}.json')):
            if '_full_' in os.path.basename(f): continue
            d = J(f)
            if d.get('val'): c['baselines ' + os.path.basename(f)[:-5]] = (d['val']['reward'], d['val'].get('reward_se'))
        if not c: return None
        k = max(c, key=lambda k: c[k][0]); return dict(policy=k, val=c[k][0], se=c[k][1], n_candidates=len(c))
    for f in glob.glob(os.path.join(B, 'baselines2', 'out', 'val2', f'*_N{N}_hidden_k0.0*.json')):
        d = J(f); c['baselines2 ' + os.path.basename(f)[:-5]] = (d['val']['reward'], d['val']['reward_se'])
    for f in glob.glob(os.path.join(B, 'shdpo2', 'out', 'runs', f'N{N}_hidden_k0.0_*.json')):
        d = J(f)
        if d.get('status') == 'finished': c['shdpo2 ' + d['tag']] = (d['selected']['val_reward'], None)
    k = max(c, key=lambda k: c[k][0]); return dict(policy=k, val=c[k][0], se=c[k][1], n_candidates=len(c))


res = dict(date='2026-12-02', note='Upper bounds on the gain of HIDDEN-observation policies (proof HBOUND.md). train/val/dev only; no test split simulated.', cells={})
for N in (2, 10, 20, 50):
    for kf in (0.0, 0.5):
        c = dict(lagrangian=lag(N, kf), ir_d1=ir(N, kf)); cand = {}
        f = B2['ir2'].get(f'N{N}_k{kf}', {})
        c['full_info_ub'] = f.get('ub95')
        if N == 2:
            c['full_info_exact'] = B2['exact_N2'][str(kf)]['gain']; js = joint(kf); c['joint'] = js
            for m in ('full', 'd1', 'belief'):
                c['joint_' + m] = best_joint(js, m)
            for m in ('d1', 'belief'):
                if c['joint_' + m]: cand['joint_' + m] = c['joint_' + m]['ub']
            lf = os.path.join(OUT, f'lower_N2_k{kf}.json')
            if os.path.exists(lf):
                L = J(lf); c['lower'] = dict(best=L['best'], episodes=L['episodes'], failed=[k for k, v in L['policies'].items() if 'failed' in v])
        else:
            bv = best_val(N, kf)
            if bv: c['lower'] = dict(best=dict(val=bv))
        for m, d in c['lagrangian'].items():
            if d['finished'] and (d.get('noarb') or 0) <= 1e-9: cand['lagrangian_' + m] = d['UB']
        if c['ir_d1']: cand['ir_d1'] = c['ir_d1']['ub95']
        c['candidates'] = cand
        if cand:
            k = min(cand, key=cand.get); c['hidden_ub'] = cand[k]; c['hidden_ub_from'] = k
            fu = c.get('full_info_exact') or c['full_info_ub']
            if fu: c['below_full_info'] = bool(cand[k] <= fu); c['tighter_than_full_pct'] = 100 * (1 - cand[k] / fu)
            if 'lower' in c:
                bv = [x.get('reward', x.get('val')) for x in c['lower']['best'].values()]; c['above_all_lower'] = bool(cand[k] >= max(bv)); c['gap_to_best_lower_pct'] = 100 * (1 - max(bv) / cand[k])
                c['full_info_gap_pct'] = 100 * (1 - max(bv) / fu) if fu else None
        if N == 2 and c.get('joint_d1'):
            g = c['joint_d1']['lo']
            c['slack_vs_exact_d1_pct'] = {k: 100 * (v / c['joint_d1']['ub'] - 1) for k, v in cand.items() if k in ('lagrangian_d1', 'ir_d1')}
            c['sanity_full_reproduced'] = None if not c['joint_full'] else dict(hbound=[c['joint_full']['lo'], c['joint_full']['ub']], bounds2_exact=c['full_info_exact'], diff=0.5 * (c['joint_full']['lo'] + c['joint_full']['ub']) - c['full_info_exact'])
        res['cells'][f'N{N}_k{kf}'] = c
res['sanity'] = dict(check_joint2=J(os.path.join(OUT, 'check_joint2.json')), lagh_full_N2=J(os.path.join(OUT, 'lagh_full_N2_k0.0_c_sanity.json'))['UB'],
                     lagh_full_N2_reference_ladder_2x=B2['lagrangian_N2_grid']['0.0']['ladder'][1][1], irh_check={k: J(os.path.join(OUT, f'irh_check_N2_k{k}.json')) for k in ('0.0', '0.5')})
v = os.path.join(OUT, 'joint2_belief_v_k0.0_N250_B350_S80_chkv.json')
if os.path.exists(v):
    a = J(v); d = J(os.path.join(OUT, 'joint2_d1_v_k0.0_N250_B350_S80_pre.json')); res['sanity']['belief_grid01_equals_d1'] = dict(belief=[a['gain_lo'], a['gain_hi']], d1=[d['gain_lo'], d['gain_hi']])
lows = [J(f) for f in glob.glob(os.path.join(OUT, 'lower_N2_k*.json'))]; ep = {}
for l in lows:
    for k, x in l['episodes'].items(): ep[k] = ep.get(k, 0) + x
res['episodes_policies_simulated'] = ep
pth = {}
for f in glob.glob(os.path.join(OUT, 'irh_*_N*.json')):
    d = J(f)
    if 'n_paths' in d: pth[d['split']] = pth.get(d['split'], 0) + d['n_paths']
for f in glob.glob(os.path.join(OUT, 'vh_*.json')): pth['train'] = pth.get('train', 0) + J(f)['train_paths']
res['exogenous_paths_for_ir'] = pth
json.dump(res, open(os.path.join(OUT, 'hbound.json'), 'w'), indent=1)
P = lambda x: '-' if x is None else f'{x:.1f}'
L = ['## 8. Results (generated by collect_h.py)', '', '| cell | best hidden policy (val / dev) | full-info bound | Lagr. d1 | Lagr. belief | IR d1 mean (SE) / ub95 | joint d1 | joint belief | HIDDEN BOUND | gap of best policy to it (to full-info) |', '|---|---|---|---|---|---|---|---|---|---|']
for k, c in res['cells'].items():
    lb = c.get('lower', {}).get('best', {}); s = ' / '.join(P(x.get('reward', x.get('val'))) for x in lb.values()) or '-'
    i = c['ir_d1']; jd = c.get('joint_d1'); jb = c.get('joint_belief')
    L.append(f"| {k} | {s} | {P(c.get('full_info_exact') or c['full_info_ub'])} | {P(c['lagrangian'].get('d1', {}).get('UB'))} | {P(c['lagrangian'].get('belief', {}).get('UB'))} | " +
             (f"{i['mean']:.1f} ({i['se']:.1f}) / {i['ub95']:.1f}" if i else '-') + f" | {P(jd['ub']) if jd else '-'} | {P(jb['ub']) if jb else '-'} | **{P(c.get('hidden_ub'))}** ({c.get('hidden_ub_from')}) | " +
             (f"{c['gap_to_best_lower_pct']:.1f}% ({c['full_info_gap_pct']:.1f}%)" if 'gap_to_best_lower_pct' in c else '-') + ' |')
open(os.path.join(OUT, 'hbound_tables.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L)); print(json.dumps(res['sanity'])[:1500])
