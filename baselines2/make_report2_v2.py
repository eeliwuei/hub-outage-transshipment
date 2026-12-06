"""out/val2, out/test2, out/tune, out/learners, out/selection2.json -> out/baselines2.json + out/tables2.md
(numbers only from files written by this folder's scripts). Round-2 continuation version (2E learners D1/P1,
E learners D1e/P1e on val only)."""
import os, json, glob
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')
ld = lambda f: json.load(open(f))
sel = ld(os.path.join(OUT, 'selection2.json')) if os.path.exists(os.path.join(OUT, 'selection2.json')) else {}
val = {os.path.basename(f)[:-5]: ld(f) for f in glob.glob(os.path.join(OUT, 'val2', '*.json'))}
tst = {os.path.basename(f)[:-5]: ld(f) for f in glob.glob(os.path.join(OUT, 'test2', '*.json'))}
started = [os.path.basename(f)[:-13] for f in glob.glob(os.path.join(OUT, 'test2', '*.json.started'))]
tune = {os.path.basename(f)[:-5]: ld(f) for f in glob.glob(os.path.join(OUT, 'tune', '*.json'))}
lrn = {os.path.basename(f)[:-5]: ld(f) for f in glob.glob(os.path.join(OUT, 'learners', '*.json'))}
jobs = [l.split()[:3] for l in open(os.path.join(HERE, 'jobs_final2_heur.txt')) if l.strip()]
for l in open(os.path.join(HERE, 'jobs_final2_learn.txt')):
    m, N, o, s, x = l.split(); jobs.append([m if x == '2' else m + 'e', N, o, s])

# policies added by the review repair (DESIGN_MAIN F2R)
F2R = set(); sel2b = ld(os.path.join(OUT, 'selection2b.json')) if os.path.exists(os.path.join(OUT, 'selection2b.json')) else {}
if os.path.exists(os.path.join(HERE, 'jobs_f2r_val.txt')):
    for l in open(os.path.join(HERE, 'jobs_f2r_val.txt')):
        j = l.split()
        if j: jobs.append(j); F2R.add((j[0] + f'_N{j[1]}_{j[2]}_k0.0' + (f'_s{j[3]}' if len(j) > 3 else '')))

# episodes simulated by this folder (round-2 runs only; the stage-1 round-1 searches are counted in the
# per-policy train totals, not here)
ep = defaultdict(int)
for d in tune.values():
    for k, v in d['episodes'].items(): ep['tune_' + k] += v
for d in lrn.values():
    for k, v in d['episodes'].items(): ep['learners_' + k] += v
for d in val.values():
    for k, v in d['episodes'].items(): ep['final_val_' + k] += v
for d in tst.values():
    for k, v in d['episodes'].items(): ep['final_test2_' + k] += v
ep = {k: v for k, v in sorted(ep.items()) if v}

res = {}
for j in jobs:
    name, N, obs = j[0], int(j[1]), j[2]; seed = int(j[3]) if len(j) > 3 else None
    tag = f'{name}_N{N}_{obs}_k0.0' + (f'_s{seed}' if seed is not None else '')
    v = val.get(tag); t = tst.get(tag)
    meta = (v or t or {}).get('meta', {})
    if name in ('D1', 'P1', 'D1e', 'P1e'):
        lj = lrn.get(f'{name[:2]}_N{N}_{obs}_k0.0_s{seed}' + ('' if name.endswith('e') else '_x2'))
        tr = int(lj['episodes']['train']) if lj else None
        lstat = 'trained' if lj else 'training not finished'
    else:
        tr = meta.get('train_episodes_total'); lstat = None
    tm = t['test2'] if t else None
    res[tag] = dict(name=name, N=N, obs=obs, seed=seed,
                    val=v['val']['reward'] if v else None, val_se=v['val']['reward_se'] if v else None,
                    val_n=v['val']['n'] if v else None,
                    test2=tm['reward'] if tm else None, test2_se=tm['reward_se'] if tm else None,
                    test2_cvar95=tm['cvar95_unmet20_over_mu'] if tm else None,
                    test2_p_spell=tm['p_spell_loss_gt_mu'] if tm else None, test2_n=tm['n'] if tm else None,
                    test2_metrics=tm, train_episodes_total=tr, params=meta.get('params'),
                    added_f2r=tag in F2R, status=('finished' if t else 'val only (F2R, not in the fixed test2 list)' if tag in F2R and tag not in sel2b.get('test2_list', []) and v else ('test2 started, not finished' if tag in started else
                            ('val only (E run, not final)' if name.endswith('e') and v else
                             ('val done, test2 not run' if v else (lstat or 'not run'))))))
json.dump(dict(results=res, selection=sel, selection2b=sel2b, episodes=ep), open(os.path.join(OUT, 'baselines2.json'), 'w'), indent=1)

f = lambda x, d=1: '-' if x is None else f'{x:.{d}f}'
L = []
for N in (10, 20, 50, 2):
    for obs in ('full', 'hidden'):
        c = f'N{N}_{obs}'
        s = sel.get(c, {})
        L.append(f'\n### N={N}, {obs}, kfrac 0\n')
        if s:
            L.append(f"Best by val among B1-B5: **{s['best_B1_B5']}**" + (f"; with B6: **{s['best_with_B6']}**." if obs == 'full' else ' (B6 is full obs only).') + '\n')
        L.append('| policy | seed | val (se) | test2 (se) | test2 CVaR95/mu | test2 P(spell>mu) | train episodes | status |')
        L.append('|---|---|---|---|---|---|---|---|')
        rows = [r for r in res.values() if r['N'] == N and r['obs'] == obs]
        for r in sorted(rows, key=lambda r: (r['name'][0] != 'B', r['name'][:2] if r['name'][0] != 'B' else '', r['name'].endswith('e'), -(r['val'] or -1e18))):
            mark = ''
            if s and r['seed'] is None:
                if r['name'] == s['best_B1_B5']: mark += ' (sel B1-B5)'
                if r['name'] == s['best_with_B6'] and obs == 'full': mark += ' (sel +B6)'
            L.append(f"| {r['name']}{mark} | {'' if r['seed'] is None else r['seed']} | {f(r['val'])} ({f(r['val_se'])}) | "
                     f"{f(r['test2'])} ({f(r['test2_se'])}) | {f(r['test2_cvar95'], 3)} | {f(r['test2_p_spell'], 4)} | "
                     f"{r['train_episodes_total'] if r['train_episodes_total'] is not None else '-'} | {r['status']} |")
        for m in ('D1', 'P1', 'D1e', 'P1e') + tuple(f'{k}-{x}' for k in ('K1', 'K2', 'K3') for x in ('greedy', 'sampled')):
            rs = [r for r in rows if r['name'] == m and r['val'] is not None]
            if rs:
                tv = [r['test2'] for r in rs if r['test2'] is not None]
                L.append(f"| {m} mean over {len(rs)} seeds | | {f(sum(r['val'] for r in rs) / len(rs))} | "
                         f"{f(sum(tv) / len(tv)) if len(tv) == len(rs) else '-'} | | | | |")
open(os.path.join(OUT, 'tables2.md'), 'w').write('\n'.join(L) + '\n\nEpisodes simulated in this folder: ' + json.dumps(ep) + '\n')
print('\n'.join(L)); print(ep)
