"""Markdown tables from out/shdpo.json -> out/tables.md (pasted into RESULTS.md). Every number comes from out/."""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, 'out', 'shdpo.json')))
L = []
f2 = lambda x: '-' if x is None else ('%.2f' % x)
L.append('### Per cell and seed (test: 20,000 CRN episodes, split test; val: selection split)\n')
L.append('| cell | seed | status | selected (iter, kind) | init val | selected val | test reward (SE) | test CVaR95 | fill | P(spell>mu) | train episodes | wall s (train) |')
L.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
for c, v in d['cells'].items():
    for r in v['seeds']:
        t = r.get('test'); s = r.get('selected') or {}
        L.append(f"| {c} | {r['seed']} | {r['status']} | {s.get('it', '-')}, {s.get('which', '-')} | {f2(r['init_val'])} | {f2(s.get('val'))} | "
                 + (f"{t['reward']:.2f} ({t['se']:.2f}) | {t['cvar95']:.2f} | {t['fill']:.4f} | {t['p_spell']:.3f}" if t else 'not tested | - | - | -')
                 + f" | {r['train_episodes']} | {r['wall_s']} |")
L.append('\n### Cell summary (test)\n')
L.append('| cell | seeds finished / tested | test mean over seeds | SD over seeds | seed-averaged per-episode reward (SE) | mean CVaR95 | mean fill | episodes to 95% of best val gain (seed-mean curve) |')
L.append('|---|---|---|---|---|---|---|---|')
for c, v in d['cells'].items():
    s = v['summary']
    L.append(f"| {c} | {s['n_finished']} / {s['n_tested']} | {f2(s.get('test_mean'))} | {f2(s.get('test_sd_seeds'))} | "
             f"{f2(s.get('test_seedavg_reward'))} ({f2(s.get('test_seedavg_se'))}) | {f2(s.get('test_cvar_mean'))} | "
             f"{'-' if s.get('test_fill_mean') is None else '%.4f' % s['test_fill_mean']} | {s.get('episodes_to_95pct_of_best_gain')} |")
L.append('\n### Ablations (test, seeds 0-2 of both; paired bootstrap on seed-averaged per-episode reward)\n')
L.append('| cell | ablation | full (s0-2) | ablation | full - ablation [95% CI] | p | loss of ablation | CVaR full / abl | best val seed-mean full / abl | episodes: full to reach abl best | abl to reach full best |')
L.append('|---|---|---|---|---|---|---|---|---|---|---|')
for a in sorted(d['ablations'], key=lambda a: (a['cell'], a['ablation'])):
    if 'diff_full_minus_abl' not in a:
        L.append(f"| {a['cell']} | {a['ablation']} | not tested | | | | | | | | |"); continue
    bv = a.get('best_val_seedmean', {})
    L.append(f"| {a['cell']} | {a['ablation']} | {a['full_seeds0to2']:.2f} | {a['ablation_mean']:.2f} | {a['diff_full_minus_abl']:.2f} "
             f"[{a['ci'][0]:.2f}, {a['ci'][1]:.2f}] | {a['p']:.4f} | {100 * a['rel_loss_of_ablation']:.2f}% | "
             f"{a['cvar_seedavg_windows']['full']:.2f} / {a['cvar_seedavg_windows']['abl']:.2f} | {f2(bv.get('full'))} / {f2(bv.get('abl'))} | "
             f"{a.get('episodes_full_to_reach_abl_best_val')} | {a.get('episodes_abl_to_reach_full_best_val')} |")
L.append('\n### N = 2 against the exact DP (env/out/dp2_*.json)\n')
for k, v in d['n2_vs_dp'].items():
    L.append(f"- {k}: " + ', '.join(f"{kk} = {vv if not isinstance(vv, float) else round(vv, 4)}" for kk, vv in v.items()))
L.append('\n### Learning curves (seed-mean val reward of the iterate at each checkpoint)\n')
for c, v in d['cells'].items():
    lc = v['summary']['learning_curve_iterate_seedmean']
    L.append(f"- {c}: " + '; '.join(f"{x['train_episodes']} ep: {x['val_mean']:.1f}" for x in lc))
open(os.path.join(HERE, 'out', 'tables.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L[:5]))
