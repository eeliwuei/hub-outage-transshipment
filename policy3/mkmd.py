from par3 import *
R = json.load(open(os.path.join(OUT, 'policy3.json'))); cells = {k: v for k, v in R.items() if k.startswith('N')}
order = ['N2_full', 'N2_hidden', 'N10_full', 'N10_hidden', 'N20_full', 'N20_hidden', 'N50_full', 'N50_hidden']
eps = {}
for l in open(os.path.join(OUT, 'episodes.jsonl')):
    for k, v in json.loads(l)['eps'].items(): eps[k] = eps.get(k, 0) + v
import glob
for f in glob.glob(os.path.join(OUT, 'fit_*.json')):   # fits whose process never reached log_eps (killed) are added from their json
    nm = os.path.basename(f)[:-5]
    if not any(json.loads(l)['tag'] == nm for l in open(os.path.join(OUT, 'episodes.jsonl'))):
        for k, v in json.load(open(f))['episodes'].items():
            if v: eps[k] = eps.get(k, 0) + v
logs = []
for nm in ('cma_N2_full_ir2', 'cma_N2_full_proj', 'cma_N2_hidden_c', 'cma_N10_full_c', 'cma_N10_hidden_c', 'cma_N20_full_c', 'cma_N20_hidden_c', 'cma_N50_full_c', 'cma_N50_hidden_c', 'cma_N10_full_s1', 'cma_N10_hidden_s1'):
    f = os.path.join(OUT, nm + '.json')
    if os.path.exists(f):
        j = json.load(open(f)); a = j['rec']; logs.append(f"| {nm} | {a['x0']['train_eval']:.1f} | {a['x0']['val']:.1f} | {a['mean']['train_eval']:.1f} | {a['mean']['val']:.1f} | {j['selected']} |")
L = ['# POLICY3: dual-to-primal planner (round 3, val only)', '', 'All numbers from files in out/ (policy3.json unless another file is named). kfrac 0. VAL episodes = those of evaluate.py (n = 4000 / 2000 / 2000 / 1000 at N = 2 / 10 / 20 / 50), same episodes for every policy, all under NoClock. test, test2, test3 never simulated. One planner fit per cell (a second fit seed at N = 10 only, below).', '',
     '## Val table (reward; paired difference = planner minus reference seed-average, SE over val episodes)', '',
     '| cell | planner val (se) | best B1-B5 | B6 | anchor | D1 (5 seeds) | S-HDPO v2 (5 seeds: min..max) | R1 (3 seeds, info) | planner - S-HDPO v2 (se, %) | planner - best B1-B5 (se, %) | planner - strict reference (name, %) | gap to bounds2 ub |', '|' + '---|' * 12]
for c in order:
    if c not in cells: L.append(f'| {c} | not finished |' + ' |' * 10); continue
    o = cells[c]; g = o['groups']; b = [k for k in g if k[:2] in ('B5', 'B3', 'B4') and k != 'B6'][0]
    strict = max([k for k in g if k not in ('DPopt', 'R1')], key=lambda k: g[k]['val_mean'] if k != 'shdpo2' else -1)
    f = lambda k: f"{g[k]['val_mean']:.1f}" if k in g else '-'
    s = g['shdpo2']; p = lambda k: f"{g[k]['paired_vs_seed_avg']['diff']:+.1f} ({g[k]['paired_vs_seed_avg']['se']:.1f}, {g[k]['pct']:+.2f}%)"
    L.append(f"| {c} | {o['val']:.1f} ({o['val_se']:.1f}) | {b} {f(b)} | {f('B6')} | {f('anchor')} | {f('D1')} | {s['val_mean']:.1f} ({s['val_seed_min']:.1f}..{s['val_seed_max']:.1f}) | {f('R1')} | {p('shdpo2')} | {p(b)} | {strict} {p(strict)} | {o['gap_to_bound_pct']:.2f}% |")
L += ['', 'Strict reference = best by val among B1-B6, anchor, D1 (entry R3). The bound is the full-information bound, also for hidden cells. CVaR95 / fill of the planner and of each reference are in out/policy3.json.', '',
      '### Seed-wise against S-HDPO v2 (paired, val)', '', '| cell | ' + ' | '.join(f's{i}' for i in range(5)) + ' |', '|---' * 6 + '|']
for c in order:
    if c in cells: L.append(f'| {c} | ' + ' | '.join(f"{cells[c]['refs'][f'shdpo2_s{i}']['paired']['diff']:+.1f} ({cells[c]['refs'][f'shdpo2_s{i}']['paired']['se']:.1f})" for i in range(5)) + ' |')
L += ['', '### CVaR95 (unmet 20-window / mean network demand, val)', '', '| cell | planner | reference best B1-B5 | strict reference |', '|---|---|---|---|']
for c in order:
    if c in cells:
        o = cells[c]; rr = o['refs']; b = [k for k in o['groups'] if k[:2] in ('B5', 'B3', 'B4') and k != 'B6'][0]; st = max([k for k in o['groups'] if k not in ('DPopt', 'R1', 'shdpo2')], key=lambda k: o['groups'][k]['val_mean'])
        stc = rr[st]['cvar'] if st in rr else np.mean([rr[k]['cvar'] for k in rr if k.startswith(st + '_s')]); L.append(f"| {c} | {o['cvar']:.3f} | {b} {rr[b]['cvar']:.3f} | {st} {stc:.3f} |")
if 'N2_full' in cells:
    o = cells['N2_full']; L += ['', f"N=2 full: exact gain 803.57 (bounds2). On these 4000 val episodes the exact DP table policy (env/out/dp2 tables) gives {o['groups']['DPopt']['val_mean']:.2f}; planner - DP optimum = {o['groups']['DPopt']['paired_vs_seed_avg']['diff']:+.2f} (paired se {o['groups']['DPopt']['paired_vs_seed_avg']['se']:.2f}, {o['groups']['DPopt']['pct']:+.2f}%). Raw planner val minus 803.57 = {o['val']-803.5694:+.2f} (the val paths are 2.2 above the gain; use the paired number)."]
n2 = json.load(open(os.path.join(OUT, 'n2_separability.json'))); pr = json.load(open(os.path.join(OUT, 'probe_scan_N10.json'))); lc = json.load(open(os.path.join(OUT, 'lpcheck.json'))); chk = json.load(open(os.path.join(OUT, 'chunks.json')))
L += ['', '## Method', '', open(os.path.join(HERE, 'method_notes.md')).read(), '', '## Diagnostics', '',
      '* N = 2 separability test (out/n2_separability.json, val, exact DP V as input): ' + '; '.join(f"{k} {v['reward']:.1f}" for k, v in n2.items()) + '.',
      '* CMA refit (train eval = fixed train set, seed 900000):', '', '| run | x0 train | x0 val | mean train | mean val | taken (by train) |', '|---|---|---|---|---|---|'] + logs + ['',
      '* Probe scan at N = 10 hidden on TRAIN, fixed V (out/probe_scan_N10.json): ' + '; '.join((f"rho {x['probe']['rho']} {x['probe']['form']} kappa {x['probe']['kappa']:g} tau {x['probe']['tau']}: {x['train']:.0f}" if x['probe'] else f"no probe: {x['train']:.0f}") for x in pr) + '.',
      '* Transport step versus the LP on the concave majorant of K (an upper bound; out/lpcheck.json, states with at least one hub down): ' + '; '.join(f"{k}: mean gap {v['gap_mean']:.1f}, max {v['gap_max']:.1f} per period over {v['states']} states" for k, v in lc.items()) + '. The gap is a bound on the loss (K is not concave because of the supply loss on small orders); six chunk ladders change the train reward by at most ' + f"{max(v for k, v in chk.items() if k.startswith('N10')) - min(v for k, v in chk.items() if k.startswith('N10')):.1f} (N10) and {max(v for k, v in chk.items() if k.startswith('N20')) - min(v for k, v in chk.items() if k.startswith('N20')):.1f} (N20) (out/chunks.json).",
      '', open(os.path.join(HERE, 'failed_notes.md')).read(), '', '## Episodes (out/episodes.jsonl; killed fits from their json)', '', '```', json.dumps(eps), '```', 'Not included: episodes of killed runs after their last json dump (first N10 GPU val attempts, the probe-grid, q2 and h10-grid runs at the moment of the kill) and short profiling rollouts; a few thousand at most (estimate, not counted).']
open(os.path.join(HERE, 'POLICY3.md'), 'w').write('\n'.join(L) + '\n'); R['episodes_total'] = eps; json.dump(R, open(os.path.join(OUT, 'policy3.json'), 'w'), indent=1); print('\n'.join(L[:40]))
