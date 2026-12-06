"""Pre-registered selection on VAL (out/val2) -> out/selection2.json. Run before any test2 evaluation.
Per cell (N, obs): best tuned baseline among B1-B5 (every variant: full; hidden -filter/-detect/-belief and B1 blind)
by val reward, and the same with B6 added (full obs only; B6 needs the true state). Learners (D1, P1) are reported
separately (all 5 seeds, best-val checkpoint each) in make_report2.py, not part of the selection set.
"""
import os, json, glob
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')
import sys
if os.environ.get('FINAL2_RUNNER') != 'v2':
    print('select2.py: refused (set FINAL2_RUNNER=v2)', file=sys.stderr); sys.exit(3)
if os.path.exists(os.path.join(OUT, 'selection2.json')) and os.path.isdir(os.path.join(OUT, 'test2')):
    print('select2.py: selection2.json is fixed (test2 started); not overwritten', file=sys.stderr); sys.exit(0)
rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, 'val2', '*.json')))]
rows = [r for r in rows if r['name'][0] == 'B']   # heuristics only (learners are not in the selection set)
cells = defaultdict(list)
for r in rows: cells[f"N{r['N']}_{r['obs']}"].append(r)
sel = {}
for c, rs in sorted(cells.items()):
    heur = [r for r in rs if r['name'][0] == 'B']
    b15 = [r for r in heur if r['name'][:2] != 'B6']
    best = lambda L: max(L, key=lambda r: r['val']['reward']) if L else None
    a, b = best(b15), best(heur)
    lr = {}
    for m in ('D1', 'P1'):
        L = [r for r in rs if r['name'] == m]
        if L:
            v = [r['val']['reward'] for r in L]
            lr[m] = dict(seeds=[r['seed'] for r in L], val=v, mean=sum(v) / len(v),
                         best_seed=max(L, key=lambda r: r['val']['reward'])['seed'])
    sel[c] = dict(best_B1_B5=a['name'], best_B1_B5_val=a['val']['reward'], best_B1_B5_val_se=a['val']['reward_se'],
                  best_with_B6=b['name'], best_with_B6_val=b['val']['reward'], best_with_B6_val_se=b['val']['reward_se'],
                  all_heur_val={r['name']: r['val']['reward'] for r in heur}, learners=lr)
json.dump(sel, open(os.path.join(OUT, 'selection2.json'), 'w'), indent=1)
for c, s in sel.items(): print(c, s['best_B1_B5'], round(s['best_B1_B5_val'], 2), '| with B6:', s['best_with_B6'], round(s['best_with_B6_val'], 2))
