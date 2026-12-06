"""Selection after the review repair (F2R), VAL only -> out/selection2b.json (written once, before any new test2 run).
Registered reference: selection2.json (unchanged). strict_2E: best by val of B1-B6, B6-belief, anchor (B5-belief-r1), D1 5-seed mean.
strict_x3: the same with the -x3 vector replacing the 2E vector of a heuristic where an -x3 exists."""
import os, json, glob, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out'); FO = os.path.join(OUT, 'selection2b.json')
assert not os.path.exists(FO), 'selection2b.json is fixed'
V = {}
for f in glob.glob(OUT + '/val2/*.json'):
    j = json.load(open(f)); V.setdefault(f"N{j['N']}_{j['obs']}", []).append(j)
sel0 = json.load(open(OUT + '/selection2.json')); out = dict(cells={}, test2_list=[])
for c in sorted(sel0):
    L = V[c]; h = {j['name']: j for j in L if j['name'][0] == 'B'}
    D = [j['val']['reward'] for j in L if j['name'] == 'D1']; assert len(D) == 5
    base = {n: j['val']['reward'] for n, j in h.items() if not n.endswith('-x3')}; base['D1'] = sum(D) / 5
    x3 = dict(base)
    for n, j in h.items():
        if n.endswith('-x3'): x3[n] = j['val']['reward']; x3.pop(n[:-3])     # 2E version is in the -x3 shortlist: -x3 val >= 2E val
    b15 = lambda d: {k: v for k, v in d.items() if k[:2] != 'B6' and k != 'B5-belief-r1' and k != 'D1'}
    mx = lambda d: max(d, key=d.get)
    S = dict(registered=sel0[c]['best_B1_B5'], registered_val=sel0[c]['best_B1_B5_val'], registered_x3=mx(b15(x3)), registered_x3_val=max(b15(x3).values()),
             strict_2E=mx(base), strict_2E_val=base[mx(base)], strict_x3=mx(x3), strict_x3_val=x3[mx(x3)], val_2E=base, val_x3=x3)
    out['cells'][c] = S
    N, o = c.split('_'); tags = []
    for n in h:
        ch = not h[n]['meta'].get('unchanged', False)
        if n in ('B6-belief',) or (n == 'B5-belief-r1' and N != 'N2') or (n == 'B6-belief-x3' and ch) or (n in (S['registered_x3'], S['strict_x3'], 'B6-x3') and n.endswith('-x3') and ch):
            tags.append(f'{n}_{c}_k0.0')
    out['test2_list'] += tags
for k in ('K1', 'K2', 'K3'):
    for m in ('greedy', 'sampled'):
        for s in range(5): out['test2_list'].append(f'{k}-{m}_N2_full_k0.0_s{s}')
out['test2_list'] = sorted(set(out['test2_list']))
json.dump(out, open(FO, 'w'), indent=1)
for c, s in out['cells'].items(): print(c, {k: v for k, v in s.items() if not k.startswith('val_')})
print(len(out['test2_list']), out['test2_list'])
