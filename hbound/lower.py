"""Hidden policies (fixed in earlier rounds) re-simulated on val and dev (N=2; kfrac 0, 0.5), under NoClock where possible.
val: the first n episodes (as in the earlier rounds); dev: same n. usage: python lower.py KF -> out/lower_N2_k{KF}.json"""
import os, sys, json, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, '..')
kf = float(sys.argv[1]); n = 4000
os.environ['DP_QMAX'] = '300'; os.environ['DP_NMAX'] = '400'; os.environ['DP_SMAX'] = '60'
for p in ('env', 'baselines', 'baselines2'): sys.path.insert(0, os.path.join(B, p))
import numpy as np
import core as C
from evaluate import evaluate
res = {}; pols = {}
if kf == 0.0:
    import final2
    for k in ('B2', 'B3', 'B4', 'B5'):
        for inf in ('belief', 'filter', 'detect'): pols[f'{k}-{inf} (round 2)'] = lambda k=k, inf=inf: final2.NoClock(final2.build(f'{k}-{inf}', 2, 'hidden', None)[0])
    pols['B1 (round 2)'] = lambda: final2.NoClock(final2.build('B1', 2, 'hidden', None)[0])
    for s in range(5): pols[f'D1 s{s} (round 2)'] = lambda s=s: final2.NoClock(final2.build('D1', 2, 'hidden', s)[0])
import run_test
for k in ('B1', 'B2-belief', 'B3-belief', 'B4-belief', 'B5-belief', 'B2-filter', 'B3-filter', 'B4-filter', 'B5-filter', 'B2-detect', 'B3-detect', 'B4-detect', 'B5-detect'):
    pols[f'{k} (round 1)'] = lambda k=k: run_test.build(k, 2, 'hidden', kf, None)[0]
import dp2, dp2_hidden
tag = 'N400_Q300_S60'
z = np.load(os.path.join(B, 'env', 'out', f'dp2_k{kf}_{tag}_tables.npz')); tabs = {k: z[k] for k in ('q1', 'q2', 'k')}
hj = json.load(open(os.path.join(B, 'env', 'out', f'dp2_hidden_k{kf}_{tag}.json')))
pols['dp2_hidden MLS (round 1)'] = lambda: dp2_hidden.BeliefPolicy(tabs, kf, None, *hj['belief_MLS']['probe_and_threshold'])
def qm():
    J = dp2.Joint(kf); gain = json.load(open(os.path.join(B, 'env', 'out', f'dp2_k{kf}_{tag}.json')))['transship']['gain']
    QQ, _ = dp2_hidden.qq_table(J, z['V'], tabs, gain)
    return dp2_hidden.BeliefPolicy(tabs, kf, QQ, *hj['belief_QMDP_candidates']['probe_and_threshold'])
pols['dp2_hidden QMDP (round 1)'] = qm
for name, mk in pols.items():
    try:
        r = {}
        for sp in ('val', 'dev'):
            p = mk() if name != 'dp2_hidden QMDP (round 1)' or sp == 'val' else p
            m = evaluate(p, 2, 'hidden', kf, split=sp, n=n); r[sp] = dict(reward=m['reward'], se=m['reward_se'])
        res[name] = r; print(name, r, flush=True)
    except Exception as ex:
        res[name] = dict(failed=repr(ex)); print('FAILED', name, repr(ex), flush=True)
ep = {k: v for k, v in C.EPISODES.items() if v}
ok = {k: v for k, v in res.items() if 'val' in v}
best = {sp: max(ok, key=lambda k: ok[k][sp]['reward']) for sp in ('val', 'dev')}
json.dump(dict(kfrac=kf, n=n, policies=res, best={sp: dict(policy=best[sp], **ok[best[sp]][sp]) for sp in best}, episodes=ep), open(os.path.join(HERE, 'out', f'lower_N2_k{kf}.json'), 'w'), indent=1)
