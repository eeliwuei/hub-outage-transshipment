"""Checks of pol2 against round 1 (val split, small n) -> out/check_pol2.json."""
import json, os, time
from common2 import *
from evaluate import evaluate
from policies import Heur, make_params
from pol2 import Heur2, make_params2
BLO = os.path.join(BL, 'out')
res = {}
for N in (10, 2):
    th = json.load(open(os.path.join(BLO, 'b5_theory.json')))[f'N{N}_k0.0']
    n = 2000
    # B6 at x0 == B5 (full)
    x0 = list(np.array(th['Y_over_mu_net'])) + [1.0, 0.0]
    a = evaluate(Heur(('B5'), N, 0.0, 'full', None, th), N, 'full', 0.0, split='val', n=n)['reward']
    b = evaluate(NoClock(Heur2('B6', N, 0.0, 'full', make_params2('B6', 'full', x0), th)), N, 'full', 0.0, split='val', n=n)['reward']
    res[f'N{N}_B6x0_vs_B5'] = [a, b]
    # filter / detect under NoClock == round-1
    for kind in ('B4', 'B5'):
        for info in ('filter', 'detect'):
            tj = json.load(open(os.path.join(BLO, 'tune', f'{kind}_{info}_N{N}_k0.0.json')))
            pr = None if kind == 'B5' else make_params(kind, info, tj['params'])
            a = evaluate(Heur(kind, N, 0.0, info, pr, th), N, 'hidden', 0.0, split='val', n=n)['reward']
            b = evaluate(NoClock(Heur2(kind, N, 0.0, info, pr, th)), N, 'hidden', 0.0, split='val', n=n)['reward']
            res[f'N{N}_{kind}_{info}_r1_vs_r2'] = [a, b]
    # belief2 smoke: warm start values
    for kind in ('B2', 'B3', 'B4', 'B5'):
        xs = [] if kind == 'B5' else json.load(open(os.path.join(BLO, 'tune', f'{kind}_filter_N{N}_k0.0.json')))['params']
        x = list(xs) + ([] if kind == 'B2' else [0.5, 0.5])
        t0 = time.time()
        r = evaluate(NoClock(Heur2(kind, N, 0.0, 'belief2', make_params2(kind, 'belief2', x), th)), N, 'hidden', 0.0, split='val', n=n)['reward']
        res[f'N{N}_{kind}_belief2_warm'] = [r, round(time.time() - t0, 1)]
    print(res, flush=True)
json.dump(res, open(os.path.join(OUT, 'check_pol2.json'), 'w'), indent=1)
