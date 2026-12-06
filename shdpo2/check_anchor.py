"""Iteration 0 of S-HDPO v2 IS the anchor: val reward of the torch anchored policy (zero-initialised network, the
policy that train2.py evaluates as checkpoint 0) against baselines/policies.Heur B5 (full) / B5-belief (hidden), same
val paths. Also the exact-anchor path (network skipped). -> out/check_anchor.json"""
import os, sys, json, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model2 as M
import core as C
from evaluate import evaluate
from policies import Heur

NVAL = {2: 4000, 10: 2000, 20: 2000, 50: 1000}   # = baselines tune_heur.n_val


def main(cells):
    torch.set_num_threads(2)
    fn = os.path.join(HERE, 'out', 'check_anchor.json')
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    for N, obs, var in cells:
        t0 = time.time(); kf = 0.0
        th, p = M.anchor_params(N, obs, kf)
        info = 'full' if obs == 'full' else ('detect' if var == 'R3' else 'belief')
        ref = Heur('B5', N, kf, info, p if info == 'belief' else None, th)
        _, a0 = evaluate(ref, N, obs, kf, split='val', n=NVAL[N], return_arrays=True)
        m = M.Anchored(N, obs, kf, var, seed=0)
        _, a1 = evaluate(M.NumpyPolicy(m), N, obs, kf, split='val', n=NVAL[N], return_arrays=True)
        m.zero_residual = True
        _, a2 = evaluate(M.NumpyPolicy(m), N, obs, kf, split='val', n=NVAL[N], return_arrays=True)
        r = dict(n=NVAL[N], anchor_val=float(a0['reward'].mean()), it0_val=float(a1['reward'].mean()),
                 exact_path_val=float(a2['reward'].mean()),
                 max_abs_diff_per_episode_it0=float(np.abs(a0['reward'] - a1['reward']).max()),
                 max_abs_diff_per_episode_exact=float(np.abs(a0['reward'] - a2['reward']).max()),
                 abs_diff_mean_it0=abs(float(a0['reward'].mean() - a1['reward'].mean())),
                 wall_s=round(time.time() - t0, 1))
        r['pass_1e-9'] = r['max_abs_diff_per_episode_it0'] <= 1e-9 and r['max_abs_diff_per_episode_exact'] <= 1e-9
        res[f'N{N}_{obs}' + ('' if var == 'full' else '_' + var)] = r; print(N, obs, r, flush=True)
        json.dump(res, open(fn, 'w'), indent=1)


if __name__ == '__main__':
    cells = [(int(a.split('_')[0]), a.split('_')[1], a.split('_')[2] if a.count('_') > 1 else 'full') for a in sys.argv[1:]]
    main(cells)
