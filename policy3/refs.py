"""Reference policies on the VAL episodes of evaluate.py (n = NVAL): best B1-B5 (baselines2 val selection), B6, D1 (5 seeds, 2E),
S-HDPO v2 anchor, S-HDPO v2 finals (5 seeds), R1 ablation finals where they exist (info). Per-episode rewards -> out/refs/."""
import torch; torch.set_num_threads(1)
from par3 import *
import model2 as M2, train2 as T2
sys.path.insert(0, os.path.join(MAIN, 'baselines2'))
import final2 as F2
RD = os.path.join(OUT, 'refs'); os.makedirs(RD, exist_ok=True)
BB = {'N2_full': 'B5', 'N10_full': 'B5', 'N20_full': 'B5', 'N50_full': 'B5', 'N2_hidden': 'B3-belief', 'N10_hidden': 'B4-belief', 'N20_hidden': 'B5-belief', 'N50_hidden': 'B5-belief'}
N = int(sys.argv[1]); obs = sys.argv[2]; cell = f'N{N}_{obs}'
jobs = [('B', BB[cell], None)] + ([('B', 'B6', None)] if obs == 'full' else []) + [('anchor', 'anchor', None)]
jobs += [('B', 'D1', s) for s in range(5)] + [('S', 'shdpo2', s) for s in range(5)] + [('S', 'R1', s) for s in range(3)]
for kind, nm, s in jobs:
    tag = f'{cell}_{nm}' + (f'_s{s}' if s is not None else ''); f = os.path.join(RD, tag + '.npz')
    if os.path.exists(f): continue
    try:
        if kind == 'B': pol, _ = F2.build(nm, N, obs, s)
        elif kind == 'anchor':
            m = M2.Anchored(N, obs, 0.0, 'full', seed=0); m.zero_residual = True; pol = M2.NumpyPolicy(m)
        else:
            v = 'full' if nm == 'shdpo2' else 'R1'
            ck = torch.load(os.path.join(MAIN, 'shdpo2', 'ckpt', f'N{N}_{obs}_k0.0_{v}_s{s}.pt'), weights_only=False)
            m, pol = T2.build(N, obs, 0.0, v, s, ck['probe']); m.load_state_dict(ck['state'])
    except Exception as ex:
        print('skip', tag, type(ex).__name__, str(ex)[:100], flush=True); continue
    mt, arr = evaluate_par(pol, N, obs, NVAL[N], 'val')
    np.savez_compressed(f, reward=arr['reward'], cvar=mt['cvar95_unmet20_over_mu'], fill=mt['fill_rate'])
    print(tag, round(mt['reward'], 2), round(mt['reward_se'], 2), flush=True)
log_eps('refs ' + cell)
