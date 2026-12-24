"""Small end-to-end checks of the simulator and the stored policies on the held-out split 'test3' (or 'test4' with --split test4).

Run from the repository root:

    python examples/quickstart.py b5    --N 10 --obs full --n 2000
    python examples/quickstart.py shdpo --N 10 --obs full --seed 0 --n 2000
    python examples/quickstart.py d2p   --N 10 --obs full --n 400
    python examples/quickstart.py d2p   --N 10 --obs hidden --n 400 [--no-probe]
    python examples/quickstart.py d2p   --N 10 --obs hidden --n 200 --split test4 --table FILE.npz --array ARRAY.npz
    python examples/quickstart.py b6    --N 10 --obs hidden --n 2000
    python examples/quickstart.py shdpo --N 10 --obs hidden --seed 0 --n 2000 [--probe]

Each command simulates the first n test3 episodes (the same episodes, in the same order, as the archived
20,000-episode arrays in results/), prints the mean reward per period, and compares the per-episode rewards
with the first n rows of the matching archived array when that array is in results/.

Before the first run:
    make                                   # builds policy3/libplan3.so (needed by b6, shdpo, d2p)
    (cd baselines && python theory.py)     # writes baselines/out/b5_theory.json, about 10 s (needed by b5, b6, shdpo)

b5     theory-only heuristic B5 (visible hubs, no tuned parameters).
b6     tuned pooling rule: B6 (visible hubs) or B6-belief (hidden hubs), parameters in baselines2/out/tune/.
shdpo  S-HDPO v2 checkpoint shdpo2/ckpt/N{N}_{obs}_k0.0_full_s{seed}.pt; --probe adds the probe rule (hidden hubs).
d2p    fitted D2P planner, value table policy3/out/<name>.npz (see models/README.md); --no-probe disables the
       probe rule (hidden hubs).
"""
import argparse, os, sys, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
for p in ('env', 'baselines', 'baselines2', 'shdpo2', 'policy3', 'bounds2', 'verdict'):
    sys.path.insert(0, os.path.join(ROOT, p))
import core as C
import evaluate as EV
from common2 import NoClock


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=('b5', 'b6', 'shdpo', 'd2p'))
    ap.add_argument('--N', type=int, default=10); ap.add_argument('--obs', default='full', choices=('full', 'hidden'))
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--probe', action='store_true'); ap.add_argument('--no-probe', action='store_true')
    ap.add_argument('--split', default='test3', choices=('test3', 'test4', 'val'))
    ap.add_argument('--table', default='', help='d2p only: any fitted planner file (cma_*.npz), run with the probe entry stored in it')
    ap.add_argument('--array', default='', help='archived array to compare with, used with --table')
    a = ap.parse_args(); cell = f'N{a.N}_{a.obs}'
    if a.kind == 'b5':
        import final2 as F2
        pol, _ = F2.build('B5', a.N, a.obs, None)
        ref = os.path.join(ROOT, 'results', 'test3_arrays', f'{cell}_B5.npz')
    elif a.kind == 'b6':
        import eval_test3 as E3
        name = 'B6' if a.obs == 'full' else 'B6-belief'
        pol, _ = E3.build_policy(a.N, a.obs, name)
        ref = os.path.join(ROOT, 'results', 'test3_arrays', f'{cell}_{name}.npz')
    elif a.kind == 'shdpo':
        import eval_test3 as E3
        kind = 'shdpo2_probe' if a.probe else 'shdpo2'
        pol, _ = E3.build_policy(a.N, a.obs, kind, a.seed)
        ref = os.path.join(ROOT, 'results', 'learned_arrays', f'{cell}_{kind}_s{a.seed}.npz')
    elif not a.table:
        import eval_test3 as E3
        pol, _ = E3.build_policy(a.N, a.obs, 'P3_no_probe' if a.no_probe else 'policy3')
        ref = (os.path.join(ROOT, 'results', 'learned_arrays', f'{cell}_P3_no_probe.npz') if a.no_probe
               else os.path.join(ROOT, 'results', 'test3_arrays', f'{cell}_policy3.npz'))
    if a.table:
        import json
        sys.path.insert(0, os.path.join(ROOT, 'policy3'))
        import planner3 as P3
        z = np.load(a.table); sl = z['sl'].astype(float); v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
        probe = json.loads(str(z['probe'])) if 'probe' in z.files and str(z['probe']) not in ('', 'null', 'None') else None
        pol = P3.Planner(P3.Kit(a.N, bool(z['lump'])), v, a.obs, probe=probe); pol.ctm = float(z['ctm']); ref = a.array
    t0 = time.time()
    if a.split == 'test4' and not a.table:                    # the fourth split keeps every array in one folder
        ref = os.path.join(ROOT, 'experiments', 'test4', 'arrays', os.path.basename(ref))
    arr = EV.run(NoClock(pol), a.N, a.obs, 0.0, split=a.split, n=a.n)
    r = arr['reward']
    print(f'{a.kind} {cell}: n={len(r)} mean reward per period {r.mean():.2f} (SE {r.std(ddof=1) / np.sqrt(len(r)):.2f}), {time.time() - t0:.1f} s')
    if os.path.exists(ref):
        z = np.load(ref)['reward']
        print(f'archived array {os.path.relpath(ref, ROOT)}: mean of its first {len(r)} episodes {z[:len(r)].mean():.2f}, '
              f'mean of all {len(z)} episodes {z.mean():.2f}, max abs per-episode difference {np.abs(r - z[:len(r)]).max():.3g}')
    else:
        print('no archived array for this policy in results/')


if __name__ == '__main__':
    main()
