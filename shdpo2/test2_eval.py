"""One-shot test2 evaluation of frozen S-HDPO v2 policies (only after every training of the batch has finished and
the final policy per run is fixed by val selection in train2.py).
  python test2_eval.py TAG [TAG ...]
For each tag: load ckpt/TAG.pt, evaluate(split='test2', n=20000) with env/evaluate.py, save per-episode arrays to
out/test2_arrays/TAG.npz in the round-1 format (reward, components, demand, wmax float64; windows = 13 non-overlapping
20-period unmet sums, float32, not divided by mu_net) and metrics to out/test2/TAG.json.
A tag that already has out/test2/TAG.json is refused (never evaluated twice)."""
import os, sys, json, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train2 as T2
import core as C
from evaluate import evaluate


def load(tag):
    ck = torch.load(os.path.join(HERE, 'ckpt', tag + '.pt'), weights_only=False)
    m, pol = T2.build(ck['N'], ck['obs'], ck['kf'], ck['variant'], ck['seed'], ck['probe'])
    m.load_state_dict(ck['state'])
    return ck, m, pol


def main():
    torch.set_num_threads(2)
    os.makedirs(os.path.join(HERE, 'out', 'test2'), exist_ok=True); os.makedirs(os.path.join(HERE, 'out', 'test2_arrays'), exist_ok=True)
    for tag in sys.argv[1:]:
        jp = os.path.join(HERE, 'out', 'test2', tag + '.json')
        if os.path.exists(jp):
            print('REFUSED (already evaluated on test2)', tag); continue
        json.dump(dict(tag=tag, status='started', time=time.time()), open(jp, 'w'))   # marks the single touch
        ck, m, pol = load(tag)
        t0 = time.time(); e0 = C.EPISODES['test2'] if 'test2' in C.EPISODES else 0
        met, arr = evaluate(pol, ck['N'], ck['obs'], ck['kf'], split='test2', n=20000, return_arrays=True)
        np.savez_compressed(os.path.join(HERE, 'out', 'test2_arrays', tag + '.npz'),
                            **{k: arr[k].astype(np.float64) for k in ('reward',) + C.COMPS + ('demand', 'wmax')},
                            windows=arr['windows'].astype(np.float32))
        met['tag'] = tag; met['test2_wall_s'] = time.time() - t0; met['status'] = 'finished'
        met['test2_episodes'] = C.EPISODES.get('test2', 0) - e0
        json.dump(met, open(jp, 'w'), indent=1)
        print(tag, 'test2 reward %.3f se %.2f cvar %.3f' % (met['reward'], met['reward_se'], met['cvar95_unmet20_over_mu']), flush=True)


if __name__ == '__main__':
    main()
