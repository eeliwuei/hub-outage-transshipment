"""One-shot test evaluation of frozen S-HDPO policies (run only after all trainings of the batch have finished).
  python test_eval.py TAG [TAG ...]
For each tag: load ckpt/TAG.pt, evaluate(split='test', n=20000) with env/evaluate.py, save per-episode arrays to
out/test_arrays/TAG.npz (reward, components, wmax, 13 window sums of unmet) and metrics to out/test/TAG.json.
A tag that already has out/test/TAG.json is skipped (never evaluated twice)."""
import os, sys, json, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'env'))
import core as C
from evaluate import evaluate
import model as M


def main():
    torch.set_num_threads(2)
    os.makedirs(os.path.join(HERE, 'out', 'test'), exist_ok=True)
    for tag in sys.argv[1:]:
        jp = os.path.join(HERE, 'out', 'test', tag + '.json')
        if os.path.exists(jp):
            print('skip (already tested)', tag); continue
        ck = torch.load(os.path.join(HERE, 'ckpt', tag + '.pt'), weights_only=False)
        m = M.SHDPO(ck['N'], ck['obs'], ck['kf'], ck['abl'], probe=ck['probe'], seed=ck['seed'])
        m.load_state_dict(ck['state']); m.gate_learn = ck.get('gate', 'learn') == 'learn'
        t0 = time.time()
        met, arr = evaluate(M.NumpyPolicy(m), ck['N'], ck['obs'], ck['kf'], split='test', n=20000, return_arrays=True)
        np.savez_compressed(os.path.join(HERE, 'out', 'test_arrays', tag + '.npz'),
                            **{k: arr[k].astype(np.float64) for k in ('reward',) + C.COMPS + ('demand', 'wmax')},
                            windows=arr['windows'].astype(np.float32))
        met['tag'] = tag; met['test_wall_s'] = time.time() - t0
        json.dump(met, open(jp, 'w'), indent=1)
        print(tag, 'test reward %.2f se %.2f cvar %.2f' % (met['reward'], met['reward_se'], met['cvar95_unmet20_over_mu']), flush=True)


if __name__ == '__main__':
    main()
