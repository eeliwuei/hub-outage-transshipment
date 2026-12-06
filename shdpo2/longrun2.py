"""Episodic (260) vs long-run (2,600 scored periods) check of verdict/longrun.py, for S-HDPO v2 finals (seed 0 of
each primary cell) on 'dev' paths, same seeds/chunks as verdict/longrun.py (gen(N, cs, 7000 + c, 'dev'), 400 episodes).
usage: python longrun2.py TAG [NEP]  -> out/longrun/TAG.json"""
import os, sys, json, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import test2_eval as TE
import core as C
TS_LONG = 2600


def main(tag, nep):
    torch.set_num_threads(2)
    t0 = time.time(); ck, m, pol = TE.load(tag); N, obs, kf = ck['N'], ck['obs'], ck['kf']
    cs = 100 if N >= 20 else 200; E1, E10 = [], []; e0 = C.EPISODES['dev']
    for c in range((nep + cs - 1) // cs):
        ex = C.gen(N, cs, 7000 + c, 'dev', Tw=C.T_WARM, Ts=TS_LONG)
        r = C.rollout(pol, ex, kf, obs, record=True)['reward_t']
        E1.append(r[:, :C.T_SCORE].mean(1)); E10.append(r.mean(1))
    E1 = np.concatenate(E1); E10 = np.concatenate(E10); d = E1 - E10; n = len(d)
    res = dict(tag=tag, N=N, obs=obs, kfrac=kf, n=n, Ts_long=TS_LONG, E260=float(E1.mean()), E260_se=float(E1.std(ddof=1) / np.sqrt(n)),
               E2600=float(E10.mean()), E2600_se=float(E10.std(ddof=1) / np.sqrt(n)), diff=float(d.mean()), diff_se=float(d.std(ddof=1) / np.sqrt(n)),
               bias_vs_gain_est=float(d.mean() / 0.9), wall_s=round(time.time() - t0, 1), dev_episodes=C.EPISODES['dev'] - e0)
    os.makedirs(os.path.join(HERE, 'out', 'longrun'), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, 'out', 'longrun', tag + '.json'), 'w'), indent=1)
    print(tag, {k: res[k] for k in ('E260', 'E2600', 'diff', 'diff_se', 'wall_s')}, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 400)
