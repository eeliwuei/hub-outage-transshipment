"""fix bounds-F2: how far is the 260-period episodic mean (the reported metric) from the long-run mean reward
(the quantity the Lagrangian bound certifies) for the policies that are compared with the bound?
Each policy runs on 'dev' paths (disjoint from train/val/test) with the usual 52-period warm-up and 2,600 scored
periods. On the same paths: E1 = mean of the first 260 scored periods (= the reported metric), E10 = mean of all
2,600. The paired difference E1 - E10 is the episodic bias (finite-horizon plus warm-up effects; E10 still has a
1/10 share of the same bias, so the bias of E1 against the gain is about (E1 - E10) / 0.9).
Policies are clock-free: B1-B5 never read state.t; S-HDPO uses t only to reset its filter at t = 0.
usage: python longrun.py N OBS KFRAC NAME [SEED] [NEP]   NAME = SHDPO or a baseline name (run_test.py names)
-> verdict/out/longrun/{NAME}_N{N}_{OBS}_k{KFRAC}[_s{SEED}].json"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); M = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(M, 'env'))
import numpy as np
import core as C

TS_LONG = 2600


def load(name, N, obs, kf, seed):
    if name == 'SHDPO':
        import torch
        torch.set_num_threads(2)
        sys.path.insert(0, os.path.join(M, 'shdpo')); import model as SM
        ck = torch.load(os.path.join(M, 'shdpo', 'ckpt', f'N{N}_{obs}_k{kf}_full_s{seed}.pt'), weights_only=False)
        m = SM.SHDPO(ck['N'], ck['obs'], ck['kf'], ck['abl'], probe=ck['probe'], seed=ck['seed'])
        m.load_state_dict(ck['state']); m.gate_learn = ck.get('gate', 'learn') == 'learn'
        return SM.NumpyPolicy(m)
    sys.path.insert(0, os.path.join(M, 'baselines')); import run_test
    return run_test.build(name, N, obs, kf, seed)[0]


def main(N, obs, kf, name, seed, nep):
    t0 = time.time(); pol = load(name, N, obs, kf, seed)
    cs = 100 if N >= 20 else 200; E1, E10 = [], []
    for c in range((nep + cs - 1) // cs):
        ex = C.gen(N, cs, 7000 + c, 'dev', Tw=C.T_WARM, Ts=TS_LONG)
        r = C.rollout(pol, ex, kf, obs, record=True)['reward_t']
        E1.append(r[:, :C.T_SCORE].mean(1)); E10.append(r.mean(1))
    E1 = np.concatenate(E1); E10 = np.concatenate(E10); d = E1 - E10; n = len(d)
    res = dict(N=N, obs=obs, kfrac=kf, name=name, seed=seed, n=n, Ts_long=TS_LONG, E260=float(E1.mean()), E260_se=float(E1.std(ddof=1) / np.sqrt(n)),
               E2600=float(E10.mean()), E2600_se=float(E10.std(ddof=1) / np.sqrt(n)), diff=float(d.mean()), diff_se=float(d.std(ddof=1) / np.sqrt(n)),
               bias_vs_gain_est=float(d.mean() / 0.9), wall_s=round(time.time() - t0, 1), episodes=dict(C.EPISODES))
    os.makedirs(os.path.join(HERE, 'out', 'longrun'), exist_ok=True)
    tag = f'{name}_N{N}_{obs}_k{kf}' + (f'_s{seed}' if seed is not None else '')
    json.dump(res, open(os.path.join(HERE, 'out', 'longrun', tag + '.json'), 'w'), indent=1)
    print(tag, {k: res[k] for k in ('E260', 'E2600', 'diff', 'diff_se', 'wall_s')}, flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    seed = int(a[4]) if len(a) > 4 and a[4] != '-' else None
    main(int(a[0]), a[1], float(a[2]), a[3], seed, int(a[5]) if len(a) > 5 else 400)
