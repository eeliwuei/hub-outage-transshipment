"""Consistency check: the numpy wrapper (used by evaluate) and the torch rollout (used in training) give the same
rewards for trained policies, on 200 'dev' episodes. -> out/check_np_torch.json"""
import os, sys, json
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'env'))
import core as C, model as M
from env_torch import rollout_torch
torch.set_num_threads(2); out = {}
for tag in ('N10_full_k0.0_full_s0', 'N10_hidden_k0.0_full_s0', 'N50_hidden_k0.0_full_s0', 'N20_hidden_k0.0_nobelief_s0', 'N10_full_k0.0_notrans_s0'):
    ck = torch.load(os.path.join(HERE, 'ckpt', tag + '.pt'), weights_only=False)
    m = M.SHDPO(ck['N'], ck['obs'], ck['kf'], ck['abl'], probe=ck['probe'], seed=ck['seed']); m.load_state_dict(ck['state'])
    m.gate_learn = ck.get('gate', 'learn') == 'learn'
    ex = C.gen(ck['N'], 200, 0, 'dev')
    a = C.rollout(M.NumpyPolicy(m), ex, ck['kf'], ck['obs'])['reward']
    with torch.no_grad(): b = rollout_torch(m, ex, ck['kf'], ck['obs'])['reward'].numpy()
    out[tag] = dict(max_abs_diff=float(np.abs(a - b).max()), mean_np=float(a.mean()), mean_torch=float(b.mean()))
    print(tag, out[tag], flush=True)
json.dump(out, open(os.path.join(HERE, 'out', 'check_np_torch.json'), 'w'), indent=1)
