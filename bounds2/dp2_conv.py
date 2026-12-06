"""Exact N=2 DP (copy of env/dp2.py logic in ./dp2.py) on a finer action grid and larger caps, for the
convergence ladder of the exact optimum (internal check F3).

Grid: every integer order q in 0..QMAX when the hub is up (small set = 0..LSUP-1 explicit, LSUP..QMAX by the
sliding-window max); hub down: kfrac 0 -> q = 0 (any other q delivers nothing at cost 10/unit, dominated);
kfrac 0.5 -> every integer q in 0..K+LSUP (q >= K+LSUP always delivers K, dominated by q = K+LSUP).
Shipments every integer |k| <= SMAX. Stock truncated at NMAX (a restriction: the value can only grow with NMAX).
Relative value iteration warm-started from the round-1 table (edge-padded); gain bracketed by [min, max](TV - V).

usage: DP_NMAX=.. DP_QMAX=.. DP_SMAX=.. DP_TOL=.. python dp2_conv.py KFRAC  -> out/dp2c_k{K}_N.._Q.._S...json
"""
import os, sys, json, time
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(k, '2')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('DP_OUT', os.path.join(HERE, 'out'))
sys.path.insert(0, os.path.join(HERE, '..', 'env')); sys.path.insert(0, HERE)
import numpy as np
import dp2, core as C

kf = float(sys.argv[1])
dp2.SMALL_UP = np.arange(0, dp2.LSUP)


def small_set(z, kfrac):
    if z == 0: return dp2.SMALL_UP
    if kfrac == 0: return np.array([0])
    K = dp2.cap_of(kfrac); return np.arange(0, K + dp2.LSUP + 1)


dp2.small_set = small_set
tag = f'dp2c_k{kf}_N{dp2.NMAX}_Q{dp2.QMAX}_S{dp2.SMAX}'
log = open(os.path.join(HERE, 'out', tag + '.log'), 'w')
print('NMAX', dp2.NMAX, 'QMAX', dp2.QMAX, 'SMAX', dp2.SMAX, 'LSUP', dp2.LSUP, 'TOL', dp2.TOL,
      'small_up', dp2.SMALL_UP.tolist(), 'small_dn', small_set(1, kf).tolist(), file=log, flush=True)
src = os.environ.get('DP_WARM', os.path.join(HERE, '..', 'env', 'out', f'dp2_k{kf}_N400_Q300_S60_tables.npz'))
V_old = np.load(src)['V'] if src.endswith('.npz') else np.load(src)
n = dp2.NMAX + 1; m = min(n, V_old.shape[1])
V0 = np.zeros((12, n, n)); V0[:, :m, :m] = V_old[:, :m, :m]
if n > m:
    V0[:, m:, :m] = V0[:, m - 1:m, :m]; V0[:, :, m:] = V0[:, :, m - 1:m]
J = dp2.Joint(kf)
sol = J.solve(V0, tol=dp2.TOL, log=log)
print('solved', json.dumps({k: v for k, v in sol.items() if k != 'hist'}), file=log, flush=True)
np.save(os.path.join(HERE, 'out', tag + '_V.npy'), J.V.astype(np.float32))
_, tabs = J.bellman(J.V, want_policy=True)
I = np.arange(n)
edge = dict(max_q_used=float(max(tabs['q1'].max(), tabs['q2'].max())), max_abs_ship_used=float(np.abs(tabs['k']).max()),
            share_states_ship_at_cap=float((np.abs(tabs['k']) >= dp2.SMAX).mean()),
            share_states_q_at_cap=float(((tabs['q1'] >= dp2.QMAX) | (tabs['q2'] >= dp2.QMAX)).mean()))
res = dict(kfrac=kf, grid=dict(NMAX=dp2.NMAX, QMAX=dp2.QMAX, SMAX=dp2.SMAX, LSUP=dp2.LSUP, small_up='0..LSUP-1 (all integers)',
           small_dn=small_set(1, kf).tolist(), tol=dp2.TOL), warm=os.path.relpath(src, HERE),
           gain=sol['gain'], lo=sol['lo'], hi=sol['hi'], iters=sol['iters'], secs=sol['secs'], edge=edge, finished=True)
json.dump(res, open(os.path.join(HERE, 'out', tag + '.json'), 'w'), indent=1)
print('done', file=log, flush=True)
