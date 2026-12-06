"""Nesting tests at N=2 -> out/test_nesting.json
(a) loss='iid' + Kim's discrete action wrapper reproduces env_kim2024.step_core (external, see README.md) period
    by period on Kim's original test streams (random discrete actions, 10,000 periods), and gen(2, 'iid')
    draws from the same law (pmf check against env_kim2024.pmf_mixture).
(b) loss='stress' reproduces stress.py: stress.py's own exogenous path (D, L, z) fed into VecEnv gives the same
    per-period rewards as env_kim2024.rollout with stress.RegimeBaseStock; gen(2, 'stress') has the same
    outage chain and outage-loss law.
(c) what differs between loss='persistent' (the design) and stress.py is listed in the json."""
import json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPRO = os.environ.get('KIM2024_REPRO', os.path.abspath(os.path.join(HERE, '..', 'third_party', 'repro_kim2024')))
sys.path.insert(0, REPRO)
import core as C
import env_kim2024 as K

res = {}
rng = np.random.default_rng(1)


def step_compare(exo, acts_fn, kim_L, kim_D, centralized=False):
    """Step VecEnv and Kim's step_core side by side; returns max abs diffs."""
    env = C.VecEnv(exo, 0.0, 'full', I0=[30, 30])
    Ik = np.full((exo.B, 2), 30.0)
    w = dict(reward=0.0, unmet=0.0, I=0.0, x=0.0)
    for t in range(exo.T):
        idx = acts_fn(t, exo.B)
        q, X = C.kim_action(idx)
        s = np.stack([X[:, 0, 1], X[:, 1, 0]], 1)
        Ikn, rk, uk, xk = K.step_core(Ik, q, s, kim_D[:, t], kim_L[:, t])
        r = env.step(q, X)
        w['reward'] = max(w['reward'], float(np.abs(r['reward'] - rk.sum(-1)).max()))
        w['unmet'] = max(w['unmet'], float(np.abs(r['unmet'] - uk.sum(-1)).max()))
        w['I'] = max(w['I'], float(np.abs(env.I - Ikn).max()))
        Ik = Ikn
    return w


# ---------------------------------------------------------------- (a) i.i.d. mode == Kim
D, L = K.kim_streams('test', 10000)
ex = C.Exo(2, 'iid', D[None].astype(float), L[None].astype(float), None, None, None, 'other', 0, 10000)
a1 = step_compare(ex, lambda t, B: np.stack([rng.integers(0, 7, B), rng.integers(0, 7, B), rng.integers(0, 5, B)], 1), L[None], D[None])
# a batch of fresh i.i.d. paths from our sampler, compared with step_core on the same arrays
ex2 = C.gen(2, 200, 0, 'dev', 'iid', 0, 500)
a2 = step_compare(ex2, lambda t, B: np.stack([rng.integers(0, 7, B), rng.integers(0, 7, B), rng.integers(0, 5, B)], 1), ex2.L, ex2.D)
# law of the sampler vs Kim's exact one-period pmf
exL = C.gen(2, 2000, 1, 'dev', 'iid', 0, 100)
def pmf_gap(x, pmf):
    k = np.arange(len(pmf)); emp = np.bincount(x.astype(int).ravel(), minlength=len(pmf))[:len(pmf)] / x.size
    n = x.size; se = np.sqrt(pmf * (1 - pmf) / n)
    return dict(max_abs=float(np.abs(emp - pmf).max()), max_z=float((np.abs(emp - pmf) / np.maximum(se, 1e-12)).max()),
                mean_emp=float(x.mean()), mean_exact=float((k * pmf).sum()), n=int(n))
pD = K.pmf_mixture(10, 60, 1, 5); pL = K.pmf_mixture(0, 10, 1, 3)
res['a_iid'] = dict(kim_test_stream_10000=a1, fresh_paths_200x500=a2,
                    demand_law=pmf_gap(exL.D, pD), loss_law=pmf_gap(exL.L, pL),
                    pass_dynamics=bool(max(a1.values()) < 1e-9 and max(a2.values()) < 1e-9))
print('a', res['a_iid'])

# ---------------------------------------------------------------- (b) stress mode == stress.py
cwd = os.getcwd(); os.chdir(REPRO)
import stress as S
os.chdir(cwd)
z = S.Zte  # (1, 10000, 2)
exs = C.Exo(2, 'stress', S.Dte.astype(float), S.Lte.astype(float), np.zeros(z.shape[:2], int), z.astype(bool),
            S.Lte.astype(float), 'other', 0, z.shape[1])
out_b = {}
for name, args in [('regime-aware base stock (75,0) + ship 45', ((75, 0), 0, 45)),
                   ('regime-aware base stock (80,20), no ship', ((80, 20), None, 15)),
                   ('regime-aware base stock (70,40) + ship 15 if I>=30', ((70, 40), 30, 15))]:
    kp = S.RegimeBaseStock(args[0], z, args[1], args[2])
    rk = K.rollout(kp, S.Dte, S.Lte)
    def ours(s, kp=kp):
        q, sh = kp(s.I, s.t)
        X = np.zeros((s.I.shape[0], 2, 2)); X[:, 0, 1] = sh[:, 0]; X[:, 1, 0] = sh[:, 1]
        return q, X
    # same policy but reading the hub state from OUR observation (not from stress.py's Z array)
    Sarr = np.asarray(args[0], float)
    def ours_obs(s, keep=args[1], amt=args[2]):
        zz = s.down_i.astype(int)
        q = np.minimum(np.maximum(Sarr[zz] - s.I, 0), 60)
        X = np.zeros((s.I.shape[0], 2, 2))
        if keep is not None:
            X[:, 0, 1] = np.where((zz[:, 1] == 1) & (zz[:, 0] == 0) & (s.I[:, 0] >= keep), amt, 0)
            X[:, 1, 0] = np.where((zz[:, 0] == 1) & (zz[:, 1] == 0) & (s.I[:, 1] >= keep), amt, 0)
        return q, X
    o1 = C.rollout(ours, exs, 0.0, 'full', record=True, I0=[30, 30])
    o2 = C.rollout(ours_obs, exs, 0.0, 'full', record=True, I0=[30, 30])
    d1 = float(np.abs(o1['reward_t'] - rk['r'].sum(-1)).max()); d2 = float(np.abs(o2['reward_t'] - rk['r'].sum(-1)).max())
    out_b[name] = dict(max_abs_diff_per_period=d1, max_abs_diff_obs_policy=d2,
                       avg_reward_stress_py=float(rk['avg_reward'][0]), avg_reward_ours=float(o2['reward'][0]))
# law of gen(2, 'stress')
g = C.gen(2, 2000, 3, 'dev', 'stress', 0, 300)
zz = g.down
p01 = float((zz[:, 1:] & ~zz[:, :-1]).sum() / (~zz[:, :-1]).sum()); p10 = float((~zz[:, 1:] & zz[:, :-1]).sum() / zz[:, :-1].sum())
pL1 = K.pmf_mixture(40, 60, 1, 3)
res['b_stress'] = dict(policies=out_b, chain=dict(p_up_to_down=p01, p_down_to_up=p10, target=[S.PREG[0, 1], S.PREG[1, 0]],
                       corr_between_hubs=float(np.corrcoef(zz[:, 100:, 0].ravel(), zz[:, 100:, 1].ravel())[0, 1])),
                       outage_loss_law=pmf_gap(g.Ldn, pL1), normal_loss_law=pmf_gap(g.L, pL),
                       pass_dynamics=bool(max(max(v['max_abs_diff_per_period'], v['max_abs_diff_obs_policy']) for v in out_b.values()) < 1e-9))
print('b', json.dumps(res['b_stress'], indent=1))

res['c_persistent_vs_stress'] = [
    "loss='stress' is stress.py exactly (flag loss='stress'); loss='persistent' is the design's model and differs in:",
    "1. hub hazards depend on the GSCPI regime (0.01, 0.03, 0.08) instead of a constant 0.02;",
    "2. a common shock (0.001, 0.004, 0.012) can take both hubs down together; in stress.py the hubs are independent;",
    "3. during an outage the delivery is capped at K_i = floor(kfrac * mu_i) after Kim's normal loss, instead of the "
    "outage loss law m~U{40..60}, s~U{1..3} (which delivers max(q - ~50, 0), about 10 for q = 60, unbounded above for large q);",
    "4. recovery 0.10 per period is the same; the regime itself (3 states, weekly GSCPI matrix) does not exist in stress.py;",
    "5. episodes are 52 warm-up + 260 scored periods with a stationary initial regime, stress.py uses one 10,000-period path.",
]
res['pass'] = bool(res['a_iid']['pass_dynamics'] and res['b_stress']['pass_dynamics'])
json.dump(res, open(os.path.join(HERE, 'out', 'test_nesting.json'), 'w'), indent=1)
print('PASS' if res['pass'] else 'FAIL')
