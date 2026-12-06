"""K1-K3: Kim, Kim & Lee (2024) learners on KimNet persistent-outage streams.

N = 2: the authors' ORIGINAL code (external, expected under $KIM2024_REPRO/orig, unchanged; not part of this repository), trained as stress.py does: one
10,000-period training path (here from our train split, persistent outages, kfrac cap) replayed for 100
episodes, the authors' seeds shifted by 1000*seed (seed 0 = their seeds). Their learners see binned on-hand
stock only, never the regime or the hub state, so one trained policy serves obs='full' and obs='hidden'.
  K1 = type 5 hetero-maximax Q (their method), K2 = type 1 decentralised Q (no transshipment),
  K3 = type 3 centralised Q (with their inventory-update bug in training, as in the original).
  The delivery law of our env, r = max(q - L, 0) and r = min(r, K) while the hub is down, is fed to the original
  code through loss objects whose __rsub__ returns r (so the original expression max(q - loss, 0) gives r exactly).
N > 2: hetero-maximax is defined for two agents only and the centralised table has 9^N * 7^N * ... entries, so
  only K2 exists: a vectorised re-implementation of their decentralised Q (Run_decentralized: gamma 0.9,
  epsilon 0.2 uniform, lr 1.0 decayed by 10^(ln 0.01 / 1e6) per step, softmax of standardised Q as the
  behaviour and test policy) with one independent learner per retailer; bins and order levels scaled by s_i.
  It is also run at N = 2 to check the re-implementation against the original code.

Budget: their protocol, 100 x 10,000 = 1e6 periods per run (= 3,205 episode-equivalents of 312 periods); not
equalised to the 2e5-episode budget of the other baselines (their learning-rate schedule is defined on 1e6 steps).

Evaluation policies: 'sampled' = their stochastic softmax test policy (as their Test_*), 'greedy' = argmax.

usage: python kim.py train TYPE N KFRAC SEED      (TYPE 1/3/5 orig at N=2; TYPE 'ind' = re-implementation)
       python kim.py val N KFRAC                  -> out/kim/val_N{N}_k{KFRAC}.json
"""
import os, sys, json, time, random
HERE = os.path.dirname(os.path.abspath(__file__))
REPRO = os.environ.get('KIM2024_REPRO', os.path.abspath(os.path.join(HERE, '..', 'third_party', 'repro_kim2024')))
sys.path.insert(0, os.path.join(HERE, '..', 'env'))
sys.path.insert(0, REPRO)
import numpy as np
import core as C
from env_kim2024 import STATE_EDGES, ORDER_ACTIONS

OUT = os.path.join(HERE, 'out', 'kim'); os.makedirs(OUT, exist_ok=True)
QA = np.array(ORDER_ACTIONS, float)
OA = np.array(((0, 0), (0, 1), (1, 0), (0, 15), (15, 0)), float)
TPER = 10000; NEP = 100


def train_path(N, seed):
    return C.gen(N, 1, 1000 + seed, 'train', Tw=0, Ts=TPER)


class CapLoss:
    """The expression q - CapLoss evaluates to the delivered quantity min(max(q - L, 0), K)."""
    __slots__ = ('L', 'K')

    def __init__(self, L, K): self.L, self.K = L, K

    def __rsub__(self, q): return min(max(q - self.L, 0.0), self.K)


class Arr:
    def __init__(self, a): self.realizedArray = a


def loss_objects(ex, i, kfrac):
    K = float(C.net(2).caps(kfrac)[i]); L = ex.L[0, :, i]; dn = ex.down_i[0, :, i]
    return Arr([CapLoss(float(L[t]), K) if dn[t] else float(L[t]) for t in range(ex.T)])


def train_orig(typ, kfrac, seed):
    sys.path.insert(0, os.path.join(REPRO, 'orig'))
    import run_orig as R
    from Agents.Retailer import Retailer
    from Agents.Parent import Parent
    from Actions.Action_retailer import Action_retailer
    from Actions.Action_parent import Action_parent
    from States.States import States
    from Simulator.Sim import Sim
    ex = train_path(2, seed)
    a1, a2, o, s = Action_retailer(), Action_retailer(), Action_parent(), States()
    mk = lambda: Retailer(30, 9, 9, 7, 5, 2, typ, 38, 2, 1, 26)
    r1, r2, par = mk(), mk(), Parent(9, 9, 7, 7, 5, 38, 2)
    sim = Sim(typ, 9, 9, 7, 7, 2, 2, 5)
    d1, d2 = Arr(ex.D[0, :, 0].astype(float)), Arr(ex.D[0, :, 1].astype(float))
    l1, l2 = loss_objects(ex, 0, kfrac), loss_objects(ex, 1, kfrac)
    off = 1000 * seed
    rE, rA1, rA2, rO, rPi = (random.Random(x + off) for x in (R.seedEGreedy, R.seedA1, R.seedA2, R.seedO, R.seedPi))
    if typ == 1: sim.InitializePi_decentralized(9, 9, 7, 7)
    if typ == 3: sim.InitializePi_centralized_New(9, 9, 7, 7, 5)
    if typ == 5: sim.InitializePi_balancedGap_New(9, 9, 7, 7, 5)
    for ep in range(NEP):
        sd = [round(g.random() * 1e6) for g in (rE, rA1, rA2)]
        if typ == 1:
            sim.Run_decentralized(TPER, d1, d2, l1, l2, r1, r2, par, a1, a2, s, *sd, round(rPi.random() * 1e6), 30, 30, 1, 1)
        else:
            f = sim.Run_centralized_New if typ == 3 else sim.Run_balancedGap_New
            f(TPER, d1, d2, l1, l2, r1, r2, par, a1, a2, o, s, *sd, round(rO.random() * 1e6), round(rPi.random() * 1e6), 30, 30, 1, 1)
    return {k: np.asarray(getattr(sim, k)) for k in ('pi1', 'pi2', 'pi', 'pi1_hetero', 'pi2_hetero', 'pio') if hasattr(sim, k)}


def train_ind(N, kfrac, seed):
    """Vectorised Run_decentralized for N independent retailers (own reward, no transshipment)."""
    ex = train_path(N, seed); nt = C.net(N); s = nt.size
    rng = np.random.default_rng([20261129, 77, N, int(kfrac * 10), seed])
    edges = STATE_EDGES[None, :] * s[:, None]                     # (N, 9)
    acts = np.round(QA[None, :] * s[:, None])                     # (N, 7)
    nS, nA = edges.shape[1], acts.shape[1]
    Q = np.zeros((N, nS, nA)); cap = nt.caps(kfrac)
    lr = 1.0; decay = 10.0 ** (np.log(0.01) / 1e6); gam = 0.9; epsx = 0.2
    ar = np.arange(N)
    binf = lambda I: np.clip((I[:, None] >= edges).sum(1) - 1, 0, nS - 1)
    D = ex.D[0]; L = ex.L[0]; dn = ex.down_i[0]
    for ep in range(NEP):
        I = nt.I0.copy()
        for t in range(TPER):
            sb = binf(I)
            q_s = Q[ar, sb]                                         # (N, nA)
            z = (q_s - q_s.mean(1, keepdims=True)) / (q_s.std(1, keepdims=True) + 1)
            p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            u = rng.random(N); explore = rng.random(N) <= epsx
            a_pi = np.minimum((rng.random(N)[:, None] >= np.cumsum(p, 1)).sum(1), nA - 1)
            a_ex = np.minimum((u * nA).astype(int), nA - 1)
            a = np.where(explore, a_ex, a_pi)
            q = acts[ar, a]
            r = np.maximum(q - L[t], 0.0); r = np.where(dn[t], np.minimum(r, cap), r)
            A = I + r; sold = np.minimum(D[t], A)
            rew = C.PRICE * sold - C.COST * q - C.HOLD * I - C.PEN * (D[t] - sold)
            I2 = A - sold; nb = binf(I2)
            Q[ar, sb, a] = (1 - lr) * Q[ar, sb, a] + lr * (rew + gam * Q[ar, nb].max(1))
            lr *= decay
            I = I2
    z = (Q - Q.mean(2, keepdims=True)) / (Q.std(2, keepdims=True) + 1)
    pi = np.exp(z - z.max(2, keepdims=True)); pi /= pi.sum(2, keepdims=True)
    return dict(Q=Q, pi=pi, edges=edges, acts=acts)


class KimPolicy:
    """Vectorised execution of the trained tables in core.VecEnv. kind: 'hetero', 'decentralized', 'centralized'
    (orig tables, N = 2) or 'ind' (re-implementation, any N). greedy or sampled (numpy rng, seeded per rollout)."""

    def __init__(self, kind, tabs, greedy, seed=0):
        self.kind, self.t, self.greedy, self.seed = kind, tabs, greedy, seed
        self.nroll = 0

    def reset(self, B, N):
        self.rng = np.random.default_rng([self.seed, self.nroll]); self.nroll += 1

    def _draw(self, P):               # P (B, k) rows sum to 1
        if self.greedy: return P.argmax(1)
        return np.minimum((self.rng.random(P.shape[0])[:, None] >= np.cumsum(P, 1)).sum(1), P.shape[1] - 1)

    def __call__(self, s):
        I = s.I; B = I.shape[0]
        if self.kind == 'ind':
            e = self.t['edges']; N = I.shape[1]
            sb = np.clip((I[:, :, None] >= e[None]).sum(2) - 1, 0, e.shape[1] - 1)
            a = np.stack([self._draw(self.t['pi'][i][sb[:, i]]) for i in range(N)], 1)
            return self.t['acts'][np.arange(N)[None], a]
        b = np.clip(np.searchsorted(STATE_EDGES, I, side='right') - 1, 0, len(STATE_EDGES) - 1)
        if self.kind == 'centralized':
            P = self.t['pi'][b[:, 0], b[:, 1]].reshape(B, -1)
            k = self._draw(P); a1, a2, o = np.unravel_index(k, self.t['pi'].shape[2:])
        else:
            k1, k2 = ('pi1', 'pi2') if self.kind == 'decentralized' else ('pi1_hetero', 'pi2_hetero')
            a1 = self._draw(self.t[k1][b[:, 0]]); a2 = self._draw(self.t[k2][b[:, 1]])
            o = self._draw(self.t['pio'][b[:, 0], b[:, 1]]) if self.kind == 'hetero' else np.zeros(B, int)
        q, X = C.kim_action(np.stack([a1, a2, o], 1))
        return q, X


KIND = {1: 'decentralized', 3: 'centralized', 5: 'hetero', 'ind': 'ind'}
NAME = {5: 'K1', 1: 'K2', 3: 'K3', 'ind': 'K2ind'}


def tabfile(typ, N, kfrac, seed):
    return os.path.join(OUT, f'tabs_{NAME[typ]}_N{N}_k{kfrac}_s{seed}.npz')


def load_policy(typ, N, kfrac, seed, greedy):
    z = np.load(tabfile(typ, N, kfrac, seed)); tabs = {k: z[k] for k in z.files}
    return KimPolicy(KIND[typ], tabs, greedy, seed=12345 + seed)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'train':
        typ = a[1] if a[1] == 'ind' else int(a[1]); N = int(a[2]); kf = float(a[3]); seed = int(a[4])
        t0 = time.time()
        tabs = train_ind(N, kf, seed) if typ == 'ind' else train_orig(typ, kf, seed)
        np.savez(tabfile(typ, N, kf, seed), **tabs)
        json.dump(dict(type=str(typ), N=N, kfrac=kf, seed=seed, periods=NEP * TPER, episode_equiv=NEP * TPER / C.T,
                       wall_s=round(time.time() - t0, 1)), open(tabfile(typ, N, kf, seed).replace('.npz', '.json'), 'w'))
        print('done', typ, N, kf, seed, round(time.time() - t0, 1), flush=True)
