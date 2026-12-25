"""KimNet(N, obs, kfrac): transshipment networks under persistent correlated outages (DESIGN_MAIN.md Sec. 1).

FROZEN constants are at the top of this file (README.md lists them). Everything is batched numpy, float64.

Period t, retailer i (state at the start of the period is observed by the policy):
  1. policy sees the state and returns orders q (B,N) >= 0 and transshipments X (B,N,N) >= 0
     (X[b,i,j] units i -> j), dense, None, or sparse {'src': (E,), 'dst': (E,), 'x': (B,E)}.
  2. shipments leave the BEGINNING on-hand I_i; if sum_j X_ij > I_i the row is cut proportionally.
     They arrive before demand (zero lead). Unit cost CT[i,j] = 2 (1 + d_ij / d_bar) (N=2: CT = 2).
  3. supplier delivery (zero lead): r_i = max(q_i - L_i, 0), L_i Kim's i.i.d. supply loss (scaled by s_i);
     if the hub of i is down: r_i = min(r_i, K_i), K_i = floor(kfrac * MU_i)   (loss='persistent')
                              r_i = max(q_i - Ldn_i, 0), Ldn_i ~ stress.py's outage loss law (loss='stress')
     loss='iid' has no hubs (Kim's original problem).
  4. A_i = I_i - out_i + in_i + r_i; demand D_i is served from A_i, the rest is lost.
  5. system reward = 26 sold - 10 q - 1 I(beginning) - 26 unmet - sum_ij CT_ij x_ij
     (Kim's economics; the transfer price 38 cancels at system level).
  6. I_i' = A_i - sold_i. Exogenous state moves to t+1.
Exogenous state e_t = (regime r_t, hub down vector z_t). r follows the weekly GSCPI chain
(env/regimes.json, started from its stationary law). Given the NEW regime r' = r_{t+1}:
a common shock with prob HC[r'] takes every up hub down (Marshall-Olkin); otherwise each up hub fails on its
own with prob HI[r']; each down hub recovers with prob REC (independently, also in a common-shock period).
Hubs start up. loss='stress' replaces this by stress.py's law: two independent hubs (one per retailer),
P(up->down) = 0.02, P(down->up) = 0.10, no regime effect, no common shock, outage loss m~U{40..60}, s~U{1..3}.

Observation: obs='full': I, hub down vector, own-hub-down per retailer, regime.
             obs='hidden': I, last period's delivered quantities r and last period's own orders q.
Episode: T_WARM = 52 unscored + T_SCORE = 260 scored periods.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------- frozen constants
PRICE, COST, HOLD, PEN = 26.0, 10.0, 1.0, 26.0
CT_BASE = 2.0
DEM = dict(lo=10, hi=60, slo=1, shi=5)          # Kim demand mixture: m ~ U{10..60}, sd ~ U{1..5}
LOSS = dict(lo=0, hi=10, slo=1, shi=3)          # Kim i.i.d. supply loss
LOSS_DN = dict(lo=40, hi=60, slo=1, shi=3)      # stress.py outage loss law
MU_BASE = 35.0                                  # mean of Kim's demand mixture (per unit size)
I0_BASE = 30.0                                  # Kim's initial inventory (per unit size)
HI = np.array([0.01, 0.03, 0.08])               # idiosyncratic hub failure hazard by regime
HC = np.array([0.001, 0.004, 0.012])            # common-shock hazard by regime
REC = 0.10                                      # recovery probability per period (mean outage 10)
STRESS_FAIL, STRESS_REC = 0.02, 0.10
T_WARM, T_SCORE = 52, 260
T = T_WARM + T_SCORE
SIZE_LO, SIZE_HI = 0.5, 2.0                     # size factors s_i log-uniform on [0.5, 2]
# ---- optional environment variant (variant.json in the repository root); without the file this is the base environment.
# Keys: rec (recovery probability), cost (order cost), freight (multiplier on the lateral freight rate),
# hubsize (average stores per hub; k-means assigns the stores, so hubs differ in size), loss_sd (multiplier on the supply-loss sd range), topo (k > 0 draws another network),
# pen (lost-sales penalty), pod (1: fee waiver, an order to a closed hub is not charged, an order to an operating hub is paid in full; build the planner with POD=1).
HUBSIZE = 5
VARIANT = {}
_vf = os.path.join(HERE, '..', 'variant.json')
if os.path.exists(_vf):
    VARIANT = json.load(open(_vf))
    REC = float(VARIANT.get('rec', REC)); COST = float(VARIANT.get('cost', COST)); PEN = float(VARIANT.get('pen', PEN))
    CT_BASE = CT_BASE * float(VARIANT.get('freight', 1.0)); HUBSIZE = int(VARIANT.get('hubsize', HUBSIZE))
    _m = int(VARIANT.get('loss_sd', 1)); LOSS = dict(lo=0, hi=10, slo=1 * _m, shi=3 * _m)
TOPO = int(VARIANT.get('topo', 0))                # 0 = the base network; k > 0 = an independent draw of locations, sizes and hubs
NS = (2, 5, 10, 20, 50)
KFRACS = (0.0, 0.5)
TAIL = 3                                        # spell = run of periods with >= 1 hub down, + TAIL periods
MASTER = 20261129
LINE_ID = 4242                                  # identifies this env family in all SeedSequences
SPLIT_ID = {'train': 1, 'val': 2, 'test': 3, 'dev': 4, 'test2': 5, 'test3': 6, 'test4': 7}  # test2: round-2 fresh test split (2026-12-01), never used before round-2 finals

_reg = json.load(open(os.path.join(HERE, 'regimes.json')))
P_REG = np.array(_reg['P_week']); P_REG = P_REG / P_REG.sum(1, keepdims=True)
PI_REG = np.array(_reg['stationary']); PI_REG = PI_REG / PI_REG.sum()

# ----------------------------------------------------------------------------- episode counter
EPISODES = {k: 0 for k in SPLIT_ID}
EPISODES['other'] = 0


def count(split, B):
    EPISODES[split if split in EPISODES else 'other'] += int(B)


# ----------------------------------------------------------------------------- geometry
class Net:
    """Fixed seeded network for size N: locations, size factors, mean demand, hub assignment, costs."""

    def __init__(self, N):
        self.N = N
        rng = np.random.default_rng(np.random.SeedSequence([MASTER, LINE_ID, 0, N] + ([TOPO] if TOPO else [])))
        self.loc = rng.random((N, 2))
        if N == 2:
            self.size = np.ones(2)
        else:
            self.size = np.exp(rng.uniform(np.log(SIZE_LO), np.log(SIZE_HI), N))
        d = np.sqrt(((self.loc[:, None] - self.loc[None]) ** 2).sum(-1))
        self.dist = d
        if N == 2:
            self.CT = CT_BASE * (1 - np.eye(2))
            self.G = 2; self.hub_of = np.array([0, 1]); self.hub_loc = self.loc.copy()
        else:
            dbar = d[~np.eye(N, dtype=bool)].mean()
            self.CT = CT_BASE * (1 + d / dbar); np.fill_diagonal(self.CT, 0.0)
            self.G = max(1, int(np.ceil(N / HUBSIZE)))
            self.hub_loc, self.hub_of = _kmeans(self.loc, self.G, rng)
        self.mu = MU_BASE * self.size
        self.MUTOT = float(self.mu.sum())
        self.I0 = np.round(I0_BASE * self.size)
        self.Hmat = np.zeros((self.G, N)); self.Hmat[self.hub_of, np.arange(N)] = 1.0   # hub -> retailer

    def caps(self, kfrac):
        """Outage delivery cap K_i = floor(kfrac * mu_i) (integer, so integer actions keep integer stock)."""
        return np.floor(kfrac * self.mu + 1e-9)

    def info(self):
        return dict(N=self.N, G=self.G, size=self.size.round(6).tolist(), mu=self.mu.round(6).tolist(),
                    hub_of=self.hub_of.tolist(), I0=self.I0.tolist(), loc=self.loc.round(6).tolist(),
                    CT_mean_offdiag=float(self.CT[~np.eye(self.N, dtype=bool)].mean()))


def _kmeans(X, G, rng, iters=100):
    """Seeded Lloyd's algorithm; returns hub locations (centroids) and nearest-hub assignment.
    Every hub serves at least one retailer and every retailer is served by its nearest hub."""
    c = X[rng.choice(len(X), G, replace=False)].copy()
    for _ in range(iters):
        a = ((X[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        c2 = np.array([X[a == g].mean(0) if (a == g).any() else c[g] for g in range(G)])
        if np.allclose(c2, c): break
        c = c2
    a = ((X[:, None] - c[None]) ** 2).sum(-1).argmin(1)
    assert len(np.unique(a)) == G
    return c, a


_NETS = {}


def net(N):
    if N not in _NETS: _NETS[N] = Net(N)
    return _NETS[N]


# ----------------------------------------------------------------------------- exogenous sampler
def hub_matrix(G, r_new):
    """Transition of the hub-down vector for G hubs under regime r_new, as a function used by the DP (G small)."""
    nst = 2 ** G
    M = np.zeros((nst, nst))
    hi, hc = HI[r_new], HC[r_new]
    for u in range(nst):
        dn = [(u >> g) & 1 for g in range(G)]
        for v in range(nst):
            e = [(v >> g) & 1 for g in range(G)]
            p_ns = 1.0; p_cs = 1.0
            for g in range(G):
                if dn[g]:
                    pg = REC if e[g] == 0 else 1 - REC
                    p_ns *= pg; p_cs *= pg
                else:
                    p_ns *= hi if e[g] else 1 - hi
                    p_cs *= 1.0 if e[g] else 0.0
            M[u, v] = (1 - hc) * p_ns + hc * p_cs
    return M


def exo_matrix(G=2, loss='persistent'):
    """Joint transition of e = (r, hub vector), index e = r * 2^G + u (u bit g = hub g down)."""
    nst = 2 ** G
    Tm = np.zeros((3 * nst, 3 * nst))
    for r in range(3):
        for r2 in range(3):
            if loss == 'stress':
                Hm = np.ones((1, 1))
                p = np.array([[1 - STRESS_FAIL, STRESS_FAIL], [STRESS_REC, 1 - STRESS_REC]])
                Hm = p
                for _ in range(G - 1): Hm = np.kron(p, Hm)
            else:
                Hm = hub_matrix(G, r2)
            Tm[r * nst:(r + 1) * nst, r2 * nst:(r2 + 1) * nst] = P_REG[r, r2] * Hm
    return Tm


def _mixture_draw(rng, shape, size, law):
    m = rng.integers(law['lo'], law['hi'] + 1, size=shape)
    s = rng.integers(law['slo'], law['shi'] + 1, size=shape)
    return np.maximum(np.round(size * rng.normal(m, s)), 0.0)


class Exo:
    """Batch of exogenous paths. D, L, Ldn (B,T,N) float64 (integer valued); reg (B,T) int; down (B,T,G) bool."""

    def __init__(self, N, loss, D, L, reg, down, Ldn=None, split='other', Tw=T_WARM, Ts=T_SCORE):
        self.N, self.loss, self.D, self.L, self.reg, self.down, self.Ldn = N, loss, D, L, reg, down, Ldn
        self.B = D.shape[0]; self.T = D.shape[1]; self.split = split
        self.Tw, self.Ts = Tw, Ts
        assert Tw + Ts == self.T
        self.net = net(N)
        self.down_i = self.down[:, :, self.net.hub_of] if down is not None else None   # (B,T,N)


def _seedseq(N, split, seed, loss):
    lid = {'persistent': 0, 'iid': 1, 'stress': 2}[loss]
    return np.random.SeedSequence([MASTER, LINE_ID, SPLIT_ID[split], N, lid, int(seed)])


def gen(N, B, seed, split='train', loss='persistent', Tw=T_WARM, Ts=T_SCORE):
    """Exogenous paths for B episodes. Splits use disjoint SeedSequence entropy (SPLIT_ID). The paths do
    not depend on obs or kfrac, so all cells of one N share common random numbers."""
    nt = net(N)
    Tt = Tw + Ts
    rng = np.random.default_rng(_seedseq(N, split, seed, loss))
    D = _mixture_draw(rng, (B, Tt, N), nt.size, DEM)
    L = _mixture_draw(rng, (B, Tt, N), nt.size, LOSS)
    if loss == 'iid':
        return Exo(N, loss, D, L, None, None, None, split, Tw, Ts)
    G = nt.G
    reg = np.zeros((B, Tt), np.int64); down = np.zeros((B, Tt, G), bool)
    reg[:, 0] = np.searchsorted(np.cumsum(PI_REG), rng.random(B), side='right').clip(0, 2)
    cumP = np.cumsum(P_REG, 1); cumP[:, -1] = 1.0
    U = rng.random((B, Tt, 2 + G))
    Ldn = None
    if loss == 'stress':
        assert N == 2
        Ldn = _mixture_draw(rng, (B, Tt, N), nt.size, LOSS_DN)
    for t in range(1, Tt):
        r = (U[:, t, 0, None] > cumP[reg[:, t - 1]]).sum(1)
        reg[:, t] = r
        dprev = down[:, t - 1]
        if loss == 'stress':
            down[:, t] = np.where(dprev, U[:, t, 2:] >= STRESS_REC, U[:, t, 2:] < STRESS_FAIL)
        else:
            shock = U[:, t, 1] < HC[r]
            fail = U[:, t, 2:] < HI[r][:, None]
            stay = U[:, t, 2:] >= REC
            down[:, t] = np.where(dprev, stay, fail | shock[:, None])
    return Exo(N, loss, D, L, reg, down, Ldn, split, Tw, Ts)


# ----------------------------------------------------------------------------- state / env
class State:
    """Batched observation. Always: t (int), I (B,N), N, mu, CT, kfrac, obs.
    obs='full': down (B,G) bool, down_i (B,N) bool (own hub down), reg (B,) int, hub_of (N,).
    obs='hidden': last_r (B,N) delivered last period, last_q (B,N) own order last period (zeros at t=0)."""

    def vec(self):
        cols = [self.I / self.mu]
        if self.obs == 'full':
            B = self.I.shape[0]
            if self.down is not None:
                reg1h = np.zeros((B, 3)); reg1h[np.arange(B), self.reg] = 1.0
                cols += [self.down.astype(float), reg1h]
        else:
            cols += [self.last_r / self.mu, self.last_q / self.mu]
        return np.concatenate(cols, 1)


def kim_action(idx):
    """Kim's discrete action wrapper (N=2): idx (B,3) = (q1 idx, q2 idx, o idx) -> (q (B,2), X (B,2,2))."""
    QA = np.array((0, 10, 20, 30, 40, 50, 60), float)
    OA = np.array(((0, 0), (0, 1), (1, 0), (0, 15), (15, 0)), float)
    idx = np.asarray(idx, int)
    q = QA[idx[:, :2]]
    o = OA[idx[:, 2]]
    X = np.zeros((idx.shape[0], 2, 2)); X[:, 0, 1] = o[:, 0]; X[:, 1, 0] = o[:, 1]
    return q, X


def _ship(I, X, CT):
    """Proportional cut of requested shipments to on-hand. Returns (out (B,N), in (B,N), cost (B,))."""
    B, N = I.shape
    if X is None:
        z = np.zeros_like(I); return z, z, np.zeros(B)
    if isinstance(X, dict):
        src, dst = np.asarray(X['src']), np.asarray(X['dst'])
        x = np.maximum(np.asarray(X['x'], float), 0.0) * (src != dst)[None]
        S = np.zeros((len(src), N)); S[np.arange(len(src)), src] = 1.0
        Dm = np.zeros((len(src), N)); Dm[np.arange(len(src)), dst] = 1.0
        out = x @ S
        sc = np.minimum(1.0, I / np.maximum(out, 1e-12))
        x = x * sc[:, src]
        return x @ S, x @ Dm, x @ CT[src, dst]
    X = np.maximum(np.asarray(X, float), 0.0) * (1.0 - np.eye(N))
    sc = np.minimum(1.0, I / np.maximum(X.sum(2), 1e-12))
    X = X * sc[:, :, None]
    return X.sum(2), X.sum(1), (X * CT).sum((1, 2))


class VecEnv:
    def __init__(self, exo, kfrac=0.0, obs='full', I0=None):
        self.exo, self.kfrac, self.obs = exo, kfrac, obs
        self.nt = exo.net; self.N = exo.N; self.B = exo.B
        self.cap = self.nt.caps(kfrac)
        self.I = np.tile(self.nt.I0 if I0 is None else np.asarray(I0, float), (self.B, 1)).astype(float)
        self.last_r = np.zeros((self.B, self.N)); self.last_q = np.zeros((self.B, self.N))
        self.W = np.zeros(self.B); self.since = np.full(self.B, 10 ** 6)
        self.wmax = np.zeros(self.B)
        self.t = 0
        self._upd()

    def _upd(self):
        if self.exo.down is None: return
        dn = self.exo.down[:, self.t].any(1)
        self.since = np.where(dn, 0, self.since + 1)
        self.inspell = self.since <= TAIL

    def state(self):
        s = State(); t = self.t
        s.t = t; s.I = self.I; s.N = self.N; s.mu = self.nt.mu; s.CT = self.nt.CT; s.kfrac = self.kfrac
        s.obs = self.obs; s.hub_of = self.nt.hub_of
        if self.obs == 'full':
            if self.exo.down is not None:
                s.down = self.exo.down[:, t]; s.down_i = self.exo.down_i[:, t]; s.reg = self.exo.reg[:, t]
            else:
                s.down = None; s.down_i = np.zeros((self.B, self.N), bool); s.reg = None
        else:
            s.last_r = self.last_r; s.last_q = self.last_q
        return s

    def step(self, q, X=None):
        t = self.t; ex = self.exo
        I = self.I
        q = np.maximum(np.asarray(q, float), 0.0)
        out, inn, trans = _ship(I, X, self.nt.CT)
        r = np.maximum(q - ex.L[:, t], 0.0)
        if ex.loss == 'persistent':
            r = np.where(ex.down_i[:, t], np.minimum(r, self.cap), r)
        elif ex.loss == 'stress':
            r = np.where(ex.down_i[:, t], np.maximum(q - ex.Ldn[:, t], 0.0), r)
        A = I - out + inn + r
        D = ex.D[:, t]
        sold = np.minimum(D, A)
        unmet = D - sold
        rev = PRICE * sold.sum(1); oc = COST * (q * ~ex.down_i[:, t] if VARIANT.get('pod') else q).sum(1); hc = HOLD * I.sum(1); pc = PEN * unmet.sum(1)
        reward = rev - oc - hc - pc - trans
        usum = unmet.sum(1)
        if ex.down is not None:
            self.W = np.where(self.inspell, self.W + usum, 0.0)
            if t >= ex.Tw: self.wmax = np.maximum(self.wmax, self.W)
        self.I = A - sold
        self.last_r, self.last_q = r, q
        self.t = t + 1
        if self.t < ex.T: self._upd()
        return dict(reward=reward, rev=rev, order=oc, hold=hc, pen=pc, trans=trans, unmet=usum,
                    demand=D.sum(1), deliv=r, q=q, scored=t >= ex.Tw)


COMPS = ('rev', 'order', 'hold', 'pen', 'trans')


def rollout(policy_fn, exo, kfrac=0.0, obs='full', record=False, I0=None):
    """Run a batched policy on exogenous paths. policy_fn(State) -> q or (q, X).
    If policy_fn has .reset(B, N), it is called first (stateful policies, e.g. belief filters).
    Returns per-episode arrays (means per scored period): reward, rev, order, hold, pen, trans, demand;
    unmet (B, T_score) network unmet per scored period; wmax (B,) max spell loss (None-mode: zeros);
    with record=True also per-period reward (B, T_score)."""
    env = VecEnv(exo, kfrac, obs, I0)
    B = exo.B
    if hasattr(policy_fn, 'reset'): policy_fn.reset(B, exo.N)
    acc = {k: np.zeros(B) for k in ('reward',) + COMPS + ('demand',)}
    U = np.zeros((B, exo.Ts)); Rt = np.zeros((B, exo.Ts)) if record else None
    for t in range(exo.T):
        a = policy_fn(env.state())
        q, X = a if isinstance(a, tuple) else (a, None)
        r = env.step(q, X)
        if r['scored']:
            for k in acc: acc[k] += r[k]
            U[:, t - exo.Tw] = r['unmet']
            if record: Rt[:, t - exo.Tw] = r['reward']
    for k in acc: acc[k] /= exo.Ts
    acc['unmet'] = U; acc['wmax'] = env.wmax.copy()
    if record: acc['reward_t'] = Rt
    count(exo.split, B)
    return acc
