"""S-HDPO v2 policy: anchored residual policy on top of B5 (full obs) / B5-belief (hidden obs).

round-2 plan Sec. 4. The anchor is re-implemented in torch, operation for operation, from
baselines/policies.py (Heur._b5, Heur._belief_act, Heur._lp_rule); the greedy receiver loop of _lp_rule is
written in closed form per donor round (x_i = min(need_i, (avail_j - prefix_{<i})^+), prefix over earlier receivers with
the same donor), which is the same arithmetic on integer data. check_anchor.py verifies equality with the numpy baseline.

Residual (every learned quantity is 0 at initialisation, so the initial policy IS the anchor):
    S_up_i  = (S_up_i^B5 + a_i * theta_i^pool) * exp(g_i)       multiplicative order residual, additive pooled buffer
    S_dn_i  = S_dn_i^B5 * exp(g'_i)                              (matters only under hidden obs / kfrac > 0)
    T_i     = T_i^B5 + mu_i * hT_i                               receiver target of the transport step (additive)
    avail_j = up_j * min(I_j, (I_j - mu_j * hk_j)^+)             donor protection level (additive, 0 at start)
(g, g', a, hT, hk) = last layer (zero-initialised) of a shared per-retailer MLP of state features.
theta^pool = the M1 pooled buffer (m1.py) as a per-regime network total allocated by mu_i / mu_net, weighted by the
regime belief. Orders are rounded up as in the anchor (straight-through gradient of the ceiling).

Variants: 'full' (S-HDPO v2), 'R2' (no pooled buffer: a = 0 and theta^pool not an input), 'R3' (hidden only: no belief
input; anchor = B5-detect of baselines/policies.py (last-delivery detector, no HMM filter) and no belief features),
'R4' (no transshipment residual: hT = hk = 0). 'R1' is the round-1 structure (r1_model.py), built in train2.py.

Policies never read state.t: the filter / detector use an internal period counter reset by reset().
"""
import os, sys, json
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); MAIN = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(MAIN, 'env')); sys.path.insert(0, os.path.join(MAIN, 'baselines'))
import core as C
from policies import NetInfo, DET_EXPIRE, make_params
from filter import HMMFilter

DT = torch.float64


class FastHMMFilter(HMMFilter):
    """baselines/filter.HMMFilter with the same arithmetic organised faster (speed only, same numbers up to float
    rounding; check_fastfilter.py): the hub likelihood L(z) = prod_g (ld_g if bit g of z else lu_g) is built by
    doubling (index = old + 2^g bit_g, the bit order of HMMFilter.bits) instead of a (B, 2^G, G) product, and the
    per-hub 2x2 transition is an einsum instead of stack/reshape."""

    def _hub_apply(self, x, K):
        if K.ndim != 2: return super()._hub_apply(x, K)
        M = x.shape[0]
        for g in range(self.G):
            y = x.reshape(M, 2 ** (self.G - 1 - g), 2, 2 ** g)
            x = np.einsum('majb,jk->makb', y, K).reshape(M, -1)
        return x

    def update(self, prior, q, r):
        up, dn = self.lik(q, r)
        G = self.G; Bn = prior.shape[0]
        lu = np.ones((Bn, G)); ld = np.ones((Bn, G))
        for g in range(G):
            m = self.hub_of == g
            lu[:, g] = np.prod(up[:, m], 1); ld[:, g] = np.prod(dn[:, m], 1)
        s = np.maximum(np.maximum(lu, ld), 1e-300)
        lu, ld = lu / s, ld / s
        L = np.ones((Bn, 1))
        for g in range(G):
            L = np.concatenate([L * lu[:, g:g + 1], L * ld[:, g:g + 1]], 1)
        post = prior * L[:, None, :]
        tot = post.sum((1, 2), keepdims=True)
        bad = tot[:, 0, 0] <= 0
        if bad.any():
            post[bad] = prior[bad]; tot[bad] = 1.0
        return post / tot
BASE = os.path.join(MAIN, 'baselines', 'out')


def anchor_params(N, obs, kfrac):
    th = json.load(open(os.path.join(BASE, 'b5_theory.json')))[f'N{N}_k{kfrac}']
    p = {}
    if obs == 'hidden':
        tj = json.load(open(os.path.join(BASE, 'tune', f'B5_belief_N{N}_k{kfrac}.json')))
        p = make_params('B5', 'belief', tj['params'])
    return th, p


def load_m1(N, kfrac):
    f = os.path.join(HERE, 'out', 'm1_buffer.json')
    if not os.path.exists(f): return np.zeros(3)
    d = json.load(open(f)); k = f'N{N}_k{kfrac}'
    return np.asarray(d[k]['used'], float) if k in d else np.zeros(3)


def st_ceil(x):
    """iceil of policies.py (ceil(max(x,0) - 1e-9)) with a straight-through gradient."""
    y = torch.clamp(x, min=0.0)
    return y + (torch.ceil(y - 1e-9) - y).detach()


class Anchored(nn.Module):
    def __init__(self, N, obs, kfrac, variant='full', seed=0, hidden=32, m1=None):
        super().__init__()
        torch.manual_seed(seed)
        self.N, self.obs, self.kfrac, self.variant = N, obs, kfrac, variant
        ni = NetInfo(N, kfrac); self.ni = ni; nt = ni.nt
        th, p = anchor_params(N, obs, kfrac)
        self.info = 'full' if obs == 'full' else ('detect' if variant == 'R3' else 'belief')
        self.tau = float(p.get('tau', 0.5)); self.pr = float(p.get('pr', 0.0))
        f = lambda a: torch.as_tensor(np.asarray(a, float), dtype=DT)
        self.mu = f(ni.mu); self.mutot = float(ni.mu.sum()); self.nv = f(ni.nv); self.Y = f(th['Y'])
        self.qcap = f(ni.qcap_dn); self.Ttab = f(ni.Ttab); self.ER = f(ni.ER)
        self.order = torch.as_tensor(ni.order, dtype=torch.long)
        self.hub_of = torch.as_tensor(nt.hub_of); self.Hm = f(nt.Hmat)
        self.capdn = self.qcap if self.info == 'full' else torch.full((N,), float('inf'), dtype=DT)
        self.m1 = f(load_m1(N, kfrac) if m1 is None else m1)                  # (3,) network totals by regime
        self.use_m1 = variant not in ('R2',)
        self.use_trans = variant not in ('R4',)
        d_hub = np.sqrt(((nt.loc - nt.hub_loc[nt.hub_of]) ** 2).sum(1)) if N > 2 else np.zeros(N)
        other = nt.hub_of[:, None] != nt.hub_of[None, :]
        cno = np.where(other, nt.CT, np.inf).min(1); cno = np.where(np.isfinite(cno), cno, 0.0)
        hubshare = (nt.Hmat @ nt.mu)[nt.hub_of] / nt.MUTOT
        self.stat = f(np.stack([np.log(nt.size), d_hub / 0.5, cno / 4.0, hubshare], 1))
        nf = 4 + 10 + (1 if self.use_m1 else 0) + (2 if self.info == 'detect' else 0)
        self.nf = nf
        self.net = nn.Sequential(nn.Linear(nf, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 5)).to(DT)
        with torch.no_grad():
            self.net[-1].weight.zero_(); self.net[-1].bias.zero_()
        self.filt = (FastHMMFilter if N >= 50 else HMMFilter)(N, kfrac) if self.info == 'belief' else None
        self.glim = None
        self.zero_residual = False        # True: skip the network (exact anchor, used by the equality check)

    # ------------------------------------------------------------------ information (no state.t)
    def reset(self, B, N=None):
        self.k = 0; self.B = B
        if self.filt is not None: self.filt.reset(B)
        if self.info == 'detect':
            self.flag = np.zeros((B, self.ni.G), bool); self.age = np.zeros((B, self.ni.G), int)

    def _np(self, x):
        return x.detach().numpy() if torch.is_tensor(x) else np.asarray(x, float)

    def beliefs(self, s):
        """-> regime probs (B,3), P(own hub down) (B,N), believed-down flags d (B,N) bool, hub down probs (B,G),
        regime index used by the anchor (B,)."""
        ni = self.ni; first = self.k == 0; self.k += 1
        if self.info == 'full':
            reg = torch.as_tensor(np.asarray(s.reg)); hub = torch.as_tensor(np.asarray(s.down)).to(DT)
            preg = torch.nn.functional.one_hot(reg, 3).to(DT)
            d = torch.as_tensor(np.asarray(s.down_i)).bool()
            return preg, hub[:, self.hub_of], d, hub, reg
        if self.info == 'belief':
            if not first:
                post = self.filt.update(self.filt.prior, self._np(s.last_q), self._np(s.last_r))
                self.filt.prior = self.filt.predict(post)
            pdg = self.filt.p_down(); preg = self.filt.p_reg()
            dg = pdg > self.tau
            reg = torch.as_tensor(preg.argmax(1))
            pdg_t = torch.as_tensor(pdg, dtype=DT)
            return (torch.as_tensor(preg, dtype=DT), pdg_t[:, self.hub_of],
                    torch.as_tensor(dg[:, ni.hub_of]), pdg_t, reg)
        # detector (policies.Heur._beliefs, info='detect')
        B = s.I.shape[0]
        if not first:
            lq, lr = self._np(s.last_q), self._np(s.last_r)
            inf = lq > ni.K + ni.Lmax
            dn = inf & (lr <= ni.K + 1e-6); upo = inf & (lr > ni.K + 1e-6)
            Hd = np.zeros((B, ni.G), bool); Hu = np.zeros((B, ni.G), bool)
            for g in range(ni.G):
                m = ni.hub_of == g; Hd[:, g] = dn[:, m].any(1); Hu[:, g] = upo[:, m].any(1)
            age = np.where(Hd, 0, self.age + 1)
            flag = np.where(Hd, True, np.where(Hu, False, self.flag)) & (age < DET_EXPIRE)
            self.flag, self.age = flag, np.where(flag, age, 0)
        fl = torch.as_tensor(self.flag)
        hub = fl.to(DT)
        preg = torch.as_tensor(np.tile(C.PI_REG, (B, 1)), dtype=DT)
        return preg, hub[:, self.hub_of], fl[:, self.hub_of], hub, torch.zeros(B, dtype=torch.long)

    # ------------------------------------------------------------------ transport (Heur._lp_rule)
    def lp_rule(self, I, d, up, q0, hT, hk):
        B, N = I.shape; ar = torch.arange(N)
        if N == 1:
            z = torch.zeros(B, 1, 1, dtype=DT); return z, torch.zeros(B, 1, dtype=torch.long), torch.zeros(B, 1, dtype=torch.bool), torch.zeros(B, 1, dtype=DT)
        U = up[:, self.order]                                              # (B, N, N-1)
        R = torch.cumsum(U.long(), 2) * U.long()
        first = torch.argmax((R == 1).to(torch.int8), 2); has1 = (R == 1).any(2)
        donor1 = self.order[ar[None], first]                               # (B, N)
        T = self.Ttab[donor1, ar[None]]
        if hT is not None: T = T + self.mu * hT
        qi = torch.minimum(q0.detach(), self.qcap).long()
        rhat = torch.gather(self.ER.expand(B, -1, -1), 2, qi[..., None])[..., 0]
        need = d.to(DT) * has1.to(DT) * torch.relu(T - I - rhat)
        avail = up.to(DT) * (torch.minimum(I, torch.relu(I - self.mu * hk)) if hk is not None else I)
        X = torch.zeros(B, N, N, dtype=DT)
        for m in range(1, min(4, N - 1) + 1):
            idx = torch.argmax((R == m).to(torch.int8), 2); ok = (R == m).any(2)
            dj = self.order[ar[None], idx]                                 # (B, N) m-th nearest up donor of i
            act = (ok & (need > 0)).to(DT)
            if not bool(act.any()): continue
            OH = torch.nn.functional.one_hot(dj, N).to(DT)                 # (B, i, j)
            an = act * need
            Cm = torch.cumsum(an[:, :, None] * OH, 1)
            pre = (Cm * OH).sum(2) - an                                    # earlier receivers with the same donor
            av = torch.gather(avail, 1, dj)
            x = act * torch.minimum(need, torch.relu(av - pre))
            Xm = x[:, :, None] * OH                                        # (B, i, j)
            avail = avail - Xm.sum(1); need = need - x
            X = X + Xm.transpose(1, 2)                                     # X[b, donor, recv]
        return X, donor1, has1, T

    # ------------------------------------------------------------------ policy
    def forward(self, s):
        I = torch.as_tensor(s.I, dtype=DT); B, N = I.shape
        if self.glim is not None and I.requires_grad:
            lim = self.glim
            def h(gr):
                n = gr.norm(dim=1, keepdim=True)
                return gr * torch.clamp(lim / torch.clamp(n, min=1e-300), max=1.0)
            I.register_hook(h)
        preg, pdi, d, hub, reg = self.beliefs(s)
        up = ~d
        Yr = self.Y[reg]                                                   # (B,)
        sh = self.mu / self.mutot
        if self.zero_residual:
            z = None
        else:
            hubI = I @ self.Hm.T; hubmu = self.Hm @ self.mu
            own_cov = (hubI / hubmu)[:, self.hub_of]
            oth_cov = (I.sum(1, keepdim=True) - hubI[:, self.hub_of]) / torch.clamp(self.mutot - hubmu[self.hub_of], min=1.0)
            base = [(I / self.mu)[..., None], pdi[..., None], d.to(DT)[..., None], preg[:, None, :].expand(B, N, 3),
                    hub.mean(1, keepdim=True)[:, :, None].expand(B, N, 1), own_cov[..., None], oth_cov[..., None],
                    (Yr[:, None] * sh / self.mu / 10).expand(B, N)[..., None]]
            if self.use_m1:
                base.append(((preg @ self.m1)[:, None] * sh / self.mu / 10)[..., None])
            if self.info == 'detect':
                base += [(torch.as_tensor(self._np(s.last_r), dtype=DT) / self.mu)[..., None],
                         (torch.as_tensor(self._np(s.last_q), dtype=DT) / self.mu)[..., None]]
            x = torch.cat([self.stat[None].expand(B, N, -1)] + base, 2)
            z = self.net(x)                                                # (B, N, 5)
        hT = z[..., 3] if (z is not None and self.use_trans) else None
        hk = z[..., 4] if (z is not None and self.use_trans) else None
        if self.info == 'belief':
            q0 = torch.where(d, torch.minimum(st_ceil(self.nv - I), self.qcap), st_ceil(self.nv - I))
        else:
            q0 = torch.minimum(st_ceil(self.nv - I), torch.where(d, self.capdn, torch.full_like(I, float('inf'))))
        X, donor1, has1, T = self.lp_rule(I, d, up, q0, hT, hk)
        extra = torch.zeros(B, N, dtype=DT).scatter_add(1, donor1, d.to(DT) * has1.to(DT) * T)
        S_up = self.nv + extra + Yr[:, None] * sh
        S_dn = T
        if z is not None:
            if self.use_m1:
                S_up = S_up + z[..., 2] * (preg @ self.m1)[:, None] * sh
            S_up = S_up * torch.exp(z[..., 0]); S_dn = S_dn * torch.exp(z[..., 1])
        pos = I - X.sum(2) + X.sum(1)
        if self.info == 'belief':
            pu = 1.0 - pdi
            Qu = torch.relu(S_up - pos); Qd = torch.minimum(torch.relu(S_dn - pos), self.qcap)
            q = st_ceil(pu * Qu + (1.0 - pu) * Qd + self.pr * self.mu * d.to(DT))
        else:
            S = torch.where(d, S_dn, S_up)
            cap = torch.where(d, self.capdn, torch.full_like(I, float('inf')))
            q = torch.minimum(st_ceil(S - pos), cap)
        return q, X


class NumpyPolicy:
    def __init__(self, model):
        self.m = model

    def reset(self, B, N):
        self.m.reset(B, N)

    def __call__(self, s):
        with torch.no_grad():
            a = self.m(s)
        if isinstance(a, tuple):
            q, X = a
            if isinstance(X, dict):
                return q.numpy(), {'src': X['src'], 'dst': X['dst'], 'x': X['x'].numpy()}
            return q.numpy(), X.numpy()
        return a.numpy()
