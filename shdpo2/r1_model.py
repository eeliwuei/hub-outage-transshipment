"""ROUND-2 COPY of shdpo/model.py (R1 ablation). Only change: the filter start uses an internal counter
instead of state.t (round-2 rule: policies never read state.t); behaviour is identical."""
"""S-HDPO policy (DESIGN_MAIN.md Sec. 3) for KimNet(N, obs, kfrac).

Components
1. Belief layer.  obs='full': identity (one-hot regime, hub down vector).  obs='hidden': exact HMM filter over
   (regime, hub down vector), 3 * 2^G states, from last period's (order, delivery) pairs, for G <= 4; for G > 4
   (N = 50, G = 10) a factored assumed-density filter: regime belief b(r) times independent per-hub
   P(down | r), projected back to product form after each step (the common-shock coupling of hubs in the
   posterior is dropped).  The belief is a detached feature (no gradient through the filter).
2. Order head.  A-target S_i = n_i + f_i(x_i) * theta_i(b), n_i newsvendor level (quantile 42/43 of D_i + L_i),
   theta_i(b) = sum_r b_r theta_{i,r} the Lundberg buffer (theory.py), f_i = 3 sigmoid(z_i + logit(1/3)) in
   (0, 3), initial value 1 (z_i = 0).  Order q_i = g_i Q_i + (1 - g_i) min(Q_i, K_i + Lbar_i) 1{K_i > 0},
   Q_i = (S_i - y_i)^+, y_i post-shipment on-hand, g_i = sigmoid(logit(P(own hub up)) + z^g_i) (gate,
   correction initialised at 0).  obs='hidden' adds a probe order pi * mu_i while P(own hub down) > 0.5
   (pi chosen on the train split before training, from {0, 0.15, 0.3}).
3. Transshipment head.  keep_i = mu_i exp(z^k_i), target_i = mu_i exp(z^T_i) (initial keep 0.5 mu_i, initial
   target n_i - Lbar_i).  Excess e_i = P(up_i) (I_i - keep_i)^+, deficit d_i = P(down_i) (target_i - I_i)^+.
   Excess is moved to deficits by two passes of proportional allocation on the edge set with weights
   w_ij = exp(beta_k log(kappa_ij + 1e-3) - beta_c CT_ij / 4 + v_j), receivers capped at their deficit.
   kappa = T7 spill kernel at zero lead (theory.py): 0 within a hub, kappa^F across hubs.  beta_k = 1,
   beta_c = 1 and v_j = 0 at the start; v_j (learned unit value at j) is an output of the shared network.
4. Shared per-retailer network: one MLP (F -> 32 -> 32 -> 5) applied to every retailer, input features =
   static (log size, distance to own hub, cost to the nearest other-hub retailer, hub share of demand) +
   dynamic (I/mu, P(own hub down), regime belief, network down share, own-hub cover, other-hub cover,
   theta(b)/mu).  Last layer initialised at zero, so the initial policy is the theory policy.

Ablations (flags): A1 'nolund' (S_i = mu_i softplus(MLP), initialised at n_i, no theta);  A2 'nokern' (beta_k = 0,
edges chosen by cost only);  A3 'nobelief' (hidden only: features from the last two (r, q) observations, P(down)
from a learned logistic head on them, regime belief = stationary);  A4 'notrans' (edge MLP outputs X directly);
A5 'nocvar' (no CVaR term; identical to the full method when the cell is unconstrained).
"""
import os, sys
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'env'))
import core as C
import importlib.util as _iu
_sp = _iu.spec_from_file_location("shdpo_theory", os.path.join(HERE, "theory.py")); TH = _iu.module_from_spec(_sp); _sp.loader.exec_module(TH)   # round-1 S-HDPO theory (baselines/theory.py has the same module name)

DT = torch.float64


def logit(p):
    return np.log(p / (1 - p))


class Filter:
    """Exact (G <= 4) or factored (G > 4) HMM filter over (regime, hubs). Works on torch tensors, no grad."""

    def __init__(self, N, kfrac, exact_max_G=4):
        nt = C.net(N); self.N = N; self.G = nt.G; self.nt = nt
        self.exact = self.G <= exact_max_G
        self.K = torch.as_tensor(nt.caps(kfrac), dtype=DT)
        Lmax = 120
        pl = np.stack([TH.pmf_mix(nt.size[i], C.LOSS, Lmax) for i in range(N)])
        self.logpmf = torch.as_tensor(np.log(np.maximum(pl, 1e-12)), dtype=DT)
        sf = np.concatenate([np.ones((N, 1)), 1 - np.cumsum(pl, 1)], 1)          # sf[:, k] = P(L >= k)
        self.logsf = torch.as_tensor(np.log(np.maximum(sf, 1e-12)), dtype=DT)
        cdf = np.cumsum(pl, 1)                                                   # cdf[:, k] = P(L <= k)
        self.logcdf = torch.as_tensor(np.log(np.maximum(cdf, 1e-12)), dtype=DT)
        self.Lmax = Lmax
        self.grad = False
        self.Hm = torch.as_tensor(nt.Hmat, dtype=DT)                              # (G, N)
        self.P = torch.as_tensor(C.P_REG, dtype=DT); self.pi = torch.as_tensor(C.PI_REG, dtype=DT)
        self.hz = torch.as_tensor(1 - (1 - C.HI) * (1 - C.HC), dtype=DT)          # marginal fail prob by new regime
        if self.exact:
            self.Tm = torch.as_tensor(C.exo_matrix(self.G), dtype=DT)
            nst = 2 ** self.G
            self.bits = torch.as_tensor([[(u >> g) & 1 for g in range(self.G)] for u in range(nst)], dtype=DT)

    def reset(self, B):
        if self.exact:
            nst = 2 ** self.G
            b = torch.zeros(B, 3, nst, dtype=DT); b[:, :, 0] = self.pi
            self.b = b.reshape(B, -1)
        else:
            self.bR = self.pi.repeat(B, 1); self.pd = torch.zeros(B, 3, self.G, dtype=DT)

    def loglik(self, q, r):
        """log P(r | q, up), log P(r | q, down) per retailer, (B, N)."""
        N = self.N; idx = torch.arange(N)
        pos = r > 1e-9
        kq = torch.clamp(torch.round(q - r), 0, self.Lmax).long()
        lp = torch.gather(self.logpmf.expand(q.shape[0], -1, -1), 2, kq[..., None])[..., 0]
        kc = torch.clamp(torch.ceil(q - 1e-9), 0, self.Lmax + 1).long()
        ls = torch.gather(self.logsf.expand(q.shape[0], -1, -1), 2, kc[..., None])[..., 0]
        if self.grad and q.requires_grad:
            # straight-through: exact value, gradient of the linear interpolation of log P(L >= x) between integers
            k0 = torch.clamp(torch.floor(q.detach()), 0, self.Lmax).long(); fr = q - k0.to(DT)
            a0 = torch.gather(self.logsf.expand(q.shape[0], -1, -1), 2, k0[..., None])[..., 0]
            a1 = torch.gather(self.logsf.expand(q.shape[0], -1, -1), 2, (k0 + 1)[..., None])[..., 0]
            sm = a0 + fr * (a1 - a0)
            ls = ls.detach() + (sm - sm.detach())
        ls = torch.where(q > 1e-9, ls, torch.zeros_like(ls))
        lup = torch.where(pos, lp, ls)
        oor = (q - r - torch.round(q - r)).abs() > 1e-6
        lup = torch.where(pos & oor, torch.full_like(lup, np.log(1e-12)), lup)
        K = self.K.expand_as(q)
        if float(self.K.max()) <= 0:
            ldn = torch.where(pos, torch.full_like(lup, np.log(1e-12)), torch.zeros_like(lup))
        else:
            atK = (r - K).abs() < 1e-9
            kk = torch.clamp(torch.floor(q - K + 1e-9), -1, self.Lmax).long()
            lc = torch.gather(self.logcdf.expand(q.shape[0], -1, -1), 2, kk.clamp(min=0)[..., None])[..., 0]
            lc = torch.where(kk < 0, torch.full_like(lc, np.log(1e-12)), lc)
            ldn = torch.where(r < K - 1e-9, lup, torch.where(atK, lc, torch.full_like(lup, np.log(1e-12))))
        return lup, ldn

    def step(self, q, r):
        lup, ldn = self.loglik(q, r)
        dG = (ldn - lup) @ self.Hm.T                                              # (B, G) log LR down/up
        if self.exact:
            ll = dG @ self.bits.T                                                 # (B, nst)
            B = q.shape[0]
            ll = ll.repeat(1, 3)                                                  # state e = r*nst + u
            lb = torch.log(torch.clamp(self.b, min=1e-300)) + ll
            lb = lb - lb.max(1, keepdim=True).values
            post = torch.exp(lb); post = post / post.sum(1, keepdim=True)
            self.b = post @ self.Tm
        else:
            e = torch.exp(torch.clamp(dG, -60, 60))[:, None, :]                   # (B,1,G)
            m = (1 - self.pd) + self.pd * e
            pd_post = self.pd * e / m
            lw = torch.log(self.bR) + torch.log(m).sum(2)
            lw = lw - lw.max(1, keepdim=True).values
            bR = torch.exp(lw); bR = bR / bR.sum(1, keepdim=True)
            # predict
            J = bR[:, :, None] * self.P[None]                                     # (B, r, r')
            bRn = J.sum(1)
            w = J / torch.clamp(bRn[:, None, :], min=1e-300)                      # P(r | r')
            pdm = torch.einsum('brs,brg->bsg', w, pd_post)
            self.pd = pdm * (1 - C.REC) + (1 - pdm) * self.hz[None, :, None]
            self.bR = bRn

    def marg(self):
        """regime belief (B,3), hub down prob (B,G)."""
        if self.exact:
            B = self.b.shape[0]; b = self.b.reshape(B, 3, -1)
            reg = b.sum(2); hub = b.sum(1) @ self.bits
            return reg, hub
        return self.bR, (self.bR[:, :, None] * self.pd).sum(1)


class SHDPO(nn.Module):
    def __init__(self, N, obs, kfrac, abl=None, hidden=32, probe=0.0, knn=10, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.N, self.obs, self.kfrac = N, obs, kfrac
        self.abl = abl or ''
        nt = C.net(N); self.nt = nt
        th = TH.retailer_theory(N, kfrac)
        f = lambda a: torch.as_tensor(np.asarray(a, float), dtype=DT)
        self.mu = f(nt.mu); self.n = f(th['n']); self.Lbar = f(th['Lbar']); self.K = f(th['K'])
        self.theta = f(th['theta'])                                               # (N, 3)
        self.hub_of = torch.as_tensor(nt.hub_of); self.Hm = f(nt.Hmat)
        self.CT = f(nt.CT); self.probe = probe
        kap = th['kappa']; self.kappa_scalar = th['info']['kappa_F']
        # edge set
        if N <= 20:
            src, dst = np.where(~np.eye(N, dtype=bool))
        else:
            src, dst = [], []
            for i in range(N):
                if self.abl == 'nokern':
                    cand = [j for j in np.argsort(nt.CT[i]) if j != i]
                else:
                    cand = [j for j in np.argsort(nt.CT[i]) if j != i and kap[i, j] > 0]
                for j in cand[:knn]: src.append(i); dst.append(j)
            src, dst = np.array(src), np.array(dst)
        self.src, self.dst = src, dst
        self.tsrc = torch.as_tensor(src); self.tdst = torch.as_tensor(dst)
        self.E = len(src)
        self.logkap = f(np.log(kap[src, dst] + 1e-3)); self.ct_e = f(nt.CT[src, dst])
        # static features
        d_hub = np.sqrt(((nt.loc - nt.hub_loc[nt.hub_of]) ** 2).sum(1)) if N > 2 else np.zeros(N)
        other = nt.hub_of[:, None] != nt.hub_of[None, :]
        cno = np.where(other, nt.CT, np.inf).min(1); cno = np.where(np.isfinite(cno), cno, 0.0)
        hubshare = (nt.Hmat @ nt.mu)[nt.hub_of] / nt.MUTOT
        self.stat = f(np.stack([np.log(nt.size), d_hub / 0.5, cno / 4.0, hubshare], 1))   # (N, 4)
        self.pi = f(C.PI_REG)
        nf = 4 + 9
        if self.abl == 'nobelief': nf = 4 + 5 + 4 + 2
        self.net = nn.Sequential(nn.Linear(nf, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 5)).to(DT)
        with torch.no_grad():
            self.net[-1].weight.zero_()
            b0 = torch.zeros(5, dtype=DT); b0[2] = np.log(0.5)
            self.net[-1].bias.copy_(b0)
        # per-retailer initial target (target_i = (n_i - Lbar_i) at start) handled as offset
        self.zT0 = torch.log(torch.clamp(self.n - self.Lbar, min=1.0) / self.mu)
        if self.abl == 'nolund':
            # S = mu softplus(z + c_i), initial S = n_i
            y = (self.n / self.mu).numpy(); self.cS = f(np.log(np.expm1(y)))
        self.beta_k = nn.Parameter(torch.tensor(0.0 if self.abl == 'nokern' else 1.0, dtype=DT))
        self.beta_c = nn.Parameter(torch.tensor(1.0, dtype=DT))
        if self.abl == 'notrans':
            self.enet = nn.Sequential(nn.Linear(2 * nf + 1, hidden), nn.Tanh(), nn.Linear(hidden, 1)).to(DT)
            with torch.no_grad():
                self.enet[-1].weight.zero_(); self.enet[-1].bias.fill_(-4.0)
        if self.abl == 'nobelief':
            self.pnet = nn.Linear(4, 1).to(DT)            # logistic P(down) from stacked (r, q) / mu
            with torch.no_grad():
                self.pnet.weight.copy_(torch.tensor([[-4.0, 4.0, -2.0, 2.0]], dtype=DT)); self.pnet.bias.fill_(-1.0)
        self.filt = Filter(N, kfrac) if obs == 'hidden' and self.abl != 'nobelief' else None
        self.glim = None
        self.beliefgrad = False     # set by train.py: differentiate through the filter (straight-through likelihood)
        self.gate_learn = True

    # ------------------------------------------------------------------ belief
    def reset(self, B, N=None):
        self.B = B; self.t_last = -1; self.k = 0   # internal period counter (round 2: policies never read state.t)
        if self.filt is not None: self.filt.reset(B)
        self.prev = torch.zeros(B, self.N, 2, dtype=DT)

    def belief(self, s):
        first = self.k == 0; self.k += 1
        B = s.I.shape[0]
        if self.obs == 'full':
            reg = torch.nn.functional.one_hot(torch.as_tensor(s.reg), 3).to(DT)
            hub = torch.as_tensor(s.down).to(DT)
            return reg, hub, hub[:, self.hub_of], None
        lr = torch.as_tensor(s.last_r, dtype=DT).detach(); lq = torch.as_tensor(s.last_q, dtype=DT).detach()
        if self.abl == 'nobelief':
            x = torch.stack([lr / self.mu, lq / self.mu, self.prev[..., 0], self.prev[..., 1]], 2)
            p = torch.sigmoid(self.pnet(x))[..., 0]
            if first: p = p * 0
            self.prev = torch.stack([lr / self.mu, lq / self.mu], 2)
            reg = self.pi.repeat(B, 1)
            hub = (p @ self.Hm.T) / self.Hm.sum(1)
            return reg, hub, p, x
        if not first:
            if self.beliefgrad:
                self.filt.step(torch.as_tensor(s.last_q, dtype=DT), torch.as_tensor(s.last_r, dtype=DT))
            else:
                self.filt.step(lq, lr)
        reg, hub = self.filt.marg()
        return reg, hub, hub[:, self.hub_of], None

    # ------------------------------------------------------------------ act
    def forward(self, s):
        I = torch.as_tensor(s.I, dtype=DT)
        B, N = I.shape
        if self.glim is not None and I.requires_grad:
            # adjoint clipping (TIDE): per path, the norm of d loss / d I_t is capped at
            # glim = 2 x the economic bound 52 sqrt(N) / (B Ts mu_net) (a unit of stock is worth at most p + pen)
            lim = self.glim
            def h(gr):
                n = gr.norm(dim=1, keepdim=True)
                return gr * torch.clamp(lim / torch.clamp(n, min=1e-300), max=1.0)
            I.register_hook(h)
        reg, hub, p, xo = self.belief(s)
        p = p.clamp(0.0, 1.0)
        th = reg @ self.theta.T                                                   # (B, N)
        hubI = (I @ self.Hm.T); hubmu = self.Hm @ self.mu
        own_cov = (hubI / hubmu)[:, self.hub_of]
        tot_cov = I.sum(1, keepdim=True) / self.mu.sum()
        oth_cov = (I.sum(1, keepdim=True) - hubI[:, self.hub_of]) / torch.clamp(self.mu.sum() - hubmu[self.hub_of], min=1.0)
        if self.abl == 'nobelief':
            dyn = torch.cat([(I / self.mu)[..., None], p[..., None], hub.mean(1, keepdim=True)[:, :, None].expand(B, N, 1),
                             own_cov[..., None], oth_cov[..., None], xo,
                             (th / self.mu / 10)[..., None], tot_cov[:, :, None].expand(B, N, 1)], 2)
        else:
            dyn = torch.cat([(I / self.mu)[..., None], p[..., None], reg[:, None, :].expand(B, N, 3),
                             hub.mean(1, keepdim=True)[:, :, None].expand(B, N, 1), own_cov[..., None],
                             oth_cov[..., None], (th / self.mu / 10)[..., None]], 2)
        x = torch.cat([self.stat[None].expand(B, N, -1), dyn], 2)
        z = self.net(x)                                                           # (B, N, 5)
        # ---------------- transshipment
        if self.abl == 'notrans':
            fe = torch.cat([x[:, self.tsrc], x[:, self.tdst], (self.ct_e / 4)[None, :, None].expand(B, -1, 1)], 2)
            xe = self.mu[self.tsrc][None] * torch.nn.functional.softplus(self.enet(fe)[..., 0])
            sc = torch.clamp(I / torch.clamp(torch.zeros_like(I).index_add(1, self.tsrc, xe), min=1e-3), max=1.0)
            xe = xe * sc[:, self.tsrc]
        else:
            keep = self.mu * torch.exp(z[..., 2])
            tgt = self.mu * torch.exp(z[..., 3] + self.zT0)
            e = (1 - p) * torch.relu(I - keep)
            d = p * torch.relu(tgt - I)
            lw = self.beta_k * self.logkap[None] - self.beta_c * self.ct_e[None] / 4.0 + z[:, self.tdst, 4]
            w = torch.exp(lw - lw.max(1, keepdim=True).values.detach())
            xe = torch.zeros(B, self.E, dtype=DT)
            for _ in range(2):
                a = w * d[:, self.tdst]
                rs = torch.zeros_like(I).index_add(1, self.tsrc, a)
                # smoothed ratios (delta = 0.5 unit): plain ratios of near-zero quantities gave adjoints of 1e16
                x0 = e[:, self.tsrc] * a / (rs[:, self.tsrc] + 0.5 * w.max(1, keepdim=True).values)
                inf = torch.zeros_like(I).index_add(1, self.tdst, x0)
                sj = (d + 0.5) / (torch.maximum(inf, d) + 0.5)
                x1 = x0 * sj[:, self.tdst]
                xe = xe + x1
                e = torch.relu(e - torch.zeros_like(I).index_add(1, self.tsrc, x1))
                d = torch.relu(d - torch.zeros_like(I).index_add(1, self.tdst, x1))
        out = torch.zeros_like(I).index_add(1, self.tsrc, xe); inn = torch.zeros_like(I).index_add(1, self.tdst, xe)
        y = I - out + inn
        # ---------------- orders
        if self.abl == 'nolund':
            S = self.mu * torch.nn.functional.softplus(z[..., 0] + self.cS)
        else:
            f = 3 * torch.sigmoid(z[..., 0] + float(logit(1 / 3)))
            S = self.n + f * th
        Q = torch.relu(S - y)
        pu = (1 - p).clamp(1e-4, 1 - 1e-4)
        g = torch.sigmoid(torch.log(pu / (1 - pu)) + (z[..., 1] if self.gate_learn else 0.0))
        capped = torch.minimum(Q, (self.K + self.Lbar).expand_as(Q)) * (self.K > 0).to(DT)
        q = g * Q + (1 - g) * capped
        if self.obs == 'hidden' and self.probe > 0:
            q = q + self.probe * self.mu * torch.sigmoid((p - 0.5) * 20.0)
        return q, {'src': self.src, 'dst': self.dst, 'x': xe}


class NumpyPolicy:
    """Wraps the torch policy for core.rollout / evaluate (no grad)."""

    def __init__(self, model):
        self.m = model

    def reset(self, B, N):
        self.m.reset(B, N)

    def __call__(self, s):
        with torch.no_grad():
            q, X = self.m(s)
        return q.numpy(), {'src': X['src'], 'dst': X['dst'], 'x': X['x'].numpy()}
