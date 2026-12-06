"""Float64 differentiable twin of core.VecEnv (identical dynamics and operation order).

All dynamics are piecewise linear in (q, X) (max, min, proportional cut), so per-episode rewards are
differentiable almost everywhere in the policy parameters on a fixed exogenous path (pathwise / CRN gradients).
verify_twin.py checks equality with the numpy env to 1e-9.

    from env_torch import rollout_torch
    out = rollout_torch(policy_fn, exo, kfrac, obs)   # policy_fn(TState) -> q or (q, X) torch tensors
    loss = -out['reward'].mean(); loss.backward()
"""
import numpy as np, torch
import core as C


def _floor(x, lo=1e-12):
    return torch.where(x > lo, x, torch.full_like(x, lo))


class TState:
    def vec(self):
        cols = [self.I / self.mu]
        if self.obs == 'full':
            if self.down is not None:
                cols += [self.down.to(self.I.dtype), torch.nn.functional.one_hot(self.reg, 3).to(self.I.dtype)]
        else:
            cols += [self.last_r / self.mu, self.last_q / self.mu]
        return torch.cat(cols, 1)


class TorchEnv:
    def __init__(self, exo, kfrac=0.0, obs='full', device='cpu', dtype=torch.float64, I0=None):
        self.exo = exo; self.kfrac = kfrac; self.obs = obs; self.dev = device; self.dt = dtype
        f = lambda a: torch.as_tensor(np.asarray(a, float), dtype=dtype, device=device)
        nt = exo.net; self.nt = nt; self.N = exo.N; self.B = exo.B
        self.D = f(exo.D); self.L = f(exo.L)
        self.Ldn = f(exo.Ldn) if exo.Ldn is not None else None
        if exo.down is not None:
            self.down = torch.as_tensor(exo.down, device=device)
            self.down_i = torch.as_tensor(exo.down_i, device=device)
            self.reg = torch.as_tensor(exo.reg, device=device)
            since = np.full(exo.B, 10 ** 6); insp = np.zeros((exo.B, exo.T), bool)
            for t in range(exo.T):
                since = np.where(exo.down[:, t].any(1), 0, since + 1); insp[:, t] = since <= C.TAIL
            self.insp = torch.as_tensor(insp, device=device)
        else:
            self.down = None
        self.mu = f(nt.mu); self.CT = f(nt.CT); self.cap = f(nt.caps(kfrac))
        self.offd = f(1.0 - np.eye(self.N))
        self.I = f(nt.I0 if I0 is None else I0).repeat(self.B, 1)
        self.last_r = torch.zeros(self.B, self.N, dtype=dtype, device=device); self.last_q = self.last_r.clone()
        self.W = torch.zeros(self.B, dtype=dtype, device=device); self.wmax = self.W.clone()
        self.t = 0

    def state(self):
        s = TState(); t = self.t
        s.t = t; s.I = self.I; s.N = self.N; s.mu = self.mu; s.CT = self.CT; s.kfrac = self.kfrac; s.obs = self.obs
        s.hub_of = self.nt.hub_of
        if self.obs == 'full':
            if self.down is not None:
                s.down = self.down[:, t]; s.down_i = self.down_i[:, t]; s.reg = self.reg[:, t]
            else:
                s.down = None; s.down_i = torch.zeros(self.B, self.N, dtype=torch.bool); s.reg = None
        else:
            s.last_r = self.last_r; s.last_q = self.last_q
        return s

    def _ship(self, I, X):
        if X is None:
            z = torch.zeros_like(I); return z, z, torch.zeros(self.B, dtype=self.dt, device=self.dev)
        if isinstance(X, dict):
            src = torch.as_tensor(np.asarray(X['src']), device=self.dev); dst = torch.as_tensor(np.asarray(X['dst']), device=self.dev)
            E = len(src)
            x = X['x'].clamp(min=0.0) * (src != dst).to(self.dt)[None]
            S = torch.zeros(E, self.N, dtype=self.dt, device=self.dev); S[torch.arange(E), src] = 1.0
            Dm = torch.zeros(E, self.N, dtype=self.dt, device=self.dev); Dm[torch.arange(E), dst] = 1.0
            out = x @ S
            sc = torch.clamp(I / _floor(out), max=1.0)
            x = x * sc[:, src]
            return x @ S, x @ Dm, x @ self.CT[src, dst]
        X = X.clamp(min=0.0) * self.offd
        sc = torch.clamp(I / _floor(X.sum(2)), max=1.0)
        X = X * sc[:, :, None]
        return X.sum(2), X.sum(1), (X * self.CT).sum((1, 2))

    def step(self, q, X=None):
        t = self.t; ex = self.exo; I = self.I
        q = q.clamp(min=0.0)
        out, inn, trans = self._ship(I, X)
        r = (q - self.L[:, t]).clamp(min=0.0)
        if ex.loss == 'persistent':
            r = torch.where(self.down_i[:, t], torch.minimum(r, self.cap.expand_as(r)), r)
        elif ex.loss == 'stress':
            r = torch.where(self.down_i[:, t], (q - self.Ldn[:, t]).clamp(min=0.0), r)
        A = I - out + inn + r
        D = self.D[:, t]
        sold = torch.minimum(D, A)
        unmet = D - sold
        rev = C.PRICE * sold.sum(1); oc = C.COST * q.sum(1); hc = C.HOLD * I.sum(1); pc = C.PEN * unmet.sum(1)
        reward = rev - oc - hc - pc - trans
        usum = unmet.sum(1)
        if self.down is not None:
            self.W = torch.where(self.insp[:, t], self.W + usum, torch.zeros_like(usum))
            if t >= ex.Tw: self.wmax = torch.maximum(self.wmax, self.W)
        self.I = A - sold
        self.last_r, self.last_q = r, q
        self.t = t + 1
        return dict(reward=reward, rev=rev, order=oc, hold=hc, pen=pc, trans=trans, unmet=usum,
                    demand=D.sum(1), deliv=r, q=q, scored=t >= ex.Tw)


def rollout_torch(policy_fn, exo, kfrac=0.0, obs='full', device='cpu', dtype=torch.float64, I0=None):
    """Differentiable per-episode means per scored period: reward, rev, order, hold, pen, trans, demand;
    unmet (B, T_score); wmax (B,)."""
    env = TorchEnv(exo, kfrac, obs, device, dtype, I0)
    if hasattr(policy_fn, 'reset'): policy_fn.reset(exo.B, exo.N)
    keys = ('reward',) + C.COMPS + ('demand',)
    acc = {k: torch.zeros(env.B, dtype=dtype, device=device) for k in keys}
    U = []
    for t in range(exo.T):
        a = policy_fn(env.state())
        q, X = a if isinstance(a, tuple) else (a, None)
        r = env.step(q, X)
        if r['scored']:
            for k in keys: acc[k] = acc[k] + r[k]
            U.append(r['unmet'])
    for k in keys: acc[k] = acc[k] / exo.Ts
    acc['unmet'] = torch.stack(U, 1); acc['wmax'] = env.wmax
    C.count(exo.split, exo.B)
    return acc
