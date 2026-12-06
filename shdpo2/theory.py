"""Theory layer of S-HDPO, computed from the KimNet model (env/core.py). No training data is used here.

Formulas (all per retailer i, size s_i, cap K_i = floor(kfrac mu_i)):

* Demand D_i = max(round(s_i Z), 0), Z ~ N(m, sd), m ~ U{10..60}, sd ~ U{1..5};  supply loss L_i the same with
  U{0..10}, U{1..3}.  Exact pmfs by integrating the normal over the rounding cells (pmf_mix).
* Newsvendor level n_i = quantile of (D_i + L_i) at the critical ratio CR = (p + pen - c)/(p + pen - c + h)
  = 42/43 (zero lead, lost sales, leftover carried one period at holding 1). The order head targets
  available stock A_i = n_i + f_i theta_i and orders q_i = (n_i + f_i theta_i - y_i)^+ where y_i is the
  post-shipment on-hand; n_i already contains the supply-loss allowance.
* Outage persistence: a down hub stays down with prob rho = 1 - REC = 0.9 in every regime.  The regime chain
  modulates the failure hazards, not the persistence.  The Markov-additive matrix of T2.6 is
  Q[r, r'] = P_REG[r, r'] rho, so rho_eff = sp(Q) = rho, the right Perron vector is 1 and the Perron exit
  prefactor c_r = v_r (w'1)/(w'v) = 1 for every r (computed numerically below, not assumed).
* Lundberg coefficient: gamma_i solves rho * M_{X_i}(gamma) = 1 with X_i = D_i - K_i (outage drain).
  Cramer constant C_i = (1 - rho) / (rho gamma kappa'(gamma)), kappa = log M_X (T2.1 / theory.py of bench).
  psi_i(x) = P(outage drain > x) ~ c_r C_i exp(-gamma_i x)  (T2.5 / T2.6').
* Risk level: the design's unconstrained cells have no eps.  We use the economic eps of the marginal buffer
  unit: holding one more unit costs h = 1 per up-period; it earns (p + pen - c) = 42 (the sale and the penalty, minus the replacement order) once per outage onset whose
  drain exceeds x.  With onset hazard lambda_r per period (regime r, hazard of the next regime averaged over
  P_REG[r, .], own failure or common shock) the first-order condition is h = 42 lambda_r psi(x), so
  eps_r = h / (42 lambda_r) and theta_{i,r} = max(0, log(c_r C_i / eps_r) / gamma_i).
  Holding during the spell: a unit at depth x is also held during the outage until the drain reaches it.
  The marginal cost is therefore h (1 + lambda_r H(x)), H(x) = sum_{n>=0} rho^n P(S_n <= x) (exact convolution).
  USED FORMULA: theta_{i,r} solves  x = log(c_r C_i 42 lambda_r / (h (1 + lambda_r H(x)))) / gamma_i
  (= log(c_r C_i / eps_r(x)) / gamma_i with eps_r(x) = h (1 + lambda_r H(x)) / (42 lambda_r)); 0 if no root > 0.
  Under a belief b over regimes theta_i(b) = sum_r b_r theta_{i,r}.
* Spill kernel (T7.1, zero lateral lead): kappa_ij = E[rho^tau_j] at the onset of i's outage, tau_j the residual
  downtime of j's hub.  Same hub: tau_j = N_i, so kappa_ij = 0 (no cover).  Other hub, committed capacity:
  kappa^C = 1 - pi_ij (1 - rho)/(1 - rho^2) = 1 - pi_ij/(1 + rho)  (T7.1 closed form at L = 0, independent
  recovery), discounted for re-failure (T7.1(d)): kappa^F = kappa^C (1 - rho^2)/(1 - rho^2 + rho h_j),
  h_j = stationary failure hazard of an up hub.  pi_ij = P(hub of j down | hub of i fails now), computed from
  the exact two-hub chain (exo_matrix(2)) in stationarity.  The adaptation to zero lead: L = 0 sets rho^L = 1,
  and a dispatch in period s covers period s.
"""
import os, sys, json
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'env'))
import core as C

RHO = 1.0 - C.REC
CR = (C.PRICE + C.PEN - C.COST) / (C.PRICE + C.PEN - C.COST + C.HOLD)
VAL_UNIT = C.PRICE + C.PEN - C.COST   # value of a buffer unit used in a spell: sale + penalty saved - replacement order


def pmf_mix(size, law, nmax=400):
    """pmf of max(round(size * Z), 0), Z ~ N(m, sd), m ~ U{lo..hi}, sd ~ U{slo..shi}; support 0..nmax."""
    k = np.arange(nmax + 1, dtype=float)
    p = np.zeros(nmax + 1)
    ms = np.arange(law['lo'], law['hi'] + 1); ss = np.arange(law['slo'], law['shi'] + 1)
    for m in ms:
        for s in ss:
            # round(size Z) = k  <=>  Z in [(k-0.5)/size, (k+0.5)/size)  (np.round: half to even, measure 0)
            up = norm.cdf(((k + 0.5) / size - m) / s)
            lo = norm.cdf(((k - 0.5) / size - m) / s)
            lo[0] = 0.0
            p += up - lo
    p /= len(ms) * len(ss)
    return p / p.sum()


def logM(pmf, g, shift=0.0):
    k = np.arange(len(pmf))
    a = g * (k - shift); mx = a.max()
    return mx + np.log((pmf * np.exp(a - mx)).sum())


def dlogM(pmf, g, shift=0.0):
    k = np.arange(len(pmf)) - shift
    a = g * k; w = pmf * np.exp(a - a.max())
    return (w * k).sum() / w.sum()


def perron(Q):
    ev, V = np.linalg.eig(Q); k = int(np.argmax(ev.real)); r = float(ev[k].real)
    v = np.abs(V[:, k].real)
    ew, W = np.linalg.eig(Q.T); w = np.abs(W[:, int(np.argmax(ew.real))].real)
    c = v * w.sum() / (w @ v)
    return r, c


def held_periods(pD, K, xmax=6000):
    """H(x) = expected number of outage periods during which a unit at depth x is still on hand:
    sum_{n>=0} rho^n P(S_n <= x), S_n = drain of the first n outage periods (exact convolution, truncated)."""
    acc = np.ones(xmax + 1)                      # n = 0: S_0 = 0 <= x
    cur = np.zeros(xmax + 1); cur[0] = 1.0       # P(S_n = s), s in 0..xmax; for K > 0 the walk is clipped at 0
    n = 0; w = 1.0
    while w > 1e-8 and n < 2000:
        n += 1; w *= RHO
        nxt = np.convolve(cur, pD)[:xmax + 1 + int(K)]
        if K > 0:
            # shift by -K; mass below 0 is kept at 0 (a deficit below zero counts as "still on hand")
            low = nxt[:int(K)].sum(); nxt = nxt[int(K):]; nxt[0] += low
        cur = nxt[:xmax + 1]
        acc += w * np.cumsum(cur)
    xs = np.arange(xmax + 1)
    return lambda x: float(np.interp(x, xs, acc))


def onset_hazard():
    """lambda_r: P(an up hub fails next period | current regime r) = sum_r' P[r,r'] (1-(1-HI[r'])(1-HC[r']))."""
    h = 1 - (1 - C.HI) * (1 - C.HC)
    return C.P_REG @ h


def pi_codown():
    """pi = P(other hub down | this hub fails now), stationary exact two-hub chain (G = 2 law)."""
    Tm = C.exo_matrix(2)
    ev, V = np.linalg.eig(Tm.T); st = np.abs(V[:, int(np.argmax(ev.real))].real); st /= st.sum()
    num = den = 0.0
    for e in range(12):
        r, u = divmod(e, 4)
        if u & 1: continue                    # hub 0 up now
        for e2 in range(12):
            r2, u2 = divmod(e2, 4)
            if not (u2 & 1): continue         # hub 0 down next
            p = st[e] * Tm[e, e2]
            den += p; num += p * ((u2 >> 1) & 1)
    # stationary failure hazard of an up hub
    up = sum(st[e] for e in range(12) if not (e % 4) & 1)
    return num / den, den / up


def retailer_theory(N, kfrac):
    nt = C.net(N); K = nt.caps(kfrac)
    rho_eff, c = perron(C.P_REG * RHO)
    lam = onset_hazard()
    out = dict(rho=RHO, rho_eff=rho_eff, perron_c=c.tolist(), onset_hazard=lam.tolist(),
               eps_econ=(C.HOLD / (VAL_UNIT * lam)).tolist(), CR=CR)
    n_lvl = np.zeros(N); Lbar = np.zeros(N); gam = np.zeros(N); Cc = np.zeros(N); th = np.zeros((N, 3))
    for i in range(N):
        pD = pmf_mix(nt.size[i], C.DEM); pL = pmf_mix(nt.size[i], C.LOSS)
        pDL = np.convolve(pD, pL)[:len(pD) + len(pL) - 1]
        cdf = np.cumsum(pDL); n_lvl[i] = float(np.searchsorted(cdf, CR))
        Lbar[i] = float((np.arange(len(pL)) * pL).sum())
        # drain X = D - K during an outage; rho M_X(g) = 1
        f = lambda g: np.log(RHO) + logM(pD, g, K[i])
        hi = 1.0
        while f(hi) < 0: hi *= 2
        g = brentq(f, 1e-10, hi, xtol=1e-14)
        kp = dlogM(pD, g, K[i])
        gam[i] = g; Cc[i] = (1 - RHO) / (RHO * g * kp)
        Hx = held_periods(pD, K[i])
        for r in range(3):
            # fixed point theta = log(c_r C / eps_r(theta)) / gamma, eps_r(x) = h (1 + lambda_r H(x)) / (42 lambda_r)
            phi = lambda x: np.log(c[r] * Cc[i] * VAL_UNIT * lam[r] / (C.HOLD * (1 + lam[r] * Hx(x)))) / g - x
            th[i, r] = 0.0 if phi(0.0) <= 0 else brentq(phi, 0.0, 20000.0)
    pi, hz = pi_codown()
    kC = 1 - pi / (1 + RHO)
    kF = kC * (1 - RHO ** 2) / (1 - RHO ** 2 + RHO * hz)
    kap = np.where(nt.hub_of[:, None] == nt.hub_of[None, :], 0.0, kF)
    np.fill_diagonal(kap, 0.0)
    out.update(newsvendor=n_lvl.tolist(), Lbar=Lbar.tolist(), gamma=gam.tolist(), cramer_C=Cc.tolist(),
               theta=th.tolist(), pi_codown=pi, hazard_up=hz, kappa_C=kC, kappa_F=kF)
    return dict(n=n_lvl, Lbar=Lbar, gamma=gam, C=Cc, theta=th, kappa=kap, K=K, info=out)


if __name__ == '__main__':
    res = {}
    for N in C.NS:
        for kf in C.KFRACS:
            r = retailer_theory(N, kf); res[f'N{N}_k{kf}'] = r['info']
            print(N, kf, 'theta(reg) retailer0', np.round(r['theta'][0], 1), 'n0', r['n'][0], 'gamma0 %.5f C0 %.3f' % (r['gamma'][0], r['C'][0]),
                  'kappa', round(r['info']['kappa_F'], 3))
    json.dump(res, open(os.path.join(HERE, 'out', 'theory.json'), 'w'), indent=1)
