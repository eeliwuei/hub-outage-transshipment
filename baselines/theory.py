"""B5 network buffer from theory only (no simulation): out/b5_theory.json.

Joint outage (every hub down) of KimNet(N, ., kfrac): the network drain per period is X = sum_i D_i - sum_i K_i
(exact integer pmfs of D_i). While all hubs are down, every hub must stay down, so the joint-outage chain over
regimes is Q[r, r'] = P_REG[r, r'] rho_all with rho_all = (1 - REC)^G (recovery does not depend on the regime).
  * T2.6 / T2.6': h(g) = log sp(diag(M_X(g)) Q) = log rho_all + log M_X(g) (regime-free drain), so gamma solves
    rho_all M_X(gamma) = 1. The Perron vector of Q is uniform, so the Perron exit prefactor is c_r = 1 in every
    regime (stated, not assumed: computed below).
  * Cramer constant C = (1 - rho) / (rho gamma kappa'(gamma)) (T2.5), theta(eps) = log(c_r C / eps) / gamma.
  * eps by cost balance per joint-outage onset: a unit held at depth x costs HOLD per period over the
    1/lambda_r periods between onsets and saves 42 (= 26 + 26 - 10) with probability psi(x); so
    eps_r = HOLD / (42 lambda_r), lambda_r = onset rate of a joint outage under the frozen regime r
    (stationary hub law of hub_matrix(G, r)). If eps_r >= 1 the buffer is 0.
  * T7.1 spill kernel at lateral lead 0: kappa_ij = rho^0 E[rho^tau] is the same for all pairs of different hubs,
    so the pooled buffer is allocated proportionally to mu_i (done in policies.Heur._b5).
"""
import json, os
import numpy as np
from scipy.optimize import brentq
from filter import mixture_pmf, C

HERE = os.path.dirname(os.path.abspath(__file__))


def drain_pmf(N, kfrac):
    nt = C.net(N); p = np.array([1.0])
    for s in nt.size: p = np.convolve(p, mixture_pmf(s, C.DEM))
    return p, float(nt.caps(kfrac).sum())


def b5_theory(N, kfrac):
    nt = C.net(N); G = nt.G
    pX, Ksum = drain_pmf(N, kfrac); x = np.arange(len(pX)) - Ksum
    rho = (1 - C.REC) ** G
    Q = C.P_REG * rho
    ev, V = np.linalg.eig(Q); k = int(np.argmax(ev.real)); v = np.abs(V[:, k].real)
    ew, W = np.linalg.eig(Q.T); w = np.abs(W[:, int(np.argmax(ew.real))].real)
    c = v * w.sum() / (w @ v)
    logM = lambda g: np.log(pX @ np.exp(g * (x - x.max()))) + g * x.max()
    gam = brentq(lambda g: np.log(rho) + logM(g), 1e-12, 0.02)
    wts = pX * np.exp(gam * (x - x.max())); kp = float((wts * x).sum() / wts.sum())
    Cc = (1 - rho) / (rho * gam * kp)
    lam = np.zeros(3)
    allm = 2 ** G - 1
    for r in range(3):
        M = C.hub_matrix(G, r)
        e, U = np.linalg.eig(M.T); pi = np.abs(U[:, int(np.argmin(np.abs(e - 1)))].real); pi /= pi.sum()
        lam[r] = sum(pi[u] * M[u, allm] for u in range(2 ** G) if u != allm)
    eps = C.HOLD / (42.0 * lam)
    theta = np.where(eps < 1, np.maximum(np.log(c * Cc / eps) / gam, 0.0), 0.0)
    return dict(N=N, kfrac=kfrac, G=G, rho_all=rho, perron_c=c.tolist(), gamma=float(gam), kappa_prime=kp,
                cramer_C=float(Cc), onset_rate=lam.tolist(), eps=eps.tolist(), Y=theta.tolist(),
                Y_over_mu_net=(theta / nt.MUTOT).tolist())


if __name__ == '__main__':
    out = {}
    for N in C.NS:
        for kf in C.KFRACS:
            out[f'N{N}_k{kf}'] = b5_theory(N, kf); print(out[f'N{N}_k{kf}'])
    json.dump(out, open(os.path.join(HERE, 'out', 'b5_theory.json'), 'w'), indent=1)
