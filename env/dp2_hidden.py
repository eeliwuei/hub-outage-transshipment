"""Hidden-observation bounds at N=2 (persistent outages), built on the full-observation DP of dp2.py.

Upper bound: the full-observation optimal gain (a hidden-obs policy is a full-obs history-dependent policy, so
it cannot do better; in the average-reward criterion this is also what the QMDP bound reduces to).
Lower bounds (implementable hidden-obs policies, simulated in the env with obs='hidden'):
  * belief filter: exact HMM filter over e = (regime, hub0, hub1) from last period's delivered quantity and own
    order (likelihood = exact pmf of the delivery given q and hub status), prediction through exo_matrix(2).
  * MLS: apply the DP action of the most likely e.
  * QMDP-candidate: among the 12 DP actions a*_{e'}(I), apply the one maximising sum_e b(e) Q_e(I, a*_{e'}(I)),
    Q_e the full-obs state-action value from the converged relative value function.
Also re-simulates the full-obs DP table on more episodes.

usage: python dp2_hidden.py KFRAC   -> out/dp2_hidden_k{KFRAC}_{TAG}.json
"""
import os, sys, json, time
import numpy as np
import dp2
import core as C
from dp2 import NMAX, SMAX, QMAX, LSUP, TAG, OUT, incr_pmf

NSIM_H = int(os.environ.get('DP_NSIM_H', 4000))


def qq_table(J, V, tabs, gain):
    """QQ[e, e', I1, I2] = Q_e(I, a*_{e'}(I))."""
    EV = np.tensordot(J.Tm, V, 1)
    QQ = np.zeros((12, 12, NMAX + 1, NMAX + 1))
    kf = J.kfrac
    for e in range(12):
        z = J.zs(e)
        F = J.Fmat(EV[e]); FPt = F @ J.Pl.T; PlF = J.Pl @ F; Fc = J.Pl @ FPt
        for e2 in range(12):
            q1 = tabs['q1'][e2].astype(int).ravel(); q2 = tabs['q2'][e2].astype(int).ravel()
            kb = (tabs['k'][e2].astype(int) + SMAX).ravel()
            idx = np.arange(q1.size)
            y1 = J.y1.reshape(J.y1.shape[0], -1)[kb, idx]; y2 = J.y2.reshape(J.y2.shape[0], -1)[kb, idx]
            cost = J.cost_k.reshape(J.cost_k.shape[0], -1)[kb, idx]
            L1 = (z[0] == 0) & (q1 >= LSUP); L2 = (z[1] == 0) & (q2 >= LSUP)
            E = np.zeros(q1.size)
            m = L1 & L2; E[m] = Fc[y1[m] + q1[m], y2[m] + q2[m]]
            for side in (0, 1):            # exactly one side large
                m = (L1 & ~L2) if side == 0 else (~L1 & L2)
                qs = q2 if side == 0 else q1
                for qv in np.unique(qs[m]):
                    mm = m & (qs == qv); p = incr_pmf(qv, z[1 - side], kf)
                    for u in np.nonzero(p)[0]:
                        if side == 0: E[mm] += p[u] * PlF[y1[mm] + q1[mm], y2[mm] + u]
                        else: E[mm] += p[u] * FPt[y1[mm] + u, y2[mm] + q2[mm]]
            m = ~L1 & ~L2
            if m.any():
                pairs = np.unique(np.stack([q1[m], q2[m]], 1), axis=0)
                for a, b in pairs:
                    mm = m & (q1 == a) & (q2 == b); p1 = incr_pmf(a, z[0], kf); p2 = incr_pmf(b, z[1], kf)
                    for u1 in np.nonzero(p1)[0]:
                        for u2 in np.nonzero(p2)[0]:
                            E[mm] += p1[u1] * p2[u2] * F[y1[mm] + u1, y2[mm] + u2]
            QQ[e, e2] = (cost + E - C.COST * (q1 + q2)).reshape(NMAX + 1, NMAX + 1)
    diag = max(float(np.abs(QQ[e, e] - (V[e] + gain)).max()) for e in range(12))
    return QQ, diag


class BeliefPolicy:
    def __init__(self, tabs, kfrac, QQ=None, probe=0, thr=0.5):
        self.t = tabs; self.QQ = QQ; self.kf = kfrac; self.probe = probe; self.thr = thr
        self.Tm = C.exo_matrix(2, 'persistent')
        self.b0 = np.zeros(12)
        for r in range(3): self.b0[r * 4] = C.PI_REG[r]
        qmax = QMAX + 1
        self.LK = np.zeros((2, qmax, qmax))                 # P(delivered = r | q, z)
        for z in (0, 1):
            for q in range(qmax):
                p = incr_pmf(q, z, kfrac); self.LK[z, q, :len(p)] = p
        self.zbits = np.array([[e % 4 & 1, (e % 4) >> 1 & 1] for e in range(12)])
        self.ent = []

    def reset(self, B, N):
        self.b = np.tile(self.b0, (B, 1)); self.ent = []

    def __call__(self, s):
        B = s.I.shape[0]
        if s.t > 0:
            q = np.clip(np.rint(s.last_q).astype(int), 0, QMAX); r = np.clip(np.rint(s.last_r).astype(int), 0, QMAX)
            lik = np.ones((B, 12))
            for i in (0, 1):
                lik *= self.LK[self.zbits[:, i][None, :], q[:, i:i + 1], r[:, i:i + 1]]
            post = self.b * lik; tot = post.sum(1, keepdims=True)
            post = np.where(tot > 0, post / np.maximum(tot, 1e-300), self.b)
            self.b = post @ self.Tm
        I = np.minimum(s.I.astype(int), NMAX); i1, i2 = I[:, 0], I[:, 1]
        if self.QQ is None:
            ec = self.b.argmax(1)
        else:
            Q = self.QQ[:, :, i1, i2]                        # (12, 12, B)
            ec = np.einsum('be,efb->bf', self.b, Q).argmax(1)
        self.ent.append(float(-(self.b * np.log(np.maximum(self.b, 1e-300))).sum(1).mean()))
        q = np.stack([self.t['q1'][ec, i1, i2], self.t['q2'][ec, i1, i2]], 1)
        if self.probe > 0:     # order at least `probe` where the own hub is believed down, to learn its recovery
            pdn = np.stack([self.b @ self.zbits[:, 0], self.b @ self.zbits[:, 1]], 1)
            q = np.where(pdn > self.thr, np.maximum(q, self.probe), q)
        k = self.t['k'][ec, i1, i2]
        X = np.zeros((B, 2, 2)); X[:, 0, 1] = np.maximum(k, 0); X[:, 1, 0] = np.maximum(-k, 0)
        return q, X


def main(kf):
    t0 = time.time()
    full = json.load(open(os.path.join(OUT, f'dp2_k{kf}_{TAG}.json')))
    z = np.load(os.path.join(OUT, f'dp2_k{kf}_{TAG}_tables.npz'))
    tabs = {k: z[k] for k in ('q1', 'q2', 'k')}; V = z['V']
    gain = full['transship']['gain']
    J = dp2.Joint(kf)
    QQ, diag = qq_table(J, V, tabs, gain)
    res = dict(kfrac=kf, upper_bound_full_obs_gain=gain, ub_bracket=[full['transship']['lo'], full['transship']['hi']],
               qq_diag_check_max_abs=diag, qq_secs=round(time.time() - t0, 1))
    res['full_obs_table_resim_20000'] = dp2.simulate(dp2.TablePolicy(tabs), kf, 'full', 20000)
    # probe level and belief threshold chosen on the TRAIN split (1,000 episodes), reported on val
    GRID = [(0, 0.5)] + [(pb, th) for pb in (5, 10, 15, 20, 30) for th in (0.2, 0.5, 0.8)]
    names = []
    for name, qq in (('belief_MLS', None), ('belief_QMDP_candidates', QQ)):
        tr = {g: dp2.simulate(BeliefPolicy(tabs, kf, qq, *g), kf, 'hidden', 1000, 'train')['reward'] for g in GRID}
        pb = max(tr, key=tr.get)
        pol = BeliefPolicy(tabs, kf, qq, *pb)
        m = dp2.simulate(pol, kf, 'hidden', NSIM_H)
        m['mean_belief_entropy'] = float(np.mean(pol.ent)); m['probe_and_threshold'] = list(pb); m['probe_train_rewards'] = {str(k): v for k, v in tr.items()}
        res[name] = m; names.append(name)
        if pb[0] != 0:
            m0 = dp2.simulate(BeliefPolicy(tabs, kf, qq, 0), kf, 'hidden', NSIM_H); res[name + '_noprobe'] = m0
        print(name, 'probe', pb, m['reward'], m['reward_se'], flush=True)
    best = max(names, key=lambda k: res[k]['reward'])
    res['lower_bound'] = dict(policy=best, reward=res[best]['reward'], se=res[best]['reward_se'],
                              note='simulated reward of an implementable hidden-obs policy (val split); '
                                   'max of two policies evaluated on the same val paths')
    res['gap_ub_minus_lb'] = gain - res[best]['reward']; res['gap_rel'] = res['gap_ub_minus_lb'] / gain
    res['wall_s'] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(OUT, f'dp2_hidden_k{kf}_{TAG}.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=1))


if __name__ == '__main__':
    main(float(sys.argv[1]))
