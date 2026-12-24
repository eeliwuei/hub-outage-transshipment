"""Single-hub model in three versions, solved after the experiments (and after review) for the 14 environments and for several freight levels.
  none   no lateral supply: gain (u - c) mu at an open hub, loss c mu at a closed one
  same   lateral supply available also after a failed order in the same period: gain f mu, loss c mu (the version of Section 4.3)
  ahead  orders and shipments decided together, no recourse within the period: gain f mu, loss (u - f) mu
Also: share of the payment refunded when nothing is delivered. usage: python model_versions.py  (writes out_versions.json)"""
import json, os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from probe_dp import loss_pmf
from lateral_cases import CASES, HERE
U = 52.0
def solve(n=5, mu=35, c=10, h=0.03, r=0.10, w=9.0, beta=0.99, f=4.0, version='same', refund=0.0, sd=1, probe=True, G=2001, qmax=40):
    pmf = loss_pmf(sdmult=sd); cc = c * (1 - refund)
    a = (U - c if version == 'none' or f is None else min(f, U - c)) * mu; b = (cc if version != 'ahead' or f is None else max(U - f - (c - cc), 0)) * mu
    ks = np.arange(len(pmf)); cdf = np.cumsum(pmf); qs = np.arange(1, qmax + 1); eps = np.array([1 - cdf[q - 1] for q in qs]); aq = np.array([w * (np.maximum(q - ks, 0) * pmf).sum() - c * q for q in qs])
    p = np.linspace(0, 1, G); ph = p * (1 - r) + (1 - p) * h; V = np.zeros(G); pz = p[:, None] + (1 - p[:, None]) * eps; pt = np.where(pz > 0, p[:, None] / np.maximum(pz, 1e-300), 0); phit = pt * (1 - r) + (1 - pt) * h
    for _ in range(20000):
        Vh = np.interp(h, p, V); Q = [n * ((1 - p) * a - p * b) + beta * ((1 - p) * Vh + p * np.interp(1 - r, p, V)), beta * np.interp(ph, p, V)]
        if probe: QP = (1 - p[:, None]) * aq - p[:, None] * cc * qs + beta * ((1 - p[:, None]) * (1 - eps) * Vh + pz * np.interp(phit, p, V)); jq = QP.argmax(1); Q.append(QP.max(1))
        Vn = np.max(Q, 0)
        if np.abs(Vn - V).max() < 1e-7 * max(1, np.abs(Vn).max()): break
        V = Vn
    act = np.argmax(Q, 0); reg = p[act == 2] if probe else []; full = p[act == 0]
    def resume(thr):
        x, t = 1 - r, 0
        while x > thr and t < 500: x = x * (1 - r) + (1 - x) * h; t += 1
        return t if t < 500 else None
    x = 1 - r; k = 0
    while probe and act[int(round(x * (G - 1)))] == 1 and k < 500: x = x * (1 - r) + (1 - x) * h; k += 1
    return dict(V=float(np.interp(h, p, V)) * (1 - beta), region=[float(reg.min()), float(reg.max())] if len(reg) else None, contiguous=bool(len(reg) == 0 or (act[(p >= reg.min()) & (p <= reg.max())] == 2).all()),
                myopic=a / (a + b), full_max=float(full.max()), resume_opt=resume(full.max()), resume_myopic=resume(a / (a + b)), wait_before_probe=k if probe and k < 500 else None)
def pair(kw):
    A = solve(probe=True, **kw); B = solve(probe=False, **kw); return dict(kw=kw, gain=A['V'] - B['V'], region=A['region'], contiguous=A['contiguous'], myopic=A['myopic'], wait_before_probe=A['wait_before_probe'], resume_opt=B['resume_opt'], resume_myopic=B['resume_myopic'], full_max_noprobe=B['full_max'])
def rank(v):   # gains below 0.001 are solver residue and count as zero
    v = np.asarray(v, float); v = np.where(np.abs(v) < 1e-3, 0.0, np.round(v, 6)); return np.array([(v < x).sum() + ((v == x).sum() + 1) / 2 for x in v])
if __name__ == '__main__':
    J = []
    for v in ('none', 'same', 'ahead'):
        for name, kw, sd, hubs in CASES: k = dict(f=4.0); k.update(kw); J.append(('env', v, name, hubs, dict(k, version=v, sd=sd)))
    for v in ('same', 'ahead'):
        for f in (2.0, 4.0, 8.0, 16.0): J.append(('freight', v, f, 1, dict(f=f, version=v)))
        for x in (0.0, 0.25, 0.5, 0.75, 1.0): J.append(('refund', v, x, 1, dict(f=4.0, version=v, refund=x)))
    for x in (0.15, 0.158, 0.16, 0.17, 0.18, 0.19, 0.20): J.append(('recovery', 'none', x, 1, dict(f=None, version='none', r=x)))
    for x in (0.0, 0.5, 1.0): J.append(('refund', 'none', x, 1, dict(f=None, version='none', refund=x)))
    with ProcessPoolExecutor(min(20, os.cpu_count() or 1)) as ex: R = list(ex.map(pair, [j[4] for j in J]))
    out = [dict(kind=j[0], version=j[1], case=j[2], hubs=j[3], **r) for j, r in zip(J, R)]
    obs = {c[0]: json.load(open(os.path.join(HERE, '..', 'environments', c[0], 'exp1.json')))['gain_vs_noprobe_refit']['mean'] for c in CASES}; o = np.array([obs[c[0]] for c in CASES]); S = {}
    for v in ('none', 'same', 'ahead'):
        g = np.array([x['gain'] * x['hubs'] for x in out if x['kind'] == 'env' and x['version'] == v]); nf = [i for i, c in enumerate(CASES) if not c[0].startswith('fr')]
        S[v] = dict(level_base=g[0], pct=dict(zip([c[0] for c in CASES], (100 * g / g[0]).round(0))), spearman=float(np.corrcoef(rank(g), rank(o))[0, 1]), pearson=float(np.corrcoef(g, o)[0, 1]), spearman_nofreight=float(np.corrcoef(rank(g[nf]), rank(o[nf]))[0, 1])); print(v, S[v])
    for x in out:
        if x['kind'] != 'env': print(x['kind'], x['version'], x['case'], 'gain %.1f' % x['gain'], 'region', x['region'], x['contiguous'], 'myopic %.3f' % x['myopic'], 'probe after', x['wait_before_probe'], 'no-probe resumes', x['resume_opt'], x['resume_myopic'], 'full max %.3f' % x['full_max_noprobe'])
    json.dump(dict(rows=out, summary=S), open(os.path.join(HERE, 'out_versions.json'), 'w'), indent=1)
