"""Single-hub probe model: exact belief DP and one-step closed-form thresholds.

Hub state z in {up, down}: Pr(down'|up)=h, Pr(up'|down)=r.  n identical stores, mean demand mu.
Orders are paid when placed (c per unit) and a down hub delivers nothing.
Actions each period (reward relative to ordering nothing):
  F  every store orders mu.   up: +n*a, down: -n*b.   Reveals the state.
  P  one store orders q.      up: +a_q, down: -c*q.   Up is revealed w.p. 1-eps(q), eps(q)=Pr(L>=q).
  N  no order, no signal.
a=(price+penalty-c)*mu, b=c*mu, a_q = w*E[(q-L)^+] - c*q  (w = value of a surplus delivered unit).
"""
import numpy as np, itertools, json, sys

def loss_pmf(scale=1.0, sdmult=1.0, kmax=200):
    from math import erf, sqrt
    Phi = lambda x: 0.5*(1+erf(x/sqrt(2)))
    pmf = np.zeros(kmax+1)
    for m in range(0, 11):
        for sd in (1, 2, 3):
            s = sd*sdmult
            for k in range(kmax+1):
                lo = -np.inf if k == 0 else (k-0.5)/scale
                hi = (k+0.5)/scale
                pmf[k] += (Phi((hi-m)/s) - (0.0 if k == 0 else Phi((lo-m)/s)))/33.0
    return pmf/pmf.sum()

def solve(n=5, mu=35, price=26, pen=26, c=10, h=0.03, r=0.10, w=9.0, beta=0.99, pmf=None,
          probe=True, qmax=40, G=2001, f=None):
    # f: freight per unit of lateral supply. A store that does not order from its hub is then served laterally
    # at c+f per unit instead of losing the sale, so the gain from ordering at an operating hub is f*mu.
    a = ((price+pen-c) if f is None else min(f, price+pen-c))*mu; b = c*mu
    ks = np.arange(len(pmf)); cdf = np.cumsum(pmf)
    qs = np.arange(1, qmax+1)
    eps = np.array([1-(cdf[q-1]) for q in qs])                    # Pr(L>=q)
    aq = np.array([w*np.sum(np.maximum(q-ks, 0)*pmf) - c*q for q in qs])
    p = np.linspace(0, 1, G)
    phi = lambda x: x*(1-r) + (1-x)*h
    V = np.zeros(G)
    for it in range(20000):
        Vi = lambda x: np.interp(x, p, V)
        QF = n*((1-p)*a - p*b) + beta*((1-p)*Vi(h) + p*Vi(1-r))
        QN = beta*Vi(phi(p))
        Q = [QF, QN]
        if probe:
            pz = p[:, None] + (1-p[:, None])*eps[None, :]         # Pr(zero delivery)
            pt = np.where(pz > 0, p[:, None]/np.maximum(pz, 1e-300), 0.0)
            QP = (1-p[:, None])*aq[None, :] - p[:, None]*c*qs[None, :] \
                 + beta*((1-p[:, None])*(1-eps[None, :])*Vi(h) + pz*Vi(phi(pt)))
            jq = QP.argmax(1); Q.append(QP.max(1))
        Vn = np.max(Q, 0)
        if np.max(np.abs(Vn-V)) < 1e-9*max(1, np.max(np.abs(Vn))): V = Vn; break
        V = Vn
    act = np.argmax(Q, 0)                                          # 0 F, 1 N, 2 P
    out = dict(V_h=float(np.interp(h, p, V))*(1-beta), pibar=a/(a+b))
    if probe:
        reg = p[act == 2]
        out.update(p1=float(reg.min()) if reg.size else None, p2=float(reg.max()) if reg.size else None,
                   q_at_post=int(qs[jq[np.searchsorted(p, min(1-r, 0.999))]]),
                   act_post='FNP'[act[np.searchsorted(p, min(1-r, 0.999))]])
        # one-step closed forms at the q used after a failed delivery
        j = out['q_at_post']-1; mh = (1-h)*a - h*b
        o1 = (n*a - aq[j] + beta*eps[j]*n*mh)/max(n*b - c*qs[j], 1e-12)
        A = aq[j] + beta*(1-eps[j])*n*mh
        out.update(eps=float(eps[j]), p1_cf=float(o1/(1+o1)) if n*b > c*qs[j] else None,
                   p2_cf=float(A/(A + c*qs[j])) if A > 0 else 0.0)
    return out

if __name__ == '__main__':
    base = dict(n=5, h=0.03, r=0.10, w=9.0)
    rows = []
    def run(tag, **kw):
        d = dict(base); sd = kw.pop('sdmult', 1.0); d.update(kw)
        pmf = loss_pmf(sdmult=sd)
        A = solve(pmf=pmf, probe=True, **d); B = solve(pmf=pmf, probe=False, **d)
        gain = 100*(A['V_h']-B['V_h'])/abs(B['V_h']) if B['V_h'] else float('nan')
        rows.append(dict(tag=tag, sdmult=sd, **d, **A, V_noprobe=B['V_h'], gain_pct=gain))
        f = lambda x: 'None' if x is None else f'{x:.3f}'
        print(f"{tag:14s} n={d['n']:<3d} h={d['h']:.2f} r={d['r']:.2f} sd*{sd:<3g} c={d.get('c',10):<3g} f={str(d.get('f')):<5s}| "
              f"p1={f(A['p1'])} (cf {f(A['p1_cf'])}) p2={f(A['p2'])} (cf {f(A['p2_cf'])}) pibar={A['pibar']:.3f} "
              f"post={A['act_post']} q={A['q_at_post']} eps={A['eps']:.3f} | V={A['V_h']:.1f} noprobe={B['V_h']:.1f} gain={gain:.2f}%")
    if len(sys.argv) > 2:
        for f in (2.0, 4.0, 8.0, 16.0, 42.0): run('freight', f=f)
        for n in (1, 2, 10): run('freight4 n', f=4.0, n=n)
        json.dump(rows, open(sys.argv[1], 'w'), indent=1); sys.exit()
    run('base')
    for n in (1, 2, 3, 10, 20): run('stores/hub', n=n)
    for r in (0.05, 0.15, 0.19, 0.25, 0.40): run('recovery', r=r)
    for h in (0.01, 0.08, 0.15): run('hazard', h=h)
    for s in (2, 4, 8): run('loss noise', sdmult=s)
    for c in (5, 20, 30): run('order cost', c=c)
    for w in (0.0, 5.0): run('surplus value', w=w)
    for f in (2.0, 4.0, 8.0, 16.0, 42.0): run('freight', f=f)
    json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else '/dev/null', 'w'), indent=1)
