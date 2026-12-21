"""[route A copy: split test4, fresh on 2026-12-20; adds refitted planner tables from the environment trees]
One-shot test3 evaluation worker (n=20,000 CRN episodes, NoClock) for Round 3 verdict.
Refuses to run any tag whose output json or .started lock already exists.
Usage: eval_test3.py TAG N OBS KIND [SEED] [--nw 16]
"""
import os, sys, json, time, argparse
import numpy as np
import torch
torch.set_num_threads(1)

MAIN = os.path.expanduser("~/scv_route_a/work/main")
for p in ('env', 'baselines', 'baselines2', 'shdpo2', 'policy3', 'bounds2'):
    fp = os.path.join(MAIN, p)
    if fp not in sys.path:
        sys.path.insert(0, fp)

import core as C
import evaluate as EV
from common2 import NoClock, Filter2
import final2 as F2
import final2b as F2B
import model2 as M2
import train2 as T2
from planner3 import Kit, Planner, load_ir2
import final3 as P3F

SPLIT = "test4"
OUT_J = os.path.join(MAIN, "route_a", "out", "test4", "json")
OUT_A = os.path.join(MAIN, "route_a", "out", "test4", "arr")
REFIT = {10: "base", 20: "b20"}
os.makedirs(OUT_J, exist_ok=True)
os.makedirs(OUT_A, exist_ok=True)

P3_FINAL = {
    'N2_full': 'cma_N2_full_ir2',
    'N2_hidden': 'cma_N2_hidden_ir2_c',
    'N10_full': 'cma_N10_full_c',
    'N10_hidden': 'cma_N10_hidden_c',
    'N20_full': 'cma_N20_full_c',
    'N20_hidden': 'cma_N20_hidden_c',
    'N50_full': 'cma_N50_full_c',
    'N50_hidden': 'cma_N50_hidden_c',
}

# Train-selected (seed 900000) probe params for S-HDPO v2 + probe (from review3_policy3/probe.log)
SHDPO_PROBE = {
    10: (0.45, 0.1),
    20: (0.30, 0.1),
    50: (0.30, 0.3),
}

class ProbeWrap:
    def __init__(self, base, N, rho, tau):
        self.b, self.N, self.rho, self.tau = base, N, rho, tau
    def reset(self, B, N):
        if hasattr(self.b, 'reset'):
            self.b.reset(B, N)
        kit = Kit(self.N)
        p = Planner.__new__(Planner)
        p.kit = kit
        p.obs = 'hidden'
        p.probe = dict(rho=self.rho, kappa=1e6, tau=self.tau)
        if kit.G >= 10:
            class FF(Filter2):
                _hub_apply = M2.FastHMMFilter._hub_apply
                update = M2.FastHMMFilter.update
            p.filt = FF(self.N, 0.0)
        else:
            p.filt = Filter2(self.N, 0.0)
        p.bits = ((np.arange(2 ** kit.G)[:, None] >> np.arange(kit.G)[None]) & 1).astype(float)
        p.pj = []
        for g in range(kit.G):
            m = np.nonzero(kit.nt.hub_of == g)[0]
            p.pj.append((m, m[np.argmin(kit.LS[m])]))
        p.filt.reset(B)
        self.p = p
    def __call__(self, s):
        f = np.asarray(self.p.filt.step(s))
        self.p.pdh = f.sum(1) @ self.p.bits
        a = self.b(s)
        q, X = a if isinstance(a, tuple) else (a, None)
        return self.p.add_probe(np.array(q, float)), X


def build_policy(N, obs, kind, seed=None):
    cell = f'N{N}_{obs}'
    if kind in ('P3_refit', 'P3_refit_no_probe'):       # tables refitted in the route-A tree of the same (base) environment
        f = os.path.expanduser(f'~/scv_route_a/envs/{REFIT[N]}/work/main/policy3/out/cma_N{N}_hidden_' + ('c' if kind == 'P3_refit' else 'n') + '.npz')
        z = np.load(f); sl = z['sl'].astype(float); kit = Kit(N, bool(z['lump']))
        v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
        pr = json.loads(str(z['probe'])) if kind == 'P3_refit' else None
        pol = Planner(kit, v, 'hidden', probe=pr); pol.ctm = float(z['ctm']); return pol, dict(src=f, probe=pr)
    if kind == 'policy3':
        return P3F.load(P3_FINAL[cell], N, obs), dict(src=P3_FINAL[cell])
    if kind == 'P3_no_trans':
        pol = P3F.load(P3_FINAL[cell], N, obs)
        pol.ctm = 1e6
        return pol, dict(src=P3_FINAL[cell], ablation='no_trans')
    if kind == 'P3_no_probe':
        pol = P3F.load(P3_FINAL[cell], N, obs)
        pol.probe = None
        return pol, dict(src=P3_FINAL[cell], ablation='no_probe')
    if kind == 'P3_raw_ir2':
        kit = Kit(N, lump=(N >= 50))
        kitF = Kit(N)
        v = load_ir2(kitF)
        if (N >= 50) and kitF.ex.kind == 'full':
            import ir2 as _ir2
            pi = _ir2.stationary(kitF.ex.T)
            vl = np.zeros((N, kit.nE, kit.Y))
            w = np.zeros((N, kit.nE, 1))
            idx = {s: k for k, s in enumerate(kit.ex.st)}
            for i in range(N):
                for e in range(kitF.nE):
                    k = idx[(int(kitF.ex.r[e]), int(kitF.ex.m[e]), int(kitF.ex.zown[i, e]))]
                    vl[i, k] += pi[e] * v[i, e]
                    w[i, k] += pi[e]
            v = vl / np.maximum(w, 1e-300)
        pr = P3F.info(P3_FINAL[cell])[1] if obs == 'hidden' else None
        pol = Planner(kit, v, obs, probe=pr)
        return pol, dict(src='bounds2_ir2_raw', probe=pr)
    if kind == 'shdpo2':
        ck = torch.load(os.path.join(MAIN, 'shdpo2', 'ckpt', f'N{N}_{obs}_k0.0_full_s{seed}.pt'), weights_only=False)
        m, pol = T2.build(N, obs, 0.0, 'full', seed, ck['probe'])
        m.load_state_dict(ck['state'])
        return pol, dict(src=f'shdpo2_s{seed}')
    if kind == 'shdpo2_probe':
        ck = torch.load(os.path.join(MAIN, 'shdpo2', 'ckpt', f'N{N}_{obs}_k0.0_full_s{seed}.pt'), weights_only=False)
        m, pol = T2.build(N, obs, 0.0, 'full', seed, ck['probe'])
        m.load_state_dict(ck['state'])
        rho, tau = SHDPO_PROBE[N]
        return ProbeWrap(pol, N, rho, tau), dict(src=f'shdpo2_s{seed}+probe', rho=rho, tau=tau)
    if kind.startswith(('K1-', 'K2-', 'K3-', 'B6-belief', 'B5-belief-r1')) or kind.endswith('-x3'):
        return F2B.build(kind, N, obs, seed)
    return F2.build(kind, N, obs, seed)


# Parallel evaluation matching evaluate.py exact CRN seed schedule (seed = 0, 1, ..., n//B - 1)
_G = {}
def _worker(args):
    sd, B = args
    N, obs, kind, seed = _G['spec']
    pol, _ = build_policy(N, obs, kind, seed)
    ex = C.gen(N, B, sd, split=SPLIT, loss='persistent')
    r = C.rollout(NoClock(pol), ex, 0.0, obs)
    return r


def run_parallel_test3(N, obs, kind, seed, n=20000, nw=16):
    import multiprocessing as mp
    cs = EV.chunk_size(N)
    assert n % cs == 0, f'n={n} not divisible by chunk_size({N})={cs}'
    nb = n // cs
    _G['spec'] = (N, obs, kind, seed)
    ctx = mp.get_context('fork')
    with ctx.Pool(min(nw, nb)) as pool:
        outs = pool.map(_worker, [(k, cs) for k in range(nb)])
    arr = {k: np.concatenate([o[k] for o in outs], axis=0) for k in outs[0]}
    arr['windows'] = EV.window_unmet(arr['unmet'])
    C.count(SPLIT, n)
    m = EV.metrics(arr, N, 'persistent')
    return m, arr


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('N', type=int)
    ap.add_argument('obs')
    ap.add_argument('kind')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--nw', type=int, default=16)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()

    if a.dry:
        pol, meta = build_policy(a.N, a.obs, a.kind, a.seed)
        print('DRY OK:', a.tag, type(pol).__name__, meta)
        sys.exit(0)

    fj = os.path.join(OUT_J, a.tag + '.json')
    fa = os.path.join(OUT_A, a.tag + '.npz')
    if os.path.exists(fj) or os.path.exists(fj + '.started'):
        print('SKIP (already done/started):', a.tag, flush=True)
        sys.exit(0)
    open(fj + '.started', 'w').write(time.ctime())
    t0 = time.time()
    try:
        _, meta = build_policy(a.N, a.obs, a.kind, a.seed)
        m, arr = run_parallel_test3(a.N, a.obs, a.kind, a.seed, n=20000, nw=a.nw)
        np.savez_compressed(
            fa,
            reward=arr['reward'],
            windows=arr['windows'].astype(np.float32),
            wmax=arr['wmax'],
            **{k: arr[k] for k in C.COMPS},
        )
        m = {k: v for k, v in m.items() if k != 'episodes_counter'}
        json.dump(
            dict(tag=a.tag, N=a.N, obs=a.obs, kind=a.kind, seed=a.seed, split=SPLIT, n=20000, test3=m, meta=meta, wall_s=round(time.time() - t0, 1)),
            open(fj, 'w'),
            indent=1,
        )
        os.remove(fj + '.started')
        print(f"TEST4 {a.tag:32s} reward={m['reward']:8.2f} (SE {m['reward_se']:5.2f}) cvar={m['cvar95_unmet20_over_mu']:6.3f} wall={time.time()-t0:.1f}s", flush=True)
    except Exception:
        if os.path.exists(fj + '.started'):
            os.remove(fj + '.started')
        raise
