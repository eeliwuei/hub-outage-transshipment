"""CMA-ES on few scales of a fitted V (train split only). x: 6 horizontal log-scales (regime x own hub up/down; sl'(I) = sl(I / k)),
2 shortage-premium log-scales (own hub up/down; sl' = 9 + c (sl - 9)), 1 horizontal slope in the share of hubs down, 1 log transport-cost
multiplier (planner only); hidden: + log rho, log kappa of the probe. Fresh CRN train episodes per generation. Final: CMA mean vs x0 on the
fixed train set (seed 900000); the better one is kept. val only reported.
usage: cma3.py N obs --init FILE --tag T --gens G --pop P --n EPIS [--probe JSON]"""
import argparse, cma
from par3 import *
ap = argparse.ArgumentParser(); ap.add_argument('N', type=int); ap.add_argument('obs'); ap.add_argument('--init'); ap.add_argument('--tag', default='c')
ap.add_argument('--gens', type=int, default=25); ap.add_argument('--pop', type=int, default=14); ap.add_argument('--n', type=int, default=600); ap.add_argument('--probe', default='')
ap.add_argument('--sig', type=float, default=0.08); ap.add_argument('--nev', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args(); N = a.N
z = np.load(a.init); sl0 = z['sl'].astype(float); lump = bool(z['lump']) if 'lump' in z.files else False
kn = list(z['knots']) if 'knots' in z.files and len(z['knots']) else None
kit = Kit(N, lump, knots=kn); p0 = json.loads(a.probe) if a.probe else None
G = kit.G; r = np.repeat(kit.ex.r, kit.nc); m = np.repeat(kit.ex.m, kit.nc); g = np.arange(kit.Y)
dim = 10 + (2 if p0 else 0)
CTM0 = float(z['ctm']) if p0 and p0.get('form') in ('scaled', 'floor') and 'ctm' in z.files else 1.0   # reduced ordering keeps the transport multiplier of its start; the other fits start at 1


def build(x):
    sl = np.empty_like(sl0)
    for i in range(N):
        for e in range(kit.nE):
            zo = int(kit.zown[i, e]); k = np.exp(x[2 * r[e] + zo] + x[8] * (m[e] / G - 0.3)); c = np.exp(x[6 + zo])
            s = np.interp(g / k, g[1:], sl0[i, e, 1:]); sl[i, e] = (C.COST - C.HOLD) + c * (s - (C.COST - C.HOLD)); sl[i, e, 0] = 0
    v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
    pr = dict(p0, rho=float(p0['rho'] * np.exp(x[10])), kappa=float(p0['kappa'] * np.exp(x[11] * 5))) if p0 else None
    pol = Planner(kit, v, a.obs, probe=pr); pol.ctm = float(np.exp(x[9])) * CTM0; return pol, sl, pr


name = f'cma_N{N}_{a.obs}_{a.tag}'; log = open(os.path.join(HERE, 'logs', name + '.log'), 'w'); t0 = time.time()
es = cma.CMAEvolutionStrategy(np.zeros(dim), a.sig, dict(popsize=a.pop, seed=a.seed + 1, verbose=-9))
for k in range(a.gens):
    X = es.ask(); F = [-evaluate_par(build(x)[0], N, a.obs, a.n, 'train', seed0=800000 + 100 * k + 10000 * a.seed)[0]['reward'] / kit.nt.MUTOT for x in X]
    es.tell(X, F); print(k, 'best %.2f mean %.2f sig %.4f' % (-min(F) * kit.nt.MUTOT, -np.mean(F) * kit.nt.MUTOT, es.sigma), np.round(es.mean, 3).tolist(), round(time.time() - t0), file=log, flush=True)
nev = a.nev or {2: 4000, 10: 2000, 20: 1000, 50: 500}[N]; rec = {}
for nm, x in (('x0', np.zeros(dim)), ('mean', es.mean)):
    pol, sl, pr = build(x); mt, _ = evaluate_par(pol, N, a.obs, nev, 'train', seed0=900000); mv, _ = evaluate_par(pol, N, a.obs, NVAL[N], 'val')
    rec[nm] = dict(x=list(map(float, x)), train_eval=mt['reward'], val=mv['reward'], val_se=mv['reward_se'], probe=pr, ctm=pol.ctm)
    print(nm, json.dumps(rec[nm]), file=log, flush=True)
w = max(rec, key=lambda q: rec[q]['train_eval']); pol, sl, pr = build(np.array(rec[w]['x']))
np.savez_compressed(os.path.join(OUT, name + '.npz'), sl=sl.astype(np.float32), knots=np.array(kn or []), lump=lump, ctm=rec[w]['ctm'], probe=json.dumps(pr))
json.dump(dict(args=vars(a), rec=rec, selected=w, episodes=dict(C.EPISODES), wall=time.time() - t0), open(os.path.join(OUT, name + '.json'), 'w'), indent=1)
log_eps(name); print('done', w, file=log, flush=True)
