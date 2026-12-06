"""Final planner per cell: candidate npz with the best TRAIN evaluation (seed 900000) among FIT and CMA outputs; one val evaluation on the
evaluate.py val episodes under NoClock; paired differences to the stored references (out/refs). Writes out/final/ and out/policy3.json."""
import glob
from par3 import *
CAND = {'N2_full': ['cma_N2_full_ir2', 'fit_N2_full_a'], 'N10_full': ['cma_N10_full_c', 'fit_N10_full_sep2'], 'N20_full': ['cma_N20_full_c', 'fit_N20_full_sep2'],
        'N50_full': ['cma_N50_full_c', 'fit_N50_full_sep2'], 'N2_hidden': ['cma_N2_hidden_c', 'fit_N2_hidden_r0.4_0.1', 'fit_N2_hidden_r0.3_0.1'],
        'N10_hidden': ['cma_N10_hidden_c', 'fit_N10_hidden_h'], 'N20_hidden': ['cma_N20_hidden_c', 'fit_N20_hidden_h'], 'N50_hidden': ['cma_N50_hidden_c', 'fit_N50_hidden_h']}
UB = {2: 803.569435831007, 10: 4827.5, 20: 10065.1, 50: 24732.7}
FD = os.path.join(OUT, 'final'); os.makedirs(FD, exist_ok=True)


def info(nm):
    j = json.load(open(os.path.join(OUT, nm + '.json')))
    if nm.startswith('cma'): return j['rec'][j['selected']]['train_eval'], j['rec'][j['selected']]['probe']
    h = [x for x in j['hist'] if x['it'] == j['best_it']][0]; p = j['args']['probe']
    return h['train_eval'], (json.loads(p) if p else None)


def load(nm, N, obs):
    z = np.load(os.path.join(OUT, nm + '.npz')); sl = z['sl'].astype(float); kn = list(z['knots']) if 'knots' in z.files and len(z['knots']) else None
    kit = Kit(N, bool(z['lump']) if 'lump' in z.files else False, knots=kn); v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2)
    pol = Planner(kit, v, obs, probe=info(nm)[1]); pol.ctm = float(z['ctm']) if 'ctm' in z.files else 1.0
    return pol


def stat(d): return dict(diff=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))))


if __name__ == '__main__':
    cells = sys.argv[1:] or list(CAND); fj = os.path.join(OUT, 'policy3.json'); res = json.load(open(fj)) if os.path.exists(fj) else {}
    for cell in cells:
        N = int(cell[1:].split('_')[0]); obs = cell.split('_')[1]
        cand = {c: info(c)[0] for c in CAND[cell] if os.path.exists(os.path.join(OUT, c + '.json'))}; w = max(cand, key=cand.get)
        m, arr = evaluate_par(load(w, N, obs), N, obs, NVAL[N], 'val'); r = arr['reward']
        np.savez_compressed(os.path.join(FD, cell + '.npz'), reward=r, windows=arr['windows'].astype(np.float32))
        o = dict(selected=w, candidates_train_eval=cand, probe=info(w)[1], n_val=len(r), val=m['reward'], val_se=m['reward_se'], cvar=m['cvar95_unmet20_over_mu'], fill=m['fill_rate'], refs={})
        grp = {}
        for f in sorted(glob.glob(os.path.join(OUT, 'refs', cell + '_*.npz'))):
            nm = os.path.basename(f)[len(cell) + 1:-4]; z = np.load(f); d = stat(r - z['reward'][:len(r)])
            o['refs'][nm] = dict(val=float(z['reward'].mean()), cvar=float(z['cvar']), paired=d); grp.setdefault(nm.split('_s')[0], []).append(z['reward'])
        o['groups'] = {g: dict(n_seeds=len(a), val_mean=float(np.mean(a)), val_seed_min=float(np.mean(a, 1).min()), val_seed_max=float(np.mean(a, 1).max()),
                               paired_vs_seed_avg=stat(r - np.mean(a, 0)), pct=float(100 * (r.mean() / np.mean(a) - 1))) for g, a in grp.items()}
        o['bound'] = UB[N]; o['gap_to_bound_pct'] = float(100 * (1 - r.mean() / UB[N]))
        res[cell] = o; json.dump(res, open(fj, 'w'), indent=1)
        print(cell, w, round(o['val'], 1), {g: (round(x['val_mean'], 1), round(x['paired_vs_seed_avg']['diff'], 1), round(x['paired_vs_seed_avg']['se'], 2), round(x['pct'], 2)) for g, x in o['groups'].items()}, 'gap %.2f%%' % o['gap_to_bound_pct'], flush=True)
    log_eps('final ' + ' '.join(cells))
