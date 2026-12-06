from par3 import *
res = {}
for N, f, n in ((10, 'fit_N10_full_sep2', 1000), (20, 'fit_N20_full_sep2', 500)):
    z = np.load(os.path.join(OUT, f + '.npz')); sl = z['sl'].astype(float); kit = Kit(N); v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2); tabs = kit.tables(v)
    for ch in ((8, 2, 1), (16, 4, 1), (1,), (32, 8, 2, 1), (64, 32, 16, 8, 4, 2, 1), (4, 1)):
        m, _ = evaluate_par(Planner(kit, v, 'full', chunks=ch, tabs=tabs), N, 'full', n, 'train', seed0=900000); res[f'N{N}_{ch}'] = m['reward']; print(N, ch, round(m['reward'], 2), round(m['trans'], 2), flush=True)
json.dump(res, open(os.path.join(OUT, 'chunks.json'), 'w'), indent=1); log_eps('chunks')
