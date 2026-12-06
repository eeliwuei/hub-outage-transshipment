"""scan probe rules for a fixed V on the fixed TRAIN set (seed 900000)"""
from par3 import *
N = int(sys.argv[1]); f = sys.argv[2]; z = np.load(f); sl = z['sl'].astype(float); kit = Kit(N, bool(z['lump']) if 'lump' in z.files else False)
v = np.cumsum(np.concatenate([np.zeros_like(sl[:, :, :1]), sl[:, :, 1:]], 2), 2); tabs = kit.tables(v)
nev = {2: 4000, 10: 1500, 20: 600, 50: 300}[N]; res = []
for rho in [float(x) for x in sys.argv[3].split(',')]:
    for form, kap, tau in [('lin', 1e6, 0.0), ('lin', 1e6, 0.1), ('lin', 1e6, 0.3), ('ent', 1.0, 0), ('ent', 3.0, 0), ('ent', 8.0, 0)]:
        pr = dict(rho=rho, kappa=kap, tau=tau, form=form); m, _ = evaluate_par(Planner(kit, v, 'hidden', probe=pr, tabs=tabs), N, 'hidden', nev, 'train', seed0=900000)
        res.append(dict(probe=pr, train=m['reward'], se=m['reward_se'])); print(pr, round(m['reward'], 2), flush=True)
m, _ = evaluate_par(Planner(kit, v, 'hidden', tabs=tabs), N, 'hidden', nev, 'train', seed0=900000); res.append(dict(probe=None, train=m['reward'])); print('none', m['reward'])
json.dump(res, open(os.path.join(OUT, f'probe_scan_N{N}.json'), 'w'), indent=1); log_eps(f'probe_scan N{N}')
