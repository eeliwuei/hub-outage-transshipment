from par3 import *
import dp2
tabs = np.load(os.path.join(MAIN, 'env/out/dp2_k0.0_N400_Q300_S60_tables.npz')); pol = dp2.TablePolicy({k: tabs[k] for k in tabs.files})
m, arr = evaluate_par(pol, 2, 'full', 4000, 'val'); print(m['reward'], m['reward_se'])
np.savez_compressed(os.path.join(OUT, 'refs', 'N2_full_DPopt.npz'), reward=arr['reward'], cvar=m['cvar95_unmet20_over_mu'], fill=m['fill_rate']); log_eps('n2opt')
