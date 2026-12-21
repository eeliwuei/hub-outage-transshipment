"""Build a self-contained code tree for one environment variant.  usage: python make_env.py NAME '{"rec":0.2}'
Tree: ~/scv_route_a/envs/NAME/{variant.json, work/...}.  The planner starts from the base table mapped onto the variant's
exogenous states (same regime, same own-hub status, nearest share of other hubs down)."""
import os, sys, json, subprocess
name, var = sys.argv[1], json.loads(sys.argv[2]); N = int(var.pop('N', 10))
SRC = os.path.expanduser('~/scv_route_a/work'); T = os.path.expanduser(f'~/scv_route_a/envs/{name}')
os.makedirs(T, exist_ok=True)
subprocess.check_call(['rsync', '-a', '--exclude', 'out/', '--exclude', 'logs/', '--exclude', 'ckpt*/', '--exclude', '__pycache__', '--exclude', '*.orig',
                       '--exclude', '*.so', SRC, T + '/'])
json.dump(dict(var, N=N, name=name), open(os.path.join(T, 'variant.json'), 'w'))
P3 = os.path.join(T, 'work', 'main', 'policy3')
for d in ('out', 'logs'): os.makedirs(os.path.join(P3, d), exist_ok=True)
os.makedirs(os.path.join(T, 'work', 'main', 'route_a', 'out'), exist_ok=True)
subprocess.check_call(['gcc', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-shared', '-fPIC', f"-DORDCOST={float(var.get('cost', 10.0))}",
                       'plan3.c', '-o', 'libplan3.so', '-lm'], cwd=P3)
code = f'''
from planner3 import *
b = np.load({os.path.join(SRC, "main", "route_a", f"base_init_N{N}.npz")!r}); kit = Kit({N}); ex = kit.ex
sl = np.zeros((kit.N, kit.nE, kit.Y), np.float32); G0 = int(b["G"]); Y0 = b["sl"].shape[2]
for i in range(kit.N):
    j = i if not C.TOPO else int(np.argmin(np.abs(np.log(b["s"]) - np.log(kit.s[i]))))   # new topology: base store of nearest size, stock axis rescaled
    yy = np.arange(kit.Y) if not C.TOPO else np.minimum(np.round(np.arange(kit.Y) * b["s"][j] / kit.s[i]).astype(int), Y0 - 1)
    for e in range(kit.nE):
        zo = int(kit.zown[i, e]); oth = (int(ex.m[e]) - zo) / max(kit.G - 1, 1); o0 = int(round(oth * (G0 - 1)))
        c = [k for k in range(b["sl"].shape[1]) if b["r"][k] == ex.r[e] and b["zown"][j, k] == zo and b["m"][k] - b["zown"][j, k] == o0]
        sl[i, e] = b["sl"][j, c[0]][yy] if C.TOPO else b["sl"][j, c[0]]
np.savez_compressed(os.path.join(OUT, "init.npz"), sl=sl, knots=np.array([]), lump=False)
print("env", C.VARIANT, "G", kit.G, "nE", kit.nE, "REC", C.REC, "COST", C.COST, "CT", round(float(kit.nt.CT.mean()), 3), "LS", kit.LS.tolist())
'''
subprocess.check_call([sys.executable, '-c', code], cwd=P3)
