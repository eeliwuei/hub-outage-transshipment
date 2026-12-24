"""New environments with a lost-sales penalty ('pen'), payment on delivery ('pod') and small hubs in new topologies. usage: make_env2.py NAME JSON. Code from the hy_base tree plus the two patches below."""
import os, sys, json, subprocess
name, var = sys.argv[1], json.loads(sys.argv[2]); N = 10; H = os.path.expanduser('~/scv_route_a/'); SRC = H + 'envs/hy_t10_01/work'; T = H + f'envs/{name}'; assert not os.path.exists(T); os.makedirs(T)
subprocess.check_call(['rsync', '-a', '--exclude', 'out/', '--exclude', 'logs/', '--exclude', 'ckpt*/', '--exclude', '__pycache__', '--exclude', '*.so', SRC, T + '/']); json.dump(dict(var, N=N, name=name), open(T + '/variant.json', 'w')); M = T + '/work/main/'
def sub(f, *ab):
    s = open(M + f).read()
    for a, b, k in ab: assert s.count(a) == k, (f, a, s.count(a)); s = s.replace(a, b)
    open(M + f, 'w').write(s)
sub('env/core.py', ("COST = float(VARIANT.get('cost', COST))", "COST = float(VARIANT.get('cost', COST)); PEN = float(VARIANT.get('pen', PEN))", 1), ("oc = COST * q.sum(1)", "oc = COST * (q * ~ex.down_i[:, t] if VARIANT.get('pod') else q).sum(1)", 1))
sub('policy3/plan3.c', ("int yy = Yi[i];\n      memset(D", "int yy = Yi[i]; double pup = 0;\n      memset(D", 1), ("else { for (int a = 0; a < yy; a++) { U[a]", "else { pup += p; for (int a = 0; a < yy; a++) { U[a]", 1), ("double cur = -BIG;", "\n#ifdef POD\n      const double oc = ORDCOST * pup;\n#else\n      const double oc = ORDCOST;\n#endif\n      ocv[i] = oc; double cur = -BIG;", 1),
    ("Uc[a] - ORDCOST * a", "Uc[a] - oc * a", 1), ("vi[a + L] + ORDCOST * a", "vi[a + L] + oc * a", 1), ("double v = -ORDCOST * qq;", "double v = -ocv[i] * qq;", 1), ("vi[yi + L] + ORDCOST * yi", "vi[yi + L] + ocv[i] * yi", 1), ("  i64 tot = 0;\n", "  i64 tot = 0; double ocv[256];\n", 1))
P = M + 'policy3'; [os.makedirs(d, exist_ok=True) for d in (P + '/out', P + '/logs', M + 'route_a/out')]
subprocess.check_call(['gcc', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-shared', '-fPIC', f"-DORDCOST={float(var.get('cost', 10.0))}"] + (['-DPOD'] if var.get('pod') else []) + ['plan3.c', '-o', 'libplan3.so', '-lm'], cwd=P)
s = open(H + 'work/main/route_a/make_env.py').read(); i = s.index("code = f'''") + len("code = f'''"); code = s[i:s.index("'''", i)]; W = H + 'work'
code = eval("f'''" + code + "'''", dict(os=os, SRC=W, N=N)); subprocess.check_call([sys.executable, '-c', code], cwd=P)
