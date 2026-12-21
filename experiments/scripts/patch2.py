import os, re
M = os.path.expanduser('~/scv_route_a/work/main')
def sub(path, old, new, n=1):
    s = open(path).read(); assert s.count(old) == n, (path, old, s.count(old)); open(path, 'w').write(s.replace(old, new))
c = os.path.join(M, 'env/core.py')
sub(c, "'test2': 5, 'test3': 6}", "'test2': 5, 'test3': 6, 'test4': 7}")
sub(c, "    _m = int(VARIANT.get('loss_sd', 1)); LOSS = dict(lo=0, hi=10, slo=1 * _m, shi=3 * _m)\n",
       "    _m = int(VARIANT.get('loss_sd', 1)); LOSS = dict(lo=0, hi=10, slo=1 * _m, shi=3 * _m)\nTOPO = int(VARIANT.get('topo', 0))                # 0 = the frozen network; k > 0 = an independent draw of locations, sizes and hubs\n")
sub(c, "rng = np.random.default_rng(np.random.SeedSequence([MASTER, LINE_ID, 0, N]))", "rng = np.random.default_rng(np.random.SeedSequence([MASTER, LINE_ID, 0, N] + ([TOPO] if TOPO else [])))")
e = os.path.join(M, 'route_a/exp1_eval.py')
sub(e, "    POLS['noprobe_refit'], _ = load(f'cma_N{N}_hidden_n', False)\n",
       "    POLS['noprobe_refit'], _ = load(f'cma_N{N}_hidden_n', False)\n"
       "    _b6 = os.path.join(HERE0, 'out', 'b6_tune.json')\n"
       "    if os.path.exists(_b6):\n"
       "        import pol2b; _j = json.load(open(_b6)); meta['b6'] = _j['params']\n"
       "        _th = json.load(open(os.path.expanduser('~/scv_route_a/work/main/baselines/out/b5_theory.json')))[f'N{N}_k0.0']\n"
       "        POLS['b6'] = pol2b.B6Bel(N, 0.0, _j['params'], _th)\n")
sub(e, "res = dict(variant=C.VARIANT, N=N, n=NE, split=SPLIT, probe=meta['probe'],", "res = dict(variant=C.VARIANT, N=N, n=NE, split=SPLIT, probe=meta['probe'], b6=meta.get('b6'), net=C.net(N).info(),")
sub(e, "res['wall'] = time.time() - t0\n", "res['wall'] = time.time() - t0\n    if 'b6' in POLS: res['probe_minus_b6'] = gain('probe', 'b6'); res['noprobe_refit_minus_b6'] = gain('noprobe_refit', 'b6')\n")
sub(e, "open(os.path.join(HERE0, 'out', 'exp1.json'), 'w')", "open(os.path.join(HERE0, 'out', 'exp1.json' if SPLIT == 'val' else f'exp_{SPLIT}.json'), 'w')")
m = os.path.join(M, 'route_a/make_env.py')
sub(m, "sl = np.zeros((kit.N, kit.nE, kit.Y), np.float32); G0 = int(b[\"G\"])\nfor i in range(kit.N):\n",
       "sl = np.zeros((kit.N, kit.nE, kit.Y), np.float32); G0 = int(b[\"G\"]); Y0 = b[\"sl\"].shape[2]\nfor i in range(kit.N):\n"
       "    j = i if not C.TOPO else int(np.argmin(np.abs(np.log(b[\"s\"]) - np.log(kit.s[i]))))   # new topology: base store of nearest size, stock axis rescaled\n"
       "    yy = np.arange(kit.Y) if not C.TOPO else np.minimum(np.round(np.arange(kit.Y) * b[\"s\"][j] / kit.s[i]).astype(int), Y0 - 1)\n")
sub(m, "        c = [k for k in range(b[\"sl\"].shape[1]) if b[\"r\"][k] == ex.r[e] and b[\"zown\"][i, k] == zo and b[\"m\"][k] - b[\"zown\"][i, k] == o0]\n        sl[i, e] = b[\"sl\"][i, c[0]]\n",
       "        c = [k for k in range(b[\"sl\"].shape[1]) if b[\"r\"][k] == ex.r[e] and b[\"zown\"][j, k] == zo and b[\"m\"][k] - b[\"zown\"][j, k] == o0]\n        sl[i, e] = b[\"sl\"][j, c[0]][yy] if C.TOPO else b[\"sl\"][j, c[0]]\n")
print('patched')
