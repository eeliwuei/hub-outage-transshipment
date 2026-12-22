import re,sys
s=open(sys.argv[1]).read()
i=s.index("    json.dump(res, open(")
s=s[:i]+"""    import sys as _s; name = os.path.basename(os.path.abspath(os.path.join(HERE0, '..', '..', '..'))); D = os.path.expanduser('~/scv_route_a/arrays_env'); os.makedirs(D, exist_ok=True)
    np.savez_compressed(f'{D}/{name}.npz', **{f'{t}|{k}': arr[t][k].astype(np.float32 if k != 'reward' else float) for t in arr for k in ('reward', 'order_down', 'trans', 'pen')})
    old = json.load(open(os.path.join(HERE0, 'out', 'exp1.json' if SPLIT == 'val' else f'exp_{SPLIT}.json')))
    print(name, {t: (round(float(arr[t]['reward'].mean()), 2), round(float(arr[t]['reward'].mean()) - old['cells'][t]['reward'], 6)) for t in arr}, flush=True)
"""
open(sys.argv[2],'w').write(s)
