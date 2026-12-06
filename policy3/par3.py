"""Process-parallel evaluation on the evaluate.py episodes (same chunk seeds) and train rollouts; counts episodes."""
import multiprocessing as mp
from planner3 import *
from evaluate import metrics, window_unmet, chunk_size
NP = int(os.environ.get('NPROC', '16'))
_G = {}


def _slice(ex, sl):
    return C.Exo(ex.N, ex.loss, ex.D[sl], ex.L[sl], ex.reg[sl], ex.down[sl], None, ex.split, ex.Tw, ex.Ts)


def _ev(job):
    key, N, obs, split, c, lo, hi, kw = job
    pol = _G[key]
    ex = _slice(C.gen(N, chunk_size(N), c, split), slice(lo, hi))
    return C.rollout(NoClock(pol), ex, 0.0, obs)


def evaluate_par(pol, N, obs, n=None, split='val', nproc=None, seed0=0):
    assert split in ('train', 'val', 'dev')
    n = n or NVAL[N]; cs = chunk_size(N); nproc = nproc or NP; jobs = []
    step = max(5, int(np.ceil(n / nproc / (1 if nproc > 1 else 1) / 2)))
    for c in range((n + cs - 1) // cs):
        b = min(cs, n - c * cs)
        for lo in range(0, b, step): jobs.append(('pol', N, obs, split, seed0 + c, lo, min(b, lo + step), {}))
    _G['pol'] = pol
    with mp.get_context('fork').Pool(nproc) as pool: outs = pool.map(_ev, jobs, chunksize=1)
    arr = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
    arr['windows'] = window_unmet(arr['unmet']); C.count(split, n)
    return metrics(arr, N), arr


def log_eps(tag):
    with open(os.path.join(OUT, 'episodes.jsonl'), 'a') as f:
        f.write(json.dumps(dict(tag=tag, time=time.strftime('%F %T'), eps={k: v for k, v in C.EPISODES.items() if v})) + '\n')
    for k in C.EPISODES: C.EPISODES[k] = 0
