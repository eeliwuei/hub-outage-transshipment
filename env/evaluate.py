"""One-call evaluation of a policy on KimNet(N, obs, kfrac), plus paired bootstrap and Holm.

    from evaluate import evaluate
    m = evaluate(policy_fn, N=10, obs='hidden', kfrac=0.0)            # 20,000 CRN test episodes
    m, arr = evaluate(policy_fn, 10, 'full', 0.0, split='val', n=2000, return_arrays=True)

Training / tuning code must use split='train' or 'val'. The test split is touched once per final policy.
Episodes are generated in fixed chunks (chunk c uses seed c), so the same (N, split, n) gives the same paths
for every policy, obs and kfrac (common random numbers).
"""
import time
import numpy as np
import core as C

N_TEST = 20_000
WIN = 20


def chunk_size(N):
    return 2000 if N <= 10 else (1000 if N <= 20 else 500)


def run(policy_fn, N, obs, kfrac, split='test', n=N_TEST, loss='persistent', seed0=0):
    """Per-episode arrays over n episodes: reward, components, demand (means per scored period),
    unmet (n, T_SCORE) network unmet per period, wmax (n,) max spell loss."""
    cs = chunk_size(N); outs = []
    for c in range((n + cs - 1) // cs):
        b = min(cs, n - c * cs)
        ex = C.gen(N, cs, seed0 + c, split, loss)
        if b < cs:   # keep chunk paths identical whatever n is: draw the full chunk, use its first b rows
            ex = C.Exo(N, loss, ex.D[:b], ex.L[:b], None if ex.reg is None else ex.reg[:b],
                       None if ex.down is None else ex.down[:b], None if ex.Ldn is None else ex.Ldn[:b], split)
        outs.append(C.rollout(policy_fn, ex, kfrac, obs))
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def window_unmet(unmet, win=WIN):
    B, Ts = unmet.shape
    return unmet[:, :Ts // win * win].reshape(B, -1, win).sum(-1)


def cvar(x, alpha=0.95):
    x = np.sort(np.ravel(x)); k = max(1, int(round((1 - alpha) * x.size)))
    return float(x[-k:].mean())


def metrics(arr, N, loss='persistent'):
    nt = C.net(N); n = len(arr['reward'])
    m = dict(n=n, reward=float(arr['reward'].mean()), reward_se=float(arr['reward'].std(ddof=1) / np.sqrt(n)))
    for k in C.COMPS: m[k] = float(arr[k].mean())
    m['fill_rate'] = float(1 - arr['unmet'].mean(1).sum() / arr['demand'].sum())
    w = window_unmet(arr['unmet'])
    m['cvar95_unmet20_over_mu'] = cvar(w) / nt.MUTOT
    m['mean_unmet20_over_mu'] = float(w.mean() / nt.MUTOT)
    if loss != 'iid':
        f = arr['wmax'] > nt.MUTOT
        m['p_spell_loss_gt_mu'] = float(f.mean()); m['p_spell_se'] = float(f.std(ddof=1) / np.sqrt(n))
    else:
        m['p_spell_loss_gt_mu'] = None; m['p_spell_se'] = None
    m['mu_net'] = nt.MUTOT
    return m


def evaluate(policy_fn, N, obs, kfrac, split='test', n=N_TEST, loss='persistent', return_arrays=False):
    t0 = time.time()
    arr = run(policy_fn, N, obs, kfrac, split, n, loss)
    m = metrics(arr, N, loss)
    m.update(N=N, obs=obs, kfrac=kfrac, split=split, loss=loss, wall_s=round(time.time() - t0, 2),
             episodes_counter=dict(C.EPISODES))
    if return_arrays:
        arr['windows'] = window_unmet(arr['unmet'])
        return m, arr
    return m


# ----------------------------------------------------------------------------- statistics
def paired_bootstrap(a, b, n_boot=10_000, seed=0):
    """Paired (CRN) bootstrap of mean(a - b) over episodes: mean diff, 95% CI, two-sided p-value."""
    d = np.asarray(a, float) - np.asarray(b, float); n = len(d)
    rng = np.random.default_rng(seed); bs = np.empty(n_boot)
    for i in range(0, n_boot, 200):
        idx = rng.integers(0, n, (min(200, n_boot - i), n)); bs[i:i + idx.shape[0]] = d[idx].mean(1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); p = max(p, 1.0 / n_boot)
    # one-sided p for H1: mean(a - b) > 0 (fix envnum-F2: a two-sided p fed to holm() rejects in cells where a is
    # significantly WORSE; use p_greater with holm() when counting cells where a beats b)
    pg = max((bs <= 0).mean(), 1.0 / n_boot)
    return dict(diff=float(d.mean()), lo=float(lo), hi=float(hi), p=float(min(1.0, p)), p_greater=float(pg))


def paired_bootstrap_cvar(wa, wb, n_boot=2000, seed=0, alpha=0.95):
    """Paired bootstrap (resampling episodes) of CVaR95(windows of a) - CVaR95(windows of b); wa, wb (n, n_win)."""
    n = wa.shape[0]; rng = np.random.default_rng(seed); bs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n); bs[i] = cvar(wa[idx], alpha) - cvar(wb[idx], alpha)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return dict(diff=cvar(wa, alpha) - cvar(wb, alpha), lo=float(lo), hi=float(hi))


def holm(pvals, alpha=0.05):
    """Holm step-down; list of booleans (reject) in input order. Sign-blind: pass one-sided p-values
    (paired_bootstrap(...)['p_greater']) when the hypothesis is directional."""
    order = np.argsort(pvals); m = len(pvals); rej = [False] * m
    for k, i in enumerate(order):
        if pvals[i] <= alpha / (m - k): rej[i] = True
        else: break
    return rej
