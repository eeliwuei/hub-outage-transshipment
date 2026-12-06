"""Train one S-HDPO policy (or an ablation) on one cell.  Train split for gradients and the probe choice, val split
for model selection and learning curves.  Never touches test.

  python train.py --N 10 --obs full --kf 0.0 --seed 0 [--abl nolund|nokern|nobelief|notrans|nocvar] [--beta 8.0]

Recipe (reused from an earlier project, TIDE: Adam lr 0.03 with cosine decay, global gradient-norm clip 10,
spike guard (skip a step whose gradient norm is non-finite or > 30x the running median), Polyak averaging of
the iterates over the second half (0.98), dual ascent on the risk multiplier, per-path clipping of the
state adjoint (here: of d loss / d I_t, capped at 2 x the economic bound 52 sqrt(N) / (B Ts mu_net); without it
the pilots diverged, gradient norms up to 1e16)).  Not reused: tilted path mixture (TIDE targets rare-event
risk; here the objective is mean reward), val calibration of a scalar.

Training episodes are shorter than evaluation episodes (20 warm-up + 100 scored periods, fresh CRN batch each
iteration).  Every simulated episode is counted (core.EPISODES) and the episode-periods are reported.
"""
import os, sys, json, time, argparse, math
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'env'))
import core as C
from env_torch import rollout_torch
from evaluate import evaluate, window_unmet
import model as M

DEF = {2: dict(B=256, iters=150, nval=2000), 5: dict(B=256, iters=150, nval=2000),
       10: dict(B=256, iters=150, nval=2000), 20: dict(B=192, iters=120, nval=1000),
       50: dict(B=128, iters=100, nval=500)}


def val_eval(model, N, obs, kf, n):
    pol = M.NumpyPolicy(model)
    m, arr = evaluate(pol, N, obs, kf, split='val', n=n, return_arrays=True)
    return dict(reward=m['reward'], se=m['reward_se'], cvar=m['cvar95_unmet20_over_mu'], fill=m['fill_rate'],
                trans=m['trans'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--N', type=int); ap.add_argument('--obs'); ap.add_argument('--kf', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--abl', default='')
    ap.add_argument('--beta', type=float, default=None); ap.add_argument('--iters', type=int, default=None)
    ap.add_argument('--B', type=int, default=None); ap.add_argument('--lr', type=float, default=0.03)
    ap.add_argument('--nval', type=int, default=None); ap.add_argument('--tag', default=None)
    ap.add_argument('--Tw', type=int, default=20); ap.add_argument('--Ts', type=int, default=100)
    ap.add_argument('--noclip', action='store_true')
    ap.add_argument('--beliefgrad', type=int, default=1); ap.add_argument('--gate', default='auto')
    ap.add_argument('--threads', type=int, default=2); ap.add_argument('--ncheck', type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    d = DEF[a.N]; B = a.B or d['B']; iters = a.iters or d['iters']; nval = a.nval or d['nval']
    tag = a.tag or f"N{a.N}_{a.obs}_k{a.kf}_{a.abl or 'full'}{'' if a.beta is None else '_b%g' % a.beta}_s{a.seed}"
    os.makedirs(os.path.join(HERE, 'out', 'runs'), exist_ok=True); os.makedirs(os.path.join(HERE, 'ckpt'), exist_ok=True)
    t0 = time.time(); nt = C.net(a.N); mu_net = nt.MUTOT
    log = dict(tag=tag, args=vars(a), B=B, iters=iters, nval=nval, curve=[], probe=None, status='running')
    jpath = os.path.join(HERE, 'out', 'runs', tag + '.json')

    def dump():
        log['wall_s'] = time.time() - t0; log['episodes'] = dict(C.EPISODES)
        json.dump(log, open(jpath, 'w'), indent=1)

    # ---- probe level (hidden obs): chosen on 1000 train episodes with the initial policy
    probe = 0.0
    if a.obs == 'hidden':
        res = {}
        for pi in (0.0, 0.15, 0.3):
            m0 = M.SHDPO(a.N, a.obs, a.kf, a.abl, probe=pi, seed=a.seed)
            pol = M.NumpyPolicy(m0); rs = []
            for c in range(max(1, 1000 // 500)):
                ex = C.gen(a.N, 500, 10 ** 6 + c, 'train')
                rs.append(C.rollout(pol, ex, a.kf, a.obs)['reward'])
            res[str(pi)] = float(np.concatenate(rs).mean())
        probe = float(max(res, key=res.get)); log['probe'] = dict(choice=probe, train_reward=res)
    model = M.SHDPO(a.N, a.obs, a.kf, a.abl, probe=probe, seed=a.seed)
    if a.gate == 'auto': a.gate = 'learn' if a.obs == 'full' else 'fixed'
    model.gate_learn = a.gate == 'learn'
    if model.filt is not None:
        model.beliefgrad = bool(a.beliefgrad); model.filt.grad = bool(a.beliefgrad)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * k / iters)))
    avg = None; lam = 0.0; gnh = []; skipped = 0; cv_ema = None
    checks = sorted(set([0] + [int(round(iters * k / a.ncheck)) for k in range(1, a.ncheck + 1)]))
    best = None; ep_train = 0; ep_periods = 0
    hist = []

    def snapshot(state_dict, which, it):
        nonlocal best
        cur = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state_dict)
        v = val_eval(model, a.N, a.obs, a.kf, nval)
        model.load_state_dict(cur)
        rec = dict(it=it, which=which, train_episodes=ep_train, train_episode_periods=ep_periods,
                   val_episodes_total=C.EPISODES['val'], **v, wall_s=time.time() - t0)
        log['curve'].append(rec)
        feas = a.beta is None or v['cvar'] <= a.beta
        key = (feas, v['reward'] if feas else -v['cvar'])
        if best is None or key > best[0]:
            best = (key, rec, {k: t.clone() for k, t in state_dict.items()})
        print(f"[{tag}] it {it} {which} val {v['reward']:.2f} (se {v['se']:.2f}) cvar {v['cvar']:.2f} "
              f"train_ep {ep_train} t {time.time() - t0:.0f}s", flush=True)
        dump()

    for it in range(iters + 1):
        if it in checks:
            snapshot(model.state_dict(), 'iterate', it)
            if avg is not None and it > 0:
                snapshot(avg, 'polyak', it)
        if it == iters: break
        ex = C.gen(a.N, B, a.seed * 100000 + it, 'train', Tw=a.Tw, Ts=a.Ts)
        model.glim = None if a.noclip else 2.0 * 52.0 * math.sqrt(a.N) / (B * a.Ts * mu_net)
        out = rollout_torch(model, ex, a.kf, a.obs)
        model.glim = None
        ep_train += B; ep_periods += B * (a.Tw + a.Ts)
        R = out['reward'].mean() / mu_net
        loss = -R
        cv = None
        if a.beta is not None and a.abl != 'nocvar':
            W = out['unmet'][:, :a.Ts // 20 * 20].reshape(B, -1, 20).sum(-1).reshape(-1) / mu_net
            tq = torch.quantile(W.detach(), 0.95)
            cv = tq + torch.relu(W - tq).mean() / 0.05
            loss = loss + lam * (cv - a.beta) / 10.0
        opt.zero_grad(); loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1e30))
        med = np.median(gnh[-20:]) if len(gnh) >= 5 else None
        if not np.isfinite(gn) or (med is not None and gn > 30 * med):
            skipped += 1; opt.zero_grad()
        else:
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
        gnh.append(gn if np.isfinite(gn) else 1e30)
        sched.step()
        if cv is not None:
            c = float(cv); cv_ema = c if cv_ema is None else 0.9 * cv_ema + 0.1 * c
            lam = max(0.0, lam + 0.05 * (cv_ema - a.beta))
        if it >= iters // 2:
            sd = model.state_dict()
            if avg is None: avg = {k: v.clone() for k, v in sd.items()}
            else:
                for k in avg:
                    if avg[k].dtype.is_floating_point: avg[k].mul_(0.98).add_(sd[k], alpha=0.02)
        hist.append(dict(it=it, R=float(out['reward'].mean()), gn=gn, lam=lam, cv=None if cv is None else float(cv)))
        if it % 10 == 0:
            print(f"[{tag}] it {it} train R {float(out['reward'].mean()):.2f} gn {gn:.3g} lam {lam:.3f} "
                  f"cv {cv_ema} t {time.time() - t0:.0f}s", flush=True)
    model.load_state_dict(best[2])
    torch.save(dict(state=best[2], N=a.N, obs=a.obs, kf=a.kf, abl=a.abl, probe=probe, seed=a.seed, gate=a.gate,
                    beliefgrad=a.beliefgrad),
               os.path.join(HERE, 'ckpt', tag + '.pt'))
    log.update(status='finished', selected=best[1], skipped_steps=skipped, train_hist=hist,
               train_episodes=ep_train, train_episode_periods=ep_periods,
               final_params=dict(beta_k=float(model.beta_k), beta_c=float(model.beta_c)))
    dump()
    print(f"[{tag}] done selected {best[1]['it']} {best[1]['which']} val {best[1]['reward']:.2f}", flush=True)


if __name__ == '__main__':
    main()
