"""Train one S-HDPO v2 policy (or ablation) on one cell. Train split for gradients, val split for selection.
Never touches test / test2 (test2_eval.py does that once per final policy).

  python train2.py --N 10 --obs full --seed 0 [--variant full|R1|R2|R3|R4] [--lr 0.01] [--iters K] [--tag T]

Recipe (round-1 train.py safeguards, round-2 plan Sec. 4): pathwise gradients through env_torch on FULL-length
train episodes (52 warm-up + 260 scored), fresh CRN batch from the train split per iteration, loss = -mean reward /
mu_net, Adam with cosine decay to 0.1x, global grad-norm clip 10, spike guard (skip step if norm non-finite or > 30x
running median of the last 20), per-path clip of the state adjoint d loss / d I_t at 2 x 52 sqrt(N) / (B Ts mu_net),
Polyak averaging (0.98) over the second half. Budget: 3x the round-1 training EPISODES per run (each now 2.6x longer).
Checkpoints every iters/NCHECK iterations (= a fixed number of episodes); candidates = iterates at checkpoints
(checkpoint 0 = the anchor for the anchored variants) + Polyak averages after the half; selection = best val reward.
Every simulated episode is counted (core.EPISODES, per split).
"""
import os, sys, json, time, argparse, math
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model2 as M2
import core as C
from env_torch import rollout_torch
from evaluate import evaluate
import r1_model as R1M

# round-1 per-run episodes: N<=10 256x150, N20 192x120, N50 128x100 -> x3
DEF = {2: dict(B=256, iters=450), 10: dict(B=256, iters=450), 20: dict(B=192, iters=360), 50: dict(B=128, iters=300)}
NVAL = {2: 4000, 10: 2000, 20: 2000, 50: 1000}     # = baselines tune_heur.n_val = check_anchor.py


def build(N, obs, kf, variant, seed, probe=0.0):
    if variant == 'R1':
        m = R1M.SHDPO(N, obs, kf, '', probe=probe, seed=seed)
        m.gate_learn = obs == 'full'
        if m.filt is not None:
            m.beliefgrad = True; m.filt.grad = True
        return m, R1M.NumpyPolicy(m)
    m = M2.Anchored(N, obs, kf, variant, seed=seed)
    return m, M2.NumpyPolicy(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--N', type=int); ap.add_argument('--obs'); ap.add_argument('--kf', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--variant', default='full')
    ap.add_argument('--iters', type=int, default=None); ap.add_argument('--B', type=int, default=None)
    ap.add_argument('--lr', type=float, default=None); ap.add_argument('--nval', type=int, default=None)
    ap.add_argument('--ncheck', type=int, default=10); ap.add_argument('--tag', default=None)
    ap.add_argument('--outdir', default='runs'); ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    d = DEF[a.N]; B = a.B or d['B']; iters = a.iters or d['iters']; nval = a.nval or NVAL[a.N]
    lr = a.lr if a.lr is not None else (0.03 if a.variant == 'R1' else 0.01)
    tag = a.tag or f"N{a.N}_{a.obs}_k{a.kf}_{a.variant}_s{a.seed}"
    odir = os.path.join(HERE, 'out', a.outdir); os.makedirs(odir, exist_ok=True)
    os.makedirs(os.path.join(HERE, 'ckpt'), exist_ok=True)
    t0 = time.time(); mu_net = C.net(a.N).MUTOT; Tw, Ts = C.T_WARM, C.T_SCORE
    log = dict(tag=tag, args=vars(a), B=B, iters=iters, lr=lr, nval=nval, Tw=Tw, Ts=Ts, curve=[], probe=None,
               status='running', host=os.uname()[1])
    jpath = os.path.join(odir, tag + '.json')

    def dump():
        log['wall_s'] = time.time() - t0; log['episodes'] = dict(C.EPISODES)
        json.dump(log, open(jpath, 'w'), indent=1)

    probe = 0.0
    if a.variant == 'R1' and a.obs == 'hidden':          # round-1 probe choice, 1000 train episodes
        res = {}
        for pi in (0.0, 0.15, 0.3):
            m0, pol = build(a.N, a.obs, a.kf, 'R1', a.seed, pi); rs = []
            for c in range(2):
                ex = C.gen(a.N, 500, 10 ** 6 + c, 'train')
                rs.append(C.rollout(pol, ex, a.kf, a.obs)['reward'])
            res[str(pi)] = float(np.concatenate(rs).mean())
        probe = float(max(res, key=res.get)); log['probe'] = dict(choice=probe, train_reward=res)
    model, npol = build(a.N, a.obs, a.kf, a.variant, a.seed, probe)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * k / iters)))
    avg = None; gnh = []; skipped = 0
    checks = sorted(set([0] + [int(round(iters * k / a.ncheck)) for k in range(1, a.ncheck + 1)]))
    best = None; ep_train = 0; ep_periods = 0; hist = []

    def snapshot(sd, which, it):
        nonlocal best
        cur = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(sd)
        m, arr = evaluate(npol, a.N, a.obs, a.kf, split='val', n=nval, return_arrays=True)
        model.load_state_dict(cur)
        rec = dict(it=it, which=which, train_episodes=ep_train, train_episode_periods=ep_periods,
                   val_reward=m['reward'], val_se=m['reward_se'], val_cvar=m['cvar95_unmet20_over_mu'],
                   val_fill=m['fill_rate'], val_trans=m['trans'], wall_s=time.time() - t0)
        if it == 0: rec['val_arr_sha'] = float(np.sum(arr['reward'] * np.arange(1, len(arr['reward']) + 1)))
        log['curve'].append(rec)
        if best is None or m['reward'] > best[0]:
            best = (m['reward'], rec, {k: t.clone() for k, t in sd.items()})
            # best-so-far state, so that an interrupted run keeps its val-selected policy (reported as not finished)
            torch.save(dict(state=best[2], N=a.N, obs=a.obs, kf=a.kf, variant=a.variant, probe=probe, seed=a.seed, tag=tag,
                            partial=True, rec=rec), os.path.join(HERE, 'ckpt', tag + '.partial.pt'))
        print(f"[{tag}] it {it} {which} val {m['reward']:.3f} (se {m['reward_se']:.2f}) cvar {m['cvar95_unmet20_over_mu']:.2f} "
              f"train_ep {ep_train} t {time.time() - t0:.0f}s", flush=True)
        dump()

    for it in range(iters + 1):
        if it in checks:
            snapshot(model.state_dict(), 'iterate', it)
            if avg is not None and it > 0: snapshot(avg, 'polyak', it)
        if it == iters: break
        ex = C.gen(a.N, B, 7_000_000 + a.seed * 100_000 + it, 'train', Tw=Tw, Ts=Ts)
        model.glim = 2.0 * 52.0 * math.sqrt(a.N) / (B * Ts * mu_net)
        out = rollout_torch(model, ex, a.kf, a.obs)
        model.glim = None
        ep_train += B; ep_periods += B * (Tw + Ts)
        loss = -out['reward'].mean() / mu_net
        opt.zero_grad(); loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1e30))
        med = np.median(gnh[-20:]) if len(gnh) >= 5 else None
        if not np.isfinite(gn) or (med is not None and gn > 30 * med):
            skipped += 1; opt.zero_grad()
        else:
            torch.nn.utils.clip_grad_norm_(params, 10.0); opt.step()
        gnh.append(gn if np.isfinite(gn) else 1e30)
        sched.step()
        if it >= iters // 2:
            sd = model.state_dict()
            if avg is None: avg = {k: v.clone() for k, v in sd.items()}
            else:
                for k in avg:
                    if avg[k].dtype.is_floating_point: avg[k].mul_(0.98).add_(sd[k], alpha=0.02)
        hist.append(dict(it=it, R=float(out['reward'].mean()), gn=gn))
        if it % 10 == 0:
            print(f"[{tag}] it {it} train R {float(out['reward'].mean()):.2f} gn {gn:.3g} t {time.time() - t0:.0f}s", flush=True)
            log['train_hist'] = hist; log['train_episodes'] = ep_train; dump()
    model.load_state_dict(best[2])
    torch.save(dict(state=best[2], N=a.N, obs=a.obs, kf=a.kf, variant=a.variant, probe=probe, seed=a.seed, tag=tag),
               os.path.join(HERE, 'ckpt', tag + '.pt'))
    log.update(status='finished', selected=best[1], skipped_steps=skipped, train_hist=hist,
               train_episodes=ep_train, train_episode_periods=ep_periods)
    dump()
    print(f"[{tag}] done selected {best[1]['it']} {best[1]['which']} val {best[1]['val_reward']:.3f}", flush=True)


if __name__ == '__main__':
    main()
