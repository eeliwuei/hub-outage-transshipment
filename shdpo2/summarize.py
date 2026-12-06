"""Collect S-HDPO v2 results -> out/shdpo2.json, out/curves_*.png, out/results_tables.md (tables for RESULTS2.md).
Every number comes from files under out/ written by train2.py, test2_eval.py, longrun2.py, m1.py, check_*.py."""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt


def J(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def get(r, a, b=None):
    x = r.get(a)
    if b is None:
        return x
    return x.get(b) if isinstance(x, dict) else None


PRIMARY = [(N, o) for N in (10, 20, 50) for o in ("full", "hidden")] + [(2, "full"), (2, "hidden")]
ABL = [(N, o, v) for v in ("R1", "R2", "R3", "R4") for N in (10, 20) for o in ("full", "hidden") if not (v == "R3" and o == "full")]
jobs = [(N, o, "full", s) for (N, o) in PRIMARY for s in range(5)] + [(N, o, v, s) for (N, o, v) in ABL for s in range(3)]

runs = {}
for (N, o, v, s) in jobs:
    tag = f"N{N}_{o}_k0.0_{v}_s{s}"
    L = J(os.path.join(OUT, "runs", tag + ".json")); T = J(os.path.join(OUT, "test2", tag + ".json"))
    LR = J(os.path.join(OUT, "longrun", tag + ".json"))
    r = dict(tag=tag, N=N, obs=o, variant=v, seed=s, status="not started" if L is None else L["status"])
    if L is not None:
        cur = L["curve"]; c0 = [c for c in cur if c["it"] == 0 and c["which"] == "iterate"]
        r.update(iters_planned=L["iters"], B=L["B"], lr=L["lr"], nval=L["nval"], wall_s=L.get("wall_s"),
                 train_episodes=L.get("train_episodes", 0), episodes_counter=L.get("episodes"),
                 val_it0=c0[0]["val_reward"] if c0 else None,
                 curve=[dict(it=c["it"], which=c["which"], train_episodes=c["train_episodes"], val=c["val_reward"],
                             val_se=c["val_se"], cvar=c["val_cvar"]) for c in cur],
                 skipped_steps=L.get("skipped_steps"), probe=L.get("probe"))
        best = max(cur, key=lambda c: c["val_reward"]) if cur else None
        sel = L.get("selected") or best
        if sel:
            r["selected"] = dict(it=sel["it"], which=sel["which"], train_episodes=sel["train_episodes"],
                                 val=sel["val_reward"], val_se=sel["val_se"])
        if L.get("train_hist"):
            th = L["train_hist"]
            r["train_R_first10"] = float(np.mean([h["R"] for h in th[:10]]))
            r["train_R_last10"] = float(np.mean([h["R"] for h in th[-10:]]))
    if T is not None and T.get("status") == "finished":
        r["test2"] = {k: T[k] for k in ("reward", "reward_se", "cvar95_unmet20_over_mu", "fill_rate", "p_spell_loss_gt_mu",
                                        "trans", "test2_episodes", "test2_wall_s") if k in T}
    elif T is not None:
        r["test2"] = dict(status=T.get("status"))
    if LR is not None:
        r["longrun_dev"] = {k: LR[k] for k in ("n", "E260", "E260_se", "E2600", "E2600_se", "diff", "diff_se", "dev_episodes")}
    runs[tag] = r


def cellstat(rs, key):
    xs = [key(r) for r in rs]; xs = [x for x in xs if x is not None]
    if not xs:
        return dict(mean=None, sd=None, n=0)
    return dict(mean=float(np.mean(xs)), sd=float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0, n=len(xs))


cells = {}
for (N, o) in PRIMARY:
    rs = [runs[f"N{N}_{o}_k0.0_full_s{s}"] for s in range(5)]
    cells[f"N{N}_{o}"] = dict(val_it0=cellstat(rs, lambda r: r.get("val_it0")),
                              val_sel=cellstat(rs, lambda r: get(r, "selected", "val")),
                              val_sel_minus_it0=cellstat(rs, lambda r: (get(r, "selected", "val") - r["val_it0"]) if r.get("selected") and r.get("val_it0") is not None else None),
                              test2=cellstat(rs, lambda r: get(r, "test2", "reward")),
                              finished=sum(r["status"] == "finished" for r in rs),
                              n_selected_anchor=sum(1 for r in rs if get(r, "selected", "it") == 0))
abl = {}
for (N, o, v) in ABL:
    rs = [runs[f"N{N}_{o}_k0.0_{v}_s{s}"] for s in range(3)]
    fr = [runs[f"N{N}_{o}_k0.0_full_s{s}"] for s in range(3)]
    d = []
    for a_, b_ in zip(rs, fr):
        if get(a_, "test2", "reward") is not None and get(b_, "test2", "reward") is not None:
            ra = np.load(os.path.join(OUT, "test2_arrays", a_["tag"] + ".npz"))["reward"]
            rb = np.load(os.path.join(OUT, "test2_arrays", b_["tag"] + ".npz"))["reward"]
            dd = ra - rb
            d.append(dict(seed=a_["seed"], diff=float(dd.mean()), se=float(dd.std(ddof=1) / np.sqrt(len(dd)))))
    abl[f"N{N}_{o}_{v}"] = dict(val_sel=cellstat(rs, lambda r: get(r, "selected", "val")),
                                test2=cellstat(rs, lambda r: get(r, "test2", "reward")),
                                finished=sum(r["status"] == "finished" for r in rs), test2_minus_full_same_seed=d,
                                mean_test2_minus_full=float(np.mean([x["diff"] for x in d])) if d else None)

ep = dict(train=0, val=0, test2=0, dev=0)
for r in runs.values():
    c = r.get("episodes_counter") or {}
    ep["train"] += c.get("train", 0); ep["val"] += c.get("val", 0)
    if isinstance(r.get("test2"), dict):
        ep["test2"] += r["test2"].get("test2_episodes", 0)
    if r.get("longrun_dev"):
        ep["dev"] += r["longrun_dev"]["dev_episodes"]
pre = dict(m1_brute={}, timing={}, check_anchor_val=0, check_fastfilter_val=0)
for N in (10, 20):
    b = J(os.path.join(OUT, f"m1_brute_N{N}.json"))
    if b:
        pre["m1_brute"][f"N{N}"] = b["episodes"]
for fn in glob.glob(os.path.join(OUT, "timing", "*.json")):
    t = J(fn); pre["timing"][os.path.basename(fn)[:-5]] = t["episodes"]
ca = J(os.path.join(OUT, "check_anchor.json")) or {}
pre["check_anchor_val"] = int(sum(3 * v["n"] for v in ca.values()))
cf = J(os.path.join(OUT, "check_fastfilter.json")) or {}
pre["check_fastfilter_val"] = int(sum(v["episodes"] for v in cf.values() if isinstance(v, dict)))
dead = {}
for fn in sorted(glob.glob(os.path.join(OUT, "runs_dead_attempt1", "*.json"))):
    t = J(fn); dead[t["tag"]] = dict(train=t["episodes"]["train"], val=t["episodes"]["val"], status="killed (not finished), restarted",
                                     wall_s=t.get("wall_s"), note="counts as last dumped (it 10); the run died before it 20, so train <= 2560")
pre["dead_attempt1"] = dead
tot = dict(ep)
for v in dead.values():
    tot["train"] += v["train"]; tot["val"] += v["val"]
for v in pre["m1_brute"].values():
    tot["train"] += v["train"]; tot["val"] += v["val"]
for v in pre["timing"].values():
    tot["train"] += v["train"]; tot["val"] += v["val"]
tot["val"] += pre["check_anchor_val"] + pre["check_fastfilter_val"]
m1 = J(os.path.join(OUT, "m1_check.json")) or {}
res = dict(runs=runs, primary_cells=cells, ablations=abl, episodes_runs=ep, episodes_pre=pre, episodes_total=tot,
           m1_verdict=m1.get("verdict"), m1_used=m1.get("m1_used"), m1_buffer_used=m1.get("used"),
           wall_s_total_runs=float(sum(r.get("wall_s") or 0 for r in runs.values())))
json.dump(res, open(os.path.join(OUT, "shdpo2.json"), "w"), indent=1)

for (N, o) in PRIMARY:
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for s in range(5):
        r = runs[f"N{N}_{o}_k0.0_full_s{s}"]
        if not r.get("curve") or r.get("val_it0") is None:
            continue
        it = [c for c in r["curve"] if c["which"] == "iterate"]; pk = [c for c in r["curve"] if c["which"] == "polyak"]
        ln, = ax.plot([c["train_episodes"] for c in it], [c["val"] - r["val_it0"] for c in it], "-o", ms=2, label=f"s{s}")
        if pk:
            ax.plot([c["train_episodes"] for c in pk], [c["val"] - r["val_it0"] for c in pk], ":", lw=1, color=ln.get_color())
    ax.axhline(0, color="k", lw=.5); ax.set_xlabel("train episodes"); ax.set_ylabel("val reward - anchor")
    ax.set_title(f"N={N} {o} (solid iterate, dotted Polyak)", fontsize=9); ax.legend(fontsize=6); fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"curves_N{N}_{o}.png"), dpi=110); plt.close(fig)


def f(x, d=1):
    return "-" if x is None else f"{x:.{d}f}"


L = ["## Per-seed table (primary cells and N=2, kfrac 0)", "",
     "| cell | seed | status | sel it/which | train ep sel/total | val anchor (it0) | val sel | val sel-anchor | test2 reward (se) | test2 CVaR95/mu | test2 fill | wall h |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for (N, o) in PRIMARY:
    for s in range(5):
        r = runs[f"N{N}_{o}_k0.0_full_s{s}"]; sl = r.get("selected") or {}; t2 = r.get("test2") or {}
        dv = f(sl["val"] - r["val_it0"]) if sl and r.get("val_it0") is not None else "-"
        L.append(f"| N{N} {o} | {s} | {r['status']} | {sl.get('it', '-')}/{sl.get('which', '-')} | "
                 f"{sl.get('train_episodes', '-')}/{r.get('train_episodes', '-')} | {f(r.get('val_it0'))} | {f(sl.get('val'))} | {dv} | "
                 f"{f(t2.get('reward'))} ({f(t2.get('reward_se'), 2)}) | {f(t2.get('cvar95_unmet20_over_mu'), 3)} | "
                 f"{f(t2.get('fill_rate'), 4)} | {f((r.get('wall_s') or 0) / 3600, 2)} |")
L += ["", "## Ablations (3 seeds; test2 paired difference to the full method of the same seed, common random numbers)", "",
      "| cell | variant | seed | status | sel it/which | val it0 | val sel | test2 reward (se) | test2 - full, same seed (se) |",
      "|---|---|---|---|---|---|---|---|---|"]
for (N, o, v) in ABL:
    dd = {x["seed"]: x for x in abl[f"N{N}_{o}_{v}"]["test2_minus_full_same_seed"]}
    for s in range(3):
        r = runs[f"N{N}_{o}_k0.0_{v}_s{s}"]; sl = r.get("selected") or {}; t2 = r.get("test2") or {}; x = dd.get(s)
        xs = (f(x["diff"]) + " (" + f(x["se"], 2) + ")") if x else "-"
        L.append(f"| N{N} {o} | {v} | {s} | {r['status']} | {sl.get('it', '-')}/{sl.get('which', '-')} | {f(r.get('val_it0'))} | "
                 f"{f(sl.get('val'))} | {f(t2.get('reward'))} ({f(t2.get('reward_se'), 2)}) | {xs} |")
L += ["", "## Learning curves (mean over seeds of val - anchor at each checkpoint, iterates; it = iteration)", ""]
for (N, o) in PRIMARY:
    rs = [runs[f"N{N}_{o}_k0.0_full_s{s}"] for s in range(5)]
    rs = [r for r in rs if r.get("curve") and r.get("val_it0") is not None]
    if not rs:
        continue
    its = sorted(set(c["it"] for r in rs for c in r["curve"] if c["which"] == "iterate"))
    row = []
    for it in its:
        v = [c["val"] - r["val_it0"] for r in rs for c in r["curve"] if c["it"] == it and c["which"] == "iterate"]
        row.append(f"{it}:{np.mean(v):+.1f}(n{len(v)})")
    L.append(f"- N{N} {o}: " + ", ".join(row))
L += ["", "## Long-run check on dev (seed 0 per primary cell, 400 episodes, mean of first 260 vs all 2600 scored periods)", "",
      "| tag | E260 (se) | E2600 (se) | diff (paired se) |", "|---|---|---|---|"]
for r in runs.values():
    x = r.get("longrun_dev")
    if x:
        L.append(f"| {r['tag']} | {f(x['E260'])} ({f(x['E260_se'], 2)}) | {f(x['E2600'])} ({f(x['E2600_se'], 2)}) | {f(x['diff'], 2)} ({f(x['diff_se'], 2)}) |")
L += ["", "## Episodes", "", "```", json.dumps(dict(runs=ep, pre=pre, total=tot), indent=1), "```"]
open(os.path.join(OUT, "results_tables.md"), "w").write("\n".join(L) + "\n")
print(json.dumps(dict(cells=cells, total_episodes=tot), indent=1))
