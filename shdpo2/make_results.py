"""Build RESULTS2.md from out/shdpo2.json, out/results_tables.md, out/m1_check.json, out/check_anchor.json (numbers only from files)."""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
S = json.load(open(os.path.join(OUT, "shdpo2.json"))); M1 = json.load(open(os.path.join(OUT, "m1_check.json")))
CA = json.load(open(os.path.join(OUT, "check_anchor.json"))); TAB = open(os.path.join(OUT, "results_tables.md")).read()
NOTES = open(os.path.join(HERE, "results_notes.md")).read()
f = lambda x, d=1: "-" if x is None else f"{x:.{d}f}"
L = ["# S-HDPO v2 (round 2) results", "",
     "All numbers below are read from files under shdpo2/out/ (shdpo2.json, test2/, test2_arrays/, runs/, longrun/, m1_*.json, "
     "check_*.json). kfrac = 0 everywhere. test2 = env split 'test2', n = 20,000 per final policy, evaluated once. "
     "No comparison with baselines here.", "",
     "## Cell summary (5 seeds; mean and sd over seeds)", "",
     "| cell | finished | val anchor (it0) | val selected | val sel - anchor | seeds selecting it0 | test2 mean | test2 sd over seeds |",
     "|---|---|---|---|---|---|---|---|"]
for k, c in S["primary_cells"].items():
    L.append(f"| {k} | {c['finished']}/5 | {f(c['val_it0']['mean'])} | {f(c['val_sel']['mean'])} | {f(c['val_sel_minus_it0']['mean'])} | "
             f"{c['n_selected_anchor']} | {f(c['test2']['mean'])} (n{c['test2']['n']}) | {f(c['test2']['sd'])} |")
L += ["", "## Ablation summary (3 seeds; mean over seeds of the paired test2 difference to the full method of the same seed)", "",
      "| cell | variant | finished | val selected mean | test2 mean | test2 - full (mean over seeds) |", "|---|---|---|---|---|---|"]
for k, a in S["ablations"].items():
    cell, v = k.rsplit("_", 1)
    L.append(f"| {cell} | {v} | {a['finished']}/3 | {f(a['val_sel']['mean'])} | {f(a['test2']['mean'])} | {f(a['mean_test2_minus_full'])} |")
L += ["", "R1 = round-1 S-HDPO structure (no anchor) with the round-2 recipe; R2 = no pooled-buffer feature; R3 = no belief input "
      "(anchor B5-detect); R4 = no transshipment residual.", "",
      "## Anchor check (iteration 0 = anchor, val)", "", "| cell | n | anchor val | it0 val | max per-episode diff | pass 1e-9 |", "|---|---|---|---|---|---|"]
for k, v in CA.items():
    L.append(f"| {k} | {v['n']} | {f(v['anchor_val'], 3)} | {f(v['it0_val'], 3)} | {v['max_abs_diff_per_episode_it0']} | {v['pass_1e-9']} |")
L += ["", "## M1 check (out/m1_check.json)", "", "| N | M1 prediction B_r (network) | brute-force b_r | b_r/mu_net | val brute - anchor (paired se) | val M1 - anchor | M1 ok |",
      "|---|---|---|---|---|---|---|"]
for N in ("N10", "N20"):
    b = M1["brute"][N]; v = M1["verdict"][N]
    L.append(f"| {N} | {[round(x, 2) for x in v['m1_B']]} | {[round(x, 1) for x in b['b_opt']]} | {[round(x, 3) for x in b['b_opt_over_mu_net']]} | "
             f"{f(b['val_brute_minus_anchor'])} ({f(b['val_brute_minus_anchor_se'], 2)}) | {f(b['val_m1_minus_anchor'])} | {v['m1_ok']} |")
L += ["", "Buffer used as the pooled-buffer feature (out/m1_buffer.json): " + json.dumps(M1["used"]), ""]
L += [NOTES, "", TAB, "", "## Wall time", "", f"Sum of run wall times (train2.py incl. val checkpoints): {S['wall_s_total_runs'] / 3600:.1f} h "
      f"(runs executed in parallel, 2 threads each).", ""]
open(os.path.join(HERE, "RESULTS2.md"), "w").write("\n".join(L) + "\n")
print("ok")
