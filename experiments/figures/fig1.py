"""Figure 1 of the paper from the stored results. Needs NumPy and Matplotlib. Writes Fig1.pdf next to this file."""
import os, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); E = os.path.join(H, '..', 'environments'); J = lambda e, f: json.load(open(os.path.join(E, e, f)))
S = {e: J(e, 'scaled_ordering.json') for e in os.listdir(E)}; F = {e: J(e, 'share_of_demand_fit.json' if os.path.exists(os.path.join(E, e, 'share_of_demand_fit.json')) else 'share_of_demand.json') for e in S}
sh = lambda D, k: 100 * D[k]['scaled_minus_noprobe']['mean'] / D[k]['rule_minus_noprobe']['mean']; pt = lambda k: (S[k]['wait']['noprobe'], S[k]['rule_minus_noprobe']['mean'])
plt.rcParams.update({'font.size': 8, 'font.family': 'sans-serif', 'pdf.fonttype': 42}); fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6)); x = np.arange(4); kk = ['hub1', 'hub2', 'base', 'hub10']
ax[0].bar(x - .19, [sh(S, k) for k in kk], .36, color='#0072B2', label='Share of order'); ax[0].bar(x + .19, [sh(F, k) for k in kk], .36, color='#E69F00', label='Share of demand')
ax[0].axhline(100, color='k', lw=.8, ls='--'); ax[0].text(3.45, 102, 'probe rule', ha='right', va='bottom', fontsize=7); ax[0].set_xticks(x, ['1', '2', '5 (original)', '10']); ax[0].set_xlabel('Mean stores per hub'); ax[0].set_ylabel('Gain recovered (%)'); ax[0].set_ylim(0, 150); ax[0].legend(frameon=False, loc='upper right', ncols=2, fontsize=7); ax[0].set_title('a', loc='left', fontweight='bold')
fr = ['fr05', 'base', 'fr2', 'fr4']; [ax[1].plot(*pt(k), 'o', color='#999999', ms=4) for k in S if k not in fr]; X, Y = zip(*[pt(k) for k in fr]); ax[1].plot(X, Y, '-s', color='#D55E00', ms=4, lw=1)
for a, b, l in zip(X, Y, ('×0.5', '×1', '×2', 'freight ×4')): ax[1].annotate(l, (a, b), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=7)
ax[1].set_xlabel('Wait without tests (periods)'); ax[1].set_ylabel('Gain per period'); ax[1].set_ylim(0, 760); ax[1].set_title('b', loc='left', fontweight='bold')
for q in ax: q.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(H, 'Fig1.pdf'))
