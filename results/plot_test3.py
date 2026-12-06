"""Plot the final held-out comparisons from the archived test3 summary."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser()
parser.add_argument("report", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
report = json.loads(args.report.read_bytes())
assert report["split"] == "test3" and report["n_episodes"] == 20000
args.destination.mkdir(parents=True, exist_ok=True)

families = {
    role: {row["cell"]: row for row in report["families"][role]["rows"]}
    for role in ("registered", "strict_2E", "vs_shdpo2")
}
probe = {row["cell"]: row for row in report["probe_2x2"]}
colors = ("#58666c", "#176073", "#ad4d16")
markers = ("o", "D", "^")
legend = ("Original reference", "Tuned pooling rule", "Learned policy (tuned probe when hidden)")
cells = [(n, obs) for n in (10, 20, 50) for obs in ("full", "hidden")]
rows = []
labels = []

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9})
fig, (reward_ax, risk_ax) = plt.subplots(
    ncols=2, figsize=(7.25, 3.55), gridspec_kw={"width_ratios": [1.5, 1]},
)
fig.subplots_adjust(left=.185, right=.976, bottom=.17, top=.76, wspace=.22)

for y, (n, obs) in enumerate(cells):
    cell = f"N{n}_{obs}"
    original = families["registered"][cell]
    tuned = families["strict_2E"][cell]
    if obs == "hidden":
        learned_name = "S-HDPO v2 with tuned probe"
        learned_row = probe[cell]
        learned_gain = learned_row["p3_minus_shdpo2_probe"]["pct"]
        learned_mean = learned_row["shdpo2_probe"]
    else:
        learned_name = "S-HDPO v2"
        learned_row = families["vs_shdpo2"][cell]
        learned_gain = learned_row["gain_pct"]
        learned_mean = learned_row["ref_mean"]
    assert abs(learned_gain - 100 * (tuned["p3_mean"] / learned_mean - 1)) < 1e-8

    labels.append(f"{n} stores, {'visible' if obs == 'full' else 'hidden'} hubs")
    for gain, color, marker in zip((original["gain_pct"], tuned["gain_pct"], learned_gain), colors, markers):
        reward_ax.plot(gain, y, color=color, marker=marker, markersize=5.8, linestyle="none", zorder=3)
    cv = tuned["cvar"]
    risk_ax.errorbar(
        cv["diff"], y, xerr=[[cv["diff"] - cv["lo"]], [cv["hi"] - cv["diff"]]],
        fmt="D", markersize=4.0, capsize=3, color=colors[1], linewidth=1.3, zorder=3,
    )
    rows.append((
        cell, original["ref"], original["gain_pct"], tuned["ref"], tuned["gain_pct"],
        tuned["diff"], *tuned["ci95"], cv["diff"], cv["lo"], cv["hi"],
        learned_name, learned_mean, learned_gain,
    ))

for ax in (reward_ax, risk_ax):
    ax.set_ylim(len(cells) - .45, -.55)
    ax.set_yticks(range(len(cells)))
    ax.grid(axis="y", color="#e1e5e6", linewidth=.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#83898a")
    ax.tick_params(length=0, labelsize=8.5, pad=4)
reward_ax.set_yticklabels(labels)
risk_ax.tick_params(labelleft=False)
reward_ax.set(xlim=(0, 18.5), xticks=[0, 5, 10, 15], xlabel="Planner reward gain over reference (%)")
risk_ax.set(xlim=(-1.45, .07), xticks=[-1.2, -.8, -.4, 0], xlabel="Difference in normalized CVaR")
reward_ax.axvline(5, linestyle="--", color="#73787a", linewidth=.9, zorder=1)
risk_ax.axvline(0, linestyle="--", color="#73787a", linewidth=.9, zorder=1)
reward_ax.set_title("(a)  Mean reward per period", fontsize=10.2, loc="left", pad=8)
risk_ax.set_title("(b)  Tail shortage vs. tuned pooling", fontsize=10.2, loc="left", pad=8)
handles = [
    Line2D([], [], color=color, marker=marker, linestyle="none", markersize=5.8, label=label)
    for color, marker, label in zip(colors, markers, legend)
]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .985), ncol=3,
           frameon=False, fontsize=8.2, handletextpad=.35, columnspacing=1.25)
for ext in ("pdf", "png"):
    fig.savefig(args.destination / f"test3_comparison.{ext}", dpi=260,
                bbox_inches="tight", pad_inches=.08)
plt.close(fig)

# Keep historical field names for reproducibility. The recorded profit fields are reward differences.
with (args.destination / "test3_comparison.csv").open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow((
        "cell", "registered_reference", "registered_gain_pct", "strict_reference", "strict_gain_pct",
        "strict_profit_difference", "profit_difference_ci_lo", "profit_difference_ci_hi",
        "strict_cvar_difference", "cvar_difference_ci_lo", "cvar_difference_ci_hi",
        "learned_reference", "learned_reference_mean_reward", "learned_gain_pct",
    ))
    writer.writerows(rows)
