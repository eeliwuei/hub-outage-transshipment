"""Derived quantities for the revision, computed only from archived files in this folder.

No simulator is called and no new episodes are drawn. Requires NumPy (SciPy optional,
used only as a cross-check of the fractional matrix power).

Outputs r2_derived.json with:
  1. probe_2x2: paired episode-level contrasts behind Table 2 (hidden cells), with
     mean, paired SE (ddof=1) and a 95% percentile episode bootstrap interval.
  2. operating_margin: planner minus strict reference, sales revenue minus ordering,
     holding and freight costs (shortage penalty removed), as an amount and a percentage.
  3. conditional_archive: completed / scheduled evaluation tasks.
  4. regimes: stationary laws of the monthly and the weekly regime chains.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
N = 20_000
SEED = 20261203          # same base seed as the archived learned-policy families
REPLICATES = 10_000
SIZES = (10, 20, 50)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, expected_hash, keys=("reward",)):
    if sha(path) != expected_hash:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    with np.load(path, allow_pickle=False) as f:
        out = {k: f[k].astype(np.float64) for k in keys}
    for k, v in out.items():
        if v.shape[0] != N:
            raise ValueError(f"Unexpected shape for {k} in {path.name}")
    return out


def bootstrap_ci(delta, seed=SEED, replicates=REPLICATES):
    """Percentile interval of the mean over episode resamples (same routine as
    check_learned_comparisons.reward_interval)."""
    rng = np.random.default_rng(seed)
    means = np.empty(replicates)
    for i in range(0, replicates, 40):
        batch = min(40, replicates - i)
        sample = rng.integers(0, N, size=(batch, N))
        means[i:i + batch] = delta[sample].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def summarise(delta, denom_mean=None, seed=SEED):
    out = {
        "mean": float(delta.mean()),
        "paired_se": float(delta.std(ddof=1) / np.sqrt(N)),
        "ci95_bootstrap": bootstrap_ci(delta, seed),
    }
    if denom_mean is not None:
        out["pct_of_comparator_mean"] = float(100 * delta.mean() / denom_mean)
    return out


def main():
    report = json.loads((ROOT / "verdict3.json").read_text())
    original = json.loads((ROOT / "test3_sources.json").read_text())["files"]
    exports = json.loads((ROOT / "learned_sources.json").read_text())["files"]
    strict = {r["cell"]: r for r in report["families"]["strict_2E"]["rows"]}

    def test3(cell, tag, keys=("reward",)):
        name = f"{cell}_{tag}.npz"
        return load(ROOT / "test3_arrays" / name, original[name]["npz_sha256"], keys)

    def learned(tag):
        name = tag + ".npz"
        return load(ROOT / "learned_arrays" / name, exports[name]["export_npz_sha256"])["reward"]

    result = {
        "scope": ("Retrospective calculations on the archived 20,000 paired test3 episodes per cell "
                  "and on archived JSON records. No new episodes, fits or policy selection."),
        "bootstrap": {
            "replicates": REPLICATES,
            "generator": "numpy.random.default_rng",
            "seed": SEED,
            "seed_rule": "fresh generator with this seed for every contrast, so all contrasts in a cell share resample indices",
            "interval": "2.5th and 97.5th percentiles of the resampled mean paired difference",
            "se": "std(delta, ddof=1)/sqrt(20000) over episode-level paired differences",
        },
    }

    # ------------------------------------------------------------------ 1. probe 2x2
    probe = {"definitions": {
        "D2P": "planner with probe (test3 policy3)",
        "D2P_no_probe": "same planner with probe disabled (learned_arrays *_P3_no_probe)",
        "SHDPO_avg": "episode-wise mean reward of the five S-HDPO v2 fits without probe",
        "SHDPO_probe_avg": "episode-wise mean reward of the same five fits with their tuned probe",
        "B6_belief": "strict reference in hidden cells (test3 B6-belief)",
        "pct_of_comparator_mean": "100 * mean(delta) / mean(comparator), comparator = second term",
    }, "cells": {}}
    convention_check = []
    probe_rows = {r["cell"]: r for r in report["probe_2x2"]}
    fam_rows = report["families"]["vs_shdpo2_probe"]["rows"]
    for n in SIZES:
        cell = f"N{n}_hidden"
        p3 = test3(cell, "policy3")["reward"]
        b6 = test3(cell, "B6-belief")["reward"]
        nop = learned(f"{cell}_P3_no_probe")
        sh = [learned(f"{cell}_shdpo2_s{s}") for s in range(5)]
        shp = [learned(f"{cell}_shdpo2_probe_s{s}") for s in range(5)]
        sh_avg, shp_avg = np.mean(sh, axis=0), np.mean(shp, axis=0)

        # Point estimates must match the archived 2x2 record exactly.
        arch = probe_rows[cell]
        np.testing.assert_allclose([p3.mean(), nop.mean(), sh_avg.mean(), shp_avg.mean(), b6.mean()],
                                   [arch["p3"], arch["p3_no_probe"], arch["shdpo2"], arch["shdpo2_probe"],
                                    strict[cell]["ref_mean"]], rtol=2e-12, atol=2e-12)

        contrasts = {
            "D2P_minus_SHDPO_probe_avg": summarise(p3 - shp_avg, shp_avg.mean()),
            "D2P_no_probe_minus_SHDPO_avg": summarise(nop - sh_avg, sh_avg.mean()),
            "probe_effect_on_D2P": summarise(p3 - nop, nop.mean()),
            "probe_effect_on_SHDPO_avg": summarise(shp_avg - sh_avg, sh_avg.mean()),
            "interaction": summarise((p3 - nop) - (shp_avg - sh_avg)),
            "D2P_no_probe_minus_B6_belief": summarise(nop - b6, b6.mean()),
            "D2P_minus_B6_belief": summarise(p3 - b6, b6.mean()),
            "SHDPO_avg_minus_B6_belief": summarise(sh_avg - b6, b6.mean()),
            "SHDPO_probe_avg_minus_B6_belief": summarise(shp_avg - b6, b6.mean()),
        }
        # Check paired means and SEs against the archived 2x2 decomposition.
        for mine, theirs in (("probe_effect_on_D2P", "probe_effect_on_p3"),
                             ("probe_effect_on_SHDPO_avg", "probe_effect_on_shdpo2"),
                             ("interaction", "interaction"),
                             ("D2P_minus_SHDPO_probe_avg", "p3_minus_shdpo2_probe")):
            np.testing.assert_allclose([contrasts[mine]["mean"], contrasts[mine]["paired_se"]],
                                       [arch[theirs]["diff"], arch[theirs]["se"]], rtol=1e-10, atol=1e-10)
        # Convention check: our bootstrap routine reproduces the archived Table 1 interval
        # for D2P minus SHDPO+probe when given the archived seed (20261203 + family index).
        idx = next(i for i, r in enumerate(fam_rows) if r["cell"] == cell)
        ci = bootstrap_ci(p3 - shp_avg, SEED + idx)
        np.testing.assert_allclose(ci, fam_rows[idx]["ci95"], rtol=1e-12, atol=1e-9)
        convention_check.append({"cell": cell, "seed": SEED + idx, "ci95": ci,
                                 "archived_ci95": fam_rows[idx]["ci95"], "match": True})

        sh_means = np.array([s.mean() for s in sh])
        shp_means = np.array([s.mean() for s in shp])
        per_seed = []
        for s in range(5):
            per_seed.append({
                "fit_seed": s,
                "SHDPO_mean": float(sh_means[s]),
                "SHDPO_probe_mean": float(shp_means[s]),
                "D2P_no_probe_minus_SHDPO": summarise(nop - sh[s], sh[s].mean()),
                "D2P_minus_SHDPO_probe": summarise(p3 - shp[s], shp[s].mean()),
            })
        probe["cells"][cell] = {
            "means": {"D2P": float(p3.mean()), "D2P_no_probe": float(nop.mean()),
                      "SHDPO_avg": float(sh_avg.mean()), "SHDPO_probe_avg": float(shp_avg.mean()),
                      "B6_belief": float(b6.mean())},
            "contrasts": contrasts,
            "fit_seed_spread": {
                "SHDPO_fit_means_sd_ddof1": float(sh_means.std(ddof=1)),
                "SHDPO_fit_means_range": [float(sh_means.min()), float(sh_means.max())],
                "SHDPO_probe_fit_means_sd_ddof1": float(shp_means.std(ddof=1)),
                "SHDPO_probe_fit_means_range": [float(shp_means.min()), float(shp_means.max())],
                "n_fits_where_D2P_no_probe_below_SHDPO": int((nop.mean() < sh_means).sum()),
                "n_fits_where_D2P_below_SHDPO_probe": int((p3.mean() < shp_means).sum()),
            },
            "per_fit_seed": per_seed,
        }
    probe["bootstrap_convention_check_vs_archived_table1"] = convention_check
    result["probe_2x2"] = probe

    # ------------------------------------------------------------------ 2. operating margin
    table3 = {  # values printed in manuscript Table 3 (tab:accounts), for the reproduction check
        "N10_full": (116.9, 95.0, -77.3, -61.4, 73.2, 116.9, 190.2),
        "N10_hidden": (229.4, 272.2, -351.5, -21.0, 129.2, 229.4, 358.6),
        "N20_full": (124.9, 149.8, -3.1, -104.0, 167.5, 124.9, 292.4),
        "N20_hidden": (181.3, 464.6, -246.5, -56.3, 343.2, 181.3, 524.5),
        "N50_full": (165.2, 408.1, 181.2, -256.7, 497.9, 165.2, 663.1),
        "N50_hidden": (355.3, 948.5, -387.4, -132.0, 784.5, 355.3, 1139.7),
    }
    keys = ("reward", "rev", "order", "hold", "pen", "trans")
    margin = {"formula": {
        "operating_margin_per_episode": "M = rev - order - hold - trans (mean per scored period; Eq. reward without the 26*(D-y-R)^+ term)",
        "reward_identity": "reward = M - pen (checked to 2e-10 per episode)",
        "margin_gain": "dM = mean(M_planner - M_ref), paired by episode",
        "margin_gain_pct": "100 * mean(M_planner - M_ref) / mean(M_ref)",
        "reward_gain_pct": "100 * mean(R_planner - R_ref) / mean(R_ref) (Table 1 strict gain)",
        "shortage_share_of_reward_gain_pct": "100 * mean(pen_ref - pen_planner) / mean(R_planner - R_ref)",
        "ref": "strict_2E reference of verdict3.json (B6 visible, B6-belief hidden)",
    }, "cells": {}}
    for n in SIZES:
        for obs in ("full", "hidden"):
            cell = f"N{n}_{obs}"
            ref = strict[cell]["ref"]
            c = test3(cell, "policy3", keys)
            b = test3(cell, ref, keys)
            for z in (c, b):
                np.testing.assert_allclose(z["reward"], z["rev"] - z["order"] - z["hold"] - z["pen"] - z["trans"],
                                           rtol=1e-11, atol=2e-10)
            mc = c["rev"] - c["order"] - c["hold"] - c["trans"]
            mb = b["rev"] - b["order"] - b["hold"] - b["trans"]
            comp = [float((c["rev"] - b["rev"]).mean()), float((b["order"] - c["order"]).mean()),
                    float((b["hold"] - c["hold"]).mean()), float((b["trans"] - c["trans"]).mean()),
                    float((mc - mb).mean()), float((b["pen"] - c["pen"]).mean()),
                    float((c["reward"] - b["reward"]).mean())]
            np.testing.assert_allclose(np.round(comp, 1), table3[cell], rtol=0, atol=1e-9)
            dm = mc - mb
            margin["cells"][cell] = {
                "ref": ref,
                "components_planner_minus_ref": dict(zip(
                    ("sales_revenue", "order_saving", "holding_saving", "freight_saving",
                     "operating_margin", "shortage_charge_saved", "reward_gain"), comp)),
                "table3_reproduced_at_1dp": True,
                "planner_margin_mean": float(mc.mean()),
                "ref_margin_mean": float(mb.mean()),
                "planner_reward_mean": float(c["reward"].mean()),
                "ref_reward_mean": float(b["reward"].mean()),
                "margin_gain": summarise(dm, mb.mean()),
                "reward_gain_pct": float(100 * (c["reward"] - b["reward"]).mean() / b["reward"].mean()),
                "shortage_share_of_reward_gain_pct": float(100 * comp[5] / comp[6]),
            }
    pcts = [v["margin_gain"]["pct_of_comparator_mean"] for v in margin["cells"].values()]
    margin["margin_gain_pct_range"] = [min(pcts), max(pcts)]
    result["operating_margin"] = margin

    # ------------------------------------------------------------------ 3. archive audit
    audit = json.loads((ROOT / "conditional-archive-audit.json").read_text())["partial_counts"]
    result["conditional_archive"] = {
        "source": "conditional-archive-audit.json partial_counts",
        "completed_tasks": audit["completed_tasks"],
        "expected_tasks": audit["expected_tasks"],
        "fraction": audit["completed_tasks"] / audit["expected_tasks"],
        "pct": 100 * audit["completed_tasks"] / audit["expected_tasks"],
    }

    # ------------------------------------------------------------------ 4. regime chains
    reg = json.loads((ROOT / "regimes.json").read_text())
    pm = np.array(reg["P_month"])
    vals, vecs = np.linalg.eig(pm)
    frac = (vecs @ np.diag(vals.astype(complex) ** (12 / 52)) @ np.linalg.inv(vecs)).real
    pw = np.clip(frac, 0, None)
    pw /= pw.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(pw, np.array(reg["P_week"]), rtol=0, atol=1e-12)
    try:
        from scipy.linalg import fractional_matrix_power
        alt = np.clip(fractional_matrix_power(pm, 12 / 52).real, 0, None)
        alt /= alt.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(alt, pw, rtol=0, atol=1e-10)
        scipy_check = True
    except ImportError:
        scipy_check = None

    def stationary(p):
        w, v = np.linalg.eig(p.T)
        x = np.real(v[:, np.argmin(np.abs(w - 1))])
        x = x / x.sum()
        np.testing.assert_allclose(x @ p, x, atol=1e-12)
        return x

    pi_m = stationary(pm)
    pi_w = stationary(np.array(reg["P_week"]))
    np.testing.assert_allclose(pi_m, reg["stationary"], atol=1e-10)
    result["regimes"] = {
        "formula": "P_week = rownorm(clip(P_month^(12/52), 0)); stationary pi solves pi P = pi, sum(pi) = 1",
        "P_week_reproduced_from_P_month": True,
        "scipy_fractional_matrix_power_agrees": scipy_check,
        "negative_entries_clipped": int((frac < 0).sum()),
        "min_unclipped_entry": float(frac.min()),
        "stationary_monthly": pi_m.tolist(),
        "stationary_weekly": pi_w.tolist(),
        "archived_stationary_field_equals": "stationary_monthly",
        "max_abs_difference": float(np.abs(pi_w - pi_m).max()),
        "weekly_pi_times_P_month_minus_pi_max": float(np.abs(pi_w @ pm - pi_w).max()),
    }

    result["inputs_sha256"] = {name: sha(ROOT / name) for name in (
        "verdict3.json", "test3_sources.json", "learned_sources.json",
        "conditional-archive-audit.json", "regimes.json")}
    (ROOT / "r2_derived.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps(result, indent=1)[:200])


if __name__ == "__main__":
    main()
