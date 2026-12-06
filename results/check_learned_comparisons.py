"""Recover learned-policy comparisons from frozen test3 arrays. Requires only NumPy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
N = 20_000


def load(file, expected_hash):
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"SHA-256 mismatch: {file.name}")
    with np.load(file, allow_pickle=False) as archive:
        rewards = archive["reward"].astype(np.float64)
        windows = archive["windows"].astype(np.float64)
    if rewards.shape != (N,) or windows.shape != (N, 13):
        raise ValueError(f"Unexpected shape: {file.name}")
    return rewards, windows


def cvar(windows, mu):
    flat = windows.ravel()
    k = flat.size // 20
    return float(np.partition(flat, -k)[-k:].mean() / mu)


def exact_close(observed, archived):
    np.testing.assert_allclose(observed, archived, rtol=2e-12, atol=2e-12)


def reward_interval(delta, seed, replicates):
    rng = np.random.default_rng(seed)
    means = np.empty(replicates)
    for i in range(0, replicates, 40):
        batch = min(40, replicates - i)
        sample = rng.integers(0, N, size=(batch, N))
        means[i:i+batch] = delta[sample].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def check(replay_intervals):
    report = json.loads((ROOT / "verdict3.json").read_text())
    original = json.loads((ROOT / "test3_sources.json").read_text())["files"]
    exports = json.loads((ROOT / "learned_sources.json").read_text())["files"]
    variations = json.loads((ROOT / "fit_variation_and_budgets.json").read_text())["cells"]

    def load_export(tag, mu):
        name = tag + ".npz"
        record = exports[name]
        reward, windows = load(ROOT / "learned_arrays" / name, record["export_npz_sha256"])
        tail = cvar(windows, mu)
        exact_close([reward.mean(), reward.std(ddof=1) / np.sqrt(N)],
                    [record["source_reward_mean"], record["source_reward_se"]])
        # The evaluation JSON predates storage of the per-window array as float32.
        np.testing.assert_allclose(tail, record["source_window_cvar95"], rtol=0, atol=1e-7)
        return reward, tail

    for size in (10, 20, 50):
        for obs in ("full", "hidden"):
            cell = f"N{size}_{obs}"
            name = f"{cell}_policy3.npz"
            mu = original[name]["mean_network_demand"]
            planner, windows = load(ROOT / "test3_arrays" / name, original[name]["npz_sha256"])
            ptail = cvar(windows, mu)
            group_means = {}
            families = ["shdpo2", "shdpo2_probe"] if obs == "hidden" else ["shdpo2"]
            for family in families:
                rows = report["families"]["vs_" + family]["rows"]
                index = next(i for i, r in enumerate(rows) if r["cell"] == cell)
                row = rows[index]
                fits = [load_export(f"{cell}_{family}_s{s}", mu) for s in range(5)]
                rewards, tails = zip(*fits)
                per_fit = [float(r.mean()) for r in rewards]
                exact_close(per_fit, row["ref_meta"]["seed_means"])
                exact_close(per_fit, [r["mean_reward"] for r in variations[cell][family]["fit_means"]])
                ref = np.mean(rewards, axis=0)
                group_means[family] = ref
                delta = planner - ref
                mean = float(delta.mean())
                se = float(delta.std(ddof=1) / np.sqrt(N))
                gain = float(100 * mean / ref.mean())
                rt = float(np.mean(tails))
                exact_close([planner.mean(), ref.mean(), mean, se, gain, ptail, rt, ptail-rt],
                            [row["p3_mean"], row["ref_mean"], row["diff"], row["se"], row["gain_pct"],
                             row["cvar"]["cvar_p3"], row["cvar"]["cvar_ref"], row["cvar"]["diff"]])
                if replay_intervals:
                    exact_close(reward_interval(delta, 20261203+index, 10000), row["ci95"])
                print(cell, family, f"D2P={planner.mean():.2f} comparator={ref.mean():.2f}",
                      f"gain={gain:.3f}% paired_SE={se:.4f} archived_95%_CI={row['ci95']}")
            if obs == "hidden":
                no_probe, _ = load_export(cell + "_P3_no_probe", mu)
                with_probe = group_means["shdpo2_probe"]
                without_probe = group_means["shdpo2"]
                row = next(r for r in report["probe_2x2"] if r["cell"] == cell)
                exact_close([planner.mean(), no_probe.mean(), without_probe.mean(), with_probe.mean()],
                            [row["p3"], row["p3_no_probe"], row["shdpo2"], row["shdpo2_probe"]])
                probe_deltas = {
                    "probe_effect_on_p3": planner - no_probe,
                    "probe_effect_on_shdpo2": with_probe - without_probe,
                    "interaction": (planner - no_probe) - (with_probe - without_probe),
                    "p3_minus_shdpo2_probe": planner - with_probe,
                }
                for key, delta in probe_deltas.items():
                    exact_close([delta.mean(), delta.std(ddof=1)/np.sqrt(N)], [row[key]["diff"], row[key]["se"]])
                    if replay_intervals:
                        exact_close(reward_interval(delta, 20261203, 4000), row[key]["ci95"])
                print(cell, "D2P minus S-HDPO v2, both without probes / both with probes:",
                      f"{(no_probe-without_probe).mean():.3f} / {(planner-with_probe).mean():.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reward-intervals", action="store_true",
                        help="Also reproduce archived reward-contrast percentile intervals by paired resampling of existing episodes.")
    check(parser.parse_args().reward_intervals)
