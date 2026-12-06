"""Check the seed rule behind the archived heuristic-family bootstrap intervals.

For every row of the families in verdict3.json whose two policies are both in
test3_arrays/, rebuild the 95% percentile interval of the mean paired reward
difference with 10,000 episode resamples, numpy.random.default_rng(20261203 + k),
where k is the zero-based row index within the family, and compare it with the
archived ci95. Reads archived arrays only. Writes check_bootstrap_seeds.json.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
N = 20_000
BASE_SEED = 20261203
REPLICATES = 10_000


def interval(delta, seed):
    # Same resampling loop as reward_interval() in check_learned_comparisons.py.
    rng = np.random.default_rng(seed)
    means = np.empty(REPLICATES)
    for i in range(0, REPLICATES, 40):
        batch = min(40, REPLICATES - i)
        sample = rng.integers(0, N, size=(batch, N))
        means[i:i + batch] = delta[sample].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def load(name, sha):
    path = ROOT / "test3_arrays" / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, name
    reward = np.load(path)["reward"].astype(float)
    assert reward.shape == (N,)
    return reward


def main():
    verdict = json.loads((ROOT / "verdict3.json").read_text())
    files = json.loads((ROOT / "test3_sources.json").read_text())["files"]
    out = {"rule": "numpy.random.default_rng(20261203 + k), k = zero-based row index within the family; "
                   "10,000 episode resamples; 2.5th and 97.5th percentiles",
           "families": {}}
    for family, block in verdict["families"].items():
        rows = []
        for k, row in enumerate(block["rows"]):
            cell, ref = row["cell"], row["ref"]
            ref_name, planner_name = f"{cell}_{ref}.npz", f"{cell}_policy3.npz"
            if ref_name not in files:
                rows.append({"cell": cell, "ref": ref, "checked": False,
                             "reason": "reference array not in release"})
                continue
            delta = load(planner_name, files[planner_name]["npz_sha256"]) - load(ref_name, files[ref_name]["npz_sha256"])
            ci = interval(delta, BASE_SEED + k)
            ok = bool(np.allclose(ci, row["ci95"], rtol=1e-10, atol=1e-9))
            rows.append({"cell": cell, "ref": ref, "seed": BASE_SEED + k, "checked": True,
                         "ci95_rebuilt": ci, "ci95_archived": row["ci95"], "match": ok,
                         "p_one_archived": row["p_one"], "resampling_floor": 1 / (REPLICATES + 1)})
            print(family, cell, ref, BASE_SEED + k, "match" if ok else "MISMATCH")
        out["families"][family] = rows
    (ROOT / "check_bootstrap_seeds.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
