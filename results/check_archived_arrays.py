"""Verify the two main comparator families from the included, unchanged test3 arrays."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SUPPLEMENT = Path(__file__).resolve().parent


def read_array(folder, manifest, cell, tag):
    name = f"{cell}_{tag}.npz"
    source = manifest[name]
    file = folder / name
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if digest != source["npz_sha256"]:
        raise ValueError(f"Source hash mismatch for {name}")
    size, observation = cell.split("_")
    count = source["episodes"]
    if (source["split"], source["network_size"], source["observed_information"], count) != (
        "test3", int(size[1:]), observation, 20_000
    ):
        raise ValueError(f"Unexpected source metadata for {name}")
    with np.load(file, allow_pickle=False) as archive:
        reward = archive["reward"].astype(np.float64)
        windows = archive["windows"].astype(np.float64)
    if reward.shape != (count,) or windows.shape != (count, 13):
        raise ValueError(f"Unexpected dimensions for {name}")
    if not (np.isfinite(reward).all() and np.isfinite(windows).all()):
        raise ValueError(f"Nonfinite value in {name}")
    tail_count = windows.size // 20
    tail = np.partition(windows.ravel(), -tail_count)[-tail_count:]
    return reward, float(tail.mean() / source["mean_network_demand"]), digest


def check(folder):
    manifest = json.loads((SUPPLEMENT / "test3_sources.json").read_text())["files"]
    report = json.loads((SUPPLEMENT / "verdict3.json").read_text())
    reference = {(r["cell"], r["role"]): r for r in
                 json.loads((SUPPLEMENT / "independent-table-check.json").read_text())}
    results = []
    for size in (10, 20, 50):
        for observation in ("full", "hidden"):
            cell = f"N{size}_{observation}"
            cand, cand_tail, cand_hash = read_array(folder, manifest, cell, "policy3")
            for family in ("registered", "strict_2E"):
                tag = next(r["ref"] for r in report["families"][family]["rows"] if r["cell"] == cell)
                ref, ref_tail, ref_hash = read_array(folder, manifest, cell, tag)
                if manifest[f"{cell}_policy3.npz"]["mean_network_demand"] != manifest[f"{cell}_{tag}.npz"]["mean_network_demand"]:
                    raise ValueError(f"Comparator demand scale mismatch for {cell}")
                delta = cand - ref
                metrics = dict(candidate_mean=float(cand.mean()), reference_mean=float(ref.mean()),
                               diff=float(delta.mean()), paired_se=float(delta.std(ddof=1)/np.sqrt(len(delta))),
                               gain_pct=float(100 * delta.mean()/ref.mean()), cvar_diff=cand_tail-ref_tail)
                row = dict(cell=cell, role=family, reference=tag, **metrics,
                           policy_array_sha256=cand_hash, reference_array_sha256=ref_hash, episodes=len(cand))
                prior = reference[(cell, family)]
                for key, value in row.items():
                    if key in metrics:
                        np.testing.assert_allclose(value, prior[key], rtol=1e-12, atol=1e-12,
                                                   err_msg=f"{cell} {family} {key}")
                    elif value != prior[key]:
                        raise ValueError(f"Comparison metadata mismatch in {cell} {family} {key}")
                results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", nargs="?", type=Path,
                        help="Optional complete archive root if using the original archive layout")
    args = parser.parse_args()
    folder = (args.archive_root / "work/main/verdict/out/test3_arrays"
              if args.archive_root else SUPPLEMENT / "test3_arrays")
    print(json.dumps(check(folder), indent=2, allow_nan=False))
