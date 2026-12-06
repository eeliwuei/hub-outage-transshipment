"""Recompute the descriptive original three-fit comparison from the historical archive layout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def validation_curve(folder, cell, arm, seeds):
    curves = []
    for seed in seeds:
        file = folder / 'runs' / f'{cell}_{arm}_s{seed}.json'
        records = json.loads(file.read_text())['curve']
        curves.append({r['train_episodes']: round(r['reward'], 3)
                       for r in records if r['which'] == 'iterate'})
    steps = sorted(curves[0])
    assert all(sorted(c) == steps for c in curves)
    return {step: np.mean([c[step] for c in curves]) for step in steps}


def replay(folder):
    archive = json.loads((folder / 'shdpo.json').read_text())
    result = {}
    for size in (10, 20):
        for obs in ('full', 'hidden'):
            cell = f'N{size}_{obs}_k0.0'
            historical = next(row for row in archive['ablations']
                              if row['cell'] == cell and row['ablation'] == 'notrans')
            rewards, hashes = {}, {}
            for design in ('full', 'notrans'):
                fits = []
                for seed in range(3):
                    p = folder / 'test_arrays' / f'{cell}_{design}_s{seed}.npz'
                    hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
                    with np.load(p, allow_pickle=False) as a:
                        r = a['reward']
                        assert r.shape == (20_000,) and np.isfinite(r).all()
                        fits.append(r)
                rewards[design] = np.stack(fits).mean(axis=0)
            structured = float(rewards['full'].mean())
            direct = float(rewards['notrans'].mean())
            loss = (structured - direct) / abs(structured)
            for quantity, reference in ((structured, 'full_seeds0to2'), (direct, 'ablation_mean'),
                                         (loss, 'rel_loss_of_ablation')):
                np.testing.assert_allclose(quantity, historical[reference], rtol=1e-10, atol=1e-10)
            result[cell] = dict(structured=structured, direct=direct, direct_loss_percent=100*loss,
                                array_sha256=hashes)
            direct_curve = validation_curve(folder, cell, 'notrans', range(3))
            crossings = {}
            for count in (3, 5):
                curve = validation_curve(folder, cell, 'full', range(count))
                target = max(curve.values())
                full_hit = next(step for step, value in curve.items() if value >= target)
                direct_hit = next((step for step, value in direct_curve.items() if value >= target), None)
                if count == 5:
                    assert direct_hit == historical['episodes_abl_to_reach_full_best_val']
                crossings[f'{count}_structured_3_direct'] = dict(
                    structured_target=target, structured_first_episode=full_hit,
                    direct_first_episode=direct_hit, last_checkpoint=max(direct_curve),
                    direct_right_censored=direct_hit is None)
            result[cell]['descriptive_validation_crossings'] = crossings
    return dict(split='Archived original S-HDPO experiment, separate from test3 and the fresh A4 test',
                fit_seeds=[0, 1, 2], matched_episodes_per_fit=20_000, cells=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shdpo_out', type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.shdpo_out), indent=2, allow_nan=False))
