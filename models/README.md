# Fitted model files

The code loads model files from fixed paths inside the code directories, so the files stay there and this page describes them.

## S-HDPO v2 checkpoints: `shdpo2/ckpt/`

40 files named `N{N}_{obs}_k0.0_full_s{seed}.pt`, with N in 2, 10, 20, 50, obs in `full` (visible hubs) or `hidden`, and seed 0 to 4. `k0.0` is the outage capacity fraction (0 in every reported setting) and `full` is the complete model variant, as opposed to the ablations R1 to R4, which are not included.

Each file is a `torch.save` dictionary with these keys:

| key | content |
|---|---|
| `state` | `state_dict` of `model2.Anchored`: a three layer MLP (`net.0`, `net.2`, `net.4`, weights and biases, float64) that outputs a residual around the anchor rule |
| `N`, `obs`, `kf`, `variant`, `seed` | the cell and run identifiers (`kf` = 0.0, `variant` = `'full'`) |
| `probe` | probe argument passed to `train2.build` (0.0 for these runs) |
| `tag` | the file name without extension |

Loading, as done in `verdict/eval_test3.py` and `examples/quickstart.py`:

```python
import torch, train2 as T2            # shdpo2/ on sys.path
ck = torch.load('shdpo2/ckpt/N10_full_k0.0_full_s0.pt', weights_only=False)
model, policy = T2.build(ck['N'], ck['obs'], 0.0, 'full', ck['seed'], ck['probe'])
model.load_state_dict(ck['state'])    # policy(state) -> (q, X), batched numpy
```

The checkpoint holds only the learned residual. The anchor rule is rebuilt at load time from three other files:

| file | needed for | status |
|---|---|---|
| `baselines/out/b5_theory.json` | all checkpoints | not stored; regenerate with `(cd baselines && python theory.py)` (about 10 s, deterministic) |
| `shdpo2/out/m1_buffer.json` | all checkpoints | included. It is the `m1_buffer_used` entry of the archived summary `shdpo2/out/shdpo2.json`, written back in the format `m1.py summary` produces. If this file is absent the code silently uses a zero buffer and the policy is not the trained one. |
| `baselines/out/tune/B5_belief_N{N}_k0.0.json` | `hidden` checkpoints | included (tuned parameters of the hidden anchor from the first experiment round) |

With these files in place the checkpoints reproduce the archived arrays in `results/learned_arrays/` up to floating point rounding (see `examples/quickstart.py shdpo`).

## D2P value tables: `policy3/out/`

The fitted separable stock values of the D2P planner are read by `policy3/final3.py:load(name, N, obs)` from `policy3/out/{name}.npz` together with `policy3/out/{name}.json`. The final tables are the ones listed in `P3_FINAL` in `verdict/eval_test3.py`:

| setting | name | shape of `sl` |
|---|---|---|
| N2 visible / hidden | `cma_N2_full_ir2` / `cma_N2_hidden_ir2_c` | (2, 12, 401) |
| N10 visible / hidden | `cma_N10_full_c` / `cma_N10_hidden_c` | (10, 12, 797) |
| N20 visible / hidden | `cma_N20_full_c` / `cma_N20_hidden_c` | (20, 48, 750) |
| N50 visible / hidden | `cma_N50_full_c` / `cma_N50_hidden_c` | (50, 60, 783) |

Keys of each `.npz`, as written by `policy3/cma3.py`:

| key | content |
|---|---|
| `sl` | float32 array (N, nE, Y): slope of the stock value of store i in exogenous state e at integer stock level I. The value table is `v[..., 0] = 0`, `v[..., I] = sl[..., 1] + ... + sl[..., I]` (see `final3.load`). nE is 3 regimes times 2^G hub patterns for G <= 4 hubs, and the lumped space (regime, number of hubs down, own hub down) at 50 stores. Y is the stock grid length, `ceil(400 s_max) + 1` for the largest store size factor. |
| `knots` | knots of the optional pooled stock context; empty in all final tables |
| `lump` | bool, forces the lumped exogenous space also for G <= 4; False in all final tables |
| `ctm` | float, transport cost multiplier used inside the planner |
| `probe` | JSON string with the probe rule parameters `rho`, `kappa`, `tau` (hidden hubs), or `null` |

The companion `.json` holds `args` (the `cma3.py` command line), `rec` (the two candidates `x0` and `mean`, each with the scale vector `x`, `train_eval`, `val`, `val_se`, `probe`, `ctm`), `selected` (the candidate with the higher train evaluation), `episodes` and `wall`. `final3.info` reads the probe parameters from `rec[selected]`. The `init` entry of `args` names the intermediate fit file (`out/fit_*.npz`) the scale search started from; those intermediate files are not included.

```python
import final3 as P3F                      # policy3/ on sys.path, after `make`
planner = P3F.load('cma_N10_hidden_c', 10, 'hidden')   # planner(state) -> (q, X)
```

## Information relaxation value tables: `bounds2/out/v2_*.npz`

Four files, one per network size, named in `VF` in `policy3/planner3.py`. They are the separable values fitted for the upper benchmark with visible hubs (`bounds2/ir2.py train`) and are the starting point of the D2P refit (`fit3.py --init ir2`, loaded by `planner3.load_ir2`). Keys: `theta` (float64, (N, nE, K): knot values of the piecewise linear tables), `nb`, `vnb`, `kstep` (grid and knot parameters passed to `ir2.Tab`). The `.json` next to each file is the training record. `ir2.load_theta` reads them, and it also needs the multipliers in `bounds/out/lagr_N{N}_k0.0.json`.

## Tuned heuristic parameters

`baselines/out/tune/{K}_{info}_N{N}_k0.0.json` (first round, 70 files) and `baselines2/out/tune/*.json` (final references, 94 files). Each file is the record of one CMA-ES tuning run; the policy is built from its `params` list by `baselines2/final2.py:build` or `baselines2/final2b.py:build`. `baselines2/out/selection2.json` and `selection2b.json` record which heuristic was selected per setting on validation data.

## What `policy3/out/final/*.npz` is

These eight files are evaluation outputs, not model parameters. `final3.py` writes them: `reward` (per episode mean reward on the validation episodes, 4,000 at N = 2, 2,000 at N = 10 and 20, 1,000 at N = 50) and `windows` (float32, 13 sums of network unmet demand over 20 periods per episode). `policy3/out/policy3.json` is the matching summary (selected candidate, validation mean, paired differences to the references).
