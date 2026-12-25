# Small test orders and hidden hub recovery in distribution networks with lateral transshipment

Code, fitted model files and archived results for the manuscript

> Chunjie Yan, Wei Liu, Seojin Jang. Small test orders and hidden hub recovery in distribution networks with lateral transshipment. Manuscript, 2026.

Earlier versions of the manuscript had the titles "Lateral transshipment and replenishment in freight networks with observed or inferred hub outages" and "Lateral transshipment, suspended ordering and probe orders in distribution networks with hidden hub outages". Its result archive on the third held-out split is kept in `results/`.

The study is a simulation of a distribution network with 10, 20 or 50 stores (plus a 2 store diagnostic) served by regional hubs whose outages persist over time. It compares:

- a one period "dual-to-primal" (D2P) planner that uses fitted separable stock values and, when hub status is hidden, a probe order rule;
- tuned heuristic reference policies (B1 to B6 and their belief variants);
- a learned policy, S-HDPO v2, trained by differentiable simulation;
- information relaxation upper benchmarks.

With hidden hub status, stores that are supplied by lateral transshipment rarely order from their hub, so the hub's recovery goes unseen. The follow-up experiments in `experiments/` measure this wait and the gain from probe orders on a fourth held-out split, in 14 one-parameter environments, on 20 resampled networks and in 10 further networks (small hubs, no lost-sales penalty, a fee waiver under which orders to a closed hub are not charged), and compare the probe with a policy that keeps ordering a small share at every store (reduced ordering). A small instance solved on a belief grid gives the optimal policy as a benchmark. A single-hub model of the probe decision goes with them.

Code identifiers use the working names of the project: the simulator family is `KimNet(N, obs, kfrac)`, stores are "retailers", `obs='full'` means visible hubs and `obs='hidden'` means hub status must be inferred, and the D2P planner is `policy3`.

## Layout

| path | content |
|---|---|
| `env/` | simulator (`core.py`), differentiable torch twin (`env_torch.py`), evaluation and paired bootstrap (`evaluate.py`), exact dynamic programs for the 2 store diagnostic, regime chain `regimes.json`. See `env/README.md`. |
| `baselines/` | first round heuristics B1 to B5, exact HMM filter, CMA-ES tuner, theory levels for B5 (`theory.py`), wrapper for the Kim et al. learners (`kim.py`), tuned parameters in `out/tune/` |
| `baselines2/` | final heuristic references: B6, belief variants, tuning (`tune2.py`, `tune2b.py`), selection, final evaluation (`final2.py`, `final2b.py`), plain learned baselines D1 and P1 (`learners2.py`), tuned parameters in `out/tune/` |
| `policy3/` | D2P planner: `planner3.py` with the C step `plan3.c`, value refit `fit3.py`, scale search `cma3.py`, selection `final3.py`, fitted value tables in `policy3/out/` |
| `shdpo2/` | S-HDPO v2: model, training, evaluation, checkpoints in `shdpo2/ckpt/` |
| `shdpo/` | S-HDPO v1, the earlier architecture, compared in `docs/EARLIER_PROTOCOL.md` |
| `bounds/` | first round Lagrangian upper bound. `bounds2/ir2.py` starts from its multipliers. |
| `bounds2/` | information relaxation bound with a dual penalty for visible hubs, exact and lattice DPs used to validate it |
| `hbound/` | upper bounds for hidden hub policies (delay one information relaxation, Lagrangian, joint belief DP at 2 stores) |
| `verdict/` | held out evaluation on the `test3` split (`eval_test3.py`) and the comparison statistics (`verdict3.py`) |
| `models/` | description of the model files and where the code expects them |
| `experiments/` | single-hub probe model, mechanism, environment and topology experiments, per episode arrays of the fourth held-out split `test4`, and `check_tables.py`. See `experiments/README.md`. |
| `results/` | the result archive of the third held-out split `test3`: per episode arrays, JSON summaries, check scripts. Self contained, needs only NumPy. |
| `docs/` | experimental protocol with its dated deviation log (`DESIGN_MAIN.md`) and the method and result notes |
| `examples/quickstart.py` | short runs of the simulator and the stored policies |

The code directories sit side by side because the scripts import each other through relative `sys.path` entries (`../env`, `../baselines`, and so on). Do not rename them.

`baselines/`, `bounds/` and `shdpo/` are older code. They are kept for these reasons, found from the import graph: `baselines2/`, `shdpo2/` and `policy3/` import `filter.py`, `policies.py` and `tune_heur.py` from `baselines/`; `bounds2/ir2.py` and `bounds2/certify_grid.py` read the multipliers that `bounds/lagr.py` writes; `shdpo/` is the v1 model, and `shdpo2/r1_model.py` is its copy used as ablation R1.

## Requirements

Python 3.10 or later with NumPy, SciPy, PyTorch, Matplotlib and `cma`. A C compiler (gcc or clang) for the planner library. The tests listed below were run with Python 3.11, NumPy 2.4, SciPy 1.17, PyTorch 2.7 and Matplotlib 3.9 on macOS (arm64).

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

The bound scripts in `bounds2/` and `hbound/` were written for a CUDA GPU and take the device as an option (`--dev`, or `DP_DEV` for `dp2g.py`). Some defaults name a second GPU (`cuda:1`), so pass the device explicitly.

## Build the planner library

`policy3/planner3.py` loads `policy3/libplan3.so` with ctypes. Build it from `policy3/plan3.c`:

```sh
make            # cc -O3 -ffast-math -fno-finite-math-only -fPIC [-march=native] -shared policy3/plan3.c -o policy3/libplan3.so -lm
```

The Makefile works on Linux and macOS. The library keeps the name `libplan3.so` on macOS too, because the Python code loads that name. The build uses `-ffast-math`, so the last digits of planner results can depend on the compiler and CPU.

## Quick start

### 1. Verify the reported numbers from the archive

```sh
cd results
python check_archived_arrays.py          # hashes of the 18 test arrays, the twelve heuristic comparisons of Table 1
python check_learned_comparisons.py      # learned policy rows, probe comparisons
python check_learned_comparisons.py --reward-intervals
python secondary_contrasts.py            # reward components and visibility contrasts
python r2_derived.py                     # Table 2 intervals, Table 4 accounting, regime laws (about 30 s)
python check_bootstrap_seeds.py          # rebuilds the archived bootstrap intervals
python plot_test3.py verdict3.json figures   # Figure 1 and its CSV (needs Matplotlib)
```

These scripts read only the files in `results/`. `results/README.md` documents every file and array field. The directory is the computational supplement that accompanied the submission; two sentences of its README were updated to point to the simulator and the model files in this repository, and all data files are unchanged.

### 2. Run the simulator

```python
import sys; sys.path.insert(0, 'env')
import numpy as np
import core as C
from evaluate import evaluate

def order_up_to(state):                       # batched policy: state -> orders q (B, N), or (q, X)
    return np.maximum(60 * state.mu / 35 - state.I, 0)

m = evaluate(order_up_to, N=10, obs='full', kfrac=0.0, split='val', n=2000)
print(m['reward'], m['fill_rate'])
```

`env/README.md` gives the full interface. A stronger reference without any tuned parameter is the heuristic B5:

```sh
mkdir -p baselines/out && (cd baselines && python theory.py)     # writes baselines/out/b5_theory.json, about 10 s
python examples/quickstart.py b5 --N 10 --obs full --n 2000
```

This simulates the first 2,000 episodes of the held out split and compares them with the archived array `results/test3_arrays/N10_full_B5.npz`. On the test machine the per episode rewards were identical to the archive.

The tuned pooling rule (B6 with visible hubs, B6-belief with hidden hubs) and the stored S-HDPO v2 checkpoints run the same way:

```sh
make                                     # these commands import the planner module
python examples/quickstart.py b6    --N 10 --obs hidden --n 2000
python examples/quickstart.py shdpo --N 10 --obs full --seed 0 --n 2000
python examples/quickstart.py shdpo --N 10 --obs hidden --seed 0 --n 2000 --probe
```

### 3. Evaluate the fitted D2P planner

```sh
make
python examples/quickstart.py d2p --N 10 --obs full --n 2000
python examples/quickstart.py d2p --N 10 --obs hidden --n 2000
python examples/quickstart.py d2p --N 10 --obs hidden --n 2000 --no-probe
```

Each command loads the fitted value table from `policy3/out/` through `policy3/final3.py`, runs the planner on the first n held out episodes in one process and compares the per episode rewards with the archived array (`results/test3_arrays/N10_full_policy3.npz` and so on). With n = 2,000 a run takes about 15 to 25 s at 10 stores. The paper reports the mean over all 20,000 episodes, 4620.1 with visible hubs and 4131.6 with hidden hubs at 10 stores; `--n 20000` reproduces these in a few minutes. On the test machine the per episode rewards were identical to the archive.

The evaluation used in the paper is `python verdict/eval_test3.py TAG N OBS KIND [--seed S] [--nw 16]`, which runs all 20,000 episodes in parallel worker processes and writes `verdict/out/test3/TAG.json` and `verdict/out/test3_arrays/TAG.npz`. `KIND` is `policy3`, `P3_no_probe`, `P3_no_trans`, `P3_raw_ir2`, `shdpo2`, `shdpo2_probe`, or a heuristic name such as `B5`, `B6`, `B4-belief`, `B6-belief`.

## Paper tables and figures

The tables and figures of the current paper are listed in `experiments/README.md` and are recomputed by `python experiments/check_paper_tables.py`. `check_tables.py` covers the older experiments, now mostly in Online Resource 1.

The table below covers the archive of the third held-out split in `results/`, which `docs/EARLIER_PROTOCOL.md` describes. Item numbers in this table follow the earlier version of the manuscript. Every number can be checked from `results/` without running the simulator. The last column names the code that produced the underlying arrays.

| item | check script and data in `results/` | generating code |
|---|---|---|
| Table 1, held out mean reward, paired differences, CVaR differences | `check_archived_arrays.py` (heuristic rows) and `check_learned_comparisons.py` (S-HDPO rows) on `test3_arrays/`, `learned_arrays/`; intervals in `verdict3.json`, rebuilt by `check_bootstrap_seeds.py` | `verdict/eval_test3.py`, `verdict/verdict3.py` |
| Figure 1, reward gains and CVaR differences | `plot_test3.py verdict3.json figures`; points and intervals in `test3_comparison.csv` | `verdict/verdict3.py` |
| Table 2, probe orders in the hidden settings | `check_learned_comparisons.py`, `r2_derived.py` on `learned_arrays/*_probe_*`, `*_P3_no_probe.npz`; output `r2_derived.json` | `verdict/eval_test3.py` (kinds `shdpo2_probe`, `P3_no_probe`) |
| Table 3, upper estimates, planner gaps, heuristic headroom | `context-v5-complete.json` (corrected upper benchmarks; these supersede the gap fields of `verdict3.json`) | `bounds2/ir2.py`, `hbound/irh.py`, `hbound/joint2.py`, `hbound/lagh.py`; notes in `docs/BOUND2.md`, `docs/HBOUND.md`. The script that produced the corrected file is not in this repository. |
| Table 4, planner minus tuned pooling rule by reward component | `r2_derived.py`, `secondary_contrasts.py` on `test3_arrays/`; outputs `r2_derived.json`, `secondary_contrasts.json` | `verdict/eval_test3.py` |
| Section 6.4 and Appendix B, transport architecture and training budgets | `original_transport_replay.json`, `conditional_training.json`, `conditional-archive-audit.json`, `fit_variation_and_budgets.json` | `shdpo/` (v1), `shdpo2/`; the v1 arrays are not included, so `original_transport_replay.py` cannot be rerun |
| Appendix A, construction of the benchmarks | `context-v5-complete.json` | `bounds2/`, `hbound/`, proofs in `docs/BOUND2.md`, `docs/HBOUND_proof.md` |

## What is not included

| missing | effect |
|---|---|
| `env_kim2024.py` and the original code of Kim et al. (2024) | `env/dp2.py`, `env/dp2_hidden.py`, `bounds2/dp2.py`, `env/test_nesting.py` and `baselines/kim.py` import it. Set `KIM2024_REPRO` to a folder that contains it (default `third_party/repro_kim2024`). It is third party code and is not redistributed here. Nothing in the 10, 20 and 50 store pipeline needs it. |
| Episode arrays of the older experiment rounds (splits `test` and `test2`, S-HDPO v1) | Outside the scope of the published archive. Summaries are in `docs/verdict_tables.md`, `docs/verdict2_tables.md`, `docs/RESULTS2.md`. |
| Raw outputs of the bound runs (per path values, logs, intermediate value tables, secondary settings with `kfrac` 0.5) | Large and tied to GPU runs. The collected numbers are in `bounds2/out/bounds2.json` and `hbound/out/hbound.json`. The four value tables that initialise the D2P fit are in `bounds2/out/`, and the first round outputs, including the Lagrangian multipliers, are in `bounds/out/`. |
| Intermediate fit outputs `policy3/out/fit_*.npz` and the validation reference arrays `policy3/out/refs/` | Only needed to rerun `cma3.py` or `final3.py` from the middle of the fitting chain. The final tables are included. |
| Training logs, learner checkpoints for D1 and P1, S-HDPO ablation checkpoints, first round tuning files for `kfrac` 0.5 and for 5 stores | Not used by the reported tables. Run records are summarized in `shdpo2/out/shdpo2.json`. |
| The full set of test3 arrays and summaries that `verdict/verdict3.py` reads (`verdict/out/test3/`, `verdict/out/test3_arrays/`) | `results/` holds the arrays for the reported comparisons, and `verdict/out/verdict3.json` (same file as `results/verdict3.json`) holds the statistics. Regenerating the full set means running `verdict/eval_test3.py` for every policy. |
| Job queue and launcher shell scripts | They were specific to the machines used. Arguments of every script are given in its docstring, and the settings of each run are recorded in `docs/DESIGN_MAIN.md`. |

Three practical notes. `baselines/out/b5_theory.json` is not stored; `(cd baselines && python theory.py)` regenerates it in about 10 s. `baselines2/final2.py` and `baselines2/select2.py` run only when the environment variable `FINAL2_RUNNER=v2` is set; this guard protected the held out splits during the study. Scripts write to `out/` and `logs/` folders inside their own directory and some expect those folders to exist.

## Documentation

`docs/DESIGN_MAIN.md` is the protocol as registered before the first run, followed by the dated log of deviations. The other notes report methods and results per component: `BASELINES2.md` (heuristic references), `RESULTS2.md` (S-HDPO v2), `POLICY3.md` (D2P planner), `BOUND.md` and `BOUND2.md` (bounds for visible hubs), `HBOUND.md` and `HBOUND_proof.md` (bounds for hidden hubs), and three verdict tables, one per experiment round. The paper's main comparisons come from the third round (`verdict3_tables.md`). The notes use the working vocabulary of the project, including the pre-registered pass or fail labels of the protocol, and their upper gap figures predate the corrected benchmarks in `results/context-v5-complete.json`. Where a note and the paper differ, the paper and `results/` are authoritative.

## Data sources

The supply pressure regime chain (`env/regimes.json`, also `results/regimes.json`) is a three state model fitted to the Global Supply Chain Pressure Index (GSCPI) published by the Federal Reserve Bank of New York, converted to a weekly transition matrix. The file contains the fitted matrices and state means, not the index series. The hub failure and recovery rates conditional on the regime are model inputs set in `env/core.py`.

Unit economics (price 26, order cost 10, holding cost 1, lost sales penalty 26, demand and supply loss mixtures) follow

> Kim, B., Kim, J. G., Lee, S. (2024). A multi-agent reinforcement learning model for inventory transshipments under supply chain disruption. IISE Transactions, 56(7), 715-728. https://doi.org/10.1080/24725854.2023.2217248

All other data in this repository are simulated.

## License

Apache License 2.0, see `LICENSE`. Copyright 2026 the authors.

## How to cite

```
Yan, C., Liu, W., Jang, S. (2026). Small test orders and hidden hub recovery in distribution
networks with lateral transshipment. Manuscript.
```

## Contact

Corresponding author: Seojin Jang (seojinygud@deepfarm.net). Chunjie Yan and Wei Liu contributed equally.
