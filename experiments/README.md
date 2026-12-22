# Follow-up experiments: suspended ordering and probe orders

This folder holds the single-hub model, the result files and the per episode arrays behind Sections 4 and 7 of the paper. `check_tables.py` recomputes the reported figures from these files and needs only NumPy:

```sh
python experiments/check_tables.py
```

## Content

| path | content |
|---|---|
| `single_hub_model/probe_dp.py` | Exact belief dynamic program and one-step thresholds of the single-hub model (Section 4). `python probe_dp.py` prints the comparison of exact and one-step thresholds for every parameter set, about 100 s. `out_freight.json` is the stored output of the lateral supply cases. `lateral_cases.py` solves the model with lateral supply for all 14 environments. It was written after the environment results were known. |
| `mechanism/` | Waiting time between a hub's recovery and the first positive delivery from it, and payments to closed hubs, on 2,000 validation episodes at 10 stores and 1,000 at 20 stores. `exp3_*.json`: planner with and without the probe. `exp3b_*.json`: planner, the five learned policies and B6-belief. |
| `environments/<name>/` | The 14 one-parameter environments at 10 stores. `variant.json` is the change to the base environment and `exp1.json` the result on 2,000 validation episodes: planner with the probe, the same tables with the probe switched off, and the planner refitted without the probe. |
| `topologies/<name>/` | 10 resampled networks at 10 stores (`t10_*`) and 10 at 20 stores (`t20_*`), plus the original 20 store network (`b20`). `cma_*_c` are the planner tables fitted with the probe and `cma_*_n` without it, `b6_tune.json` is B6-belief retuned on that network, and `exp_test4.json` the result on 2,000 episodes of the fourth split. `base/` holds the two refitted tables of the original 10 store network. |
| `test4/arrays/`, `test4/json/` | Per episode rewards, reward components and shortage windows of all policies on the fourth held-out split (20,000 episodes, original networks), with the run summaries. Learned policies have one file per fitting seed. `P3_refit` and `P3_refit_no_probe` are the planner refitted with and without the probe, available at 10 and 20 stores. |
| `figures/` | Figures 1 and 2 of the paper. |
| `scripts/` | The scripts as they were run. See below. |

Names of the environments: `rec005`, `rec020`, `rec030` set the recovery probability, `hub1`, `hub2`, `hub10` the number of stores per hub, `cost5`, `cost20` the order cost, `loss2`, `loss4` the multiplier on the supply loss spread, `fr05`, `fr2`, `fr4` the multiplier on the lateral freight rate. `base` is the unchanged environment.

## Paper items

| item | files |
|---|---|
| Tables 1 and 2, single-hub model | `single_hub_model/probe_dp.py` |
| Tables 4 and 5, mechanism and waiting times | `mechanism/` |
| Table 6 and Figure 1, environments | `environments/*/exp1.json` |
| Table 8, model with lateral supply against the simulation | `single_hub_model/lateral_cases.py`, `single_hub_model/out_lateral.json` |
| Table 9 and Figure 2, topologies | `topologies/*/exp_test4.json`, `topologies/*/b6_tune.json` |
| Tables 10 to 12, held-out comparison and reward accounts | `test4/arrays/` |
| Table A1 (Appendix A), benchmark gaps | upper benchmarks in `../results/context-v5-complete.json`, policy means from `test4/arrays/` |

## Running an environment variant

The simulator reads an optional `variant.json` in the repository root (`env/core.py`). Without the file it is the base environment, and the archived arrays of all splits are reproduced unchanged. The keys are `rec`, `cost`, `freight`, `hubsize`, `loss_sd` and `topo`. A change of `cost` also needs the planner library built with the same value:

```sh
echo '{"cost": 20}' > variant.json
make clean && make ORDCOST=20
```

The first episodes of the fourth split can be replayed against the arrays with the base environment:

```sh
python examples/quickstart.py d2p --N 10 --obs hidden --n 200 --split test4
```

## About `scripts/`

These files are stored as they ran and are not adapted to this repository's layout. They expect a working tree `~/scv_route_a/work/main/` that contains the code folders of this repository (`env`, `baselines`, `baselines2`, `policy3`, `shdpo2`) and the scripts themselves in `route_a/`. `make_env.py` copies that tree once per environment and writes its `variant.json`. `run_env.sh` and `run_env2.sh` then fit the planner with and without the probe and evaluate (`exp1_eval.py`, `b6_tune.py`). `eval_test4.py` and `queue_test4.sh` produced the fourth split, `exp3_mech.py` and `exp3b_policies.py` the mechanism measurements, `tab*.py` and `ms_stats.py` the tables, and `ms_figs.py` the figures. To rerun them, rebuild that layout or change the paths at the top of each script.

## What was not run

The planner without the probe was not refitted at 50 stores. The environment experiment used the planner only. The learned policy was not retrained outside the original networks. Payment on delivery and partial delivery from a closed hub were not simulated.
