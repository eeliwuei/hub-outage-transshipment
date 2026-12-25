# Follow-up experiments: suspended ordering and probe orders

This folder holds the single-hub model, the small instance, the result files and the per episode arrays behind Sections 4, 5 and 7 of the paper. `check_paper_tables.py` recomputes the tables of the paper from these files and needs only NumPy:

```sh
python experiments/check_paper_tables.py
```

## Content

| path | content |
|---|---|
| `single_hub_model/probe_dp.py` | Exact belief dynamic program and one-step thresholds of the single-hub model (Section 4). `python probe_dp.py` prints the comparison of exact and one-step thresholds for every parameter set, about 100 s. `out_freight.json` is the stored output of the lateral supply cases. `lateral_cases.py` solves the model with lateral supply for all 14 environments. It was written after the environment results were known. `model_versions.py` solves the three versions (no lateral supply, with recourse, without recourse), with output in `out_versions.json`, and `unit_value_check.py` shows the effect of valuing a delivered unit at the order cost less 1 instead of 9 in the earlier model, `check_theorem.py` checks Theorem 1(iii) on 300 random parameter sets, and `side_checks.py` the side calculations quoted in Section 4. |
| `mechanism/` | Waiting time between a hub's recovery and the first positive delivery from it, and payments to closed hubs, on 2,000 validation episodes at 10 stores and 1,000 at 20 stores. `exp3_*.json`: planner with and without the probe. `exp3c_*.json`: the five learned policies, their untrained anchor and B6-belief, with and without the probe and with transport switched on or off inside the policy. `exp3b_*.json` is an earlier version. **Its cells without shipments (`noship`) are invalid**: shipments were deleted after the policy had computed its orders, so it still ordered as if supplied. They are kept for the record and not used. `wait_exp34_*.json`: waits with the number of censored recoveries and Kaplan-Meier means restricted to 52 periods. |
| `environments/<name>/` | The 14 one-parameter environments at 10 stores. `variant.json` is the change to the base environment and `exp1.json` the result on 2,000 validation episodes: planner with the probe, the same tables with the probe switched off, and the planner refitted without the probe. `cma_*_c` and `cma_*_n` are the two fitted tables and `arrays.npz` holds the per episode rewards, payments to closed hubs, freight and penalties. |
| `topologies/<name>/` | 10 resampled networks at 10 stores (`t10_*`) and 10 at 20 stores (`t20_*`), plus the original 20 store network (`b20`). `cma_*_c` are the planner tables fitted with the probe and `cma_*_n` without it, `b6_tune.json` is B6-belief retuned on that network, and `exp_test4.json` the result on 2,000 episodes of the fourth split, with per episode values in `arrays.npz`. `base/` holds the two refitted tables of the original 10 store network. |
| `further_networks/<name>/` | Ten 10-store networks added last. `h2_21` to `h2_25` have two stores per hub on average (`hubsize` 2; the hubs serve 3,1,1,2,3 / 1,3,1,4,1 / 3,2,1,2,2 / 1,1,3,3,2 / 2,3,1,1,3 stores) and `h1_21` to `h1_23` one store at every hub, each on a topology not used before (fourth test split). `pen0` has no lost-sales penalty and `pod` is the fee waiver, where an order to a closed hub is not charged and an order to an operating hub is paid in full, including units lost on the way (both validation episodes). `cma_*_c`, `_n` and `_H` are the fits with the probe rule, without tests and for the share of order. `result.json` holds the training scores of the candidates, the selection and the result on 2,000 episodes, `result.npz` the per episode rewards. Candidate names give the form, the tables (`n` or `c`) and the share. |
| `fixed_total/` | Test orders with the total quantity per hub held fixed, on the tables, trigger and shipments of the probe rule (`scripts/ablate.py`). `scripts/no_delivery.py` gives the probability that an open hub delivers nothing in each arm. `N10` and `N20` are the original networks, the others the six networks with two stores per hub on average. In the `.npz` files `one_M` puts M times the rule's quantity at the rule's store, `split_M` divides the same total over the stores of the hub, `rand_1` uses a random store, and `dem_m` switches hubs with exactly m stores to the share-of-demand rule (`dem_0`: every hub). Per episode rewards on the fourth split. The `.json` files add waits, units and the training rewards. |
| `test4/arrays/`, `test4/json/` | Per episode rewards, reward components and shortage windows of all policies on the fourth held-out split (20,000 episodes, original networks), with the run summaries. Learned policies have one file per fitting seed. `P3_refit` and `P3_refit_no_probe` are the planner refitted with and without the probe, available at 10 and 20 stores. |
| `refits/` | Four further fits of the planner with the probe rule (`p`) and four without it (`n`) at 10 and 20 stores, from starts that never used the rule: `R` the relaxation tables, `V` the tables fitted under visible hub status, followed by the fitting seed. Test arrays are `test4/arrays/*_neutral_*`. `fit_N*_full_sep2.npz` are the tables fitted under visible hub status from which the `V` fits start. |
| `priced/` | Planner tables of the hub resumption policy, tuned from initial thresholds 0.8 (`A8`) and 0.5 (`A5`). Test arrays are `test4/arrays/*_priced_*`, where `P1` is the model-based probe on the tables of the first refit. |
| `noship/` | Refits of the planner without lateral shipments (freight multiplied by 1,000), with (`Rp`) and without (`Rn`) the probe, two seeds, with test rewards and waits. |
| `scaled_ordering/` | Scaled ordering in the original networks: no dedicated probe, every store on a suspected hub keeps ordering a tuned share of its open-hub order. Six fits per network (`H` from the best fit without the probe, `HR*` and `HV*` from the other fits without it, `Hn` from the first pair at 20 stores, `HVp1` and `HRp0` from the best fit with it). The tuned share is `rho` in the stored `probe` entry. `sel_orig_*.json` holds the training scores of the six fits and of 18 fixed-share candidates (`G`, then `n`, `c` or `b` for the tables of the best fit without the probe, the first fit with it or the best fit with it, then the share) and the selected policy. `stats_scaled_*.json` holds the contrasts on the fourth split and `added_units.txt` the units each rule adds. Test arrays are `test4/arrays/*_hybrid*.npz`. In each environment and topology folder, `cma_*_H` is the fit there, `scaled_ordering.json` the selection and result, and `scaled_ordering.npz` the per episode rewards. |
| `share_of_demand/` | The share-of-demand rule in the original networks: selected planner tables and the training scores of its 18 candidates (`sel_floor_*.json`, names as for `sel_orig_*.json` with `F` for `G`). In each environment and topology folder, `share_of_demand.*` holds the selection among fixed shares and the result. `cma_*_FL` and `share_of_demand_fit.*` add a full fit where one was run. `zero_orders.json` counts how often the open-hub order is zero when the trigger fires. |
| `small_instance/` | The small instance of Section 5, solved on a belief grid, with stored output. `small_exact_beginning_stock.py` charges the holding cost on beginning stock instead. The environment variable `PEN` sets the lost-sales penalty. |
| `sweeps/` | Training scores of the hub resumption threshold and of the untuned share, and the log of the runs behind `test4/arrays/*_ext_*`. |
| `rollout/` | Rewards of the rollout policy on the first 400 test episodes at 10 stores. |
| `figures/` | Figure 1 of the paper with its script `fig1.py`, and Figure S1 of Online Resource 1 (`Fig2.pdf`). |
| `scripts/` | The scripts as they were run. See below. |

Names of the environments: `rec005`, `rec020`, `rec030` set the recovery probability, `hub1`, `hub2`, `hub10` the average number of stores per hub (`hub2` has hubs with 3, 2, 3, 1 and 1 stores), `cost5`, `cost20` the order cost, `loss2`, `loss4` the multiplier on the supply loss spread, `fr05`, `fr2`, `fr4` the multiplier on the lateral freight rate. `base` is the unchanged environment.

## Paper items

`python experiments/check_paper_tables.py` recomputes Tables 2 to 8 of the paper and Table S5 from the stored files. `check_tables.py` covers the older experiments, now mostly in Online Resource 1. Neither script covers the CVaR columns, the numerical upper estimates or the shipment-heuristic check.

| item | files |
|---|---|
| Table 1, one hub with several stores | `single_hub_model/hub_structure.py`, output `out_structure.json` |
| Table 2 and Online Resource 1 Section S3, small instance | `small_instance/small_exact.py` (needs PyTorch and a GPU, under a minute per case), stored output `results*.jsonl.txt` |
| Table 3, ways of ordering from a suspected hub | `test4/arrays/`, `scaled_ordering/`, `share_of_demand/` |
| Table 4, fixed total quantity, and the comparison by hub size | `fixed_total/` |
| Table 5 and Figure 1, environments | `environments/*/scaled_ordering.*`, `environments/*/share_of_demand*` |
| Table 6 and the per-topology table | `topologies/*/scaled_ordering.*`, `topologies/*/share_of_demand.*`, `topologies/*/b6_tune.json` |
| Table 7, further networks | `further_networks/` |
| Table 8, waits with intervals | `mechanism/wait_ci_*.json` |
| Table 9, no lateral shipments | `noship/`, `mechanism/exp3c_*.json` |
| Online Resource 1: trigger | `sweeps/trigger_N10.json` |
| Online Resource 1: fits and repeated refits | `scaled_ordering/`, `refits/`, `test4/json/` |
| Online Resource 1: all policies, archived planner, wrong filter | `test4/arrays/`, `mechanism/exp3_*.json`, `test4/arrays/*_ext_mis*` |
| Online Resource 1: earlier single-hub model and predictions | `single_hub_model/probe_dp.py`, `model_versions.py`, `out_versions.json` |

The paper calls scaled ordering the share-of-order rule. The share-of-demand rule is `form = floor` in the code. `scripts/sel_floor.py` selects its share, `scripts/floor_fit.sh` and `sel_floorfit.py` fit it in full at several hub sizes, `scripts/gaps.py` counts how often the open-hub order is zero, `scripts/tau_sweep.py` varies the trigger and `scripts/wait_ci.py` gives the intervals of the waits. `scripts/make_env2.py`, `new_chain.sh`, `new_all.sh` and `sel_new.py` built, fitted and evaluated the ten further networks. The first version of `sel_new.py` evaluated on the training episodes by mistake; the stored results come from the corrected version.

Material moved out of the paper: `../docs/EARLIER_PROTOCOL.md` (earlier comparison set, criteria and transport study) and `../docs/REWARD_ACCOUNTS.md` (reward components of the planner against the tuned pooling rule).

## Running an environment variant

The simulator reads an optional `variant.json` in the repository root (`env/core.py`). Without the file it is the base environment, and the archived arrays of all splits are reproduced unchanged. The keys are `rec`, `cost`, `freight`, `hubsize`, `loss_sd`, `topo`, `pen` (lost-sales penalty) and `pod` (1 for the fee waiver: orders to a closed hub are not charged). A change of `cost` or `pod` also needs the planner library built with the same value:

```sh
echo '{"cost": 20}' > variant.json
make clean && make ORDCOST=20
```

```sh
echo '{"pod": 1}' > variant.json
make clean && make POD=1
```

Remove `variant.json` and rebuild with `make clean && make` to return to the base environment.

The first episodes of the fourth split can be replayed against the arrays with the base environment:

```sh
python examples/quickstart.py d2p --N 10 --obs hidden --n 200 --split test4
```

Any fitted planner file runs with the probe entry stored in it, for example scaled ordering:

```sh
python examples/quickstart.py d2p --N 10 --obs hidden --n 200 --split test4 --table experiments/scaled_ordering/cma_N10_hidden_H.npz --array experiments/test4/arrays/N10_hidden_hybrid.npz
```

## About `scripts/`

These files are stored as they ran and are not adapted to this repository's layout. They expect a working tree `~/scv_route_a/work/main/` that contains the code folders of this repository (`env`, `baselines`, `baselines2`, `policy3`, `shdpo2`) and the scripts themselves in `route_a/`. `make_env.py` copies that tree once per environment and writes its `variant.json`. `run_env.sh` and `run_env2.sh` then fit the planner with and without the probe and evaluate (`exp1_eval.py`, `b6_tune.py`). `eval_test4.py` and `queue_test4.sh` produced the fourth split, `exp3_mech.py` and `exp3b_policies.py` the mechanism measurements, `tab*.py` and `ms_stats.py` the tables, and `ms_figs.py` the figures. `run_neutral.sh` and `eval_neutral.py` produced the repeated refits. `patch_priced.py` adds the two policies that price information to `planner3.py`, `run_priced.sh` tunes hub resumption, `eval_priced.py` and `wait_exp34.py` evaluate both, and `stats_exp34.py` computes the contrasts. `eval_ext.py` runs the variants of size and stores, the threshold sweep, the wrong filter and the second model-based probe. `patch_hybrid.py`, `run_hybrid.sh` and `eval_hybrid.py` cover scaled ordering, `run_nosh.sh`, `eval_nosh.py` and `exp1_nosh.py` the refits without shipments, `exp3c_policies.py` the learned policy without transport, `rollout_bench.py` the rollout policy, `mk_arrays.py` the per episode files of the environments and topologies, and `stats_review.py` and `paired_env.py` the contrasts. `hy_all.sh`, `hy_one.sh`, `hy_after.sh` and `hy_jobs.txt` ran the fits of scaled ordering in the 34 environments and topologies and the further fits in the original networks, `eval_hy.py` and `sel_hy.py` evaluated and selected, `sel_orig.py` did the selection in the original networks, and `eval_hybrid_fits.py`, `stats_scaled.py`, `wait_scaled.py` and `added_units_sel.py` the held-out rewards, contrasts, waits and added units. The policies that the patch scripts add are now part of `../policy3/planner3.py`: set `form` in the probe entry to `scaled`, `dp` (model-based probe) or `all` (hub resumption). The second model-based probe and the variants of size and stores remain in `eval_ext.py`. To rerun the scripts, rebuild that layout or change the paths at the top of each script.

## What was not run

The planner without the probe was not refitted at 50 stores. The environment experiment used the planner only. The learned policy was not retrained outside the original networks. The fee waiver was run in the original 10-store network only, without a full fit of the share-of-demand rule. Partial refunds and partial delivery from a closed hub were not simulated.
