# Data and code accompanying the manuscript

## Reproduce the main comparisons

The `test3_arrays/` directory contains the 18 original NumPy files for six settings (10, 20 or 50 stores, with visible or hidden hub status). Each setting has three files: the fitted planner (`policy3`), the selected original heuristic, and the selected stronger comparator. The `registered` and `strict_2E` entries of `verdict3.json` identify those two comparators. Within a setting, row i in each file refers to the same held-out episode. Each file contains 20,000 episodes; pairing three policies does not increase this denominator. Shared paths across information settings also preclude treating all six panels as independent cohorts.

Run these commands from this directory with Python 3 and NumPy. They only read the archived outputs. They do not call a simulator.

```sh
python check_archived_arrays.py
python secondary_contrasts.py
```

The first command checks all 18 original file hashes against `test3_sources.json`, then verifies twelve comparisons against `independent-table-check.json`. It prints the candidate mean reward, comparator mean reward, mean paired difference, standard error of that difference, percentage gain relative to the comparator, and difference in normalized shortage CVaR for each comparison. The JSON output also gives both source hashes and the episode count. The second command reproduces the retrospective reward-component and visibility contrasts. To regenerate the figure and CSV from the summary, also install Matplotlib and run:

```sh
python plot_test3.py verdict3.json figures
```

### Array fields and scale

- `reward` is mean system reward per scored week for an episode. `rev`, `order`, `hold`, `pen` and `trans` give mean weekly sales revenue, ordering cost, holding cost, lost-sales penalty and transfer cost. Subtract the four costs from revenue to obtain reward. Historical output keys containing “profit” refer to this penalized reward.
- `windows` holds 13 non-overlapping 20-week sums of network unmet demand per episode. Pool the 260,000 windows for each policy, take the mean of the largest 13,000, and divide by nominal weekly network demand. Subtract the comparator value from the planner value to obtain the reported CVaR difference. Differences below zero indicate lower tail shortages. `wmax` is an additional archival episode-level field unused in these calculations.
- `test3_sources.json` documents the network size, observation regime, episode count, demand normalizer and hashes. Each NPZ is byte-for-byte the original archive file. The JSON manifest is an extract: its policy-summary SHA-256 values identify the original metadata records from which the normalizers were read. The NPZ hashes are also recorded in the independent check.
- `verdict3.json` supplies the archived confidence intervals and adjusted bootstrap tail fractions. The two commands above reproduce point estimates and the named secondary contrasts. The release does not include the original bootstrap resample indices or outputs for every alternative policy. The `test3_comparison.csv` file contains the points and strict-comparison intervals used for the figure.

## Retrospective checks

`context-v5-complete.json` provides the corrected numerical upper benchmarks used in the paper. For any upper estimate U and historical policy mean J the displayed percentage is 100(1 − J/U). The corrected results supersede the upper-gap fields in `verdict3.json`. The interval conventions for the sampled bound are nominal. The corrected calculation reuses the historical mean and does not evaluate a new policy.

`regimes.json` contains the fitted monthly transition matrix, the weekly conversion used by the simulator, and the three estimated GSCPI state means. One simulator period is one week. The archived `stationary` field is the stationary law of the monthly matrix. The stationary law of the weekly matrix, (0.4797, 0.3302, 0.1901), is computed by `r2_derived.py` and stored in `r2_derived.json` under `regimes.stationary_weekly`, which leaves `regimes.json` as archived. It differs from the monthly law by at most 0.0069 in any state. The simulator code is in `../env/`. The disruption rates conditional on those states are model inputs.

`secondary_contrasts.py` reproduces `secondary_contrasts.json` from the original test arrays. Within each network size it recovers the same integer total demand for every scored episode across both policies and both information settings. The check uses the identity that sales revenue plus the shortage charge equals 26 times realized demand. The paired change in the two relative gains uses the episode-level influence function of each ratio of means. A normal critical value for three Bonferroni-adjusted intervals gives the reported simultaneous intervals, conditional on the fitted policies. The reward components contain income and savings with positive signs, and extra costs with negative signs. These descriptive calculations were specified after the historical test evaluation.

The release contains the primary heuristic comparisons and the learned-policy comparisons described below. Full training trajectories, other baseline families and the older transport experiment’s episode arrays are outside the scope of this directory. The fitted model files are described in `../models/README.md`.

## Original S-HDPO transport experiment

The archived output `original_transport_replay.json` holds the four historical three-fit comparisons reported in Section 6.4 and Appendix B. It was produced by `python original_transport_replay.py /path/to/work/main/shdpo/out`. That command needs the older experiment's test arrays and validation run records, which are not released (see above), so the script cannot be rerun from this supplement alone. `original_transport_replay.json` records paired fit identifiers, both reward means, percentage loss relative to the structured policy, and the hashes of all 24 source arrays. A negative loss favours the direct transport head. The validation replay reports the first checkpoint at which each arm reaches the structured maximum. It reconstructs the historical five-versus-three comparison and also uses the same three fitting seeds on both sides. A null crossing is right-censored at the last checkpoint. This split predates the D2P comparison and the five-fit structural test.

The separate fixed-ordering-rule experiment is documented in `conditional_training.json`. It records the counted budgets and hashes for all 30 direct transport fits. Quantities ordered can differ because the rule acts on the inventory left after each policy's shipments. The file reports training only.

The file `conditional-archive-audit.json` gives the hashes of two archived evaluation schedules, their completion counts and source-record hashes. Its `partial_counts` field shows that 439 of 1,875 scheduled evaluation tasks (23%) were completed, 229 of 1,518 on one host and 210 of 357 on the other. The counts track work completed and do not estimate reward or shortages.

## Fitting seeds and training budgets

`fit_variation_and_budgets.json` reports the five existing S-HDPO v2 held-out mean rewards for each setting. For hidden hubs it also reports those same fits with the probe rule enabled. The ranges and sample standard deviations describe fitting-seed variation on fixed evaluation paths. The file traces each selected planner back through its archived CMA and refit receipts, separates optimizer rollouts from all train-split evaluations, and gives the SHA-256 fingerprints of the records. Some cells reuse upstream refits. The selected chain counts do not include construction of the upstream value tables.


## Learned policies and probe comparisons

In addition to the 18 unmodified files above, `learned_arrays/` contains 48 lossless extracts. There are 30 ordinary S-HDPO v2 evaluations (five fitting seeds in each setting), 15 evaluations of the same hidden-hub fits with the probe heuristic tuned for those fits, and three evaluations of D2P with its probe disabled. Only the original `reward` and `windows` arrays are copied; each array retains its original values, type and episode order. `learned_sources.json` gives SHA-256 fingerprints of the original NPZ file, the two-column export, and the original evaluation summary.

```sh
python check_learned_comparisons.py
python check_learned_comparisons.py --reward-intervals
```

The first command checks reward means, their standard errors and shortage CVaR for each recorded fit. It then compares D2P to the five-fit average in the same episodes, calculates the six headline gains (with probes enabled and tuned separately for each policy in the hidden settings), checks the learned reference used in the main table, and verifies the D2P and S-HDPO rankings with and without probes. The reward standard error uses the 20,000 episode-level **paired differences**. Tail shortage for a learned comparator is the mean of its five seed-specific CVaRs. The exported shortage-window arrays have the original archive's float32 precision; rounding at the point of storage changes these seed-specific CVaRs by less than 0.000000003 relative to the original evaluation summaries.

The optional command also reconstructs the recorded **reward-difference** intervals using only paired resampling of those same stored episodes. The `families.vs_shdpo2` and `families.vs_shdpo2_probe` outcomes in `verdict3.json` use 10,000 resamples (NumPy default random generator, seed 20261203 plus the zero-based within-family cell index, 2.5th and 97.5th percentiles). The separate four-way probe decomposition uses 4,000 resamples and seed 20261203, so its archived interval for the same point contrast can differ slightly. This command checks CVaR point estimates. CVaR intervals are archived with their corresponding comparator-family rows in `verdict3.json`; the original analysis resampled whole episodes jointly across policies and retained all 13 windows for each sampled episode.

## Derived figures and bootstrap seeds

```sh
python r2_derived.py
python check_bootstrap_seeds.py
```

`r2_derived.py` writes `r2_derived.json` from the archived arrays and JSON files only (about 30 s, NumPy). It first checks every array against the SHA-256 values in the manifests. It then computes the paired differences, standard errors and 95% bootstrap intervals for the probe comparison in Table 2 (D2P without probe minus the five-fit S-HDPO average, with per-fit-seed contrasts), the operating-margin gains over the tuned pooling rule (sales revenue minus ordering, holding and transfer costs, so that reward equals this margin minus `pen`), the completion fraction of the conditional evaluation schedules, and the stationary laws of the monthly and weekly regime chains. It reproduces the reward accounting in Table 4 of the paper and the archived intervals for the learned-policy comparisons as built-in checks.

`check_bootstrap_seeds.py` writes `check_bootstrap_seeds.json`. For every row of the heuristic families in `verdict3.json` whose two policies are in `test3_arrays/`, it rebuilds the archived 95% reward interval with 10,000 episode resamples and `numpy.random.default_rng(20261203 + k)`, where k is the zero-based row index within the family. All 19 checkable rows match the archived intervals. Every archived one-sided tail fraction equals the resampling floor 1/10,001 before the Holm adjustment.
