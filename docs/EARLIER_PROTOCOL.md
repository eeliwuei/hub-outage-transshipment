# Earlier protocol and transport architecture study

Moved from the appendices of an earlier draft of the paper. Labels in parentheses refer to that draft.

# Earlier protocol, comparison set and criteria

The project began as a comparison of control policies and was reorganised around the probe mechanism after the results above. This appendix records the earlier protocol and how the policies fared against it, so that the selection of what is reported in the main text can be checked.

#### Development rounds and splits

Training, validation, development and each test stage used separate random-number streams. Earlier rounds used two test splits for structured and anchored differentiable policies. A third split compared the planner, the tuned heuristics and the numerical benchmarks, and its records are in the repository. The archived policies were selected before the third split was opened. The fourth split is used throughout the main text.

#### Original comparison set

The original protocol named the best of B1–B5 on validation episodes as the reference in each setting. This selected the untuned rule B5 in all three visible settings, B4-belief at 10 stores with hidden hubs and B5-belief at 20 and 50 stores with hidden hubs. The tuned pooling rule was added before the third split because the original set omitted heuristics that were stronger on validation. Table (tab:orig) gives the comparison with the original set on the fourth split. Those gains combine a change in decision rule with a change in tuning effort.

| Setting | Planner | Ref. | Ref. mean | Diff. (SE) | Gain | 95% CI | $`\Delta`$CVaR |
|:---|---:|:---|---:|---:|---:|---:|---:|
| N10 visible | 4615.2 | B5 | 4289.9 | 325.3 (0.99) | 7.58% | \[323.3, 327.2\] | $`-0.743`$ |
| N10 hidden | 4123.5 | B4-belief | 3519.9 | 603.5 (2.02) | 17.15% | \[599.5, 607.5\] | $`-1.047`$ |
| N20 visible | 9818.5 | B5 | 9189.8 | 628.7 (1.56) | 6.84% | \[625.6, 631.7\] | $`-0.943`$ |
| N20 hidden | 9076.2 | B5-belief | 8045.8 | 1030.4 (3.16) | 12.81% | \[1024.3, 1036.7\] | $`-0.642`$ |
| N50 visible | 24271.6 | B5 | 22853.0 | 1418.6 (2.61) | 6.21% | \[1413.5, 1423.8\] | $`-0.352`$ |
| N50 hidden | 22611.6 | B5-belief | 20503.9 | 2107.8 (4.82) | 10.28% | \[2098.3, 2117.1\] | $`-0.620`$ |

Planner against the original reference (best of B1–B5 on validation) on the fourth test split. Columns as in Table (tab:main)

#### Criteria

The protocol asked whether the relative gain in mean reward reached 5% in at least four of the six settings, with a positive gain and no detected increase in shortage CVaR. Against the original set the planner meets this in all six settings. Against the tuned pooling rule it meets it in the three hidden settings only, one short of four. None of the six comparisons with the learned policy reaches 5%. A second criterion asked for a gap of at most 5% to the numerical upper benchmark in four settings. Three settings meet it with the full-information benchmark and five when hidden settings use the delay-one benchmark (Table (tab:bounds)). A third criterion concerned the transport architecture of the learned policy and was not shown to be met (Appendix (sec:secondary)). We report these outcomes for completeness and draw no conclusion from the 5% threshold in the main text.

#### Ablations on the third split

Two ablations of the planner were run on the third split. Switching off transshipment cost 42% to 58% of reward. With visible hubs, using the raw information-relaxation value function without the refit cost 2.5% at 10 stores and 6.8% to 6.9% at 20 or 50 stores. In hidden settings, where the raw-value variant still used the tuned probe, the loss was 15.5% to 27.4%.

# Transport architecture and training budgets

An earlier experiment tested the transport architecture within version 1 of S-HDPO (Section (sec:method)). The policy kept its ordering architecture and replaced the structured transport head with a network that predicted shipments directly. We recomputed the comparison from the original test arrays for three paired fitting seeds and 20,000 shared episodes per fit. At 10 stores the direct head scored 0.06% less than the structured head with visible hubs and 1.00% more with hidden hubs. At 20 stores it scored 0.67% more and 0.15% less, respectively. None of these four point estimates reaches the specified 2% loss. Even if both unmeasured 50-store settings crossed that threshold, this original-policy comparison could not supply the required three reward losses. This earlier split contains no corresponding 50-store comparison. On the earlier validation curves, the structured head at 10 stores with visible hubs first reached its own best mean reward after 6,400 training episodes. The direct head reached that same target after 25,600 episodes when the target used all five structured fits, and after 32,000 when both groups used the same three fitting seeds. The choice also mattered at 20 stores with hidden hubs. The direct head reached the five-fit target after 15,360 episodes, but never reached the three-fit target within the 23,040-episode budget. These descriptive comparisons use different targets. The historical split establishes neither the five-fit learning-time comparison nor its six-setting success count.

A separate diagnostic fitted a direct transport head while retaining the planner’s ordering rule. The fixed rule acts on the stock remaining after each policy’s shipments, so realised orders can differ. The five fits in each setting had per-fit budgets of 121,536,480 and 91,927,680 periods at 10 stores, 50,943,360 and 40,872,000 at 20, and 12,729,600 and 7,758,816 at 50 (visible and hidden). The corresponding planner construction accounts charge 65,352 short refit episodes of 156 periods and 1,011,452 other training and selection episodes of 312 periods across the six settings. Counting each selected policy’s dependencies gives $`5(65{,}352\times156+1{,}011{,}452\times312)=1{,}628{,}839{,}680`$ periods. Shared initial tables are charged to each policy using them, so this total measures the allocation to the 30 fits. Independent evaluation stopped after 439 of 1,875 scheduled evaluation tasks (23%), before the six-setting comparison was complete. The repository documents the coverage by host.
