# Where the reward difference comes from

Moved from Section 7 of an earlier draft of the paper. The figures come from `experiments/test4/arrays/`.

## Where the reward difference comes from

The reward includes a lost-sales penalty of 26 per unit, so part of each difference in Table (tab:main) is avoided penalty. Table (tab:accounts) separates the components for the comparison with the tuned pooling rule. Without the penalty, the planner’s operating margin was higher by 1.44%, 1.68% and 2.07% with visible hubs and by 2.76%, 3.75% and 3.50% with hidden hubs. Avoided penalties made up 24.9% to 64.0% of the reward differences. In every setting the planner sold more and spent less on orders, and spent more on freight.

|             |         |        |            |            |        |               |        |
|:------------|--------:|-------:|-----------:|-----------:|-------:|--------------:|-------:|
|             |   Sales |  Order |    Holding |    Freight | Margin |    Lost-sales | Reward |
|             | revenue | saving |     saving |     saving |        | penalty saved |   gain |
| N10 visible |   116.3 |   95.2 |  $`-77.7`$ |  $`-61.3`$ |   72.4 |         116.3 |  188.7 |
| N10 hidden  |   227.8 |  272.4 | $`-351.2`$ |  $`-20.8`$ |  128.1 |         227.8 |  356.0 |
| N20 visible |   125.0 |  149.7 |   $`-3.9`$ | $`-103.9`$ |  166.9 |         125.0 |  291.9 |
| N20 hidden  |   182.6 |  465.0 | $`-246.5`$ |  $`-56.3`$ |  344.8 |         182.6 |  527.4 |
| N50 visible |   164.8 |  408.3 |      181.4 | $`-256.8`$ |  497.8 |         164.8 |  662.6 |
| N50 hidden  |   356.0 |  947.7 | $`-387.7`$ | $`-131.8`$ |  784.2 |         356.0 | 1140.1 |

Planner minus tuned pooling rule on the fourth test split, in currency units per period. Positive entries are improvements. The operating margin deducts ordering, holding and freight costs from sales revenue. Adding avoided lost-sales penalties gives the reward difference. Totals use unrounded components

The hidden-status rows show the trade described in Section (sec:twoways) in accounting terms. At 10 stores the planner with probes spent 272.4 less on orders than B6-belief and held 351.2 more in inventory cost. With a unit holding charge of one, that is 351.2 more units of beginning inventory on average. Repricing only that inventory at a holding charge $`\chi`$ gives a reward difference of $`356.0-351.2(\chi-1)`$, which reaches zero at about $`\chi=2.01`$. This is an accounting statement about the recorded orders and shipments. Policies fitted at a different holding charge would choose different inventory levels.
