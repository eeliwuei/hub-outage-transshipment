# Round 2 Formal Verdict (test2, n = 20,000, post-F2R repair)

**Verdict: `no_breakthrough`**

## Criteria Summary
- **(a) Registered (B1-B5, >=5%, Holm, CVaR not higher)**: **1/6** (need >=4) -> FAIL. (At >=1%: 5/6; N10_full fails CVaR).
- **(a-strict) Strict reference (B1-B6, B6-belief, anchor, D1, >=5%)**: **0/6** (strict_x3: 0/6) -> FAIL. (S-HDPO v2 loses to B6-belief in N20_hidden -1.54% and N50_hidden -2.13%).
- **(b) Gap <= 5% to validated full-info IR upper bound**: **2/6** (N20_full 4.03%, N50_full 3.64%; N2 route fails: 2.05% full, 22.36% hidden) -> FAIL. (Bound slack at N>=10 unknown.)
- **(c) Structure matters**: **FAIL** (R2/R4 lose <2% under full obs; R1 (unanchored round-1 structure) beats S-HDPO v2 in N10/N20 hidden).
- **(d) Beat every Kim method at N=2 by >=20%**: **PASS** (best Kim K3-greedy = 222.2 vs S-HDPO v2 N2_full 787.1, N2_hidden 623.9).

Full paired tables, strict-x3 tables, ablations, Kim tables, and episode budgets are in `baselines2/out/strict2.md` and `baselines2/out/strict2.json`.
