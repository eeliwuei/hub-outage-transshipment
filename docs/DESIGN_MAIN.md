# Main line: transshipment networks under persistent correlated outages (KimNet-N)

Written 2026-11-29 before any code of this line exists. This file is the design and the pre-registration.
After the first training run of the new method it may only be changed by appending to "Deviations".

## 0. Why this line

Reproduction: in Kim, Kim & Lee (2024) the "disruption" is i.i.d. supply
loss; tuned base stock beats their method by 12%; transshipment is worth 0.4%. With persistent outages
(stress.py) transshipment is worth 27%, their method is 35% below the exact optimum, and mean-optimal and
tail-optimal policies differ. Nobody computed the risk-constrained frontier, nobody scaled it beyond 2
retailers, and a 2-retailer rule already reaches 95% of the optimum. The claim to test: at scale and with a
hidden regime, simple rules fail and a theory-structured differentiable policy comes provably close to
optimal.

## 1. Environment family KimNet(N, obs, kfrac)

Keep Kim's economics so that N=2, i.i.d. loss, is their original problem (regression-tested against a separate
reimplementation of their environment, `env_kim2024.py`, which is not part of this repository).

* Retailers i = 1..N, N in {2, 5, 10, 20, 50}. Zero order lead time and lost sales as in Kim (variant L=1 is
  secondary). Price 26, order cost 10, holding 1 on beginning inventory, unmet penalty 26, transshipment
  cost c_ij = 2 (1 + d_ij / d_bar) with d_ij the distance between fixed seeded locations in the unit square
  (N=2: c = 2 as in Kim). Transfer price cancels at system level and is dropped.
* Demand: Kim's mixture (per-period mean U{10..60}, sd drawn as in the code, rounded normal, >= 0), scaled
  per retailer by a fixed seeded size factor s_i in [0.5, 2] (s = 1 at N=2).
* Supply: G = max(1, ceil(N/5)) regional hubs; retailer i is served by its nearest hub. A common regime
  r_t in {0,1,2} follows the weekly GSCPI chain (`env/regimes.json`). Hub g has an up/down chain with
  failure hazard (0.01, 0.03, 0.08) by regime plus a common-shock hazard (0.001, 0.004, 0.012) that takes
  all hubs down together (Marshall-Olkin), and recovery probability 0.10 per period (mean outage 10). While
  hub g is down, each of its retailers receives at most kfrac x its mean demand; kfrac in {0, 0.5}.
  At N=2 there are two hubs (one per retailer) so that the stress case of `stress.py` is nested.
* Actions: continuous orders q_i >= 0 and transshipments X_ij >= 0 (zero lead, shipped before demand, cut
  proportionally to on-hand). Kim's discrete action set is available as a wrapper for N=2.
* Observation: `obs='full'` gives inventories, hub up/down and regime. `obs='hidden'` gives inventories and
  last period's delivered quantities only (hub state is revealed by short deliveries, the regime never).
* Episode: 52 warm-up + 260 scored periods. Splits train / val / test with disjoint SeedSequence entropy.
  Test: 20,000 CRN episodes per cell, touched once per final policy.
* Metrics: mean system reward per period (primary). Tail: CVaR95 of unmet demand per 20-period window
  divided by mean network demand (as in stress.py), and P(spell loss > one period of mean network demand).
* Risk-constrained problem: maximise mean reward subject to CVaR95 <= beta, beta in a grid that spans the
  mean-optimal and the tail-optimal policy; the unconstrained problem is beta = infinity.

A torch twin (float64) must equal the numpy env to 1e-9 on random rollouts.

## 2. Certificates

* Exact: value iteration at N=2 (full obs) on a fine grid; belief-state DP or a QMDP/FIB upper bound for the
  hidden case; risk-constrained frontier by Lagrangian DP on the augmented state where feasible, otherwise
  reported as "not computed".
* Upper bound on reward at any N: Lagrangian relaxation of the transshipment balance with multipliers
  lambda(regime, hub pattern) -> N single-retailer DPs; multipliers by subgradient. Second bound: perfect
  information on the outage path with penalties (information relaxation). Both validated against the exact
  optimum at N=2 (and N=3 or 4 if the DP is feasible). A bound that is not validated may not be reported.
* The bound is for full observation, so it also bounds the hidden case.

## 3. Methods

Baselines (all tuned on train/val with the same episode budget as the new method, CMA-ES where applicable):
B1 regime-blind base stock, no transshipment. B2 regime-aware base stock, no transshipment. B3 B2 +
nearest-neighbour rule "ship to a disrupted neighbour up to a tuned amount" (the 2-retailer rule that
reaches 95%). B4 B2 + myopic LP transshipment (one-period expected-shortage balancing). B5 theory-only
levels (Lundberg gamma, Perron prefactor, spill-kernel pooling), no tuning. K1-K3 Kim's hetero-maximax,
decentralised Q, centralised Q with their own code at N=2; independent tabular Q extended to N > 2 (their
hetero scheme is defined for two agents only; say so). P1 PPO (MLP, same budget). D1 vanilla
differentiable-simulation MLP (HDPO style, no structure).

New method S-HDPO (structured hindsight differentiable policy optimisation):
1. Belief layer: exact HMM filter over (regime, hub states) from deliveries; identity when obs='full'.
2. Order head: order-up-to level S_i = newsvendor level + f_i(belief) x theta_i(belief), where
   theta = log(C/eps)/gamma is the Lundberg buffer of T2 with the Perron prefactor of T2.6' computed from
   the model, and f_i is a learned bounded multiplier (softplus, initial value 1).
3. Transshipment head: each retailer keeps a learned protection level; excess above it is allocated to
   deficits by a differentiable transport step whose costs are c_ij minus a learned value of a unit at j;
   initial weights from the spill kernel kappa of T7.
4. Training: pathwise gradients through the torch twin on CRN batches, Rockafellar-Uryasev CVaR term with a
   dual variable for the risk constraint.
Ablations: A1 no Lundberg floor (plain MLP level), A2 no kernel initialisation, A3 no belief layer (stacked
last observations), A4 no transport structure (MLP outputs X), A5 no CVaR term.

Learning methods: 5 seeds per cell, all reported.

## 4. Pre-registered verdict

Primary cells: N in {10, 20, 50} x obs in {full, hidden} at kfrac = 0, unconstrained (6 cells), Holm at 0.05.
Paired bootstrap (10,000 resamples) on per-episode reward, seed-averaged.

"Breakthrough" iff all of:
(a) S-HDPO beats the best tuned baseline among B1-B5 by >= 5% of mean reward in at least 4 of 6 primary
    cells, CI excluding 0 after Holm, with CVaR95 not higher (paired CI of the difference contains 0 or is
    below 0);
(b) its gap to the validated upper bound is <= 5% in at least 4 of 6 primary cells, or it is within 1% of
    the exact optimum at N=2 in both observation modes;
(c) structure matters: A1 or A4 loses >= 2% reward, or needs >= 3x the episodes to reach the same val
    reward, in at least 3 primary cells;
(d) at N=2 with persistent outages it beats every Kim method by >= 20%.
"Useful but not a breakthrough": (b) and (d) hold and (a) holds with a margin between 1% and 5%.
Otherwise "no breakthrough"; report the numbers as they are, including the case that B3 or B4 is enough.
Risk-constrained cells (beta grid) and kfrac = 0.5, L = 1, N in {2, 5} are secondary and are reported in
full, never selected.

## 5. Rules

No test-driven choices. Count every simulated episode. No fabricated numbers; a run that did not finish is
reported as not finished.

## Deviations
D1 (2026-11-29, env build, env; interpretations of Sec. 1, made before any method was trained):
* Outage cap: K_i = floor(kfrac * mu_i), mu_i = 35 s_i. Reason: "at most kfrac x mean demand" read as an
  integer cap so integer actions keep integer stock (exact DP lattice). At N=2, kfrac=0.5 this is 17, not 17.5.
* Kim's i.i.d. supply loss also applies in loss='persistent' (r = max(q - L, 0), then capped at K_i while the
  hub is down). Reason: this nests both Kim's problem (no hubs) and stress.py (loss in the normal state).
* Size factors s_i log-uniform on [0.5, 2] (N > 2), seeded. Demand and supply loss of retailer i are
  max(round(s_i * Z), 0) with Z Kim's normal draw. Initial stock round(30 s_i). Reason: the design gives only
  the range; at s = 1 this is Kim exactly.
* Hubs: seeded k-means (Lloyd) on the retailer locations; each retailer is served by its nearest hub, every hub
  serves at least one retailer. d_bar = mean off-diagonal distance. N=2: one hub per retailer, c = 2.
* Hub chain: the failure hazards of the NEW regime r_{t+1} apply. A common shock takes
  every up hub down; down hubs recover with 0.10 independently, also in a shock period. Start: regime from its
  stationary law, all hubs up.
* obs='hidden' also gives the agent its own last order (needed to read the delivery; it carries no outside
  information).
* Shipments leave the beginning on-hand (before the supplier delivery), as in Kim; holding is charged on
  beginning stock, as in Kim.
* Spell (for P(spell loss > mu_net)): a maximal run of periods with at least one hub down, extended by 3
  periods (TAIL). The network unmet demand is summed within the spell; an episode counts if
  this sum exceeds mu_net = sum_i mu_i in a scored period. CVaR95: over all non-overlapping 20-period windows
  of the 260 scored periods (13 per episode), pooled over episodes, divided by mu_net.
* Persistent mode vs stress.py: the design's mode differs from stress.py (regime hazards, common shock, cap
  instead of the outage loss law). The flag loss='stress' gives stress.py exactly (test_nesting.py).
* Exact DP (dp2.py) uses a finite action grid (orders q <= 300, q in {0,5,...,25} or any integer >= 30 when the
  hub is up; shipments every integer up to 60) and truncates stock at 400. The env has no such limits.
* Hidden-case bound at N=2: upper bound = full-observation gain (the QMDP bound reduces to it in the
  average-reward criterion). Lower bound = simulated reward of belief-filter policies built on the DP tables,
  with a probe order level and belief threshold chosen on the train split.
D2 (2026-11-30, S-HDPO build, shdpo; interpretations of Sec. 3 made after val-only pilots and before any
test evaluation):
* Lundberg buffer: the unconstrained cells have no eps. theta_{i,r} = log(c_r C_i / eps_r)/gamma_i with an economic
  eps_r = h (1 + lambda_r H(theta)) / (42 lambda_r): holding h = 1 per period, a buffer unit used in a spell is worth
  p + pen - c = 42, lambda_r = onset hazard of the next period given regime r, H(x) = expected outage periods a unit
  at depth x is held (exact convolution). Solved as a fixed point. Reason: the plain h/(52 lambda) version gave
  buffers about 2x the brute-force optimum of a single retailer (out/theta_check.json, first version in the log).
  Outage persistence rho = 0.9 does not depend on the regime, so the Perron prefactor is c_r = 1 (computed).
* Spill kernel at zero lateral lead: kappa = E[rho^tau] (L = 0), 0 within a hub, T7.1(d) re-failure discount
  across hubs (one value, 0.708, for every cross-hub pair). It sets the initial log-weights of the transport step.
* Hidden obs: the order gate is fixed at P(own hub up) (no learned correction). Reason: the pathwise gradient cannot
  see the information value of an order; with a learned gate the train reward fell from 617 to 458 in a val-only
  pilot at N = 2. The filter is exact for G <= 4 and factored (assumed density) for G = 10; its likelihood gets a
  straight-through gradient (exact value, interpolated derivative) so that orders affect the belief in the gradient.
* Training: per-path clipping of the state adjoint d loss / d I_t at 2 x 52 sqrt(N) / (B Ts mu_net) (the pilots
  diverged without it, gradient norms up to 1e16); training episodes of 20 + 100 periods (val and test keep 52 + 260).
* A3 (no belief layer) is run under hidden obs only: under full obs the belief layer is the identity. A5 (no CVaR
  term) equals the full method in every unconstrained cell, so in the primary cells it is not a separate run; in
  the beta grid the unconstrained run is the A5 comparison.
D2 (2026-11-30, bounds, bounds; interpretations of Sec. 2):
* The Lagrangian bound certifies the long-run mean reward (gain), not the 260-period episodic mean. Reason: orders in
  the unscored warm-up are free (issue B-bounds-1), so an episodic bound valid for every policy must allow free start
  stock, which makes the price relaxation unbounded. The information-relaxation bound is computed for the episodic metric.
* Multipliers lambda(regime, hub pattern) for G <= 4; lambda(regime, number of hubs down) for N = 50 (exact lumped chain).
  Transport cost relaxed by c_ij >= (m_i + m_j)/2, m_i = nearest-neighbour cost. Multipliers by cutting planes (Kelley,
  trust region) with a no-arbitrage constraint, not plain subgradient. N = 20, 50 searches use a retailer subset as surrogate;
  values are certified on all retailers.
* "Validated" = checked against the exact N = 2 optimum; an N = 3 DP was not run.
D3 (2026-11-30, baselines, baselines; interpretations of Sec. 3 for B1-B5, K1-K3, P1, D1):
* Budget: 2e5 train episodes per method per cell at N <= 10, 1e5 at N = 20, 5e4 at N = 50 (time; the exact filter
  at N = 50 is slow). K1-K3 use their own protocol (1e6 periods = 3,205 episodes), not the common budget, because
  their learning-rate schedule is defined on 1e6 steps.
* Kim at N = 2: original code trained on one persistent-outage train path replayed 100 times (as stress.py).
  Their learners see binned stock only, so the same policy is reported in obs full and hidden. N > 2: only an
  independent decentralised Q (re-implementation); hetero-maximax is two-agent only.
* Hidden modes: B2-B5 use the MAP state of the exact HMM filter ('-filter') or a last-delivery detector ('-detect').
  The order cap while a hub is believed down is removed in the hidden modes (otherwise the policy never probes a
  believed-down hub). Reason: a first, capped run was far worse on val; it is kept in out/superseded_capped_hidden.
* B4 "myopic LP" is solved greedily (nearest up donors first, receiver target F^-1(1 - (c+1)/53)); exact when donors
  do not bind. B5 eps comes from a cost balance per joint-outage onset (HOLD / (42 lambda_r)).
* P1 and D1 see only the current observation (no memory) and act on 4 cheapest edges per retailer; PPO width 64,
  D1 width 128. 5 seeds in the primary cells and at N = 2, kfrac 0; not run at N = 5 or kfrac 0.5.
R2 (2026-12-01, before any round-2 run): round 1 ended "no breakthrough" (docs/verdict_tables.md:
(a) 2/6, (b) 0/6, (c) not met, (d) met). Round 2 keeps Sections 1-4 unchanged and adds:
* Fresh test split 'test2' (core.SPLIT_ID = 5, new SeedSequence entropy). Every round-2 final policy, INCLUDING every
  baseline, is evaluated once on test2 (n = 20,000); the verdict of round 2 uses test2 only. Round-1 test numbers are
  reported but never used for round-2 choices beyond what is already public in verdict_tables.md.
* No policy may read the clock state.t (the warm-up loophole, issue B-bounds-1). verdict/out/longrun shows the
  260-period episodic mean equals the 2,600-period long-run mean within SE for every round-1 policy, so the gain bound
  is used for (b), with that check repeated for the round-2 finals.
* Bounds may be tightened (certificates only; a tighter valid bound can only make (b) harder to fake). Every bound
  reported must be validated against the exact N = 2 DP.
B2r2 (2026-12-01, round-2 baselines, baselines2; written before any test2 evaluation of a baseline; records the
decisions of the first round-2 attempt, which left them unrecorded, and of its continuation):
* Clock: every baseline (val and test2) runs under common2.NoClock (state passed without t; any read of t raises). The
  exact filter (Filter2) counts its own calls instead of reading t; the B*-detect detector drops its t test (same output
  as round 1, checked on val: out/check_pol2.json). P1's critic keeps the t/T input of round 1 (training only; the
  deterministic actor used at val/test2 does not see t).
* '-belief' (hidden obs, internal check F1): exact filter -> pd_i = P(own hub down), regime probabilities p_r. B2-B4: order
  q_i = ceil(pu_i (S_up_i - pos_i)^+ + pd_i (S_dn_i - pos_i)^+) with belief-weighted levels S = mu_i sum_r p_r a[r,.] (no
  order cap). B3/B4/B5: receiver iff pd_i > tau_r, donor-eligible iff pd_j < tau_d and not a receiver; B3 = round-1
  nearest-neighbour rule, B4/B5 = round-1 greedy LP transport on these sets. B5-belief = theory levels with the same
  belief-weighted order; only (tau_r, tau_d) tuned. tau in [0.01, 0.99]. (Round-1 'belief' variants are not reused.)
* B6 (full obs): B5 with x = (y_0, y_1, y_2, ps, keep): regime buffer y_r mu_i (B5: Y_r mu_i / mu_net), pooling share ps
  on the receiver targets added to the donor's up level (B5: 1), donor protection level keep mu_j (B5: 0); x0 = B5
  exactly (checked: out/check_pol2.json). Bounds y in [0, 8], ps in [0, 3], keep in [0, 4]. Selection is reported with
  and without B6 (B6 is full obs only).
* Budget (unrecorded decision of the first attempt, kept): every tuned heuristic gets 2E train episodes
  (E = 2e5 N<=10, 1e5 N=20, 5e4 N=50) = stage 1 + stage 2. Reason: the '-belief' searches of B2-B4 warm-start from the
  round-1 tuned '-filter' vector, whose E-episode search is part of their cost; to keep budgets equal every other tuned
  heuristic also gets a second CMA-ES run of E episodes (seed 1, sigma 0.3, warm start = stage-1 vector, which also
  enters the val shortlist): B2-B4 full/filter/detect restart from their round-1 vector; B3-filter N10 and B4-filter N20
  (internal check F3) are the re-tunes of round 1 (round-1 E + re-tune E); B6 = first run (from B5, sigma 0.5) + restart;
  B5-belief = first run + restart. Exceptions: B1 (round-1 grid, E) and B5 full/filter/detect (theory, 0 episodes).
* D1/P1 (internal check F5): in hidden obs the MLP input is state.vec() plus the exact filter output (P(hub g down), P(regime)).
  All D1/P1 runs were retrained in round 2. For equal budgets the final
  D1/P1 are trained with 2E episodes (learners2.py MULT=2; same nets, seeds 0-4, cosine schedule over 2E); the E runs
  are reported on val only and never touch test2. All 5 seeds are final (best-val checkpoint each).
* Selection (pre-registered rule kept): per cell the best of B1-B5 (all variants: full; hidden B1-blind, -filter,
  -detect, -belief) by val reward on tune_heur.n_val(N) val episodes (the same val episodes the tuner's shortlist used,
  as in round 1), and the same with B6 added. Learners are not in the selection set. test2 (n = 20,000) once per final
  policy after out/selection2.json exists.
S2r2 (2026-12-02, round-2 S-HDPO v2, shdpo2; written before any test2 evaluation of an S-HDPO v2 policy; records
the decisions of the first round-2 attempt, which left them unrecorded, and of its continuation):
* Anchor. Full obs: round-1 B5 (baselines/out/b5_theory.json), re-implemented in torch op for op (model2.py). Hidden obs: the
  round-1 tuned B5-belief (baselines/out/tune/B5_belief_N{N}_k0.0.json: order gate P(own hub up), one threshold tau, probe pr;
  tuned on train/val in round 1, its tuning episodes are part of the anchor cost). Reason: it is the B5 belief version that
  exists in baselines/policies.py; on val it is above the round-2 re-tuned B5-belief of baselines2 (N10 3588 vs 3447,
  N20 8191 vs 8064, same val episodes). Iteration 0 = anchor exactly (out/check_anchor.json: per-episode difference 0 on val
  in every cell and ablation anchor). R3 (no belief input) uses B5-detect (last-delivery detector) as anchor.
* M1 (pooled buffer) was derived (m1.py docstring) and predicts B_r = 0 at N = 10, 20, 50; the per-regime brute force on train
  (2000 paths, coordinate search) finds b_r/mu_net = (0.225, 0.30, 0.225) at N = 10 and (0.20, 0.225, 0.45) at N = 20, +109 and
  +224 on val over the anchor (paired SE 0.9, 0.8). M1 is REJECTED (out/m1_check.json). The residual uses the empirical buffer
  as its pooled-buffer feature/prior (gated by a zero-initialised learned coefficient, so it is not in the iteration-0 policy):
  N = 10, 20 their own brute-force b; N = 2, 50 the mean b/mu_net of N = 10, 20 times mu_net (no brute force there).
  The brute-force episodes (242,000 train at N = 10, 290,000 at N = 20) are counted as S-HDPO v2 cost.
* Training recipe: Adam lr 0.01 for the anchored variants (0.03, the round-1 value, for R1), not tuned (reason: a residual
  around a strong anchor; the 4-iteration val pilots of out/timing all improved at 0.01). Full-length train episodes
  (52 + 260). Budget 3x the round-1 episodes per run (N <= 10: 256 x 450; N = 20: 192 x 360; N = 50: 128 x 300).
  10 checkpoints at fixed episode counts + Polyak (0.98, second half) at the same points; checkpoint 0 = anchor is always a
  candidate; selection = best val mean on n_val(N) val episodes (2000 for N = 10, 20; 4000 for N = 2; 1000 for N = 50).
  The belief input is a detached feature (no straight-through gradient through the filter, unlike round 1). N = 50 uses a
  faster arrangement of the same exact-filter arithmetic (identical output: out/check_fastfilter.json).
* Every final run (primary and ablation) is evaluated once on test2 (n = 20,000).
B3r2 (2026-12-02, round-2 bounds, bounds2; certificates only, no policy is chosen with them; written before any
round-2 policy is compared with these bounds; uses train/dev/val paths only, never test or test2):
* Exact N=2 optimum (internal check F3): bounds2/dp2g.py, a GPU port of env/dp2.py (one Bellman step equals dp2.Joint on a small
  grid, max abs diff 0.0: out/dp2g_check.json), every integer order 0..QMAX when the hub is up, every integer shipment |k| <= SMAX,
  RVI with the Odoni bracket, tol 0.01. Grid ladder (NMAX, QMAX, SMAX) = (400,450,100) -> (550,600,140) -> (700,800,180), each
  warm-started from the previous. These are decisions of the first round-2 attempt (unrecorded until now) and are kept: the last two
  steps agree within the bracket. Reported optimum = the last step.
* Lagrangian grid (internal check F1): the round-1 certify_grid.py ladder (factors 1..16, stop when the last doubling changes the bound
  by < 2e-5 of its value; N=2 kfrac 0: 868.061) already is the converged value; it is not recomputed.
* New bound (Sec. 2 "perfect information with penalties"): bounds2/ir2.py, information relaxation with the dual penalty of a
  separable V = sum_i v_i(I_i, e_i), bounding the GAIN via a stationary start with free initial stock (proof in BOUND2.md); the
  per-path problem is split over retailers with path-wise prices (weak duality). V tables (piecewise linear, knots every 5 s_i, on
  0..400 s_i, linear tail with the round-1 no-arbitrage slope) are initialised at the round-1 Lagrangian relative values and fitted
  on TRAIN paths (convex objective); prices are projected onto the exact no-arbitrage set of the per-path problem. Start state: env
  sampler after 1500 discarded periods (TV to the stationary exo law 1.0e-11). T = 1040 periods per path (the free start costs
  O(1/T)). Reported = mean + 1.96 SE over VAL paths, on the larger grid of a x2 ladder. V candidates are compared on DEV paths only.
* Superseded first-attempt code (bounds2/irp.py, irpo.py, irpn.py and their out/ files, unrecorded until now): not reported. Their
  per-path stock grid was a restriction while the per-path problem was unbounded at their prices (their own 1.5x grid check raised
  per-path values by up to 5.5 per period), the start was a 300-period burn-in (TV 1.2e-4), and the irpn T=1040 runs did not converge.
* No exact DP at N=3 or N=4 (cost estimate in BOUND2.md); validation is at N=2, both kfrac, as in round 1.
S2r2b (2026-12-02, round-2 S-HDPO v2 continuation, shdpo2; written before the test2 evaluation of the last 7 S-HDPO v2
finals (N=50 hidden s0-4, N=50 full s0, s2); records decisions of the first attempt and of this continuation not in S2r2):
* Two N=50 full runs (s0, s2) of the first attempt were killed at iteration 10-19 (logs/train_queue.log: "Killed"; their
  partial logs/json are kept in logs/dead_attempt1/, out/runs_dead_attempt1/). They were restarted from scratch with the same
  seed and recipe; the restarted runs are the reported ones. The killed runs' episodes (1,408 train + 1,000 val each, as last
  dumped; <= 2,560 train each) are counted as S-HDPO v2 cost and are not candidates for anything.
* test2 was run for finished runs while the last N=50 trainings were still running (run_eval_batch.sh, run_eval_n50h.sh,
  run_chain_n50f.sh). This changes no choice: each run's final policy is fixed by its own val selection inside train2.py and
  no setting of any other run depends on test2.
* M1 brute force only at N=10 and N=20; at N=2 and N=50 the pooled-buffer feature uses the mean
  empirical b/mu_net of N=10, 20 (S2r2). No other choice uses N=2 or N=50 val beyond each run's own checkpoint selection.
* test2_eval.py refuses a tag with an existing out/test2/TAG.json, so no tag can be evaluated twice on test2.
B3r2-c (2026-12-02, round-2 bounds, continuation of B3r2, bounds2; written before any val result of the runs it
introduces; certificates only, train/dev/val paths only, never test or test2):
* N = 2 kfrac 0 val (unrecorded decision of the first attempt, kept): the first 96-path val batch with V_b (seeds 0-2, run _f1)
  had SE 0.42% of the mean (> the 0.3% target), so a second independent 96-path batch (seeds 3-5, run _f2, same V and settings)
  was run; the reported value pools both (192 paths). Reason: the SE target, a stopping rule on SE only.
* Reported IR bound per cell (bounds2/collect2.py): max(plain mean, control-variate mean) + 1.96 x its SE, plus the increase of
  the mean (if any) when the per-path stock grid is doubled. The control variates are 5 exogenous path features with exactly known
  stationary means (share of time >= 1 / >= 2 hubs down, mean number down, share in regime 2 / 1). Reason: at N = 2 kfrac 0 the
  val paths had less outage time than the stationary law and the plain mean (823.40) sits 4.41 (1.9 plain SEs) below the
  regression estimate (827.81, SE 0.82); taking the larger of the two can only make the bound larger (safer).
* V at N = 10, 20, 50 kfrac 0 (primary cells): V_a (trained on 32 / 32 / 16 train paths, B3r2) has a train objective BELOW its val
  value although the shorter train horizon (T = 260 vs 1040) favours the train value (free start stock), i.e. V_a is over-fitted
  to its train paths. V_c = V_a trained further on 4x more, new train paths (128 / 128 / 64; seeds 10100+; Adam lr 0.5;
  200 / 200 / 150 iterations; T = 260). Choice between V_a and V_c on the SAME dev paths (16 / 16 / 8 paths, T = 520, 150 price
  iterations): lower dev mean wins (bounds2/chain_c.sh, out/pick_N{N}_k00.txt). The winner is run on val with independent batches
  (seeds 0..k): N = 10 5 x 32, N = 20 2 x 16, N = 50 2 x 8 paths, T = 1040, 200 price iterations, grid ladder x2. The earlier
  single-batch V_a val runs (_p2) are superseded by these (not pooled with them).
* kfrac 0.5 at N >= 10 (secondary): V_a only (no continuation), val runs _p2 (32 / 16 / 8 paths); more paths only if SE > 0.3%.
* Not done: state-dependent Lagrange multipliers indexed by a coarse network stock level (they break the per-retailer
  decomposition); exact DP at N = 3 or 4 (cost estimate in BOUND2.md). The internal check F1 Lagrangian grid ladder at N = 2 is
  the one of B3r2 (converged, relative change < 1e-6 over the last three doublings); not recomputed.
R3 (2026-12-02; written before any round-3 code or run; round 2 formal verdict pending). Section 4 criteria unchanged.
* Known from round 2 (unpaired, test2 means, formal verdict and review pending): criterion (a) about 1 of 6 cells at +5%; bounds2 (IR with penalty, ub95): N10 4827.5, N20 10065.1, N50 24732.7.
  Full-obs gaps of S-HDPO v2: 6.9%, 4.0%, 3.6%. Hidden-obs gaps to the full-information bound: 22%, 16%, 15%.
* Fairness gap found: the S-HDPO v2 hidden anchor (round-1 tuned B5-belief) is stronger on val than every hidden baseline in baselines2 (N10 3588 vs 3519, N20 8191 vs 8064, N50 20621 vs 20472),
  so hidden margins against the baselines2 selection overstate the method. Round 3 adds that anchor, B6 and D1 to the reference set ("strict reference": best by VAL of B1-B6, anchor, D1). The registered (a) (B1-B5)
  is still computed and reported, but a pass that fails against the strict reference is NOT called a breakthrough. This only makes the bar higher.
* Criterion (b) note, not a change: under hidden obs the only bound is the full-information one, which no hidden-obs policy needs to reach, so (b) may be unattainable there. A bound for hidden-obs policies is a round-3 target; it must be proved valid and checked at N=2.
* Fresh split test3 (core.SPLIT_ID 6). Touched once per final policy, only AFTER the round-2 review is finished and its findings are fixed. No test or test2 result may drive a round-3 choice beyond what is written in this entry.
* Every round (1, 2, 3) is reported in the paper, including the failures.
B3r2-d (2026-12-02, round-2 bounds, second continuation, bounds2; written before any IR run at N = 3; certificates
only, train/dev/val paths, never test or test2):
* Exact-DP second validation point. B3r2 / B3r2-c said "no exact DP at N = 3 or 4"; N = 3 has one hub (6 exo states), so a DP on a
  COARSE stock lattice is affordable and is now done (bounds2/dp_coarse.py: orders, shipments, stocks multiples of DL = 10 and 5,
  random mean-preserving rounding of the next stock, cap 400 s_i, shipments <= 100). It is an approximation, not a certificate; its
  error is measured at N = 2 against the exact optimum with the same code.
* N = 3 kfrac 0 is not a cell of the design (Sec. 1); it is used only to check the IR bound. Lagrangian multipliers by lagr.py 3 0.0
  (into bounds2/out), V by the N = 2 recipe (V_a T260, V_b continuation T520), dev choice by lower mean, two 96-path val
  batches (seeds 0-2, 3-5; chain_n3.sh).
* N = 50 kfrac 0.5 val run _p2: the process of the first attempt died in the grid-ladder stage after its 8 paths were solved (its log
  ended with mean 24849.3158, se 15.9024, no json). The same command (same seed) was restarted from scratch; the restart
  overwrote that log. The restarted run is the reported one; the 8 paths are the same paths.
HB1 (2026-12-02, round-3 target: bound for hidden-observation policies, hbound; written before any val result of the
information-relaxation runs and before any comparison of a bound with a policy at N >= 10; train/dev/val paths only):
* Full-information relaxation is replaced by information structures that contain the hidden observation: (d1) e_{t-1} = (regime, hub
  states) revealed with delay 1; (belief) regime and OTHER hubs revealed with delay 1, losses L revealed after the period, own hub
  revealed only when an order can reveal it (event {L_i <= floor(q_i) - K_i}; for hubs with several retailers the event of any of them,
  link dualised with prices nu_{g,z} >= 0, shares proportional to size). Proof: HBOUND.md.
* N=2: joint DPs (joint2.py), integer grids, ladders in stock/order/shipment caps and in the belief grid; gain upper end of the Odoni
  bracket reported. N >= 2: per-retailer Lagrangian (lagh.py). N=2, 10 (20, 50 if time): dual-penalty IR of the d1 problem (irh.py =
  ../bounds2/ir2.py with the changes listed in mkirh.py); V_a (300 iterations), continued to V_c on 4x new train paths; V_c is used
  without a selection on val (no dev choice needed); reported = max(plain mean, control-variate mean) + 1.96 SE + ladder increase (as
  B3r2-c). Val batches are independent seeds, pooled.
* The reported hidden bound of a cell is the minimum of the valid bounds of that cell (no selection issue: the Lagrangian and joint
  bounds are deterministic; the IR bound is one pre-specified run).
* Lower bounds at N=2: hidden policies already chosen in earlier rounds (baselines2 finals, dp2_hidden), re-simulated on val and dev.
* (B3r2-d, continued) The N = 3 V_b training was stopped after iteration 80 of 400 and restarted from scratch with the same seed; the first iterations
  agree exactly. Its 64 train paths are counted twice. The choice of V at N = 3 was not changed.
HB1b (2026-12-03, hbound; written before any val result of the N >= 10 information-relaxation runs): at N = 10, 20, 50 the V_c continuation of HB1 is
  dropped, V_a (300 iterations on the first train paths) is used. Reason: GPU time; in bounds2 V_c was not better than V_a on dev (N = 10: 4803.9 vs 4801.7).
  The N = 10 V_c run was stopped at its start (no output used). N = 2 keeps V_c. Val batches: N = 10 2 x 32 paths (more if the plain SE > 0.3%), N = 20 2 x 16,
  N = 50 2 x 8, independent seeds, T = 1040. lagh.py belief at N = 10: stopped after the coarse scan of the information price (scan logs in
  out/lagh_belief_N10_*_scan.log): best gain over d1 is 2.0 (0.04%) at kfrac 0 and 0 at kfrac 0.5, so it is not pursued at N >= 10 and is not a candidate.
P3r3 (2026-12-03, round-3 dual-to-primal planner, policy3; written after the val pilots of 2026-12-02 and before any final evaluation of a planner
on a test split; train and val paths only, test / test2 / test3 never simulated):
* Policy: one-step planner with a separable V (exact one-step expectation over demand, loss, exogenous transition; integer transport in C, plan3.c; orders exact
  given V except that q < LS_i is not used inside the transport values). kfrac = 0 only. Initial V = bounds2 V (VF in planner3.py; its bound is not used here).
* Refit of V on train: fit3.py (marginal-value matching, isotonic projection), then cma3.py (10 scales, hidden 12 with the probe size and price). Between fit
  and CMA candidates the one with the higher reward on a fixed TRAIN set (seed 900000) is taken; val is reported at every step. Settings (kernel widths 0.5 ->
  0.2 mu, batch sizes, iteration counts, probe grid, tau) were chosen in pilots in which val was visible next to the train numbers: val figures are therefore
  mildly optimistic and only the fresh test3 split can confirm them.
* Hidden obs: exact filter belief; V linear in the belief, refitted on hidden rollouts; information value = a probe of ceil(rho LS_j) units by the retailer of the hub
  with the smallest loss support when P(hub down) > tau and P(up) kappa mu_hub > 10 q; the scan (train) preferred kappa so large that every believed-down hub is
  probed every period, rho about 0.5 at N = 10 (used at N = 20, 50 as starting value), 0.4 at N = 2.
* Tested and rejected on train/val: TD(1) correction, pooled-stock context (pairwise terms through the total stock of the others).
* Not run: learned residual on top of the planner (optional); replication seeds (one seed per cell so far); kfrac 0.5.
* A GPU version of the planner was started (two val runs, counted) and dropped; one unfinished run was killed (N = 10, 500 val).
* (B3r2-d, continued) Added after the N = 2 / N = 3 runs at DL = 10 and 5: lattices DL = 2 (N = 2) and DL = 4 (N = 3), cap / shipment
  sensitivity runs at DL = 10, and bounds2/domcheck.py (pathwise check on dev paths that policies' penalised value never exceeds the
  dual, N = 2 and 10). They change no reported IR bound. The N = 3 slack is reported against the finest lattice (DL = 4).
F2R (2026-12-03, repair of the round-2 review findings F1-F5, B2-1, N1-N7, baselines2 + notes in shdpo2, bounds2; written before any
result of the runs it introduces; Sections 1-4 unchanged; all choices on train/val, no test2 result drives any choice of a vector):
* B6-belief (hidden counterpart of B6, missing in round 2): baselines2/pol2b.py, 9 parameters (y0-2, ps, keep, tau_r, tau_d, probe pr, down-order weight),
  the B6 rule on the exact filter belief plus a probe. Own tuning from the theory point (pr 0.05, tau 0.5): CMA-ES E (seed 0, sigma 0.6 in scaled
  coordinates) + E (seed 1, sigma 0.3) = 2E as every other tuned heuristic (B2r2), val shortlist 5 + stage-1 best, N = 2, 10, 20, 50.
* B5-belief-r1 = the S-HDPO v2 hidden anchor (round-1 tuned B5-belief, 199000/97000/48500 train episodes) is added as a reference (R3). It was left out
  of B2r2 without a reason recorded; there was none beyond using the re-tuned B5-belief instead.
* Equal-total budget (F5): at N = 20 (both obs) and N = 10 hidden, where the S-HDPO v2 per-seed total (training + M1 brute force + anchor tuning) exceeds 2E,
  every tuned heuristic gets a third CMA-ES run (seed 2, sigma 0.3, start = 2E vector, the 2E vector stays in the val shortlist) up to that total ('-x3').
  B1 and untuned B5 full/filter/detect are unchanged.
* Selection: registered reference = best of B1-B5 by VAL from selection2.json (unchanged). Strict reference = best by VAL of B1-B6, B6-belief, anchor,
  D1 (5-seed mean); the same with the -x3 vectors replacing the 2E ones ("strict-x3"). out/selection2b.json is written before any new test2 run.
* New test2 runs (once each, refused if the file exists), each a policy that had no test2 run before: B6-belief (N = 2, 10, 20, 50), anchor at N = 10, 20, 50 hidden (N = 2:
  the existing S-HDPO v2 N2 hidden final IS the anchor, no new run), the -x3 heuristics that are the val-best of B1-B5, B6, B6-belief, B5-belief or B4-belief in their cell when their vector changed,
  and Kim K1-K3 sampled/greedy seeds 0-4 at N = 2 (round-1 tables, obs-independent). Runs after the round-2 review, so they are post-review evidence: the round-2
  registered numbers do not change. test3 is not touched.
* Not done: equal-total budget for D1/P1; N = 50 (S-HDPO v2 total 86900 hidden / 38400 full is below 2E) needs no -x3.
P3r3b (2026-12-03, round-3 review fixes and pre-test3 freeze, policy3 & verdict; written BEFORE any test3 simulation):
* Fixes made before the test3 freeze:
  (1) N2_hidden re-run from bounds2 ir2 V (fit_N2_hidden_ir2_r0.4 -> cma_N2_hidden_ir2_c, 20 gens x 14 pop x 1200 train = 336k <= 2E),
      replacing the exact-DP-initialised cma_N2_hidden_c so no reported policy3 cell uses exact DP V.
  (2) Missing N50_hidden long-run check completed on dev (n=96, 2600-period 22555.7 SE 58.2 vs first-260 22665.8 SE 155.3).
  (3) Hidden strict reference includes B6-belief and B6-belief-x3 (from F2R selection2b.json) plus anchor (B5-belief-r1) and D1 (5-seed mean).
  (4) Hidden comparison to S-HDPO v2 is reported both without and with the planner probe rule (all 5 seeds, (rho, tau) fixed on train seed 900000:
      N10 (0.45, 0.1), N20 (0.3, 0.1), N50 (0.3, 0.3)) so the probe contribution is explicitly attributed.
  (5) All test3 evaluations save 20-period unmet windows to compute paired bootstrap 95% CIs for CVaR95.
* Validated upper bounds for criterion (b) in Round 3: full-obs cells use bounds2 IR ub95 (4827.52, 10065.08, 24732.66; N2 exact 803.57);
  hidden-obs cells report BOTH the full-information bound (bounds2) AND the newly proved hidden-observation bound (hbound:
  N2 706.38 joint_belief, N10 4458.02, N20 9460.46, N50 23413.40 ir_d1).
* Criterion (c) ablations for policy3 evaluated once on test3 (n=20,000) across the 6 primary cells:
  P3_raw_ir2 (raw bounds2 ir2 V without fit3/cma3 refit), P3_no_trans (transshipment disabled, X=0), and P3_no_probe (probe disabled, hidden cells).
* test3 (SPLIT_ID = 6, n = 20,000 CRN episodes per cell, NoClock) is touched once per final policy/reference/ablation; verdict3.py computes the
  mechanical verdict from test3 arrays only.
P3r3c (2026-12-03, pre-verdict audit repairs; written BEFORE verdict3.py runs):
* F1 (verdict label): strictly enforce R3 ("a pass that fails against the strict reference is NOT called a breakthrough").
  verdict3.py removes any hybrid breakthrough label and classifies strictly as breakthrough / useful_not_breakthrough / no_breakthrough,
  reporting BOTH the R3/HB1 hidden-certificate reading and the original full-information-bound reading side by side.
* F2 (criterion c construct validity): P3_no_trans, P3_raw_ir2, and P3_no_probe are reclassified as descriptive component ablations
  (not counted as pre-registered A1/A4 passes). Criterion (c) is reported honestly as not directly tested in the pre-registered A1/A4 form.
* M1/M8/M11/Minor-1 code hardening in verdict3.py: assert trans==0 for P3_no_trans, assert ablation != policy3, verify json metadata & n==20000,
  assert bounds2 == hbound full-info UB, compute (d) dynamically from d_met and argmax, add B6 headroom table (M6) and 2x2 probe decomposition (M7).
