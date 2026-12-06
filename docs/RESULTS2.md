# S-HDPO v2 (round 2) results

All numbers below are read from files under shdpo2/out/ (shdpo2.json, test2/, test2_arrays/, runs/, longrun/, m1_*.json, check_*.json). kfrac = 0 everywhere. test2 = env split 'test2', n = 20,000 per final policy, evaluated once. No comparison with baselines here.

## Cell summary (5 seeds; mean and sd over seeds)

| cell | finished | val anchor (it0) | val selected | val sel - anchor | seeds selecting it0 | test2 mean | test2 sd over seeds |
|---|---|---|---|---|---|---|---|
| N10_full | 5/5 | 4293.0 | 4500.1 | 207.0 | 0 | 4495.8 (n5) | 5.3 |
| N10_hidden | 5/5 | 3588.2 | 3777.1 | 188.9 | 0 | 3776.1 (n5) | 11.5 |
| N20_full | 5/5 | 9199.6 | 9658.9 | 459.4 | 0 | 9659.0 (n5) | 4.8 |
| N20_hidden | 5/5 | 8190.9 | 8429.9 | 239.0 | 0 | 8433.0 (n5) | 23.1 |
| N50_full | 5/5 | 22833.9 | 23814.5 | 980.6 | 0 | 23832.5 (n5) | 6.0 |
| N50_hidden | 5/5 | 20620.9 | 21002.7 | 381.8 | 0 | 21020.1 (n5) | 116.2 |
| N2_full | 5/5 | 758.8 | 790.4 | 31.6 | 0 | 787.1 (n5) | 1.2 |
| N2_hidden | 5/5 | 629.2 | 629.2 | 0.0 | 5 | 623.9 (n5) | 0.0 |

## Ablation summary (3 seeds; mean over seeds of the paired test2 difference to the full method of the same seed)

| cell | variant | finished | val selected mean | test2 mean | test2 - full (mean over seeds) |
|---|---|---|---|---|---|
| N10_full | R1 | 3/3 | 4208.3 | 4198.6 | -296.2 |
| N10_hidden | R1 | 3/3 | 3838.6 | 3837.9 | 60.4 |
| N20_full | R1 | 3/3 | 9455.3 | 9465.6 | -193.6 |
| N20_hidden | R1 | 3/3 | 8602.3 | 8606.4 | 165.4 |
| N10_full | R2 | 3/3 | 4496.6 | 4491.9 | -2.9 |
| N10_hidden | R2 | 3/3 | 3693.2 | 3691.3 | -86.2 |
| N20_full | R2 | 3/3 | 9624.4 | 9624.3 | -35.0 |
| N20_hidden | R2 | 3/3 | 8482.1 | 8484.0 | 42.9 |
| N10_hidden | R3 | 3/3 | 3529.0 | 3526.9 | -250.7 |
| N20_hidden | R3 | 3/3 | 8123.5 | 8124.2 | -316.9 |
| N10_full | R4 | 3/3 | 4487.8 | 4483.4 | -11.4 |
| N10_hidden | R4 | 3/3 | 3723.0 | 3720.9 | -56.6 |
| N20_full | R4 | 3/3 | 9633.2 | 9633.1 | -26.2 |
| N20_hidden | R4 | 3/3 | 8377.2 | 8383.0 | -58.1 |

R1 = round-1 S-HDPO structure (no anchor) with the round-2 recipe; R2 = no pooled-buffer feature; R3 = no belief input (anchor B5-detect); R4 = no transshipment residual.

## Anchor check (iteration 0 = anchor, val)

| cell | n | anchor val | it0 val | max per-episode diff | pass 1e-9 |
|---|---|---|---|---|---|
| N2_full | 4000 | 758.792 | 758.792 | 0.0 | True |
| N2_hidden | 4000 | 629.186 | 629.186 | 0.0 | True |
| N10_full | 2000 | 4293.037 | 4293.037 | 0.0 | True |
| N10_hidden | 2000 | 3588.249 | 3588.249 | 0.0 | True |
| N20_full | 2000 | 9199.558 | 9199.558 | 0.0 | True |
| N20_hidden | 2000 | 8190.909 | 8190.909 | 0.0 | True |
| N50_full | 1000 | 22833.860 | 22833.860 | 0.0 | True |
| N50_hidden | 1000 | 20620.927 | 20620.927 | 0.0 | True |
| N10_hidden_R3 | 2000 | 3192.127 | 3192.127 | 0.0 | True |
| N20_hidden_R3 | 2000 | 7670.157 | 7670.157 | 0.0 | True |
| N10_full_R2 | 2000 | 4293.037 | 4293.037 | 0.0 | True |
| N10_hidden_R4 | 2000 | 3588.249 | 3588.249 | 0.0 | True |

## M1 check (out/m1_check.json)

| N | M1 prediction B_r (network) | brute-force b_r | b_r/mu_net | val brute - anchor (paired se) | val M1 - anchor | M1 ok |
|---|---|---|---|---|---|---|
| N10 | [0.0, 0.0, 0.0] | [93.3, 124.5, 93.3] | [0.225, 0.3, 0.225] | 109.1 (0.94) | 0.0 | False |
| N20 | [0.0, 0.0, 0.0] | [154.9, 174.2, 348.5] | [0.2, 0.225, 0.45] | 224.4 (0.79) | 0.0 | False |

Buffer used as the pooled-buffer feature (out/m1_buffer.json): {"N2_k0.0": {"used": [14.875000000000002, 18.375, 23.624999999999996], "source": "empirical b/mu_net of N=10,20 (mean) x mu_net; M1 rejected, no brute force at this N"}, "N10_k0.0": {"used": [93.34396958895559, 124.45862611860743, 93.34396958895556], "source": "empirical brute force (train), M1 rejected"}, "N20_k0.0": {"used": [154.87816990185576, 174.23794113958772, 348.47588227917544], "source": "empirical brute force (train), M1 rejected"}, "N50_k0.0": {"used": [391.444616278633, 483.54923187360544, 621.706155266064], "source": "empirical b/mu_net of N=10,20 (mean) x mu_net; M1 rejected, no brute force at this N"}}

## Method as run (details and reasons: DESIGN_MAIN.md Deviations S2r2 and S2r2b)

* Anchor: full obs = round-1 B5 (theory levels); hidden obs = round-1 tuned B5-belief (order gate P(own hub up), threshold tau,
  probe pr); R3 uses B5-detect. Residuals: order level x exp(g) (g = 0 at init), additive receiver target / donor protection
  residuals (0 at init), pooled-buffer term gated by a zero-initialised coefficient. Iteration 0 equals the anchor exactly
  (table above: per-episode difference 0.0 on val).
* M1 (pooled Lundberg buffer, derivation in m1.py docstring) predicts no extra buffer (B_r = 0) at N = 10, 20. The brute force
  on train finds a clearly positive per-regime buffer worth +109 (N=10) and +224 (N=20) on val. M1 is rejected; the empirical
  buffer is used as the pooled-buffer feature/prior (N = 2, 50: mean b/mu_net of N = 10, 20, no brute force there).
* Training: pathwise gradients through env_torch on full-length train episodes (52 + 260), Adam (lr 0.01 anchored, 0.03 R1),
  cosine decay, grad clip 10, spike guard, per-path adjoint clip, Polyak 0.98 over the second half; 3x the round-1 training
  episodes per run; 10 checkpoints at fixed episode counts plus Polyak averages; selection on val with checkpoint 0 = anchor
  always a candidate.

## Oddities and caveats (read before using the numbers)

1. N=2 hidden: every checkpoint of every seed was below the anchor on val (curve: -23 to -54), so all 5 seeds selected
   checkpoint 0. The 5 "final" N=2 hidden policies are the anchor B5-belief itself, with identical test2 numbers. S-HDPO v2 adds
   nothing at N=2 hidden.
2. Hidden obs: the round-1 structure retrained with the round-2 recipe (ablation R1, no anchor) beats the anchored full method on
   test2 at N=10 hidden (+38.7 to +72.8 per seed) and N=20 hidden (+150 to +194 per seed). Under hidden obs the anchor plus residual
   is the weaker design; the gain of round 2 there comes from the recipe, not from the anchor. Under full obs the opposite holds:
   R1 is 188-307 below the full method.
3. Hidden-obs learning curves are non-monotone and noisy (N=10 hidden mean val-anchor goes +179 at it 45, +90 at it 90, +143 at
   it 360); several seeds select very early checkpoints (it 45 of 450). N=50 hidden has seed sd 116 on test2 (range 20847 to 21130);
   s3 selected iteration 60. Full-obs cells are stable (seed sd 5-6).
4. R2 (no pooled-buffer feature) at N=20 hidden is better than the full method on 2 of 3 seeds (+46.8, +106.8, -24.9): the
   buffer feature helps under full obs (N=20: -32 to -39 without it) and is mixed under hidden obs.
5. Only R1 hidden runs had skipped (spike-guarded) steps (0-12 per run); the anchored runs skipped none.
6. Two N=50 full runs (s0, s2) were killed early in the first attempt and restarted from scratch (episodes counted). The
   restarted runs are the reported ones.
7. Long-run check (dev, seed 0): the 260-period episodic mean and the 2,600-period mean agree within paired SE in every primary
   cell (largest |diff|/se: N2 hidden 11.9/11.35, N10 hidden 71.6/54.8). The dev SEs are large (400 episodes), so this check only
   excludes biases of roughly 2 SE (about 15 at N=2 up to about 220 at N=50 hidden).
8. N=50 val selection uses 1,000 val episodes (se about 29 full, about 120-150 hidden), so N=50 hidden selection is noisy; the
   val-to-test2 gap of the selected checkpoints is nevertheless small on average (val sel 21002.7, test2 21020.1).
9. Some runs select the final Polyak average, others an iterate; no seed in any cell except N=2 hidden selected the anchor.

## Reused from the first attempt of this round

All code (model2.py, train2.py, r1_model.py, m1.py, check_*.py, test2_eval.py, longrun2.py, summarize.py), the M1 theory and
brute force, the anchor checks, all 82 training runs (80 of the first attempt, 2 restarted N=50 full runs) and 75 test2
evaluations. Done in the continuation: test2 for N=50 hidden s0-s4 and N=50 full s0, s2; all 8 long-run checks; summary;
this file; the Deviations entry S2r2b. summarize.py was extended to count the killed runs' episodes.


## Per-seed table (primary cells and N=2, kfrac 0)

| cell | seed | status | sel it/which | train ep sel/total | val anchor (it0) | val sel | val sel-anchor | test2 reward (se) | test2 CVaR95/mu | test2 fill | wall h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N10 full | 0 | finished | 270/iterate | 69120/115200 | 4293.0 | 4493.5 | 200.5 | 4488.6 (6.70) | 10.820 | 0.9422 | 0.70 |
| N10 full | 1 | finished | 315/iterate | 80640/115200 | 4293.0 | 4497.9 | 204.8 | 4493.1 (6.73) | 10.856 | 0.9415 | 0.79 |
| N10 full | 2 | finished | 225/iterate | 57600/115200 | 4293.0 | 4506.4 | 213.3 | 4502.6 (6.50) | 10.399 | 0.9474 | 0.73 |
| N10 full | 3 | finished | 45/iterate | 11520/115200 | 4293.0 | 4500.3 | 207.3 | 4497.0 (6.49) | 10.374 | 0.9473 | 0.72 |
| N10 full | 4 | finished | 225/iterate | 57600/115200 | 4293.0 | 4502.3 | 209.3 | 4497.8 (6.61) | 10.665 | 0.9434 | 0.75 |
| N10 hidden | 0 | finished | 360/iterate | 92160/115200 | 3588.2 | 3789.0 | 200.7 | 3788.7 (8.31) | 11.341 | 0.9325 | 0.82 |
| N10 hidden | 1 | finished | 45/iterate | 11520/115200 | 3588.2 | 3783.1 | 194.9 | 3780.9 (8.50) | 11.599 | 0.9286 | 0.83 |
| N10 hidden | 2 | finished | 45/iterate | 11520/115200 | 3588.2 | 3765.0 | 176.8 | 3763.0 (8.28) | 11.503 | 0.9312 | 0.86 |
| N10 hidden | 3 | finished | 360/iterate | 92160/115200 | 3588.2 | 3764.2 | 176.0 | 3764.8 (8.23) | 11.361 | 0.9325 | 0.84 |
| N10 hidden | 4 | finished | 450/polyak | 115200/115200 | 3588.2 | 3784.2 | 195.9 | 3783.4 (8.48) | 11.728 | 0.9256 | 0.81 |
| N20 full | 0 | finished | 324/iterate | 62208/69120 | 9199.6 | 9662.6 | 463.0 | 9662.6 (5.43) | 4.573 | 0.9820 | 1.08 |
| N20 full | 1 | finished | 360/iterate | 69120/69120 | 9199.6 | 9656.2 | 456.7 | 9656.1 (5.44) | 4.582 | 0.9821 | 1.09 |
| N20 full | 2 | finished | 360/iterate | 69120/69120 | 9199.6 | 9659.2 | 459.6 | 9659.0 (5.43) | 4.573 | 0.9822 | 1.13 |
| N20 full | 3 | finished | 324/iterate | 62208/69120 | 9199.6 | 9664.0 | 464.5 | 9664.4 (5.43) | 4.569 | 0.9820 | 1.09 |
| N20 full | 4 | finished | 360/iterate | 69120/69120 | 9199.6 | 9652.6 | 453.1 | 9652.7 (5.46) | 4.588 | 0.9819 | 1.14 |
| N20 hidden | 0 | finished | 144/iterate | 27648/69120 | 8190.9 | 8442.2 | 251.3 | 8443.3 (8.98) | 5.587 | 0.9726 | 1.30 |
| N20 hidden | 1 | finished | 216/polyak | 41472/69120 | 8190.9 | 8406.4 | 215.4 | 8411.7 (9.20) | 5.699 | 0.9695 | 1.26 |
| N20 hidden | 2 | finished | 180/iterate | 34560/69120 | 8190.9 | 8469.8 | 278.9 | 8468.3 (8.83) | 5.537 | 0.9729 | 1.20 |
| N20 hidden | 3 | finished | 144/iterate | 27648/69120 | 8190.9 | 8412.1 | 221.2 | 8417.1 (9.00) | 5.641 | 0.9696 | 1.21 |
| N20 hidden | 4 | finished | 288/iterate | 55296/69120 | 8190.9 | 8419.0 | 228.1 | 8424.5 (9.28) | 5.812 | 0.9683 | 1.25 |
| N50 full | 0 | finished | 270/iterate | 34560/38400 | 22833.9 | 23819.1 | 985.3 | 23838.1 (6.23) | 1.781 | 0.9917 | 1.41 |
| N50 full | 1 | finished | 300/iterate | 38400/38400 | 22833.9 | 23819.0 | 985.2 | 23837.6 (6.23) | 1.781 | 0.9916 | 2.29 |
| N50 full | 2 | finished | 300/iterate | 38400/38400 | 22833.9 | 23815.5 | 981.6 | 23832.6 (6.21) | 1.770 | 0.9916 | 1.44 |
| N50 full | 3 | finished | 240/iterate | 30720/38400 | 22833.9 | 23813.0 | 979.1 | 23830.8 (6.27) | 1.798 | 0.9913 | 2.15 |
| N50 full | 4 | finished | 270/iterate | 34560/38400 | 22833.9 | 23805.6 | 971.8 | 23823.3 (6.18) | 1.745 | 0.9920 | 2.10 |
| N50 hidden | 0 | finished | 90/iterate | 11520/38400 | 20620.9 | 20966.7 | 345.8 | 20982.9 (16.07) | 3.010 | 0.9771 | 6.06 |
| N50 hidden | 1 | finished | 270/iterate | 34560/38400 | 20620.9 | 21108.7 | 487.7 | 21122.7 (14.97) | 2.753 | 0.9821 | 6.08 |
| N50 hidden | 2 | finished | 180/iterate | 23040/38400 | 20620.9 | 21107.6 | 486.6 | 21130.5 (14.70) | 2.908 | 0.9766 | 6.20 |
| N50 hidden | 3 | finished | 60/iterate | 7680/38400 | 20620.9 | 20830.2 | 209.3 | 20847.3 (16.77) | 3.092 | 0.9772 | 6.23 |
| N50 hidden | 4 | finished | 300/polyak | 38400/38400 | 20620.9 | 21000.6 | 379.6 | 21017.3 (15.37) | 2.918 | 0.9785 | 6.17 |
| N2 full | 0 | finished | 450/iterate | 115200/115200 | 758.8 | 790.1 | 31.3 | 786.8 (1.02) | 10.057 | 0.9528 | 0.20 |
| N2 full | 1 | finished | 315/iterate | 80640/115200 | 758.8 | 791.2 | 32.4 | 787.9 (1.01) | 10.130 | 0.9519 | 0.20 |
| N2 full | 2 | finished | 135/iterate | 34560/115200 | 758.8 | 788.4 | 29.6 | 785.2 (1.01) | 10.089 | 0.9527 | 0.19 |
| N2 full | 3 | finished | 450/iterate | 115200/115200 | 758.8 | 791.2 | 32.4 | 788.0 (1.01) | 10.064 | 0.9525 | 0.19 |
| N2 full | 4 | finished | 450/polyak | 115200/115200 | 758.8 | 790.9 | 32.1 | 787.7 (1.01) | 10.099 | 0.9523 | 0.20 |
| N2 hidden | 0 | finished | 0/iterate | 0/115200 | 629.2 | 629.2 | 0.0 | 623.9 (1.56) | 12.331 | 0.9128 | 0.28 |
| N2 hidden | 1 | finished | 0/iterate | 0/115200 | 629.2 | 629.2 | 0.0 | 623.9 (1.56) | 12.331 | 0.9128 | 0.25 |
| N2 hidden | 2 | finished | 0/iterate | 0/115200 | 629.2 | 629.2 | 0.0 | 623.9 (1.56) | 12.331 | 0.9128 | 0.25 |
| N2 hidden | 3 | finished | 0/iterate | 0/115200 | 629.2 | 629.2 | 0.0 | 623.9 (1.56) | 12.331 | 0.9128 | 0.25 |
| N2 hidden | 4 | finished | 0/iterate | 0/115200 | 629.2 | 629.2 | 0.0 | 623.9 (1.56) | 12.331 | 0.9128 | 0.24 |

## Ablations (3 seeds; test2 paired difference to the full method of the same seed, common random numbers)

| cell | variant | seed | status | sel it/which | val it0 | val sel | test2 reward (se) | test2 - full, same seed (se) |
|---|---|---|---|---|---|---|---|---|
| N10 full | R1 | 0 | finished | 405/polyak | 3803.8 | 4212.7 | 4203.8 (6.64) | -284.8 (2.40) |
| N10 full | R1 | 1 | finished | 405/iterate | 3803.8 | 4205.4 | 4196.4 (6.77) | -296.7 (2.35) |
| N10 full | R1 | 2 | finished | 450/iterate | 3803.8 | 4206.9 | 4195.5 (6.69) | -307.1 (2.42) |
| N10 hidden | R1 | 0 | finished | 360/iterate | 3322.7 | 3859.3 | 3858.4 (8.70) | 69.8 (1.53) |
| N10 hidden | R1 | 1 | finished | 90/iterate | 3322.7 | 3819.2 | 3819.5 (8.85) | 38.7 (1.36) |
| N10 hidden | R1 | 2 | finished | 450/iterate | 3322.7 | 3837.2 | 3835.9 (9.05) | 72.8 (1.54) |
| N20 full | R1 | 0 | finished | 360/iterate | 8141.4 | 9453.0 | 9463.5 (5.63) | -199.2 (1.98) |
| N20 full | R1 | 1 | finished | 360/iterate | 8141.4 | 9457.8 | 9468.3 (5.58) | -187.8 (1.99) |
| N20 full | R1 | 2 | finished | 360/iterate | 8141.4 | 9454.9 | 9465.2 (5.61) | -193.9 (1.97) |
| N20 hidden | R1 | 0 | finished | 360/iterate | 7487.7 | 8594.7 | 8595.4 (8.79) | 152.2 (1.54) |
| N20 hidden | R1 | 1 | finished | 252/iterate | 7487.7 | 8600.1 | 8605.4 (8.90) | 193.7 (1.79) |
| N20 hidden | R1 | 2 | finished | 252/iterate | 7487.7 | 8612.1 | 8618.5 (8.51) | 150.2 (1.55) |
| N10 full | R2 | 0 | finished | 360/iterate | 4293.0 | 4493.4 | 4488.9 (6.68) | 0.3 (0.20) |
| N10 full | R2 | 1 | finished | 270/polyak | 4293.0 | 4492.5 | 4487.8 (6.78) | -5.3 (0.24) |
| N10 full | R2 | 2 | finished | 315/iterate | 4293.0 | 4503.9 | 4499.0 (6.61) | -3.6 (0.28) |
| N10 hidden | R2 | 0 | finished | 45/iterate | 3588.2 | 3686.1 | 3683.4 (9.09) | -105.3 (1.47) |
| N10 hidden | R2 | 1 | finished | 45/iterate | 3588.2 | 3666.1 | 3664.7 (9.23) | -116.2 (1.34) |
| N10 hidden | R2 | 2 | finished | 45/iterate | 3588.2 | 3727.5 | 3725.9 (8.86) | -37.1 (1.17) |
| N20 full | R2 | 0 | finished | 360/iterate | 9199.6 | 9623.6 | 9623.7 (5.57) | -38.9 (0.24) |
| N20 full | R2 | 1 | finished | 288/iterate | 9199.6 | 9622.4 | 9622.1 (5.59) | -33.9 (0.25) |
| N20 full | R2 | 2 | finished | 360/iterate | 9199.6 | 9627.3 | 9627.0 (5.57) | -32.0 (0.23) |
| N20 hidden | R2 | 0 | finished | 180/iterate | 8190.9 | 8489.9 | 8490.1 (9.24) | 46.8 (1.05) |
| N20 hidden | R2 | 1 | finished | 72/iterate | 8190.9 | 8518.2 | 8518.5 (9.06) | 106.8 (1.24) |
| N20 hidden | R2 | 2 | finished | 288/iterate | 8190.9 | 8438.4 | 8443.4 (9.02) | -24.9 (0.91) |
| N10 hidden | R3 | 0 | finished | 45/iterate | 3192.1 | 3460.6 | 3456.7 (9.97) | -332.0 (2.47) |
| N10 hidden | R3 | 1 | finished | 360/iterate | 3192.1 | 3558.3 | 3561.4 (9.44) | -219.5 (1.94) |
| N10 hidden | R3 | 2 | finished | 135/iterate | 3192.1 | 3568.2 | 3562.5 (10.12) | -200.5 (2.52) |
| N20 hidden | R3 | 0 | finished | 36/iterate | 7670.2 | 8119.1 | 8123.2 (10.56) | -320.1 (2.25) |
| N20 hidden | R3 | 1 | finished | 360/iterate | 7670.2 | 8093.0 | 8091.3 (11.27) | -320.4 (2.79) |
| N20 hidden | R3 | 2 | finished | 144/iterate | 7670.2 | 8158.3 | 8158.0 (11.04) | -310.3 (2.80) |
| N10 full | R4 | 0 | finished | 450/polyak | 4293.0 | 4487.5 | 4483.1 (6.73) | -5.5 (0.39) |
| N10 full | R4 | 1 | finished | 270/iterate | 4293.0 | 4488.3 | 4483.8 (6.71) | -9.3 (0.40) |
| N10 full | R4 | 2 | finished | 450/iterate | 4293.0 | 4487.5 | 4483.2 (6.69) | -19.4 (0.44) |
| N10 hidden | R4 | 0 | finished | 45/iterate | 3588.2 | 3679.0 | 3678.5 (8.93) | -110.1 (1.33) |
| N10 hidden | R4 | 1 | finished | 270/polyak | 3588.2 | 3756.8 | 3754.3 (8.58) | -26.6 (1.02) |
| N10 hidden | R4 | 2 | finished | 135/iterate | 3588.2 | 3733.1 | 3729.9 (8.64) | -33.1 (1.34) |
| N20 full | R4 | 0 | finished | 288/iterate | 9199.6 | 9638.3 | 9638.2 (5.57) | -24.4 (0.20) |
| N20 full | R4 | 1 | finished | 360/iterate | 9199.6 | 9633.6 | 9633.5 (5.57) | -22.6 (0.18) |
| N20 full | R4 | 2 | finished | 324/iterate | 9199.6 | 9627.8 | 9627.4 (5.59) | -31.6 (0.21) |
| N20 hidden | R4 | 0 | finished | 324/iterate | 8190.9 | 8342.2 | 8348.2 (9.63) | -95.0 (1.30) |
| N20 hidden | R4 | 1 | finished | 144/iterate | 8190.9 | 8395.8 | 8401.5 (9.29) | -10.1 (1.03) |
| N20 hidden | R4 | 2 | finished | 252/iterate | 8190.9 | 8393.4 | 8399.1 (9.10) | -69.2 (1.11) |

## Learning curves (mean over seeds of val - anchor at each checkpoint, iterates; it = iteration)

- N10 full: 0:+0.0(n5), 45:+195.5(n5), 90:+160.3(n5), 135:+172.3(n5), 180:+163.2(n5), 225:+195.7(n5), 270:+195.1(n5), 315:+187.4(n5), 360:+191.0(n5), 405:+193.4(n5), 450:+194.8(n5)
- N10 hidden: 0:+0.0(n5), 45:+178.7(n5), 90:+89.5(n5), 135:+164.8(n5), 180:+132.0(n5), 225:+92.3(n5), 270:+107.1(n5), 315:+126.6(n5), 360:+143.4(n5), 405:+121.4(n5), 450:+111.6(n5)
- N20 full: 0:+0.0(n5), 36:+404.0(n5), 72:+425.5(n5), 108:+433.1(n5), 144:+437.2(n5), 180:+440.8(n5), 216:+447.9(n5), 252:+450.5(n5), 288:+455.7(n5), 324:+457.5(n5), 360:+458.1(n5)
- N20 hidden: 0:+0.0(n5), 36:+133.4(n5), 72:+139.1(n5), 108:+148.9(n5), 144:+126.3(n5), 180:+159.2(n5), 216:+148.7(n5), 252:+174.7(n5), 288:+168.0(n5), 324:+141.6(n5), 360:+114.8(n5)
- N50 full: 0:+0.0(n5), 30:+828.3(n5), 60:+901.0(n5), 90:+937.8(n5), 120:+952.5(n5), 150:+960.0(n5), 180:+963.3(n5), 210:+971.3(n5), 240:+976.5(n5), 270:+978.1(n5), 300:+978.7(n5)
- N50 hidden: 0:+0.0(n5), 30:+78.7(n5), 60:+196.5(n5), 90:+117.5(n5), 120:+109.1(n5), 150:+189.5(n5), 180:+123.0(n5), 210:+174.0(n5), 240:+222.3(n5), 270:+255.9(n5), 300:+225.3(n5)
- N2 full: 0:+0.0(n5), 45:+27.2(n5), 90:+28.6(n5), 135:+29.4(n5), 180:+28.2(n5), 225:+29.4(n5), 270:+30.0(n5), 315:+28.6(n5), 360:+30.0(n5), 405:+30.3(n5), 450:+29.2(n5)
- N2 hidden: 0:+0.0(n5), 45:-41.9(n5), 90:-54.1(n5), 135:-30.2(n5), 180:-37.1(n5), 225:-22.8(n5), 270:-32.1(n5), 315:-38.9(n5), 360:-31.0(n5), 405:-31.9(n5), 450:-35.8(n5)

## Long-run check on dev (seed 0 per primary cell, 400 episodes, mean of first 260 vs all 2600 scored periods)

| tag | E260 (se) | E2600 (se) | diff (paired se) |
|---|---|---|---|
| N10_full_k0.0_full_s0 | 4439.1 (47.63) | 4481.8 (16.89) | -42.74 (44.92) |
| N10_hidden_k0.0_full_s0 | 3714.6 (57.92) | 3786.2 (20.98) | -71.62 (54.77) |
| N20_full_k0.0_full_s0 | 9697.5 (34.63) | 9693.6 (13.16) | 3.88 (32.68) |
| N20_hidden_k0.0_full_s0 | 8506.3 (58.58) | 8498.3 (22.32) | 8.06 (55.48) |
| N50_full_k0.0_full_s0 | 23838.3 (46.16) | 23819.0 (15.82) | 19.28 (42.98) |
| N50_hidden_k0.0_full_s0 | 20994.0 (119.64) | 20934.5 (42.79) | 59.46 (110.44) |
| N2_full_k0.0_full_s0 | 778.4 (7.88) | 785.3 (2.59) | -6.91 (7.41) |
| N2_hidden_k0.0_full_s0 | 609.1 (12.26) | 621.0 (3.96) | -11.90 (11.35) |

## Episodes

```
{
 "runs": {
  "train": 7267920,
  "val": 2784000,
  "test2": 1640000,
  "dev": 3200
 },
 "pre": {
  "m1_brute": {
   "N10": {
    "train": 242000,
    "val": 6000,
    "test": 0,
    "dev": 0,
    "test2": 0,
    "other": 0
   },
   "N20": {
    "train": 290000,
    "val": 6000,
    "test": 0,
    "dev": 0,
    "test2": 0,
    "other": 0
   }
  },
  "timing": {
   "T_N10_hidden_R1": {
    "train": 4024,
    "val": 600,
    "test": 0,
    "dev": 0,
    "test2": 0,
    "other": 0
   },
   "T_N50_hidden_full": {
    "train": 512,
    "val": 600,
    "test": 0,
    "dev": 0,
    "test2": 0,
    "other": 0
   },
   "T_N50_full_full": {
    "train": 512,
    "val": 600,
    "test": 0,
    "dev": 0,
    "test2": 0,
    "other": 0
   },
   "T_N20_hidden_full": {
    "train": 768,
    "val": 600,
    "test": 0,
    "dev": 0,
    "test2": 0,
    "other": 0
   },
   "T_N10_full_full": {
    "train": 1024,
    "val": 600,
    "test": 0,
    "dev": 0,
    "test2": 0,
    "other": 0
   },
   "T_N10_hidden_R3": {
    "train": 1024,
    "val": 600,
    "test": 0,
    "dev": 0,
    "test2": 0,
    "other": 0
   },
   "T_N10_hidden_full": {
    "train": 1024,
    "val": 600,
    "test": 0,
    "dev": 0,
    "test2": 0,
    "other": 0
   }
  },
  "check_anchor_val": 78000,
  "check_fastfilter_val": 400,
  "dead_attempt1": {
   "N50_full_k0.0_full_s0": {
    "train": 1408,
    "val": 1000,
    "status": "killed (not finished), restarted",
    "wall_s": 371.39929842948914,
    "note": "counts as last dumped (it 10); the run died before it 20, so train <= 2560"
   },
   "N50_full_k0.0_full_s2": {
    "train": 1408,
    "val": 1000,
    "status": "killed (not finished), restarted",
    "wall_s": 366.1960129737854,
    "note": "counts as last dumped (it 10); the run died before it 20, so train <= 2560"
   }
  }
 },
 "total": {
  "train": 7811624,
  "val": 2880600,
  "test2": 1640000,
  "dev": 3200
 }
}
```


## Wall time

Sum of run wall times (train2.py incl. val checkpoints): 100.3 h (runs executed in parallel, 2 threads each).

