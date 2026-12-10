# Phase 2: simulation checks of the detection theory

These files check the propositions in `theory/detection_theory.tex` by simulation.
All truths here are simulated from a parametric model. No real call-set data enter.
The only real input is the list of 908 median depths used by R8 to R10.

## Files

- `sim_checks.tsv`: one row per check (1384 rows: 738 from R1 to R12, then 646 from R13).
- `run_checks.log`: the run command, timings and later partial reruns.

## How to reproduce

```
OMP_NUM_THREADS=1 python3 scripts/sim/run_checks.py --reps 1000 --procs 2 --seed-offsets 0,1000
```

- Uses numpy and scipy only.
- Seeds are fixed. Each Monte Carlo seed is a nominal seed plus the offset (0 or 1000).
  Scenario seeds do not change with the offset. These are the fixed depths, the allocation classes, the R7 latent variables and the R10 fixed matrix.
- Each seed set has 41 independent replicate sets. The `draw_id` column names the base seed of each set.
  Rows with the same `draw_id` come from the same replicates, so they are correlated.
- The full run took 8.0 minutes on 2 cores. R2 was then corrected and rerun (50 s).
  R11 and R12 were added later and run on their own (0.9 s and 9 s). R13 was added after the second review and run on its own (17 min on 2 cores). See `run_checks.log`.
- `--only R3,R4` runs a subset. It overwrites the output file with only those rows, so use `--out` for subsets.

Layout of the stored file:

- Rows are in this order: seed set 0 R1 to R11, seed set 0 R12 (85 rows), seed set 1000 R1 to R10, seed set 1000 R12 (85 rows), then R13 (323 rows per seed set).
- R11 has no random draws. It is stored for seed set 0 only.
- A single full rerun of the current script gives the same values.
  It writes R11 for both seed sets and uses the run order, so it gives 1402 rows in a different order.

Code:

- `scripts/sim/unseen_core.py`: GT and SGT weights, the spectrum correction, the histogram LP and the frequency grid.
- `scripts/sim/models.py`: exact expectations and samplers for the one-stage, genotype-dependent, nested two-stage and independent two-stage models.
- `scripts/sim/run_checks.py`: the checks, grouped as R1 to R13.

## Base scenario (simulated)

- Allele-frequency density proportional to p^(-1-sigma), with sigma = 0.5.
- p ranges over [2e-5, 0.995] on a 300-point grid, giving 96,420 sites.
- Carrier frequency theta = 2p - p^2.
- n = 908 genomes, m = 111 follow-up genomes.
- Discovery rate d = 0.6, genotyping rate g = 0.99, so r = d/g = 0.606.
- Panel of P = 44 genomes.
- Expected catalogue size is about 22,800.

R8 to R10 use the 908 observed median depths from `results/phase1/vienna_sample_depth.tsv` (read only).
They use these assumed rate curves, which are not measured:

- d_het(x) = 0.85(1 - exp(-x/10)) and d_hom(x) = 0.85(1 - exp(-2x/10)).
- g_het(x) = 0.99(1 - exp(-x/3)) and g_hom(x) = 0.99(1 - exp(-2x/3)).

## Checks

- R1: one-stage thinning, follow-up targets, rescaled GT.
- R2: genotype-dependent detection, heterogeneous depths (fixed and random), the variance claim of P5(b), follow-up at another depth.
- R3: nested two-stage spectrum, catalogue counts, the spectrum correction, naive bias, the r^(1-sigma) corollary, non-identifiability, the LP with a two-stage kernel.
- R4, R10: the design-based subsample result (P13), on a model matrix (R4) and on a fixed matrix with Bernoulli and fixed-size sampling (R10).
- R5: genome equivalents.
- R6: yield, the conservative stopping bound, depth allocation.
- R7: capture-recapture with heterogeneity, the selection effect on discovery and genotyping rates (including g-inflation).
- R8: Horvitz-Thompson with observed depths, its variance and truncation, the one-r correction, the plug-in yield with genome-bootstrap coverage.
- R9: a deliberately misspecified world.
  Stage 1 and stage 2 are independent given carrier status, so the stages are not nested.
  Sites enter from the panel of 44 and from 119 further genomes.
  False genotypes occur at rate 2e-5 per genome and site, and there are 0.3 false sites per genome.
- R11: the r > 0.9 remark. It compares the grid expectation with the pure-power-law formula. It is numeric, with no random draws.
- R12: the general ascertainment function pi(k), with 250 replicates per case.
  The four cases are:
  1. nested with r = 0.606
  2. pi(1) = 0.05, pi(2) = 0.6, pi(3) = 0.9 and pi(k) = 1 for k >= 4
  3. SVarp-like, with pi(1) = 0 and pi(k) = 1 for k >= 2
  4. case 2 again with g = 0.9.

  It checks E Phi^obs_k = pi(k) E Phi^lat_k, the corrected growth estimator, the naive bias, the pi-weighted yield, and the estimation of g and pi from 40 truth genomes (P10).
  R12 uses seeds 170 to 173 plus the offset. No other check uses these seeds.
- R13: pi(1) estimated from the 40 truth genomes (the phased samples with HPRC release 2 assemblies) with matching error m.
  Families use sigma 0.5, 0.65, 0.55 and are scaled so that E Phi_1 of genotyped latent singletons is 7950, 1930, 1250.
  Discovery rate r_i = r_inf f(x_i) with x_i the observed depth proxy and f a step curve from the phase4d Alu rate ratios
  (0.27, 0.76, 0.93, 1 for proxy below 5.5, 9.5, 14.5 and above). Settings: pi(1) = 0.8, 0.9, 0.95 and m = 0.03, 0.2 for each
  family, plus Alu pi(1) = 0.9 with m = 0.06 for pairs with a <= 2 and m_hat from pairs with a >= 5 (misspecified).
  The estimator uses the true curve shape. m_hat comes from pairs with a >= 5, g_hat from matched pairs with j >= 5, and r_inf from
  the Horvitz-Thompson estimating equation on a = 1 pairs. The target is the exact expected number of new sites from one more genome
  with a cohort depth. 200 replicates per setting. The bootstrap resamples truth genomes (for pi_hat) and cohort genomes plus a site term.
  R13 uses seeds 180 to 198 plus the offset. No other check uses these seeds.

## Row identifiers

The `result_id` column keeps the proposition numbers of the first version of the tex file.
For example, R6.P16 is now the stopping bound P20.
The three simulation tables in section 11 of the tex file give each current result with its row identifiers.
Groups R8 to R12 use names, not numbers (for example R8.HT, R9.mis, R12.id).

## Columns

| column | meaning |
|---|---|
| result_id | check group and result in the first numbering (see above) |
| quantity | what is compared |
| setting | parameters |
| theory_type | `exact`: the theory claims equality, so the MC mean should differ only by MC error. `exact(+truncation<...)`: equality up to a stated, negligible truncation. `approx(...)`: a stated approximation, with the reason in brackets. `bias`: a deliberately wrong comparator (naive estimator, wrong rate), whose size the theory predicts. `bound(>=)` or `bound(<=)`: an inequality. `definition`: a value by construction or a descriptive quantity. `exact-numeric`: an exact numerical identity. |
| theoretical | value from the theory (exact expectation, closed form or quadrature) |
| sim_mean | Monte Carlo mean, or the exact numeric value being compared |
| mc_se | Monte Carlo standard error (nan when the comparison is numeric, not MC) |
| z | (sim_mean - theoretical) / mc_se |
| rel_err | (sim_mean - theoretical) / theoretical |
| comparator | `MC`, `MC vs MC`, `MC mean`, `MC (same-replicate truth)`, `exact-numeric`, `quadrature`, `closed-form`, `hypergeometric`, `definition`, `numeric optimum` |
| seed_set | seed offset, 0 or 1000 |
| draw_id | base seed of the replicate set that produced the row |

## Reading the results

**Exact rows.**
- Each seed set has 144 rows with `theory_type` starting with `exact` and a finite z.
- The largest |z| is 2.40 in seed set 0 (R4.P13, emulated naive prediction, n = 100).
- The largest |z| is 2.46 in seed set 1000 (R2.P5, E Phi_1 with random depths).
- 7 rows in seed set 0 and 9 rows in seed set 1000 have |z| > 2. About 7 are expected by chance in each set. None has |z| > 3.
- No row has |z| > 2 in both seed sets.
- Four of the 9 rows in seed set 1000 come from one R12 replicate set (SVarp-like case, rel -0.2%).

**Approximation rows.** The largest errors come from SGT extrapolation, not from the propositions:
- At t = 8.08 (subsample of 100 genomes predicting 908):
  - plain design: -9.1%
  - corrected emulated design: -14.0%
  - one-stage reference: -14.2%.
- Corollary 2 (r^(1-sigma)) is off by -5.5% on the truncated grid.
- The LP plug-in stopping rule is off by up to -13.6%.
- R8.yield bootstrap coverage is 0.991 and 0.994 (normal interval) and 0.988 and 0.997 (percentile interval), against a nominal 0.95. The bootstrap is conservative.
- R12.id: with pi estimated from 40 truth genomes, the growth estimate is biased by -2.8% to -14.5% when pi(1) is small and its SD is much larger than with the true pi.
  In the SVarp-like case the estimate is within 0.4%.
- R13 (36 correctly specified settings, two seed sets): bias of pi_hat(1) -0.042 to +0.010, SD 0.019 to 0.10, bootstrap coverage
  0.895 to 0.960. The estimate is capped at r_inf = 1 (pi(1) <= 0.934 or 0.969), which causes the negative bias for L1 and SVA at m = 0.2.
  Yield with pi_hat: bias -0.5% to +2.3%, SD 1.6% to 6.9%, coverage 0.92 to 0.985. The cohort-only bootstrap with pi_hat fixed
  covers 0.50 to 0.915. The naive Phi_1/n is -2.6% to -12.9% off.
- R13 misspecified (m = 0.06 for rare pairs, m_hat about 0.03): pi_hat(1) is 0.12 too low, coverage 0.02 and 0.04, and the yield is
  +7.8% off with coverage 0.035 and 0.045. The m error is multiplied by about N_s/N_0 (all a = 1 pairs over those at latent singletons).

**R9 (misspecified world).** Relative errors for Phi^(d)_1, and for new catalogue sites from m = 111 and m = 908 further genomes:
- naive: -20.0%, -12.1%, -21.3% to -21.5%
- nested one-r correction (delta = 1): +1.6%, +13.1% to +13.2%, +10.0% to +10.1%
- HT with estimated r: +0.03% to +0.05%, -0.13% to -0.30%, -0.45% to -0.57%
- per-sample discovery spectrum: +2.5%, +2.8% to +3.0%, +3.3% to +3.5%
- oracle GT on the true discovery spectrum: within 0.1%.

**Rows where rel_err means nothing.**
- R5.P14 "MC catalogue(n,d2) - catalogue(n+Delta,d1)": the theoretical value is a small difference, so use z instead.
- R7.P19 "inflation over d": these rows show the selection effect. They are not errors.
- `definition` rows (for example mean r_hat, R7.P18 naive minus true): z is large by design.

**Changes to the script after the first run.**
- R2: the random-depth check used a spectrum cut at K = 60 for S. S now counts all K >= 1. The homogeneous variance check uses 4000 replicates.
- R12: the first seeds (120 to 123) overlapped seed 122 of an earlier check. They were changed to 170 to 173.

**Not simulated.**
- P21(d), allocation over site classes.
- Coverage of a column bootstrap for the pi-weighted yield.
- The pi-weighted yield with an estimated pi.
