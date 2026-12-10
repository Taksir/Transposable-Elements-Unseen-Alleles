# phase2b: data-based size of the detection correction

These results go with the theory note `theory/detection_theory.tex`. See Section "Size of the correction in the
1KG-ONT-Vienna data" and the paragraph "Measured curve and optimal depth" in Section "Design rules".
Inputs are read-only files from `results/phase1`, `results/phase4d` and the carrier tables that
`scripts/phase2b_lib.py` loads. Run each script with `python3 -I`. Each takes under a few minutes on 1 or 2 cores.

## Scripts

| Script | Writes |
|---|---|
| `scripts/phase2b_lib.py` | helpers: carrier loading, spectra, per-genome split of a linear statistic, genome bootstrap |
| `scripts/phase2b_correction_size.py` | `correction_size.tsv`, `correction_size_bounds.tsv`, `correction_size_naive_intervals.tsv`, `sgt8_own_error.tsv`, `correction_size.png` |
| `scripts/phase2b_chiu_chao.py` | `chiu_chao_singletons.tsv` |
| `scripts/phase2b_optimal_depth.py` | `optimal_depth.tsv`, `optimal_depth_fit.tsv`, `optimal_depth_reviewer_check.tsv`, `optimal_depth.png` |

## Methods in brief

- **Correction size.** The ONT-only spectrum of the 908 phased genomes is used per family. Nested ascertainment
  is pi(k) = 1 - (1 - r)^k with r = pi(1) from 0.5 to 1. There are three targets: the yield of one more genome,
  growth at t = 1 (GT) and growth at t = 8 (SGT on the corrected discovery spectrum). All curves use the full
  formula of the theory note. The yield correction is sum_{l>=2} l (1 - pi(l-1)/pi(l)) Phi_l / Phi_1, and its
  leading term is 2 (1 - pi(1)/pi(2)) Phi_2/Phi_1. Columns `pi1_over_pi2`, `yield_leading_term_l2_pct` and
  `Phi2_over_Phi1` give the parts. The figure has pi(1)/pi(2) = 1/(2 - pi(1)) on its top axis.
- **Naive intervals.** Genome bootstrap with B = 2000 (`site_genome_boot`). The statistic is split over the
  genomes, the genomes are resampled, and a normal site term is added. For reference the table also gives the
  column bootstrap (B = 500, biased in location), the delete-one jackknife SE and the site Poisson SE.
- **Bounds on pi(1).** The depth-only bound is 1 - s, with s the ONT-only singleton shortfall against a
  plateau-depth cohort (`results/phase4d/shortfall_ont_only.tsv`). It is a bound, not an estimate, because
  it ignores loss at plateau depth. There is also a g-adjusted version and an Alu version with a plateau of
  10+.
- **Chiu-Chao.** Eq. 5 of Chiu and Chao (PeerJ 2016) is applied to the incidence spectrum. The benchmark is a
  power law fitted to f2..f5 with no loss. The power-law prediction f1_PL = 2 f2 / (1 - sigma) gives
  pi1_PL = f1 / f1_PL.
- **Optimal depth.** Per-sample ONT-only singleton counts are modelled as Poisson(mu_group f(coverage)). The
  main fit is Weibull f, with Hill and exponential fits as checks. There are 500 sample bootstrap draws, and
  x* = argmax f(x)/(x + rho) for a cost c0 + c1 x with rho = c0/c1.

## Key numbers

| | Alu | L1 | SVA |
|---|---|---|---|
| naive ONT-only yield per genome | 8.60 | 2.40 | 1.44 |
| naive yield, 95% half-width | 3.3% | 4.7% | 5.9% |
| depth-only bound on pi(1) | 0.922 | 0.973 | 0.946 |
| yield correction at the bound | +3.9% | +1.1% | +2.0% |
| yield correction at pi(1) = 0.8 | +9.9% | +8.2% | +7.4% |
| outside-genome effect (opposite sign) | -2.1% | -1.3% | -2.0% |
| f1 / Chiu-Chao (95%) | 2.07 (1.74-2.40) | 2.28 (1.45-3.10) | 2.94 (1.47-4.35) |
| power-law benchmark of that ratio | 2.10 | 2.87 | 2.23 |
| pi1_PL (95%) | 1.03 (0.87-1.18) | 0.76 (0.43-1.08) | 1.23 (0.64-1.78) |
| x* at rho = 10, coverage (95%) | 12.4 (11.4-13.3) | 9.6 (7.7-11.3) | 7.6 (4.0-10.9) |

At pi(1) = 0.9, 0.8 and 0.7, the Alu yield corrections are +5.0%, +9.9% and +14.9%. For the reviewer's check,
the Alu rate per unit proxy is 0.090 in the 6-9 bin and 0.059 at proxy 17. The Weibull fit gives 0.083 and 0.058.

## Scope and caveats

- The corrections assume nesting. Other pi shapes with the same pi(1) give other values, because the
  yield correction depends on pi(1)/pi(2), pi(2)/pi(3) and so on.
- The depth-only bound gives the smallest correction that agrees with the depth data. The true pi(1) is not
  measured here. That needs the truth-pair estimate of the theory note (split by panel label, matching
  error m).
- SGT at t = 8 has its own error of -6% to -20% on power-law grids (`sgt8_own_error.tsv`). This is larger
  than the pi correction at the bound.
- The depth curve holds for one genome added to a mostly deep cohort (median proxy 15). It does not give
  the yield of a cohort in which all genomes are shallow. The SVA curve is poorly determined (kappa 0.94,
  0.51-1.84).
- Chiu-Chao was derived for abundance data and for spurious (extra) singletons, not lost ones. Here it is
  used only as a check of the spectrum shape.
