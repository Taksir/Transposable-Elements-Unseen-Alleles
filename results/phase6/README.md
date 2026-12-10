# Phase 6: planning numbers (stopping, allocation, depth, caller sensitivity)

Same-pipeline catalogue predictions, locus unit, main flag rule, 908 genomes. Code: `scripts/phase6_curves.py` (accumulation curves, B = 500 sub0.7 replicates, cells in `/home/user/tp2/work/phase5/curves/`), `scripts/phase6_derive.py` (tables and figures). Everything beyond t = 1 (cohorts above 1,816 genomes) is model-dependent extrapolation. Intervals treat the 908 as a random draw from a population with this group and depth mix. Zou LP and SGT-Poisson intervals are unvalidated; the sub0.7 interval for t > 1 covers the estimator expectation, not the truth (phase 3b). Estimators shown: SGT-binomial (primary beyond t = 1) and Zou LP.

## 6.1 Stopping

Marginal yield is the slope of the cumulative new-loci curve U(t) as chord slopes on a t grid (`marginal_yield_predicted.tsv`). The one-genome GT difference near t = 1 is unstable and was not used; the chord that crosses t = 1 is left empty for SGT. Observed rarefaction slopes: `marginal_yield_observed_rarefaction.tsv`. Figure: `marginal_yield_curve.png`.

Cohort size at which the marginal yield falls below the threshold, whole cohort (`stopping_thresholds.tsv`, SGT-binomial, with Zou in brackets):

| family | 5 new loci per genome | 2 | 1 | 0.5 |
|---|---|---|---|---|
| Alu | about 2,350 (Zou 2,350) | about 5,600 (Zou 5,050) | not reached by 9n (Zou 7,100) | not reached by 9n |
| L1 | already below at 908 | about 1,430 (Zou 1,410) | about 3,590 (Zou 3,970) | about 7,720 (Zou 6,740) |
| SVA | already below at 908 | already below at 908 | about 2,110 (Zou 2,090) | about 4,590 (Zou 5,420) |

The interval columns (`lo`, `hi`) are wide (for example Alu 5 per genome, SGT-b: 1,666 to 2,657) and for several cells the upper end is not reached. Status labels (`crossed`, `below at n`, `not reached by 9n`) and `share_reps_not_reached` are in the file. Do not quote a stopping size without its status. All crossings above 1,816 genomes are extrapolation.

**Round 2 (reviewer item 3).** `stopping_thresholds_v2.tsv` supersedes `stopping_thresholds.tsv` (kept) and adds the column `validation_range_flag`: crossings beyond 2,724 genomes (t > 2 for n = 908) and thresholds not reached by 9n are marked "supplement, at least". Within range (main): Alu 5 per genome at about 2,350; L1 2 at about 1,430 (Zou 1,410); SVA 1 at about 2,110 (Zou 2,090); the "already below at 908" cells. Supplement, at least: Alu 2 (5,600; Zou 5,050) and 1 (Zou 7,100), L1 1 (3,590; Zou 3,970) and 0.5 (7,720; Zou 6,740), SVA 0.5 (4,590; Zou 5,420). The slope validation (`results/phase5/slope_validation_summary.tsv`) shows that the predicted slope is 2 to 8% below the observed slope (SGT-binomial and Zou; about 20% below for SGT-Poisson), so the true marginal yield is likely higher than predicted and the true crossing later: state crossing sizes as likely lower bounds.

**Round 3 (monotone slopes).** `stopping_thresholds_v3_monotone.tsv` supersedes `stopping_thresholds_v2.tsv` (kept), and `marginal_yield_predicted_monotone.tsv` supersedes `marginal_yield_predicted.tsv` (kept) for Figure 1 of the paper. Code: `scripts/phase6c_monotone_stopping.py`. The chord slopes of each curve (point and each bootstrap replicate) are forced to be non-increasing in t by a running minimum over finite entries; crossings, intervals and the 2,724 flag rule are otherwise as in v2. Reason: the SGT-binomial SVA chord slope was 1.21 at 1,362 genomes and 1.35 at 1,816 (`marginal_yield_raw`), so the unconstrained curve rose. The column `cohort_size_at_crossing_unconstrained` reproduces v2. Changes (whole cohort): SVA 1 per genome 2,113 -> 2,060 (interval 1,632-2,644 unchanged); L1 2 per genome upper limit 1,792 -> 1,765 (point 1,432 unchanged); L1 0.5 per genome 7,717 -> 7,707 (supplement); Alu 2 per genome upper limit 7,111 -> 7,057. Alu 5 per genome (2,352.5, printed 2,353) and all Zou crossings are unchanged. Groups: Alu AMR 5 per genome 812 -> 810; L1 AMR 1 per genome 846 -> 845. Monotone marginal yields at 1,816 genomes: SVA SGT-b 1.117 (0.921-1.267; raw 1.352), L1 1.507 (raw 1.515); Alu unchanged (5.959; interval now 4.411-6.602).

Frequency classes. **Superseded for the main text by `results/phase5/new_loci_by_frequency_class_main.tsv` (validated on splits; see `results/phase5/README.md`, R6).** The validation shows the Zou class split under-predicts k = 1 by 1 to 5% and over-predicts k = 2-5 by 8 to 30%; the linear formula is valid for t <= 0.5 and is unbiased within about 1%. Old table (`new_loci_by_frequency_class.tsv`): composition of the new loci by the number of carriers among the added genomes (k = 1, 2-5, 6 or more), not crossing sizes. Zou LP only (intervals unvalidated). Alu, adding 908 genomes (t = 1): 5,467 of 6,595 new loci are k = 1, 1,109 are k = 2-5, 19 are k >= 6. L1: 1,593 / 276 / 2.6 of 1,872. SVA: 968 / 132 / 1.5 of 1,102. At t = 3 and 7 the k = 1 share falls and the intervals become very wide (some lower limits are negative: Alu t = 7, k = 1, -3,125 to 25,872). Treat t > 1 rows as supplement.

## 6.2 Allocation across the five continental groups

Rule: per-group yield of one more genome is y_g(x) = Y0_g x shape_g(x). Y0_g is the cohort yield of a group-g genome (phase 5, `loo_yield_by_group_cohort.tsv`, item D ii; `allocation_inputs_cohort_yield.tsv`). The shape is the within-group marginal-yield curve divided by its value at t = 0, forced to be non-increasing, with t = x / n_g. Greedy allocation in blocks of 5 genomes. Bootstrap intervals pair the same replicate across groups. `allocation.tsv`, `allocation.png` (SGT-binomial rows carry intervals; Zou rows have point values only).

**Round 2 (reviewer item 5): Alu alone first, then the sum.** `allocation_main.tsv` (SGT-binomial; supersedes the order of presentation in `allocation.tsv`, which is kept).

Alu alone, expected new loci and gain over allocation proportional to group size (95% interval from the sub0.7 bootstrap):

| budget | greedy | proportional | gain over proportional | greedy allocation (AFR, AMR, EAS, EUR, SAS) |
|---|---|---|---|---|
| 100 | 1,194 | 859 | +39.0% (34.4-43.3) | 100, 0, 0, 0, 0 |
| 500 | 4,365 | 3,859 | +13.1% (6.7-21.6) | 385, 15, 85, 0, 15 |
| 1,000 | 7,396 | 6,958 | +6.3% (0.9-11.4) | 540, 75, 205, 10, 170 |

Summed Alu + L1 + SVA. The family weights are the raw expected numbers of new loci (each family counts one per locus), so Alu dominates the sum: Alu is 77%, 72% and 70% of the greedy total at budgets 100, 500 and 1,000.

| budget | greedy | proportional | gain over proportional (95%) | greedy allocation (AFR, AMR, EAS, EUR, SAS) |
|---|---|---|---|---|
| 100 | 1,547 | 1,233 | +25.4% (21.9-28.9) | 100, 0, 0, 0, 0 |
| 500 | 6,082 | 5,560 | +9.4% (7.1-13.7) | 265, 15, 155, 0, 65 |
| 1,000 | 10,572 | 10,064 | +5.0% (1.7-7.0) | 440, 75, 275, 10, 200 |

Per family (gain over proportional at 100 / 500 / 1,000): L1 +30.9 / +16.0 / +10.1%; SVA +25.6 / +13.7 / +7.1%. At budget 100 the L1 and SVA genomes go to EAS and the Alu genomes to AFR, so the summed allocation of 100 genomes to AFR follows Alu weights. A different weighting of the families would change the summed allocation. EAS gets L1 and SVA genomes partly because of its high cohort yield, which has no technical explanation in the data checked (observation with caveat, `results/phase5/README.md`, R4). Zou gives the same ordering of groups and gains of similar size.

Limits: this ignores loci that future genomes of different groups share (cross-group sharing of future loci), so the gain over proportional allocation may be overstated, more so at larger budgets. Group yields come from one cohort, with its own depth mix per group. The interval on allocation counts is wide (`alloc_*_lo`, `alloc_*_hi`).

## 6.3 Depth against number

`depth_vs_number.tsv`: phase 2b Weibull fraction of plateau yield f(x) at 5/10/15/20/30x (ONT-only singleton count per genome) times plateau Y1 (locus, main), divided by cost rho + x with fixed-cost ratio rho = 0, 5, 10 (cost unit = 1x of coverage). `depth_vs_number_empirical_bins.tsv`: the same with realised yield by depth bin (phase 5), at the bin median coverage. Coverage = 0.28 + 1.09 x depth proxy.

Best of the five depths (yield per cost; depths within 10% of the best in brackets):

| family | rho = 0 | rho = 5 | rho = 10 |
|---|---|---|---|
| Alu | 10x (5x, 10x) | 10x (10x, 15x) | 15x (10x, 15x) |
| L1 | 5x (5x, 10x) | 10x (10x) | 10x (10x) |
| SVA | 5x (5x) | 5x (5x, 10x) | 10x (5x, 10x) |

Source of the optimum: `depth_vs_number.tsv` column `relative_to_best_of_five`. The depth fraction comes from phase 2b and its intervals (`f_lo`, `f_hi`, `yield_per_cost_lo/hi`) are wide at 5x (Alu f 0.34, 0.28-0.39). The table says nothing about genotype quality or calling of non-singleton loci, which depth also changes. It covers new-locus discovery only.

## 6.4 Caller sensitivity as genome equivalents

A caller that finds a fraction delta more loci (generic delta 0.02, 0.05, 0.10, 0.20; no caller is named) is worth `extra_genomes_equivalent` additional genomes: the extra genomes m1 - m0 with U(m1) = (1 + delta) U(m0) on the predicted accumulation curve, for a study of m0 = 100, 250, 500 or 908 genomes (`genome_equivalents.tsv`, column `study_size_m0`). The assumption is that a better caller scales the number of new loci by 1 + delta at every study size. Reference points in the same file: the linear limit delta x m0 and the cohort-recall identity delta x n (Poisson regime).

At delta = 0.10: m0 = 100 gives 10.5 (Alu, SGT-b and Zou), 10.4 (L1), 10.3 (SVA); m0 = 908 gives Alu 109 (84-148; Zou 114, 107-122), L1 99 (73-158; Zou 110), SVA 176 (97-319; Zou 106, 98-117). The m0 = 908 values extend the curve past t = 1 and are model-dependent; the SVA SGT-b interval is wide. The linear limit at m0 = 908 is 90.8.

## Limits (short)

* Extrapolation past 1,816 genomes is outside any validated range (phase 5 validation reaches t = 2 as a supplement).
* The allocation ignores cross-group sharing of future loci.
* The depth tables use phase 2b fractions and bin realised yields; they do not model a lower-quality call set.
* A better caller and a bigger cohort are not interchangeable beyond the stated assumption.

## Files

`marginal_yield_predicted.tsv`, `marginal_yield_observed_rarefaction.tsv`, `marginal_yield_curve.png`, `stopping_thresholds.tsv` (superseded by `stopping_thresholds_v2.tsv`), `new_loci_by_frequency_class.tsv` (superseded for the main text), `allocation.tsv`, `allocation_main.tsv`, `allocation_inputs_cohort_yield.tsv`, `allocation.png`, `depth_vs_number.tsv`, `depth_vs_number_empirical_bins.tsv`, `genome_equivalents.tsv`.
