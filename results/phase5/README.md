# Phase 5: validation and yield of the next genome

All numbers here are **same-pipeline catalogue predictions**: they predict what the same ONT calling pipeline, run on the same kind of cohort, adds to the catalogue. They are not predictions of the true number of insertion loci in the population. Unit: locus (50 bp merge). Flag rule: main (ont_only: flag_any; panel_seeded: HWE only). Carrier: dosage >= 1. Data: 908 unrelated 1KG-ONT-Vienna genomes (AFR 245, AMR 156, EAS 182, EUR 150, SAS 175). Code: `scripts/phase5_lib.py`, `phase5_validation.py`, `phase5_summarise.py`, `phase5_yield.py`, `phase5_pi.py`. Per-draw files are in `/home/user/tp2/work/phase5/val/` (not in the repo). Seed 20261210.

## Main result and framing

* Main result: Y1, the same-pipeline catalogue yield of one more genome (mean number of loci carried by one genome and by no other, leave-one-out). Alu 8.94, L1 2.48, SVA 1.41 new loci per genome (cohort mix of the 908).
* Y2 (pi-weighted) and Y3 (adds site loss `s`) are reported as measured ranges. They are not the true yield. No table here shows pi(1)/pi(2) below 1 as a measured fact; the pi ranges come from earlier phases and were measured at sites with the flag rule off, and are applied here to loci.
* Intervals treat the 908 as a random draw from a population with this group and depth mix.

## Round 2 corrections (reviewer items 1 to 6; these win over the older sections below)

Scripts: `scripts/phase5b_yield.py`, `phase5b_slope.py`, `phase5b_eas.py`, `phase5b_freqclass.py` (phase 6: `phase6b_stopping_flag.py`, `phase6b_allocation_main.py`). Old tables are kept. Superseded: `yield_Y1_Y2_Y3_final.tsv` (by `yield_final_main.tsv` and `yield_final_supplement.tsv`), the intervals in `loo_yield_overall.tsv`, `loo_yield_by_group_cohort.tsv`, `loo_yield_by_depth_bin.tsv`, `loo_yield_by_group_depth.tsv`, `within_group_yield_n150.tsv` (by the `*_jackknife.tsv` files; the point values are unchanged), and the section "5.5" below.

### R7. Y2 of the DELLY carrier-count design; matching-error leverage (round 3)

`yield_Y2_delly_design.tsv` (code `scripts/phase5c_y2_delly_design.py`) computes Y2 for the DELLY carrier-count design with the same code path as `yield_final_main.tsv`: the functions `yields()` and `mono()` of `scripts/phase5b_yield.py`, copied unchanged, with s = 0. Inputs are the main rows of `results/phase4g/delly_K_pi_estimates.tsv` (plateau_ge = 15, dist = raw; four variants: m from common or rare pairs, no-call cells at the same count or at zero). The script recomputes the assembly and parent designs and asserts that they reproduce `yield_final_main.tsv`. Constrained Y2, cohort mix: Alu 9.541-10.112 (+6.67 to +13.07%), L1 2.566-2.780 (+3.68 to +12.36%), SVA 1.433-1.485 (+1.81 to +5.49%); plateau: Alu 10.263-10.851, L1 2.637-2.858, SVA 1.526-1.578. All lie inside the assembly-plus-parent ranges, so the all-design ranges are unchanged.

`matching_error_leverage.tsv` (code `scripts/matching_error_leverage.py`) chains the matching-error amplification (Supplementary Proposition S7(4); N_s 2,000, N_0 350, m 0.028: factor 5.88) into the leading term of the yield correction. Alu (Phi2/Phi1 = 0.2515): 1.64 delta at pi(1) = 0.8 and 2.20 delta at 0.9, against 0.50 delta for the earlier evaluation at r = 1 without the amplification. The simulation row of Supplementary Table S2 (delta = 0.03) gives +7.9%, i.e. 2.63 delta, with yield interval coverage 0.035.

### R1. Final yields: Y1 both depth bases, Y2 as a relative correction, Y3 at plateau only

`yield_final_main.tsv`. Latent new loci per genome cannot depend on sequencing depth, and pi(1) and s were measured at proxy >= 15, so Y3 is given at plateau only. Y2 uses pi forced to be non-decreasing in k (running maximum over pi(1), pi(2), pi(3-5), 1), so Y2 >= Y1. Y1 interval: delete-one-genome jackknife (see R2).

| family | Y1 cohort mix (95%) | Y1 plateau (95%) | Y2 over Y1, cohort mix | Y2 over Y1, plateau | Y3 plateau, without s | Y3 plateau, with s |
|---|---|---|---|---|---|---|
| Alu | 8.94 (8.68-9.21) | 9.66 (9.26-10.05) | +3.0 to +16.7% (9.21-10.43) | +2.8 to +15.9% (9.92-11.19) | 10.84-14.56 | 11.37-15.28 |
| L1 | 2.47 (2.34-2.60) | 2.54 (2.36-2.73) | +2.7 to +16.9% (2.54-2.89) | +2.7 to +16.9% (2.61-2.97) | 2.82-4.23 | 3.03-4.55 |
| SVA | 1.41 (1.32-1.50) | 1.50 (1.37-1.63) | +0.6 to +8.0% (1.42-1.52) | +0.6 to +7.7% (1.51-1.62) | 1.54-1.97 | 1.61-2.05 |

Check against the reviewer's expected Alu values: Y3 matches (10.8-14.6; 11.4-15.3 with s). Y2 upper end matches (10.43, +16.7%); the lower end is +3.0% (9.21), not 0%: with the monotone constraint no measured pi design gives Y2 equal to Y1, because in every measured design pi rises somewhere between k = 1 and k >= 6. The Y2 and Y3 ranges are ranges over the pi designs, not intervals. SVA parent designs stay out of Y2. `yield_final_supplement.tsv` has every design with the unconstrained pi, the constrained Y2, and the cohort-mix Y3 (marked not valid as latent counts). Unconstrained Alu Y2 (cohort mix) was 8.73-10.43.

### R2. One interval method for Y1: delete-one-genome jackknife

Every Y1 and group or depth yield interval in the tables marked `*_jackknife.tsv` and in `yield_final_main.tsv` is point +- 1.96 x jackknife SE over 908 deletions (K recomputed without the deleted genome). Alu SE 0.136, L1 0.066, SVA 0.047 (cohort mix); plateau-only SE 0.203, 0.093, 0.066. Group (cohort yield of a group-g genome, Alu): AFR 13.49 (12.44-14.53), AMR 7.33 (6.72-7.93), EAS 8.15 (7.48-8.82), EUR 5.94 (5.40-6.48), SAS 7.42 (6.72-8.13); L1: AFR 2.52 (2.21-2.83), EAS 3.42 (3.09-3.76), EUR 1.63 (1.38-1.88); SVA: AFR 1.45 (1.26-1.65), EAS 1.86 (1.63-2.08), EUR 0.97 (0.79-1.16) (other groups in `loo_yield_by_group_cohort_jackknife.tsv`). Within-group yield at n = 150 (`within_group_yield_n150_jackknife.tsv`, deleted fits rarefied to min(150, n_g - 1)): Alu AFR 22.95 (22.26-23.64), AMR 21.42 (20.32-22.52), EAS 12.51, EUR 12.31, SAS 13.24. The AFR and AMR intervals overlap. The jackknife SE is the largest of the SEs in `bootstrap_diagnostics.tsv` apart from the u_i resampling SE for Alu, so it is the conservative choice. The intervals treat the 908 as a random draw from a population with this group and depth mix.

### R3. Slope validation (stopping uses slopes; the earlier validation tested totals)

`slope_validation_summary.tsv` (per draw: `/home/user/tp2/work/phase5/slope_validation_per_draw.tsv.gz`; R = 200 draws per family; Alu / L1 / SVA).

* A. 300 to 900 runs: observed increment from 600 to 900 genomes (mean 2,999 / 814 / 456 loci) against the predicted increment U(t=2) - U(t=1) from the 300-genome spectrum. Mean relative error: SGT-binomial -6.4% / -6.4% / -7.6% (SD 5.3 / 8.1 / 10.2%); Zou LP -4.2% / -5.7% / -8.0%; SGT-Poisson -18.9% / -20.5% / -21.5%; Gravel lower -3.6 / -5.0 / -4.9% and upper +2.6 / +1.6 / +2.8% (SD 10 to 14%).
* B. Yield at 908 genomes predicted from random 454-genome subsets against the observed Y1 of the full cohort (8.944 / 2.475 / 1.408). Predicted slope (GT below t = 1 and SGT-binomial above, mean of two chords): 8.68 / 2.42 / 1.36, mean relative error -3.0% / -2.4% / -3.1% (SD 2.5 / 4.3 / 4.9%). Zou chord (t 0.8 to 1.2): -2.3% / -2.5% / -4.5%.
* Result: the slope is under-predicted by 2 to 8% for SGT-binomial and Zou, and by about 20% for SGT-Poisson. Total errors in the earlier validation (about -1% at t = 2) hide this because the increment is a small difference. Consequence for phase 6: predicted crossing sizes for the stopping thresholds are likely lower bounds (a higher true slope crosses the threshold later). `results/phase6/stopping_thresholds_v2.tsv` marks crossings beyond 2,724 genomes (t > 2) "supplement, at least".

### R4. EAS cohort yield for L1 and SVA: technical causes checked

Observation: EAS has the highest cohort yield for L1 (3.42 vs AFR 2.52) and SVA (1.86 vs 1.45), above AFR in every depth bin with data (SVA 6-9 is a tie, 1.45 vs 1.40; `loo_yield_by_group_depth.tsv`). Tables: `eas_check_*.tsv` (`scripts/phase5b_eas.py`; source for read-length and flowcell data: Supplementary Table 1 of Schloissnig et al. 2025, file in `/home/user/tp2/work/phase4d/epmc_supp/`, as in phase 4d).

* (a) Read length: median N50 AFR 20,791, AMR 20,690, EAS 21,186, EUR 23,812, SAS 17,515 bp (`eas_check_a_group_summary.tsv`). Median coverage is also similar (EAS 17.6x, AFR 16.2x). In a Poisson GLM of per-genome singleton counts, the EAS/AFR rate ratio for L1 is 1.36 (1.21-1.53) with group only, 1.35 (1.20-1.51) with log depth and log N50, 1.34 (1.19-1.51) with flowcell prefix added; SVA 1.28 (1.10-1.49), 1.26 (1.09-1.46), 1.27 (1.09-1.48) (`eas_check_a_glm.tsv`). Read length and depth do not explain it.
* (b) Batch: the table lists flowcell IDs but no centre. By flowcell ID prefix (PAH, PAI, PAK, PAM; a crude batch proxy) the groups differ in composition (chi-square p about 0.001), but within each prefix EAS L1 singleton means (3.27, 3.60, 3.31, 3.46) are above AFR (2.13, 2.55, 2.53, 2.53) (`eas_check_b_*.tsv`). Number of flowcells per genome: EAS 1.18, AFR 1.32 (L1 GLM coefficient 0.056 per flowcell).
* (c) HPRC precision of k = 1 carrier cells, EAS genomes shared with HPRC (11 samples; phase 4b method, W200_R0.7): L1 24/25 (0.96, Wilson 0.81-0.99) against AFR 38/38, EUR 18/18; SVA EAS 24/24 against AFR 18/18, EUR 10/12 (`eas_check_c_hprc_precision_by_group.tsv`). No lower precision in EAS; the counts are small.
* (d) Features of L1 singleton loci carried by EAS (631) vs AFR (632) genomes (`eas_check_d_singleton_features.tsv`, p uncorrected, about 20 tests per family): insertion length median 2,188 vs 2,924 bp (p = 0.044); share under 1 kb 28.7% vs 25.8% (p = 0.26); TSD 97.3% vs 97.8%; poly-A 95.7% vs 94.5%. Structure strings: "FOR+POLYA" 22.7% vs 32.8% (p = 0.0001), "TRUN+REV+DEL+FOR+POLYA" 18.2% vs 11.7% (p = 0.001); ont_only share 97.9% vs 91.6% (AFR has more panel-seeded singletons). SVA (358 vs 388): insertion length the same (2,748 vs 2,740), "MAST2+VNTR+SINE-R+POLYA" 7.8% vs 14.4% (p = 0.005), "Hexamer+Alu-like+VNTR+SINE-R+POLYA" 44.1% vs 36.1% (p = 0.03), perc_resolved below 90 12.8% vs 18.3% (p = 0.044).
* Verdict: no technical cause found. Read length, depth, flowcell and HPRC precision do not explain the difference. The EAS L1 singletons contain somewhat more rearranged (inversion or deletion) structure calls and shorter median length, which could reflect biology or caller behaviour; the data here do not separate them. Report as **observation with caveat**. The EAS value is also the 182-genome subset; do not use it to rank groups for new loci in general.

### R6. New loci by frequency class among the added genomes, validated on splits

`frequency_class_validation.tsv` (R = 200 random splits per family; per-draw file `/home/user/tp2/work/phase5/freqclass_per_draw.tsv.gz`). Train on n0 genomes; the target is the loci absent from the training set, by their carrier count among the remaining (added) genomes: k = 1, k = 2-5, k >= 6. Methods: "linear" = E_j = sum_{i>=j} (-1)^(i-j) C(i,j) t^i Phi_i (used only for t <= 0.5; i truncated at 60); "zou" = Zou LP tails U_r (a smoothed LP version that the code supports for any t; used for 454 to 908 at t = 1). Error of means = predicted mean over observed mean - 1.

| design | method | family | k=1 | k=2-5 | k>=6 | all new |
|---|---|---|---|---|---|---|
| 606 to 908 (t = 0.50) | linear | Alu | +0.4% | +0.5% | not interpretable | +0.4% |
| | | L1 | +0.2% | -0.5% | not interpretable | +0.1% |
| | | SVA | +0.2% | -1.2% | not interpretable | +0.1% |
| 606 to 908 | Zou | Alu / L1 / SVA | -1.0 / -2.2 / -4.3% | +7.7 / +13.4 / +30.3% | not interpretable | -0.1 / -0.8 / -1.9% |
| 454 to 908 (t = 1) | Zou | Alu / L1 / SVA | -2.2 / -3.9 / -5.0% | +8.1 / +14.0 / +26.7% | not interpretable | -0.5 / -1.5 / -1.4% |

The k >= 6 class is nearly empty for loci unseen in the training set (observed mean per draw: Alu 0.9 in 302 added genomes and 13.7 in 454; L1 0.2 and 2.2; SVA 0.1 and 1.3), so a relative error is not meaningful; absolute errors are in the table. The linear formula is unbiased within about 1% for k = 1 and k = 2-5 (draw SD for k = 2-5: 10% Alu, 19% L1, 25% SVA). The Zou LP tails under-predict k = 1 by 1 to 5% and over-predict k = 2-5 by 8 to 30%: the Zou class split is biased toward k = 2-5 and should be read with that error. 454 to 908 for the linear formula is not run (t = 1 is outside its range).

Main-text table: `new_loci_by_frequency_class_main.tsv`: 908-genome cohort, new loci per added genome by class, with the validation error beside each class. Rows: 454 added genomes (t = 0.5, linear formula) and 908 added (t = 1, Zou). Interval method: delete-one-genome jackknife (908 deletions, the number of added genomes held fixed), point +- 1.96 SE, for both. Alu per added genome: t = 0.5: k = 1 7.14 (6.66-7.62), k = 2-5 0.82 (0.57-1.06), k >= 6 about 0.006, all 7.96 (7.63-8.30); t = 1: k = 1 6.02 (5.13-6.91), k = 2-5 1.22 (0.75-1.69), k >= 6 0.020 (0.008-0.032), all 7.26 (6.79-7.73). L1: t = 0.5: 2.05 (1.82-2.27), 0.20 (0.09-0.30), all 2.24 (2.08-2.40); t = 1: 1.72 (1.15-2.30), 0.32 (0.00-0.65), all 2.05 (1.77-2.33). SVA: t = 0.5: 1.21 (1.06-1.36), 0.09 (0.02-0.16), all 1.30 (1.19-1.41); t = 1: 1.02 (0.70-1.33), 0.18 (0.00-0.35), all 1.19 (1.03-1.36). The k >= 6 rows are negligible and can be dropped from the main-text table. Zou intervals are unvalidated; they cover sampling variation only.

## 5.1 Validation by repeated subsamples (item B; main)

Design: draw `n_target` genomes from the 908 at random, use `n0` of them as the cohort, predict the number of loci seen in all `n_target`, compare. R = 200 draws per family and design. Each draw also gets a sub0.7 genome-bootstrap 95% interval (B = 200). Figure: `validation_coverage.png`. Table: `validation_split_summary.tsv`. (`validation_gt_unrestricted_note.tsv` shows why unrestricted GT is not used beyond t = 1: relative error about 1e41 at t = 2.)

| design | t | estimator | family | mean rel. error | 2.5-97.5% | share of intervals holding the observed count |
|---|---|---|---|---|---|---|
| 300 to 600 | 1 | GT | Alu | -0.07% | -1.9 to +1.9% | 99.5% |
| | | | L1 | +0.13% | -3.1 to +3.3% | 100% |
| | | | SVA | -0.13% | -4.8 to +3.4% | 99.5% |
| 450 to 908 | 1.02 | SGT-binomial | Alu | -0.14% | -1.7 to +1.3% | 98.0% |
| | | | L1 | -0.05% | -3.0 to +2.5% | 98.0% |
| | | | SVA | +0.23% | -3.2 to +3.5% | 98.5% |
| 300 to 900 | 2 | SGT-binomial | Alu | -0.88% | -2.8 to +1.2% | 97.0% |
| | | | L1 | -1.20% | -5.8 to +2.8% | 96.5% |
| | | | SVA | -1.53% | -7.4 to +3.5% | 97.0% |

At t = 2 the estimators disagree, so report the range, not one number (mean relative error over 200 draws):

| family | SGT-Poisson | SGT-binomial | Zou LP | Gravel lower | Gravel upper |
|---|---|---|---|---|---|
| Alu | -2.55% | -0.88% | -0.65% | -0.55% | +0.29% |
| L1 | -3.57% | -1.20% | -1.25% | -0.66% | +0.48% |
| SVA | -3.90% | -1.53% | -1.85% | -0.89% | +0.56% |

* The observed count lies between the Gravel lower and upper bounds in only 17.0% (Alu), 12.5% (L1) and 17.5% (SVA) of the draws. The Gravel bounds are not intervals for the observed count. Zou and Gravel intervals are unvalidated. Only point estimates are given for them.
* Simulated bias at t = 2 from earlier phases (quoted from `results/phase3/README.md`, n = 300, 3 scenarios, and `results/phase3b/README.md`): SGT-Poisson -1.7% to -6.0%; Gravel mid-point -1.9% to +1.5%; phase 3b `sim_extra`, SGT-binomial -0.1% to -3.1% at t = 2 and -7.7% to -16.3% at t = 9 (corrected 2026-12-10 against the phase 3 table; an earlier version of this line said -1% to -15% over t = 2 to 8).
* For t > 1 the sub0.7 interval covers the expectation of the estimator, not the truth (phase 3b). The 97% at t = 2 is therefore a statement about interval width against the spread of draws, not a guarantee about the truth.
* The target set contains the training genomes. This is by design (subsample of one cohort).

### Long horizon (item B; 100/250/500 to 908)

`validation_long_horizon.tsv` (t <= 2, locus, family x origin {all, ont_only} x scheme {plain, group-stratified} x n0 x target {250, 500, 750, 908}). R = 200. GT is reported only for t <= 1; SGT-Poisson, SGT-binomial, Zou and Gravel bounds for 1 < t <= 2. Panel_seeded alone is not reported (the origins run are `all` and `ont_only`). Examples (plain, all origins, mean rel. error, 2.5-97.5%):

| family | 250 to 500 (t=1, GT) | 500 to 908 (t=0.82, GT) | 250 to 750 (t=2, SGT-b) |
|---|---|---|---|
| Alu | -0.08% (-2.3, +2.2) | +0.04% (-1.4, +1.3) | -0.98% (-3.2, +1.2) |
| L1 | +0.05% (-3.2, +3.6) | +0.12% (-2.3, +2.4) | -1.22% (-6.0, +2.8) |
| SVA | +0.15% (-4.8, +4.7) | -0.09% (-2.7, +2.7) | -1.20% (-6.8, +4.2) |

Group-stratified draws (`scheme = strat` rows) have the same means and a smaller SD, for example Alu 250 to 500: SD 0.85% against 1.20% for plain draws.

Supplement, model-dependent (t > 2): `validation_long_horizon_supplement_model_dependent.tsv`. From n0 = 100, SGT-binomial under-predicts, with mean relative error for Alu -5.4% (t=4), -8.2% (t=6.5), -11.1% (t=8.1); L1 -8.4%, -11.5%, -15.4%; SVA -8.3%, -12.1%, -16.3%. Zou has similar means and 2 to 3 times larger SD. Do not use these horizons for headline numbers. Figure: `validation_error.png` (plain, all origins; GT for t <= 1, SGT-binomial above).

Bootstrap interval check on the first 50 plain draws (B = 100): `validation_long_bootstrap_coverage.tsv`. For t <= 2: 0.86 to 1.00 hold the observed count (Alu 250 to 750: 0.86; Alu 100 to 250: 0.92; all others 0.90 to 1.00). For t > 2 it falls with t (Alu from n0 = 100: 0.46, 0.16, 0.04 at t = 4, 6.5, 8.1). Only 50 draws, so each share has a standard error near 0.04 to 0.07.

Accumulation curve against the observed mean rarefaction: `accumulation_curve_check.tsv` (predicted mean and observed mean at 250/500/750/908 for each n0).

Allele unit sensitivity: `validation_allele_unit.tsv` (origin all, R = 100, plain). Errors match the locus unit (for example Alu 250 to 500, -0.05%, SD 1.05%; Alu 100 to 908, -11.2%).

## 5.2 Within-continental-group validation

`validation_within_group.tsv`. n0 = 50 and 100 genomes of one group, target the whole group (R = 200). For Alu all-origin, n0 = 100: AFR -0.30%, AMR -0.04%, EAS 0.00%, EUR +0.05%, SAS +0.02% (GT for t <= 1, SGT-binomial for AFR at t = 1.45). With n0 = 50 (t = 2 to 3.9) SGT-binomial under-predicts by 1.4% (EUR) to 3.3% (AFR). Zou LP is similar with larger SD.

## 5.3 Leave-one-out yield

* Overall: `loo_yield_overall.tsv`. Realised mean number of loci found only in the left-out genome equals predicted Phi1/n by construction (the identity mean u_i = Phi1/n is exact), so this checks code, not the estimator. Alu 8.944 (95% 8.659-9.259) vs 8.949 predicted; L1 2.475 vs 2.476; SVA 1.407 vs 1.408 (all-origin). Intervals resample the u_i.
* By depth bin: `loo_yield_by_depth_bin.tsv`, figure `yield_by_depth.png`. Realised yield rises with depth and levels off from about 15-19 (Alu all-origin: 2.70 at proxy 1-5; 7.10 at 6-9; 8.81 at 10-14; 9.77 at 15-19; 9.58 at 20-29; 9.38 at 30+; plateau (proxy >= 15) 9.66). The cohort-mean prediction is a flat line; low-depth genomes sit below it, which is a depth effect on the same-pipeline catalogue. Coverage = 0.28 + 1.09 x proxy.
* Two named group quantities (item D):
  * **Cohort yield of a group-g genome** (`loo_yield_by_group_cohort.tsv`): loci carried by exactly one of the 908 and by a group-g genome, divided by n_g. Alu: AFR 13.49, AMR 7.33, EAS 8.15, EUR 5.94, SAS 7.42. L1: AFR 2.52, AMR 1.90, EAS 3.42, EUR 1.63, SAS 2.66. SVA: AFR 1.45, AMR 1.28, EAS 1.86, EUR 0.97, SAS 1.37. Used for the allocation rule in phase 6. Also by group x depth bin in `loo_yield_by_group_depth.tsv` (small cells).
  * **Within-group yield** (`within_group_yield_n150.tsv`): next genome of group g given only g genomes, rarefied to n = 150. Alu all-origin: AFR 22.95, AMR 21.42, EAS 12.51, EUR 12.31, SAS 13.24. The AFR and AMR intervals (22.14-23.73 and 20.46-22.30, bootstrap) overlap in part. The text does not call AMR the most diverse group; the within-group value for AMR reflects its admixture and its depth mix, and the table does not separate them. L1: AFR 4.23, AMR 4.14, EAS 4.16, EUR 2.73, SAS 3.72. SVA: AFR 2.21, AMR 2.41, EAS 2.43, EUR 1.61, SAS 2.02. Two intervals are given (subset percentiles; sub0.7 rescaled); the subset interval is degenerate for EUR (n = 150).
* The two quantities answer different questions (new loci relative to the whole cohort vs. relative to the group alone) and must not be compared with each other.

## 5.4 The pi-weighted exercise (item C) and what it cannot show

pi(k) is indexed by the carrier count k in the discovery cohort (the 908), not by the subsample count. `pi_correction_size_vs_n.tsv` shows only the size of the correction against n (naive GT vs pi-weighted new loci, ont_only, 100 to 200, 250 to 500, 500 to 908; nested r = 0.7/0.8/0.9 and four corners of the measured pi ranges). Example, Alu 500 to 908: +6.5% to +19.0% for nested r = 0.9 to 0.7; corners +23.5% to -7.4%. L1 and SVA are smaller. **This cannot validate Y2.** No observed truth holds the loci that no discovery call caught. A plain subsample is unbiased by design (expectation exact for Bernoulli sampling) and cannot reveal ascertainment loss; an emulated discovery design needs per-sample discovery calls, which are not released.

Simulation check (`pi_weighted_simulation.tsv`; `scripts/phase5_pi.py`; two-stage catalogue, nested model, truth = expected catalogue size at N = 908; 300 reps; n0 = 454 and 500 to 908): naive GT under-predicts by 6.8% / 5.8% (pi(1) = 0.7), 4.6% / 3.9% (0.8), 2.4% / 1.9% (0.9). The pi-weighted estimator with the true r has bias within +-0.06% (SD 0.5-0.7%). With r misspecified by +-0.1 the bias is about +2% (r - 0.1) or -2% (r + 0.1). This validates the algebra, not the real pi values.

## 5.5 Final Y1 / Y2 / Y3 table (item E) [SUPERSEDED by R1 and R2 above; kept for the record. The cohort-mix Y3 and the unconstrained Y2 here are not to be used.]

`yield_Y1_Y2_Y3_final.tsv` (loci, main flag rule). `yield_Y2_Y3_by_design.tsv` has each pi design. Y1 = c1(ont) + c1(panel); Y2 = sum of (pi(l) - pi(l-1))/pi(l) c_l(ont) + c1(panel) with pi(6+) = 1; Y3 = c1(ont)/((1 - s) pi(1)) + c1(panel). Y2 does not depend on s. Pi designs: assembly rows (`results/phase4f/yield_three_numbers.tsv`) and parent rows with corrected `a` (`results/phase4g/parent_design_pi_a_corrected.tsv`). The SVA parent ratio is kept out of Y2 and kept in Y3. s (plateau >= 10): Alu 0.049, L1 0.073, SVA 0.041 (`results/phase4g`).

| family | depth base | Y1 (95%) | Y2 range | Y3 without s | Y3 with s |
|---|---|---|---|---|---|
| Alu | cohort mix (908) | 8.94 (8.65-9.24) | 8.73-10.43 | 10.04-13.50 | 10.53-14.17 |
| Alu | plateau (proxy >= 15, 502) | 9.66 (9.27-10.04) | 9.41-11.19 | 10.84-14.56 | 11.37-15.28 |
| L1 | cohort mix | 2.48 (2.36-2.59) | 2.48-2.89 | 2.74-4.12 | 2.95-4.44 |
| L1 | plateau | 2.54 (2.40-2.70) | 2.55-2.97 | 2.82-4.23 | 3.03-4.55 |
| SVA | cohort mix | 1.41 (1.33-1.49) | 1.37-1.52 | 1.45-1.85 | 1.51-1.93 |
| SVA | plateau | 1.50 (1.39-1.62) | 1.46-1.62 | 1.54-1.97 | 1.61-2.05 |

Y1 is the measured result. The Y2 and Y3 ranges are ranges over the pi designs, not confidence intervals and not the true yield. Check against phase 4d (`yield_mix_vs_plateau_check.tsv`): cohort-mix / plateau singleton ratio Alu 0.928, L1 0.979, SVA 0.943 vs phase 4d 1 - shortfall (GLM) 0.922 (0.899-0.945), 0.973 (0.938-1.013), 0.946 (0.899-0.993). Consistent.

## Flag rule (item G)

Yield is robust to the flag rule; catalogue size is not (`flag_robustness.tsv`, from phase 3b T3). Alu: observed loci 22,670 / 22,344 / 18,654 for none / main / sens005, but yield 9.01 / 8.94 / 8.92. L1: 4,717 / 4,663 / 4,090 against 2.49 / 2.47 / 2.47. SVA: 2,644 / 2,573 / 2,203 against 1.42 / 1.41 / 1.40.

## Bootstrap diagnostics (item F)

`bootstrap_diagnostics.tsv` (Alu / L1 / SVA):

| quantity | Alu | L1 | SVA |
|---|---|---|---|
| delete-one jackknife SE of Y1 | 0.136 | 0.066 | 0.047 |
| sub0.7 SE (B = 400) | 0.109 | 0.055 | 0.039 |
| SE, spectrum bootstrap, fixed-total multinomial | 0.082 | 0.037 | 0.028 |
| SE, spectrum bootstrap, independent Poisson cells | 0.098 | 0.052 | 0.040 |
| SE, resampling u_i | 0.155 | 0.058 | 0.041 |
| variance-to-mean ratio of per-genome singleton counts, all 908 | 2.44 | 1.21 | 1.06 |
| same, within 28 group x depth-bin strata | 1.37 | 1.06 | 1.01 |

The sub0.7 SE is 0.80 (Alu), 0.83 (L1), 0.83 (SVA) of the jackknife SE; the sub0.7 interval is somewhat narrow for Y1. The multinomial spectrum bootstrap is narrower than the Poisson one, as expected. Over-dispersion in Alu mostly disappears inside group x depth strata, so most of it is group and depth heterogeneity. All intervals treat the 908 as a random draw from a population with this group and depth mix.

## Limits

* Validation shows that the estimators predict the count of loci in a larger subset of the same cohort. It cannot show anything about loci that the pipeline misses.
* t > 1 results are model-dependent; t > 2 is supplement only.
* Zou and Gravel intervals are unvalidated; Gravel bounds do not hold the observed count in most t = 2 draws.
* Draws share the same 908 genomes, so draws are not independent samples of the population.
* No GT/SGT estimate for panel_seeded alone beyond t = 0.5 is given.

## Files

`validation_split_summary.tsv`, `validation_coverage.png`, `validation_long_horizon.tsv`, `validation_long_horizon_supplement_model_dependent.tsv`, `validation_long_bootstrap_coverage.tsv`, `accumulation_curve_check.tsv`, `validation_allele_unit.tsv`, `validation_within_group.tsv`, `validation_gt_unrestricted_note.tsv`, `validation_error.png`, `loo_yield_*.tsv`, `loo_per_genome.tsv.gz`, `within_group_yield_n150.tsv`, `yield_by_depth.png`, `pi_correction_size_vs_n.tsv`, `pi_weighted_simulation.tsv`, `yield_Y1_Y2_Y3_final.tsv`, `yield_Y2_Y3_by_design.tsv`, `yield_mix_vs_plateau_check.tsv`, `bootstrap_diagnostics.tsv`, `flag_robustness.tsv`, `yield_Y2_delly_design.tsv` (R7), `matching_error_leverage.tsv` (R7).
