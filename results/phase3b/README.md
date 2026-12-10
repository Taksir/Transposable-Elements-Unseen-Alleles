# Phase 3b: unseen-locus estimators on the real data, with genome-level bootstrap intervals

**What every number here is.** A prediction of the growth of the *genotype spectrum of this pipeline*: the number of
insertion loci (or alleles) that the final-VCF calls (carrier = dosage >= 1) would show in extra genomes drawn like these 908.
It is **not** a prediction of the growth of the latent allele count. Detection error, depth-dependent recall and the
panel ascertainment of `panel_seeded` sites are inside the spectrum and are not corrected. Intervals are 95% genome-bootstrap
intervals of the estimator (sampling variation of the 908 genomes), **not** of its bias.

Code: `unseen/bootstrap.py` (`genome_spectrum`, `genome_bootstrap`; the spectrum-level bootstrap is unchanged), `unseen/simulate.py`
(`draw_genotypes`, `genome_effects`, `true_U_p`), `scripts/phase3b_bootstrap_sim.py` (coverage simulation), `scripts/phase3b_lib.py`,
`scripts/phase3b_run.py` (one cell per call, restartable), `scripts/phase3b_assemble.py` (tables, figure),
`scripts/phase3b_compare_spectrum.py`, `scripts/phase3b_genome_cv.py`, `scripts/phase3b_readme_tables.py`. Tests: `tests/test_unseen.py`.
Run all with `python3 -I`. Nothing is committed.

## 1. Genome bootstrap: method and its simulated coverage

**Problem.** Resampling genomes (columns) with replacement and recounting `k` turns the private loci of a genome drawn twice into
doubletons and removes those of a genome drawn zero times. The replicate Phi_1 is far below the observed Phi_1, so the replicate
distribution of every Good-Toulmin statistic is shifted, and a percentile interval is not centred on the estimate.

**Choice: subsampling without replacement with rescaling** (`method="subsample"`, `frac = 0.7`). Draw n' = round(0.7 n) genomes
without replacement, recompute the spectrum, apply the same estimator at n' (same t = m/n'), and rescale the deviations of the
replicates about their mean to the full sample: `stat_boot = stat(n) * (1 + kappa * (r / mean(r) - 1))`, `kappa = sqrt(n'/(n - n'))`
(finite-population-correction ratio, valid for smooth statistics). No genome is duplicated, singletons stay singletons. Percentile
interval of `stat_boot`. B = 200 for every cell. The estimator is evaluated at n' (so Zou and Gravel LPs run at 0.7 n; this is also what makes them affordable).

**Check by simulation** (`scripts/phase3b_bootstrap_sim.py`; tables `sim/coverage_*.tsv`, `sim_extra/coverage_*.tsv`, all rows in `T4_simulated_coverage_all.tsv`).
Genotype matrices from the phase 3 `real_like` density (n = 908 and n = 200) and `neutral` (n = 200) with per-genome effects d_i (Beta, mean 0.85;
sd 0.13, and 0.20 in the `het20` scenarios; sd 0 in `nohet`). The truth is the expectation over genomes (Bernoulli product with carrier probability mean(d) p(x)),
so the coverage is of the truth, and includes estimator bias. R = 400 simulated data sets and B = 200 bootstrap replicates per method
(binomial standard error of a coverage about 0.015). Statistics: plain GT (cut at i <= n/2) at t = 0.1, 0.5, 1; next-genome yield as Phi_1/n and as GT at m = 1.
Coverage of the truth by nominal 95% intervals; last column = mean bootstrap SE divided by the empirical SD of the estimate, for yield / GT t=1.

| scenario | method | GT t=0.1 | GT t=0.5 | GT t=1 | yield Phi1/n | yield GT m=1 | SE ratio yield / GT t=1 |
|---|---|---|---|---|---|---|---|
| real_like_n908 | spectrum | 0.90 | 0.91 | 0.94 | 0.89 | 0.90 | 0.85 / 0.99 |
| real_like_n908 | wr | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.30 / 1.34 |
| real_like_n908 | sub0.5 | 0.86 | 0.90 | 0.94 | 0.86 | 0.87 | 0.77 / 0.99 |
| real_like_n908 | sub0.7 | 0.93 | 0.95 | 0.99 | 0.92 | 0.92 | 0.97 / 1.45 |
| real_like_n908_het20 | spectrum | 0.89 | 0.91 | 0.95 | 0.90 | 0.90 | 0.86 / 0.96 |
| real_like_n908_het20 | wr | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.35 / 1.31 |
| real_like_n908_het20 | sub0.5 | 0.86 | 0.91 | 0.93 | 0.87 | 0.87 | 0.79 / 0.96 |
| real_like_n908_het20 | sub0.7 | 0.94 | 0.97 | 0.99 | 0.93 | 0.93 | 0.99 / 1.41 |
| real_like_n200 | spectrum | 0.89 | 0.91 | 0.96 | 0.86 | 0.87 | 0.84 / 1.07 |
| real_like_n200 | wr | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 2.22 / 2.27 |
| real_like_n200 | sub0.5 | 0.86 | 0.88 | 0.94 | 0.84 | 0.85 | 0.79 / 1.07 |
| real_like_n200 | sub0.7 | 0.92 | 0.96 | 0.99 | 0.91 | 0.91 | 0.98 / 1.53 |
| real_like_n200_het20 | spectrum | 0.87 | 0.88 | 0.93 | 0.86 | 0.86 | 0.79 / 0.96 |
| real_like_n200_het20 | wr | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 2.14 / 2.07 |
| real_like_n200_het20 | sub0.5 | 0.87 | 0.88 | 0.93 | 0.87 | 0.87 | 0.77 / 0.97 |
| real_like_n200_het20 | sub0.7 | 0.93 | 0.96 | 0.99 | 0.92 | 0.92 | 0.94 / 1.40 |
| neutral_n200 | spectrum | 0.91 | 0.91 | 0.92 | 0.90 | 0.91 | 0.91 / 0.95 |
| neutral_n200 | wr | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.21 / 1.14 |
| neutral_n200 | sub0.5 | 0.85 | 0.86 | 0.89 | 0.83 | 0.84 | 0.73 / 0.87 |
| neutral_n200 | sub0.7 | 0.94 | 0.98 | 0.98 | 0.93 | 0.92 | 0.96 / 1.34 |
| real_like_n200_nohet | spectrum | 0.88 | 0.90 | 0.93 | 0.86 | 0.88 | 0.81 / 0.98 |
| real_like_n200_nohet | wr | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 2.12 / 2.07 |
| real_like_n200_nohet | sub0.5 | 0.82 | 0.87 | 0.93 | 0.82 | 0.81 | 0.76 / 0.98 |
| real_like_n200_nohet | sub0.7 | 0.93 | 0.95 | 0.99 | 0.91 | 0.92 | 0.94 / 1.42 |

(`spectrum` = the existing multinomial spectrum bootstrap; `wr` = columns with replacement; `subN` = subsample with frac N.)

* `wr` has coverage 0.00 in every scenario and statistic: it is unusable, as expected.
* `sub0.7` covers the next-genome yield at 0.91-0.93 (target 0.95), GT at t = 0.1 at 0.92-0.94, t = 0.5 at 0.95-0.98, and is conservative at t = 1 (0.98-0.99; its SE is 1.3-1.5 times too large). The spectrum bootstrap covers the yield at 0.86-0.91, so it is somewhat too narrow; `sub0.5` is narrower still (0.81-0.87) and `sub0.3` much too narrow (0.68-0.75, table T4). `sub0.8` (sim_extra) covers the yield at 0.94-0.96 but its t = 1 SE is 1.8-1.9 times too large; `sub0.6` covers the yield at 0.87-0.90. `frac = 0.7` was chosen as the compromise; the yield is slightly under-covered, GT at t = 1 over-covered.
* The genome effects in the simulation hardly change coverage (compare `real_like_n200`, `_nohet`, `_het20`). The simulated per-genome carried-locus CV is 0.110 (sd 0.13) at n = 908; the real data have 0.147-0.161 (`genome_cv_calibration.tsv`), which includes ancestry that the simulation does not have. No structure by ancestry was simulated.
* On the real data (`genome_vs_spectrum_bootstrap_locus_main.tsv`, 54 cells, loci, main rule) the genome-bootstrap SE of the yield is a median 1.42 times the spectrum-bootstrap SE (range 0.97-2.71; for the 18 all-origin cells 1.23-1.85). In the simulation the same ratio (`sub0.7` SE over spectrum SE, yield) is 1.06-1.18 over the six scenarios (from the `se_ratio` columns). So the real data carry more genome-to-genome variation than the simulation does (ancestry, depth), or the rescaling is too generous; the simulation cannot tell which.
* Coverage of SGT at t = 2, 4, 8 with `sub0.7` (`sim_extra`) is dominated by the estimator's bias, not by the interval: intervals cover the *expectation of the estimator* at 0.92-1.00 (except SGT binomial at t = 8 in the n = 908 scenario, 0.84, where the discrete smoothing parameter k changes with n') but the truth only where the bias is small:

| scenario | statistic | rel. bias of estimator | coverage of truth | coverage of E[estimate] | SE ratio |
|---|---|---|---|---|---|
| neutral_n200 | SGT_poisson_t2 | -0.052 | 0.94 | 0.98 | 1.27 |
| neutral_n200 | SGT_poisson_t4 | -0.148 | 0.82 | 0.98 | 1.26 |
| neutral_n200 | SGT_poisson_t8 | -0.248 | 0.63 | 0.97 | 1.26 |
| neutral_n200 | SGT_binomial_t2 | -0.017 | 0.90 | 0.92 | 0.94 |
| neutral_n200 | SGT_binomial_t4 | -0.056 | 0.96 | 0.98 | 1.39 |
| neutral_n200 | SGT_binomial_t8 | -0.120 | 0.93 | 0.96 | 1.40 |
| real_like_n200 | SGT_poisson_t2 | -0.069 | 0.74 | 0.99 | 1.29 |
| real_like_n200 | SGT_poisson_t4 | -0.196 | 0.01 | 0.99 | 1.31 |
| real_like_n200 | SGT_poisson_t8 | -0.331 | 0.00 | 1.00 | 1.33 |
| real_like_n200 | SGT_binomial_t2 | -0.019 | 0.90 | 0.93 | 0.99 |
| real_like_n200 | SGT_binomial_t4 | -0.065 | 0.90 | 1.00 | 1.42 |
| real_like_n200 | SGT_binomial_t8 | -0.153 | 0.71 | 1.00 | 1.46 |
| real_like_n908 | SGT_poisson_t2 | -0.036 | 0.92 | 0.98 | 1.31 |
| real_like_n908 | SGT_poisson_t4 | -0.133 | 0.53 | 0.98 | 1.31 |
| real_like_n908 | SGT_poisson_t8 | -0.251 | 0.09 | 0.98 | 1.31 |
| real_like_n908 | SGT_binomial_t2 | -0.012 | 0.98 | 0.99 | 1.32 |
| real_like_n908 | SGT_binomial_t4 | -0.049 | 0.93 | 0.99 | 1.37 |
| real_like_n908 | SGT_binomial_t8 | -0.066 | 0.79 | 0.84 | 0.75 |

Zou and Gravel LP coverage was **not** simulated (too slow); their intervals are unvalidated.

## 2. Real-data design

* Data: `/home/user/tp2/work/mei_dosage_sites_x_samples.npz` (31,302 sites x 908), autosomal Alu, L1, SVA; carrier = dosage >= 1; missing = non-carrier.
* Unit **locus** (main): the 50 bp merge of phase 1b (`mei_locus_map_50bp.tsv.gz`); a locus is carried if any member site is carried. Unit **allele** (sensitivity): the sites themselves.
* Origin of a locus: `panel_seeded` if any member site is `panel_seeded`, else `ont_only` (`T6b_locus_origin_composition.tsv`: 223 loci have members of both origins). Origin of an allele: its own label (phase 1b).
* Groups: ALL (n = 908) and AFR 245, AMR 156, EAS 182, EUR 150, SAS 175. A locus not carried by any genome of the group is not in that group's spectrum.
* Flag rules (`T6_flag_rules_sites_removed.tsv`, flags from `results/phase4e/site_quality_flags.tsv.gz`; sites removed first, then loci formed from the remaining members, origin fixed before removal):
  `none` = nothing removed; `main` = `ont_only`: phase 4e `flag_any` (HWE or f_missing > 0.005), `panel_seeded`: HWE flag only;
  `sens005` = `panel_seeded`: HWE or f_missing > 0.005 (phase 4e threshold); `sens05` = `panel_seeded`: HWE or f_missing > 0.05 as requested.
  **The requested `sens05` removes exactly the same sites as `main`**: the largest f_missing of any site is 0.0496 (`T6`, column `max_f_missing`). It was therefore not run separately; I added `sens005`, which looks like the intended rule. If 0.05 was meant literally, `main` is it.
* Estimators per cell (all in `estimates_long.tsv.gz`): observed loci, Phi_1..Phi_5, next-genome yield (Phi_1/n, and GT at m = 1), then at t = 0.1, 0.5, 1, 2, 4, 8 (m = round(t n)) plain GT (t <= 1 only, series cut at i <= n/2), SGT Poisson and binomial, Zou LP, Gravel LP lower/upper/mid. Estimators are reported at every t, so they can be compared; the requested set is the GT column for t <= 1 and SGT, Zou, Gravel for t >= 2. For t <= 1 SGT equals GT by construction.
* Runs: `locus` x {none, main, sens005} and `allele` x {none, main}: 5 x 54 cells. The `locus/main` run has all five estimator families; the other four runs have GT, SGT and Zou only (Gravel LP omitted for time), so Gravel columns of those runs are empty.
* Intervals for observed loci and Phi_1..Phi_5 use the same rescaled subsample scheme (for orientation; they are not predictions).

## 3. Results, loci, main flag rule, all origins

**Next-genome yield and new loci at t = 1, by family and group** (95% genome-bootstrap interval in brackets).
Group sizes differ, and the yield falls with n, so groups of different n are not directly comparable (ALL has n = 908).
`yield_GT_m1` is GT at m = 1; the Phi_1/n form is in `T1_yield_and_t1_by_family_group.tsv` and differs from it by at most 0.04.
Prediction of genotype-spectrum growth of this pipeline, not of the latent allele count. Figure: `yield_by_family_group.png`.

| family | group | n_genomes | observed_loci | yield_GT_m1 | new_loci_t1_GT |
|---|---|---|---|---|---|
| Alu | ALL | 908 | 22344 (22092-22591) | 8.94 (8.73-9.18) | 6548 (6022-6960) |
| Alu | AFR | 245 | 14695 (14508-14848) | 16.29 (15.56-16.93) | 3014 (2703-3327) |
| Alu | AMR | 156 | 9164 (8720-9516) | 20.83 (19.85-21.83) | 2605 (2320-2886) |
| Alu | EAS | 182 | 6177 (6105-6254) | 11.46 (11.01-11.95) | 1749 (1537-1931) |
| Alu | EUR | 150 | 6288 (6174-6386) | 12.29 (11.48-13.10) | 1593 (1351-1843) |
| Alu | SAS | 175 | 7000 (6924-7076) | 12.14 (11.59-12.57) | 1803 (1583-2032) |
| L1 | ALL | 908 | 4663 (4569-4750) | 2.47 (2.38-2.58) | 1826 (1644-2005) |
| L1 | AFR | 245 | 2300 (2248-2347) | 3.08 (2.82-3.29) | 571 (455-685) |
| L1 | AMR | 156 | 1562 (1468-1634) | 4.04 (3.62-4.42) | 487 (386-601) |
| L1 | EAS | 182 | 1456 (1408-1499) | 3.88 (3.61-4.16) | 598 (516-696) |
| L1 | EUR | 150 | 1155 (1120-1190) | 2.72 (2.46-3.00) | 342 (248-430) |
| L1 | SAS | 175 | 1444 (1408-1487) | 3.46 (3.21-3.75) | 575 (461-674) |
| SVA | ALL | 908 | 2573 (2516-2629) | 1.41 (1.34-1.48) | 1179 (1046-1326) |
| SVA | AFR | 245 | 1265 (1231-1298) | 1.70 (1.53-1.86) | 341 (242-438) |
| SVA | AMR | 156 | 914 (873-952) | 2.36 (2.12-2.56) | 297 (215-372) |
| SVA | EAS | 182 | 841 (805-880) | 2.26 (2.06-2.50) | 363 (293-443) |
| SVA | EUR | 150 | 680 (657-704) | 1.60 (1.41-1.80) | 209 (134-288) |
| SVA | SAS | 175 | 819 (787-841) | 1.87 (1.66-2.08) | 297 (213-382) |

New loci at t = 0.1, 0.5, 1 (plain GT), group ALL (n = 908), by origin (`T2_new_loci_ALL_group.tsv`):

| family | origin | GT_t0.1 | GT_t0.5 | GT_t1 |
|---|---|---|---|---|
| Alu | all | 793 (774-815) | 3616 (3513-3733) | 6548 (6022-6960) |
| Alu | ont_only | 752 (733-772) | 3449 (3360-3559) | 6291 (6024-6576) |
| Alu | panel_seeded | 41 (37-46) | 167 (139-196) | 257 (52-463) |
| L1 | all | 220 (211-230) | 1016 (964-1074) | 1826 (1644-2005) |
| L1 | ont_only | 211 (202-220) | 980 (923-1033) | 1830 (1668-1974) |
| L1 | panel_seeded | 9 (7-11) | 36 (25-45) | -4 (-10-1) |
| SVA | all | 126 (119-133) | 589 (554-626) | 1179 (1046-1326) |
| SVA | ont_only | 122 (116-129) | 576 (545-613) | 1111 (1015-1207) |
| SVA | panel_seeded | 4 (3-5) | 13 (6-19) | 68 (-99-251) |

Plain GT at t = 1 is unreliable for `panel_seeded` loci: it is negative for L1 and the intervals are wide for the others. The `panel_seeded` spectrum has few singletons (ascertainment by the panel), which is outside the assumptions of the estimators.

**Accuracy limits that go with every t >= 2 number below** (from `results/phase3/README.md`, simulation at n = 300, relative bias of the replicate mean, 3 scenarios): SGT-Poisson -1.7% to -6.0% at t = 2, -10.3% to -22.2% at t = 5, -16.1% to -33.1% at t = 9 (coverage near 0 at t = 5, 9 on `real_like`);
SGT-binomial -0.1% to -3.1% at t = 2, -3.5% to -9.0% at t = 5, -7.7% to -16.3% at t = 9; Zou LP -1.7% to -4.5% at t = 2, -9.9% to -13.5% at t = 5, -20.2% to -21.2% at t = 9;
Gravel LP mid-point -1.9% to +1.5% at t = 2, +5.2% to +22.0% at t = 9, with bounds at t = 9 that are 34-68% above and 24-30% below the truth. t = 4 and 8 were not simulated in phase 3 (5 and 9 are the nearest). The phase 3b simulation above (`sim_extra`, n = 200 and 908) gives SGT-Poisson -4% to -33% and SGT-binomial -1% to -15% (relative bias of the estimator) over t = 2..8.
The estimators are accurate only up to about t = 2; at t = 8 the point estimates differ by a median factor of 2 (below). The intervals below are sampling intervals and **do not contain these biases**.
`gravel_lower`/`gravel_upper` are the LP bounds (each with its own interval), not an interval for the estimate.

New loci at t = 2 (m = 2n), group ALL, origin all:

| family | sgt_poisson_t2 | sgt_binomial_t2 | zou_lp_t2 | gravel_lower_t2 | gravel_upper_t2 |
|---|---|---|---|---|---|
| Alu | 10593 (9991-11353) | 11284 (10656-11953) | 11277 (10449-12288) | 11229 (10294-12356) | 11625 (10556-12745) |
| L1 | 3159 (2818-3529) | 3224 (2931-3559) | 3277 (2888-3693) | 3309 (2859-3745) | 3390 (2920-3911) |
| SVA | 1894 (1686-2116) | 1943 (1766-2142) | 1975 (1734-2215) | 2043 (1782-2339) | 2061 (1783-2341) |

t = 4:

| family | sgt_poisson_t4 | sgt_binomial_t4 | zou_lp_t4 | gravel_lower_t4 | gravel_upper_t4 |
|---|---|---|---|---|---|
| Alu | 14689 (13482-16108) | 17456 (16093-18943) | 17231 (14292-21067) | 16516 (12859-21457) | 20096 (14849-24296) |
| L1 | 4541 (3935-5224) | 5041 (4361-5791) | 5266 (4039-6778) | 5351 (3799-7409) | 6149 (4205-8043) |
| SVA | 2755 (2318-3201) | 3111 (2618-3588) | 3291 (2535-4185) | 3686 (2618-4982) | 3865 (2679-4878) |

t = 8:

| family | sgt_poisson_t8 | sgt_binomial_t8 | zou_lp_t8 | gravel_lower_t8 | gravel_upper_t8 |
|---|---|---|---|---|---|
| Alu | 17923 (15964-20102) | 24232 (21775-26811) | 22186 (14881-34731) | 18586 (10695-35176) | 36254 (13386-49178) |
| L1 | 5775 (4760-6890) | 7738 (6312-9222) | 7329 (4326-12168) | 6814 (3453-15003) | 11583 (4067-17238) |
| SVA | 3531 (2864-4214) | 4960 (4070-5945) | 4823 (2884-7625) | 6275 (3071-12866) | 7448 (2663-10318) |

Full tables with all groups and origins: `table_locus_main.tsv` (human-readable `estimate (low-high)`), `estimates_long.tsv.gz` (long, with a label column and the t >= 2 accuracy note on every row).

### Where the estimators disagree (`estimator_disagreement_locus_main.tsv`)
* t <= 1: GT, Zou and Gravel agree within a few percent (median max/min of point estimates over the 18 family x group cells, origin all: 1.03 at t = 1). The exception is SVA (ALL, t = 1: GT 1179, Zou 1102, Gravel 1110-1111; GT is 6-7% higher) and L1 SAS, EUR (GT 575 vs Zou 518; 342 vs 330).
* t = 2: median ratio 1.12; t = 4: 1.43; t = 8: 2.14 (max/min over SGT-Poisson, SGT-binomial, Zou and the two Gravel bounds, so it includes the LP bound width).
* SGT-Poisson is the lowest of SGT-Poisson, SGT-binomial, Zou and Gravel lower in 17 of the 18 all-origin cells at t = 4 and 14 of 18 at t = 8 (consistent with its simulated downward bias); it lies outside the Gravel bounds in 18 of 18 cells at t = 4 and 15 of 18 at t = 8. SGT-binomial and Zou agree within a factor 0.89-1.07 (Zou / SGT-binomial) at t = 4 and 0.78-1.17 at t = 8; they lie inside the Gravel bounds in 7 and 8 of 18 cells at t = 4, 10 and 12 of 18 at t = 8. Gravel upper is far above at t = 8 (Alu ALL: SGT-Poisson 17,923, SGT-binomial 24,232, Zou 22,186, Gravel 18,586-36,254).
* The origin split: `ont_only` carries almost all the yield (Alu ALL: 8.46 of 8.94 new loci per genome, `T3`); `panel_seeded` yields 0.48 (Alu), 0.11 (L1), 0.05 (SVA).

## 4. Flag rule and unit sensitivity (group ALL, `T3_flag_and_unit_sensitivity_ALL_group.tsv`)
`observed` = loci or alleles with a carrier, `new_t1_GT` = new units at t = 1. `ont_only` rows are the same under `main` and `sens005` by construction.

| family | origin | unit | flag_rule | observed | Phi1 | yield_GT_m1 | new_t1_GT |
|---|---|---|---|---|---|---|---|
| Alu | all | locus | none | 22670 (22417-22916) | 8179 (7984-8391) | 9.01 (8.79-9.24) | 6599 (6073-7027) |
| Alu | all | locus | main | 22344 (22092-22591) | 8121 (7929-8336) | 8.94 (8.73-9.18) | 6548 (6022-6960) |
| Alu | all | locus | sens005 | 18654 (18398-18910) | 8101 (7912-8318) | 8.92 (8.71-9.16) | 6456 (6087-6809) |
| Alu | all | allele | none | 22805 (22551-23053) | 8244 (8042-8462) | 9.08 (8.85-9.32) | 6675 (6167-7104) |
| Alu | all | allele | main | 22414 (22162-22662) | 8158 (7960-8378) | 8.98 (8.76-9.22) | 6580 (6120-7001) |
| Alu | panel_seeded | locus | none | 8901 (8825-8981) | 433 (394-475) | 0.48 (0.43-0.52) | 268 (54-482) |
| Alu | panel_seeded | locus | main | 8787 (8711-8867) | 434 (394-478) | 0.48 (0.43-0.53) | 257 (52-463) |
| Alu | panel_seeded | locus | sens005 | 5097 (5024-5172) | 414 (369-458) | 0.46 (0.41-0.50) | 165 (45-276) |
| Alu | panel_seeded | allele | none | 8931 (8855-9011) | 433 (394-476) | 0.48 (0.43-0.52) | 286 (45-509) |
| Alu | panel_seeded | allele | main | 8805 (8729-8885) | 433 (392-478) | 0.48 (0.43-0.53) | 255 (48-439) |
| L1 | all | locus | none | 4717 (4619-4800) | 2262 (2171-2356) | 2.49 (2.39-2.59) | 1842 (1651-2020) |
| L1 | all | locus | main | 4663 (4569-4750) | 2247 (2159-2343) | 2.47 (2.38-2.58) | 1826 (1644-2005) |
| L1 | all | locus | sens005 | 4090 (3994-4180) | 2239 (2149-2335) | 2.47 (2.37-2.57) | 1853 (1676-2000) |
| L1 | all | allele | none | 4749 (4654-4833) | 2279 (2184-2372) | 2.51 (2.41-2.61) | 1863 (1677-2040) |
| L1 | all | allele | main | 4678 (4585-4768) | 2256 (2166-2350) | 2.48 (2.38-2.59) | 1847 (1672-2034) |
| L1 | panel_seeded | locus | none | 1349 (1332-1366) | 97 (78-114) | 0.11 (0.09-0.13) | -4 (-10-1) |
| L1 | panel_seeded | locus | main | 1331 (1314-1349) | 98 (79-116) | 0.11 (0.09-0.13) | -4 (-10-1) |
| L1 | panel_seeded | locus | sens005 | 758 (742-774) | 90 (74-105) | 0.10 (0.08-0.12) | 23 (-7-49) |
| L1 | panel_seeded | allele | none | 1359 (1342-1376) | 100 (81-117) | 0.11 (0.09-0.13) | 3 (-1-7) |
| L1 | panel_seeded | allele | main | 1334 (1316-1351) | 100 (80-117) | 0.11 (0.09-0.13) | 7 (-1-17) |
| SVA | all | locus | none | 2644 (2584-2706) | 1288 (1215-1360) | 1.42 (1.34-1.50) | 1195 (1043-1327) |
| SVA | all | locus | main | 2573 (2516-2629) | 1278 (1213-1348) | 1.41 (1.34-1.48) | 1179 (1046-1326) |
| SVA | all | locus | sens005 | 2203 (2144-2264) | 1275 (1209-1346) | 1.40 (1.33-1.48) | 1181 (1062-1311) |
| SVA | all | allele | none | 3170 (3110-3224) | 1360 (1290-1426) | 1.50 (1.42-1.57) | 1219 (1055-1376) |
| SVA | all | allele | main | 2851 (2793-2912) | 1325 (1250-1393) | 1.46 (1.38-1.53) | 1205 (1032-1350) |
| SVA | panel_seeded | locus | none | 836 (824-847) | 42 (31-53) | 0.05 (0.03-0.06) | 67 (-109-236) |
| SVA | panel_seeded | locus | main | 796 (783-808) | 42 (30-52) | 0.05 (0.03-0.06) | 68 (-99-251) |
| SVA | panel_seeded | locus | sens005 | 426 (414-436) | 39 (29-49) | 0.04 (0.03-0.05) | 70 (-95-200) |
| SVA | panel_seeded | allele | none | 1138 (1123-1151) | 57 (42-70) | 0.06 (0.05-0.08) | 71 (-97-230) |
| SVA | panel_seeded | allele | main | 985 (970-998) | 57 (42-70) | 0.06 (0.05-0.08) | 77 (-106-250) |

* Removing flagged sites changes the next-genome yield very little: Alu ALL 9.01 (none), 8.94 (main), 8.92 (sens005); L1 2.49, 2.47, 2.47; SVA 1.42, 1.41, 1.40. The intervals overlap throughout. The flags remove loci that are mostly common (observed loci drop, singletons barely do).
* The `sens005` rule removes many `panel_seeded` loci (Alu ALL observed 22,344 to 18,654) with little effect on the `all`-origin yield.
* Allele versus locus: the allele unit gives the same yield for Alu (9.08 vs 9.01, none) and slightly more for SVA (1.50 vs 1.42, none; 1.46 vs 1.41 main), because SVA has many multi-allele loci (observed alleles 3170 vs loci 2644, none).

## 5. Problems and doubts
* **Gravel LP fails on some small `ont_only` cells** (`T5_undefined_or_unstable_cells.tsv`): the LP returns no optimum (infeasible or numerical failure; not distinguished) for the point estimate in 5 cells (L1 AMR; SVA AFR, AMR, EAS, SAS, all `ont_only`), and in 5 more cells too many bootstrap replicates fail (valid replicates of 200: Alu AMR 3, L1 AFR 125, L1 EUR 51, L1 SAS 0, SVA EUR 0; all `ont_only`). Those Gravel numbers are empty or have no interval; replicates that fail are dropped per statistic, which can bias that interval. Counts of valid replicates are in `estimates_long.tsv.gz` (`n_valid_replicates`, empty for cells with no failures = B).
* **Zou LP bug fixed** in `unseen/zou_lp.py`: for n < 160 the geometric grid ran above carrier probability 1 and gave NaN, so the fit raised an error for every group with n' < 160 (all groups but AFR in the bootstrap, and AMR/EUR at the point). Grid points above 1 are now dropped; for n >= 160 nothing changes (test `test_zou_grid_small_n`). The affected cells were rerun.
* Plain GT / SGT can be negative (e.g. L1 `panel_seeded` ALL at t = 1; SGT for SVA `panel_seeded` at t = 2-8). These are shown as computed; they are not meaningful predictions.
* The coverage simulation has no ancestry structure, no linkage, and a simplified genome-effect model (carrier genomes drawn by weighted sampling, Poisson-binomial approximated by a binomial). Its coverage numbers are for GT and yield at n = 200 and 908-like spectra only. Intervals for t >= 2, for Zou and Gravel, and for groups with n = 150-245 are not validated; the real-data genome/spectrum SE ratio (1.4) is larger than the simulation's (1.06-1.18), which I cannot explain.
* The rescaling makes the interval conservative at t = 1 (SE 1.3-1.5 times too large in simulation) and slightly too narrow for the yield (coverage 0.91-0.93).
* The phase 3 smoke table reports Alu ALL GT at t = 1 as 6594; the current code gives 6599 (`gt_plain__t1`, `none` rule, `estimates_long.tsv.gz` has 6599 for the unflagged run); the cause (an earlier code state is possible) was not investigated.
* `tests/xfail_table.py` lists 8 expected failures; `results/phase3/README.md` says 11. The test output says 8 expected, 0 unexpected passes; the phase 3 README count appears to be out of date.
* Panel_seeded estimates are not meaningful as growth predictions (the panel pre-selects loci); they are shown to quantify how little they contribute.

## 6. Tests
`python3 -I tests/test_unseen.py`, run once at the end: 13 passed, 0 failed (9 older tests, including truth recovery with 8 expected failures and no unexpected passes, and 4 new tests: `test_genome_wr_bias_and_subsample_no_duplication`, `test_genome_bootstrap_interval_and_nan_columns`, `test_draw_genotypes_matches_expected_spectrum`, `test_zou_grid_small_n`).

## 7. Files
`estimates_long.tsv.gz` (all cells, 15,120 rows), `table_{locus,allele}_{none,main,sens005}.tsv` (readable), `T1`-`T6b` tables, `estimator_disagreement_locus_main.tsv`,
`genome_vs_spectrum_bootstrap_locus_main.tsv`, `genome_cv_calibration.tsv`, `flag_and_unit_sensitivity.tsv`, `yield_and_t1_by_family_group_main_loci.tsv`, `sim/`, `sim_extra/`, `yield_by_family_group.png`.
Per-cell scratch files: `/home/user/tp2/work/phase3b/cells/`; logs `/home/user/tp2/logs/phase3b_*.log`.
