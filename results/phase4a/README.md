# Phase 4a: stage-1 discovery vs genotyping at the 31,302 MEI sites

**How to read the joined-caller `r` (read this first).** The `r` for the joined caller set (`joined`, `joined_nodelly`, `joined_weak`) measures the agreement of two genotypers working on the same reads. It is not a per-sample discovery rate and must not be used as one. The DELLY columns are re-genotypes of sites that were merged across samples (every sample has a call at every merged site), the SVarp file keeps only sites seen in two or more samples, and the Sniffles file is a population merge that rescues weak per-sample calls (GT carriers with DV 1-2 exist). A low or high `r` therefore says how well the genotyped carriers coincide with the merged call sets, not how often a sample's own reads would have been discovered on their own. Phase 4b (`results/phase4b/`) tests directly whether rare sites are real.

Scripts (run in this order, all in `scripts/`): `phase4a_extract.py` (caller VCFs near sites -> `/home/user/tp2/work/phase4a/`), `phase4a_geno967.py`, `phase4a_build_D.py`, `phase4a_sniffles_merge_stats.py`, `phase4a_analyze.py` (library `phase4a_lib.py`), `phase4a_plot.py`, `phase4a_trios.py`. Methods reading: `notes/vienna_pipeline_methods.md`.

## Definitions

- Sites: the 31,302 MEI sites; CHM13 POS lifted to hg38 (`mei_matrix_sites.tsv`); the 92 sites that do not lift have no match anywhere. Analyses use autosomal sites with k >= 1 genotyped carriers in the cohort. Carrier = dosage >= 1 in the final unphased VCF; missing genotype = non-carrier. Cohort `908` = unrelated samples, `967` = all genotyped samples.
- Origin: `results/phase1b/mei_site_origin.tsv.gz` (`ont_only`, `panel_seeded`).
- Matching: a caller record matches a site when |POS - lifted POS| <= window and min/max(length)/max >= ratio (ratio 0 = no length test). Site length is `alt_minus_ref`. Config tag `W<window>_R<ratio>`; primary `W200_R0.7`, fixed before looking at results. A site is "called" in a sample when any matched record has a call of that type in that sample.
- Call types (`variant` column):
  - `sn_strong`: Sniffles (unfiltered multi-sample VCF, 1,027 samples) GT 0/1 or 1/1. Smallest DV among such entries is 1 (13,872 het entries with DV 1, 38,027 with DV 2; see `sniffles_merge_stats.tsv`), so GT is the threshold, not DV.
  - `sn_any`: any sample entry (FORMAT/ID != NULL), including GT 0/0 with DV >= 1 (weak, merged support).
  - `sn_dv3`: DV >= 3, any genotype (threshold chosen by me).
  - `sn_strong_graphvcf`: as `sn_strong` but from the 967-sample graph-input Sniffles VCF.
  - `dl_pass`: DELLY graph-input VCF, GT carrier with sample FT PASS. This is a re-genotype at merged sites, not a per-sample discovery (see methods note).
  - `sv_gt`: SVarp graph-input VCF, GT carrier (per-sample svtig call; 963 samples).
  - `joined` = `sn_strong` or `dl_pass` or `sv_gt`; `joined_nodelly` = `sn_strong` or `sv_gt`; `joined_weak` = `sn_any` or `dl_pass` or `sv_gt`.
- m = carriers with a call; k = carriers. ZTB = zero-truncated binomial MLE: likelihood over sites with m >= 1 only, each site contributing Bin(m; k, r) / (1 - (1-r)^k). Plain binomial MLE = sum m / sum k. Intervals: percentile bootstrap over sites (1000 resamples for curves; 500 for single-parameter fits of the four main variants, 200 for others, 100 for two- and five-parameter fits). Multi-group fits (het/hom, depth bins) are joint ZTB fits with one r per group and the truncation on the site total.
- Depth bins use `results/phase1/vienna_sample_depth.tsv` median_dr_dv: 1-5 (<=5), 6-10, 11-20, 21-30, 30+ (>30).

## Files

- `discovery_share_vs_k.tsv`: share of genotyped carriers with a call, by `variant`, `cohort` (908), `config`, `family`, `origin`, `k_bin` (1-10, 11-20, 21-50, 51+). Columns: `n_sites`, `n_carriers` (sum k), `n_carriers_with_call` (sum m), `share_obs`, `share_ci_lo/hi` (bootstrap over sites), `r_fit` (ZTB for ont_only on sites with m >= 1, plain binomial for panel_seeded, all k), `share_model_at_r_fit` (r/(1-(1-r)^k) weighted by carriers in the bin for ont_only, r for panel_seeded). Observed ont_only shares include sites with m = 0 (not in the ZTB fit).
- `discovery_share_vs_k.png`: Sniffles (`sn_strong`) and `joined`, observed with 95% bars and model curve, 3 families x 2 origins.
- `r_estimates.tsv`: columns `variant, cohort, config, estimator, origin, family, stratum_type, stratum, n_sites_stratum, n_sites_used_in_likelihood, n_carriers, n_carriers_with_call, r_hat, ci_lo, ci_hi`. `stratum_type`: `all`, `rare_k<=5`, `freq_class` (k=1, 2-5, 6-20, >=21 by carriers among the cohort), `genotype_het_hom_all` / `_k<=5`, `depth_proxy_all` / `_k<=5`. Full stratification only for `sn_strong, sn_any, joined, joined_nodelly` in cohort 908. `r_hat` is NaN where not identified (ZTB at k = 1 is flat: every kept site has m = 1).
- `r_sensitivity_window_ratio.tsv`: same columns, `all` and `rare_k<=5` strata for the 9 windows x ratios, 4 variants, cohort 908.
- `match_counts.tsv`: per caller file and config, sites with any matched record and with any call of each type, and the number of matched (site, record) pairs or called (site, sample) cells.
- `sniffles_merge_stats.tsv`: counts of Sniffles sample entries by genotype and DV near the MEI sites (`vcf`, `quantity`, `value`).
- `nesting_p_carrier_given_call.tsv`: P(genotyped carrier | call) over (site, sample) cells with a call; `cells_with_call`, `cells_with_call_and_carrier`, by variant, cohort, family, origin (autosomal sites).
- `nesting_singletons.tsv`: sites with k = 1: `n_sites_k1`, `n_k1_carrier_without_call`, share, `n_k1_nocall_but_call_outside_cohort` (a call in a universe sample outside the cohort), `n_k1_nocall_and_no_call_in_any_sample`. Rows for all 9 configs (sensitivity, 4 variants) are included; primary rows have `config = W200_R0.7`.
- `nesting_calls_outside_cohort.tsv`: sites with k >= 1; `n_sites_m0` (no carrier with a call), of which `n_m0_call_only_outside_cohort` (a call only in samples outside the cohort; for cohort 908 these are the 119 Sniffles samples not in the 908, or 59 for DELLY and SVarp), `n_m0_no_call_in_any_sample`, `n_m0_call_in_cohort_noncarrier_only`.
- `pedigree_related59.tsv`: the 59 samples of the 967 not in the 908: family, father, mother (blank = unknown), `n_parents_listed`, `n_parents_in_908`, `n_parents_in_967`, `complete_trio_in_967`.
- `trio_summary.tsv`: counts of the related samples by parents present, and the number of complete trios.
- `trio_mendelian_by_family.tsv`: per complete trio and MEI family (autosomal): `child_carried_sites`, `carried_by_neither_parent_strict` (both parents genotyped as non-carrier), `carried_by_neither_parent_missing_as_noncarrier`, `child_carried_with_a_parent_missing`, `child_missing_sites`. `child_in_908` marks children that are in the 908.

## Caveats on the data

- Sniffles records match only part of the sites (`match_counts.tsv`), and DELLY, which re-genotypes every sample at merged sites, matches most. The `joined` call set is therefore mostly a second genotype from the same reads for DELLY, not an independent discovery.
- No DELLY or SVarp unfiltered per-sample discovery output was used. The 18 GB unfiltered DELLY BCF was not downloaded.
- r estimates depend strongly on the matching rule for panel_seeded sites (see `r_sensitivity_window_ratio.tsv`).
