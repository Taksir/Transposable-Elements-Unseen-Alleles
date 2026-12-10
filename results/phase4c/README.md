# Phase 4c: end-to-end detection loss of the Vienna MEI catalogue against HPRC assembly truth

Scripts (in `scripts/`, run with `python3 -I`, in this order): `phase4c_extract_vienna.py`, `phase4c_extract_hprc.py` (all chromosomes; run as two jobs), `phase4c_classifier.py`, `phase4c_thresholds.py`, `phase4c_hprc_table.py`, `phase4c_threeway.py`, `phase4c_tables.py`, `phase4c_reverse.py`, `phase4c_plot.py`, `phase4c_gustafson.py`; shared code `phase4c_lib.py` (reuses `phase4b_lib.py`, `common.py`, `liftover.py`). Intermediates are in `/home/user/tp2/work/phase4c/`. Plot: `phase4c_summary.png`. Every number below comes from a table in this folder.

## Read this first: depth bias of the 41 shared samples
Only 3 of the 40 shared samples in the 908 have a depth proxy below 10 (HG01530 4, NA18940 4, NA19338 9), against 108 of 908 (12%) in the cohort. Pooled shares are therefore labelled `plateau_ge10` (38 samples with proxy >= 10, also includes HG03816, which is not in the 908). They are **not cohort values**. The 3 low-depth samples are pooled separately (`low_lt10`, `bin_1-5`, `bin_6-9` rows), and each sample has its own rows in `three_way_per_sample.tsv`. The group `all41` is kept only for completeness and is not a cohort value. A standardisation to the 908 is done by another worker from the per-sample table. The shares are not flat above 10 either: for Alu with HPRC allele count 1 the uncatalogued share is 0.618 (34 cells, bin 1-5), 0.282 (bin 6-9), 0.245 (10-14), 0.254 (15-19), 0.168 (20-29), 0.162 (30+).

Lower bound from the internal depth analysis: it gives about 7% for the uncatalogued share of Alu singletons. An assembly-truth share far below 7% would signal a matching problem. The measured share (Alu, HPRC count 1, plateau, primary matching) is 0.216 (0.188-0.242), above that bound, so no matching problem is indicated. Matching in the opposite direction (catalogue to assembly) confirms 0.973 of Alu catalogue carriers.

## Definitions
- Coordinates: CHM13 for Vienna (final VCF and SVAN) and HPRC (`hprc-v2.0-mc-chm13.wave.vcf.gz`), autosomes only. Vienna records: INS or COMPLEX class in the ID with len(ALT)-len(REF) >= 50 (86,535 records, `work/phase4c/vienna_ins.tsv.gz`). 31,242 of the 31,302 catalogue MEI sites are in this set (the other 60 have d < 50); the catalogue for matching and genotypes is the full 31,302 (`mei_matrix_sites.tsv`, `geno967_dosage.npy`).
- Inserted sequence = ALT after trimming the common prefix and then the common suffix against REF (`phase4c_lib.inserted_seq`). Insertion length d = len(ALT)-len(REF).
- **HPRC insertion set** (`phase4c_extract_hprc.py`, `phase4c_hprc_table.py`): the whole CHM13 wave VCF was streamed (no region restriction). 1,061,298 ALT alleles with d >= 50 (record-level, `.done` files in work). Multi-allelic records (wave output after `norm -m +any`): each ALT with d >= 50 is its own allele; a haplotype carries it only when its GT index equals that ALT index, so other ALTs count as not carrying. The `GRCh38` column (CHM13 reference sample) is dropped; 231 samples = 462 haplotypes. Nested wave records (INFO LV > 0, PS = parent snarl) and decomposed copies of one event are merged: greedy pass in position order, an allele joins a cluster when |pos - cluster pos| <= 50 and length ratio >= 0.9 (no sequence comparison). Cluster state per haplotype = carried if any member allele is carried, else missing if any member is `.`, else not carried (`8` = haploid GT with no second haplotype). Clusters carried by >= 1 haplotype: 330,392 (942,585 records merged). Allele count `ac231` = carried haplotypes of 462; classes `1`, `2-5`, `6-20`, `>20` (the ">more" class). `lv_max > 0` marks clusters with a nested record (5.7% of the MEI-classified clusters).
- `hprc_mei_insertions.tsv.gz` (21,313 clusters classified Alu/L1/SVA, autosomes and chrX): `chrom, pos, d, n_members, lv_min, lv_max, rec_id, ac231, n_called` (haplotypes with state 0 or 1), `n_missing`, `states41` (2 characters per sample in `results/phase4b/hprc_samples.tsv` order: 1 carried, 0 not, 9 missing `.`, 8 absent), `p_Alu, p_L1, p_SVA, p_other`, `family` (threshold call), `family_argmax`, `ac_class`, `seq_len`. `hprc_insertions_summary.tsv`: clusters by family x ac_class (all 231 samples): Alu 6,321 / 4,092 / 2,839 / 3,474 (classes 1 / 2-5 / 6-20 / >20), L1 1,450 / 713 / 403 / 500, SVA 730 / 340 / 230 / 221, other 116,098 / 102,754 / 54,842 / 35,385. The large `other` set is mostly tandem and VNTR-type wave alleles; it has no family label.
- **Cells and status** (`phase4c_threeway.py`): a cell is (sample, MEI-classified HPRC cluster the sample carries on >= 1 haplotype). Match to a catalogue MEI site: same chromosome, |POS difference| <= W, min(d)/max(d) >= R (R = 0: no length test). Primary W200_R0.7; sensitivity W50_R0.5, W50_R0, W500_R0.5, W500_R0 (tag `config`).
  - `A`: >= 1 matched site is a genotyped carrier (dosage >= 1) in the sample.
  - `B_missing`: matched site(s), none carried, >= 1 genotype missing (-1). `B_ref`: matched site(s), all called non-carrier. `B` = both.
  - `C1`: no catalogue MEI site matches but a Vienna INS/COMPLEX record that SVAN did not label as one of the 31,302 matches by the same rule (genotype of that record not examined). `C2`: no Vienna insertion record matches. `C` = C1 + C2.
  - The matched site's family is not required to equal the HPRC family; `family_concordance.tsv` (primary): HPRC Alu cells matched to Alu sites 49,337, to SVA sites 117; HPRC L1 6,332 to L1 sites; HPRC SVA 2,793 to SVA sites and 11 to Alu sites.
- `hethom` (haplotypes of the sample's assembly): `het`, `hom`, `one_hap_other_missing` (one carrying haplotype, the other `.` or absent; 92-93% of these cells fall in C, i.e. they sit where the assembly is incomplete).
- Flags: `lv_gt0`, `n_site_match` (matched MEI sites), `n_near_hprc` (other HPRC clusters within +-W), `ambiguous` = n_site_match >= 2 or n_near_hprc >= 1 or lv_gt0 (SVA/VNTR clusters, tandem insertions, nested records). Tables are given for `filter` = `all` and `excl_ambiguous`.
- Shares: A, B, C over N = A+B+C. `g` = A/(A+B). `ascertainment` = 1 - C/(A+B+C) (equal to (A+B)/N). Intervals: 2,000 bootstrap resamples of samples within the depth group (ratio of summed counts, percentile 95%). With 38 samples the intervals cover sampling of samples, not assembly or classifier error.
- Site origin (A and B only) is that of the carried matched site (A) or of the matched site with the smallest k967 (B). `site_k967`/`site_k908` likewise.

## Classifier (task 1; `classifier_cv_metrics.tsv`, `classifier_cv_argmax.tsv`, `classifier_cv_confusion.tsv`, `classifier_thresholds.tsv`)
Trained only on Vienna sequences: Alu 23,204, L1 4,850, SVA 3,188 (the catalogue MEI) and `other` 55,172 (every other Vienna INS/COMPLEX record with d >= 50: VNTR 33.6k, DUP, orphan, PSD, NUMT, unlabelled; 121 records whose FAM_N mixes Alu/L1/SVA or names an element together with one are left out; d is not matched to the MEI length range, the whole range 50-48,090 bp is used, so the prior of `other` is the Vienna one). Features: sqrt canonical 9-mer counts (both strands collapse), L2-normalised, plus length bin, poly-A/T at either end, GC. Multinomial logistic regression (L2 5e-5, L-BFGS). Labels are SVAN's, so this measures agreement with SVAN annotation, not an independent truth.
Validation: 5 folds of whole chromosomes held out (`clf_oof.tsv.gz`). Thresholds per class and length bin (`classifier_thresholds.tsv`): lowest p such that the held-out precision of the call is >= 0.98 with >= 20 calls; else the class is never called in that bin (Alu is never called at 401-1000, 1001-3000 and >3000 bp, L1 never at 50-100, SVA only at >= 401 bp). Thresholds are picked on the same held-out predictions that are summarised, so precision is slightly optimistic; per-fold rows (`heldout_fold0-4`) give the spread.

| length bin | class | n true | n called | precision | recall |
|---|---|---|---|---|---|
| all | Alu | 23204 | 22681 | 0.980 | 0.958 |
| all | L1 | 4850 | 4532 | 0.984 | 0.919 |
| all | SVA | 3188 | 2875 | 0.990 | 0.893 |
| 50-100 | Alu | 293 | 58 | 0.983 | 0.195 |
| 101-200 | Alu | 1649 | 1300 | 0.983 | 0.775 |
| 101-200 | L1 | 241 | 166 | 0.982 | 0.676 |
| 201-400 | Alu | 21068 | 21323 | 0.980 | 0.992 |
| 201-400 | L1 | 329 | 227 | 0.982 | 0.678 |
| 401-1000 | L1 | 865 | 790 | 0.982 | 0.897 |
| 401-1000 | SVA | 135 | 112 | 0.991 | 0.822 |
| 1001-3000 | L1 | 1380 | 1376 | 0.984 | 0.981 |
| 1001-3000 | SVA | 1939 | 1949 | 0.992 | 0.997 |
| >3000 | L1 | 1960 | 1973 | 0.985 | 0.991 |
| >3000 | SVA | 810 | 814 | 0.984 | 0.989 |

Without thresholds (argmax) precision/recall are Alu 0.974/0.974, L1 0.979/0.950, SVA 0.990/0.899. Caveats: precision on HPRC insertions can differ because the HPRC set holds alleles Vienna never called and a different mix of `other`; family-labelled HPRC cells are therefore "called as family at held-out precision >= 0.98 in Vienna". The recall loss (mostly short or truncated Alu/L1 and short SVA) means the HPRC MEI set is a subset and the shares are conditional on being classified.

## Tables
- `three_way_per_sample.tsv` (clean rows for standardisation): `config, sample, depth_proxy, depth_bin, in_908, family, ac_class, hethom, ambiguous, nA, nB_missing, nB_ref, nC1, nC2` (sum over `ambiguous` for the `all` filter).
- `three_way_pooled.tsv`: `config, filter, depth_group, stratum, family, ac_class, hethom, site_origin, n_samples, nA, nB_missing, nB_ref, nC1, nC2, N, A_share(_lo,_hi), C_share(_lo,_hi), g(_lo,_hi), ascertainment(_lo,_hi), B_share, C1_share, C2_share, B_missing_share_of_B`. `stratum` is `family`, `familyxac_class`, `familyxhethom`, `familyxsite_origin` (A and B cells only, so only g is meaningful), `familyxac_classxhethom` (primary, plateau). Depth bins: `depth_group = bin_1-5 ... bin_30+` with stratum `family`. `depth_group`: `plateau_ge10`, `low_lt10`, `all41`.
- `private_strict.tsv`: HPRC count 1 cells (`hprc_ac1_all`) and the stricter cell (`hprc_ac1_and_site_k967_eq1_or_no_site`: cluster seen on one haplotype of 462 and either no catalogue site or a matched site with k967 = 1).

## Results (primary W200_R0.7, filter all, plateau_ge10, 38 samples)
Uncatalogued share C (HPRC haplotype count 1 / 2-5) with 95% sample-bootstrap intervals:
| family | count 1: N, C | count 2-5: N, C |
|---|---|---|
| Alu | 965, 0.216 (0.188-0.242) | 1919, 0.095 (0.084-0.110) |
| L1 | 194, 0.268 (0.209-0.325) | 343, 0.157 (0.119-0.200) |
| SVA | 110, 0.236 (0.176-0.293) | 179, 0.073 (0.034-0.116) |
Excluding ambiguous cells: Alu 0.205 / 0.074, L1 0.238 / 0.107, SVA 0.256 / 0.054. Strict private cell (count 1 and site k967 = 1 or no site): C = Alu 0.401 (0.360-0.436), L1 0.441, SVA 0.371 (N 519, 118, 70). C is mostly C2 (no Vienna record): for Alu count 1, C1 29 and C2 179 of 965.
All counts, per family: C 0.098 Alu (0.096-0.101), 0.177 L1, 0.148 SVA; g = A/(A+B): 0.981 Alu (0.978-0.984), 0.970 L1, 0.960 SVA. By count class g is 0.93-0.99 (`three_way_pooled.tsv`). B is about half B_missing (genotype missing, 0.495 of B for Alu). By origin, g: Alu panel_seeded 0.984, ont_only 0.927 (0.914-0.939); L1 0.972 / 0.952; SVA 0.970 / 0.871.
Low-depth samples (3, pooled for information): Alu count 1 C 0.390 (N 105), count 2-5 0.113; g 0.938 / 0.913. Allele count >20 has C 0.099 (Alu) and 0.181 (L1): these are common alleles missing from the catalogue, many in ambiguous regions (39% of C2 clusters at count > 20 are flagged ambiguous against 10% of the matched ones).
Matching sensitivity of C (count 1 / 2-5, Alu): W200_R0.7 0.216 / 0.095, W500 (R 0 or 0.5) 0.213-0.215 / 0.095, W50 (R 0 or 0.5) 0.230-0.231 / 0.098; L1 0.263-0.273 / 0.152-0.157; SVA 0.227-0.236 / 0.073-0.078. The length-ratio rule has almost no effect.

## Reverse direction and two-source estimate (`reverse_check_per_sample.tsv`, `lincoln_petersen_per_sample.tsv`, `lincoln_petersen_pooled.tsv`)
Side by side (plateau, mean over samples, W200_R0.7):
| family | catalogue carriers confirmed by the sample's assembly (reverse) | assembly MEI found in carried catalogue (forward, A share) | carried catalogue sites per sample (n1) | assembly MEI per sample (n2) | Chapman estimate, m = A |
|---|---|---|---|---|---|
| Alu | 0.973 | 0.885 | 1357 | 1337 | 1534 |
| L1 | 0.965 | 0.799 | 203 | 188 | 254 |
| SVA | 0.748 | 0.818 | 143 | 80 | 175 |
Reverse = share of the sample's genotyped Vienna carrier MEI sites that match an insertion cluster (any classifier family) carried by its assembly. Phase 4b (`hprc_precision_pooled.tsv`) reports the same direction by k class (Alu ont_only k=1 0.972, Alu k>5 ceiling 0.971; about +-500 bp alleles, any insertion). Estimate N = (n1+1)(n2+1)/(m+1) - 1 per sample, then the mean; variants with m = confirmed sites (1375 Alu) or confirmed by the same classified family (1539 Alu) are in the table with intervals. The variant with m = all confirmed sites is smaller because n2 excludes assembly insertions under the classifier threshold. Dependence caveat: both sources detect in the same genome, and both miss repeat-rich, low-complexity or poorly assembled regions, so capture probabilities are positively dependent and the estimate is a lower bound on the true per-sample count (inferred from standard theory, not tested). SVA is limited by the classifier (SVA called only at >= 401 bp) and by the assembly side. Low-depth rows are in the pooled table.

## Gustafson sensitivity (`gustafson_three_way_pooled.tsv`, `gustafson_three_way_per_sample.tsv`; `phase4c_gustafson.py`)
Same-technology evidence (positively dependent with Vienna: ONT reads of the same cell lines), not assembly truth. 15 shared samples; catalogue lifted to hg38 (92 sites do not lift; non-MEI Vienna records lifted by POS with the same chain). Sources: `eee` (Eichler insdel VCF, FAM_N = Alu/L1/SVA, diploid-assembly GT) and `sniffles` (Sniffles 2.6.2 PASS INS with the phase 4c classifier). Loci merged across the 15 samples; `ac_class` is the haplotype count of 30 (1, 2-5, 6-20, >20). `sample_set` = with / without HG03057 (read identity 82.25). Results with W200_R0.7, C for `ac_class` 1 / 2-5 (eee, without HG03057): Alu 0.164 / 0.182, L1 0.285 / 0.279, SVA 0.421 / 0.444; sniffles: Alu 0.108 / 0.158, L1 0.244 / 0.211, SVA 0.171 / 0.159; the with-HG03057 values differ by <= 0.010 for Alu and L1 (`gustafson_three_way_pooled.tsv`). **Do not read the classes 6-20 and >20**: common hg38 insertions are largely alleles that CHM13 already carries (hg38 reference-specific), so they cannot be in an insertion catalogue (eee Alu >20: C 0.859). Only the low-count rows are comparable to the HPRC rows, and those use a much weaker private definition (a 15-sample panel). Depth proxy of the Vienna sample, not of Gustafson, drives genotype missingness.

## Skipped, failed, caveats
- chrX and chrY are not in the three-way tables (autosomes only); chrX is in `hprc_mei_insertions.tsv.gz`.
- C1 status uses record existence only; genotypes of the matched non-MEI Vienna records were not extracted.
- Family concordance is not required for A/B; discordant matches are rare (128 cells).
- HPRC clusters are merged by position and length only; two different insertions within 50 bp with similar length merge. The classifier is trained on SVAN-labelled sequences and inherits SVAN's definition of MEI; HPRC `other` alleles that are real MEI below the thresholds are not counted.
- HPRC-assembly "insertions" include wave-decomposed alleles in complex bubbles; `excl_ambiguous` removes the cells most exposed to that.
- 41 samples are one cohort of related populations only; the intervals do not include population structure or the depth bias above.
