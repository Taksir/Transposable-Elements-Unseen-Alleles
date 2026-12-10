"""Rebuild paper/number_sources.tsv from the current paper text.

For every number printed in paper/main.tex and paper/supplement.tex the script
writes one row: section, value as printed, source file, row key and column, and
the sentence context. Sources are chosen in this order:

1. manual overrides (OVERRIDES below) for numbers that are derived by
   arithmetic, defined in the text, or ambiguous for automatic matching;
2. for a sentence unchanged since the previous map (same value, same first 60
   letters and digits of context), the source recorded there, which was
   checked by hand when that map was built. Automatic matching of small
   numbers against all TSV cells gives many false hits, so it is not used
   for these sentences;
3. for new or changed sentences, a cell of a results TSV whose value rounds to
   the printed value. Preference: files named by keyword HINTS for the
   sentence, files not superseded (REPLACED_BY), cells in the same row as other
   numbers of the sentence, files holding other numbers of the sentence, files
   used for the value in the previous map;
4. the README or theory source given for the value in the previous map;
5. "notation or method setting" for indices, horizons and design constants.

The previous map is read from the committed paper/number_sources.tsv.
Only plain .tsv files are indexed (first 5,000 data rows each).

Column match_type of the output:
  checked         the number comes from scripts/number_source_overrides.tsv or an
                  inline override. A TSV source is re-read and must round to the
                  printed value with the same sign (see verify()); a non-TSV
                  source (README, notes, notation) was read by hand.
  auto_unchecked  the source was found by matching the value to table cells, or
                  kept from the previous map. It may be a coincidence of rounding.
For the abstract and the Results section (which holds the five main tables) every
row must be `checked`; the script reports the exceptions.
Column cell is the machine-readable reference R<row>:<column> of a TSV source
(row counted from 1 below the header). Column relation is `same` or `abs` (the
text prints the magnitude of a negative cell, as in "under-predicted by 6.4%").

Run with --propose FILE to write proposals for the in-scope numbers (for review).

Run: python3 -I scripts/trace_numbers.py
"""
import csv
import glob
import gzip
import io
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
OUT = os.path.join(PAPER, "number_sources.tsv")
OLD = os.path.join(PAPER, "number_sources.tsv")
OVR = os.path.join(ROOT, "scripts", "number_source_overrides.tsv")

SUPERSEDED = {
    "results/phase6/stopping_thresholds.tsv",
    "results/phase6/stopping_thresholds_v2.tsv",
    "results/phase6/marginal_yield_predicted.tsv",
    "results/phase6/new_loci_by_frequency_class.tsv",
    "results/phase5/yield_Y1_Y2_Y3_final.tsv",
}

REPLACED_BY = {
    "results/phase6/stopping_thresholds.tsv": "results/phase6/stopping_thresholds_v3_monotone.tsv",
    "results/phase6/stopping_thresholds_v2.tsv": "results/phase6/stopping_thresholds_v3_monotone.tsv",
    "results/phase6/marginal_yield_predicted.tsv": "results/phase6/marginal_yield_predicted_monotone.tsv",
    "results/phase6/new_loci_by_frequency_class.tsv": "results/phase5/new_loci_by_frequency_class_main.tsv",
    "results/phase5/yield_Y1_Y2_Y3_final.tsv": "results/phase5/yield_final_main.tsv",
}

NOTATION = "notation or method setting"

# (substring of the sentence, value as printed) -> (source, row/column)
OVERRIDES = [
    ("lists 1,027 genomes", "1,027", "results/phase1/sample_overlap_matrix.tsv", "row vienna_sniffles_1027 | col vienna_sniffles_1027 (sample count of the discovery call set)"),
    ("1,019 passed quality control", "1,019", "notes/vienna_pipeline_methods.md", "section 4 (1,027 - 8 contaminated; cohort size stated in the source paper)"),
    ("1,019 passed quality control", "8", "notes/vienna_pipeline_methods.md", "section 4 (8 cross-contaminated samples excluded)"),
    ("The other 52 of the 1,019", "52", "notes/vienna_pipeline_methods.md", "section 4 (1,019 - 967)"),
    ("The other 52 of the 1,019", "1,019", "notes/vienna_pipeline_methods.md", "section 4"),
    ("60 genomes of the discovery call set", "60", "notes/vienna_pipeline_methods.md", "section 4 (52 + 8)"),
    ("60 genomes of the discovery call set", "52", "notes/vienna_pipeline_methods.md", "section 4 (1,019 - 967)"),
    ("60 genomes of the discovery call set", "8", "notes/vienna_pipeline_methods.md", "section 4"),
    ("60 genomes of the discovery call set", "119", "results/phase1/sample_overlap_matrix.tsv", "derived: vienna_sniffles_1027 - vienna_phased_908 = 1,027 - 908"),
    ("60 genomes of the discovery call set", "1,027", "results/phase1/sample_overlap_matrix.tsv", "row vienna_sniffles_1027 | col vienna_sniffles_1027"),
    ("60 were not genotyped", "60", "notes/vienna_pipeline_methods.md", "section 4 (52 + 8)"),
    ("60 were not genotyped", "52", "notes/vienna_pipeline_methods.md", "section 4 (1,019 - 967)"),
    ("60 were not genotyped", "8", "notes/vienna_pipeline_methods.md", "section 4"),
    ("60 were not genotyped", "119", "results/phase1/sample_overlap_matrix.tsv", "derived: 1,027 - 908"),
    ("60 were not genotyped", "1,027", "results/phase1/sample_overlap_matrix.tsv", "row vienna_sniffles_1027 | col vienna_sniffles_1027"),
    ("The discovery call set lists 1,027", "1,027", "results/phase1/sample_overlap_matrix.tsv", "row vienna_sniffles_1027 | col vienna_sniffles_1027"),
    ("Two of the 908 are children", "59", "results/phase4a/trio_summary.tsv", "row n_related_samples_967_minus_908 | col value"),
    ("Two of the 908 are children", "Two", "results/phase4a/pedigree_related59.tsv", "rows NA12878 and NA19129 parents (NA12891, NA12892, NA19127, NA19128) in the 967, not in the 908; results/phase1/sample_table.tsv"),
    ("other 59 genotyped genomes", "59", "results/phase4a/trio_summary.tsv", "row n_related_samples_967_minus_908 | col value"),
    ("Six complete trios", "967", "results/phase1/sample_overlap_matrix.tsv", "row vienna_genotyped_967 | col vienna_genotyped_967"),
    ("phase 3 of the 1000 Genomes", "3", NOTATION, "release name of the 1000 Genomes Project, not a result"),
    ("power-law exponent fitted", "0.48", "results/phase2b/chiu_chao_singletons.tsv", "row Alu ont_only | col sigma_fit_f2_f5 (0.482)"),
    ("power-law exponent fitted", "0.68", "results/phase2b/chiu_chao_singletons.tsv", "row L1 ont_only | col sigma_fit_f2_f5 (0.678)"),
    ("power-law exponent fitted", "0.53", "results/phase2b/chiu_chao_singletons.tsv", "row SVA ont_only | col sigma_fit_f2_f5"),
    ("The over-statement is 2.1", "0.48", "results/phase2b/chiu_chao_singletons.tsv", "row Alu ont_only | col sigma_fit_f2_f5 (0.482)"),
    ("The over-statement is 2.1", "0.68", "results/phase2b/chiu_chao_singletons.tsv", "row L1 ont_only | col sigma_fit_f2_f5 (0.678)"),
    ("The over-statement is 2.1", "0.53", "results/phase2b/chiu_chao_singletons.tsv", "row SVA ont_only | col sigma_fit_f2_f5"),
    ("1.6\\delta", "1.6", "results/phase5/matching_error_leverage.tsv", "row Alu pi1=0.8 | col leading_term_dY_rel_per_delta (1.643)"),
    ("1.6\\delta", "2.2", "results/phase5/matching_error_leverage.tsv", "row Alu pi1=0.9 | col leading_term_dY_rel_per_delta (2.199)"),
    ("1.6\\delta", "0.8", "results/phase5/matching_error_leverage.tsv", "row Alu pi1=0.8 | col pi1"),
    ("1.6\\delta", "0.9", "results/phase5/matching_error_leverage.tsv", "row Alu pi1=0.9 | col pi1"),
    ("1.6\\delta", "0.5", "results/phase5/matching_error_leverage.tsv", "row Alu pi1=0.8 | col naive_at_r1_dY_rel_per_delta (0.503)"),
    ("0.25$ for Alu", "0.25", "results/phase5/matching_error_leverage.tsv", "row Alu | col phi2_over_phi1 (0.2515)"),
    ("2.6\\delta", "2.6", "results/phase5/matching_error_leverage.tsv", "row Alu simulation | col sim_dY_rel_per_delta (2.633)"),
    ("2.6\\delta", "0.03", "results/phase5/matching_error_leverage.tsv", "row Alu simulation | col sim_delta"),
    ("2.6\\delta", "7.9", "results/phase5/matching_error_leverage.tsv", "row Alu simulation | col sim_yield_bias_rel (0.079)"),
    ("2.6\\delta", "3.5", "results/phase5/matching_error_leverage.tsv", "row Alu simulation | col sim_yield_interval_coverage (0.035)"),
    ("2.6\\delta", "0.035", "results/phase5/matching_error_leverage.tsv", "row Alu simulation | col sim_yield_interval_coverage"),
    ("N_s\\approx2{,}000", "2,000", "results/phase5/matching_error_leverage.tsv", "row Alu | col N_s"),
    ("N_s\\approx2{,}000", "350", "results/phase5/matching_error_leverage.tsv", "row Alu | col N_0"),
    ("factor 5.9", "5.9", "results/phase5/matching_error_leverage.tsv", "row Alu | col amplification_relative (5.879)"),
    ("chord slope at 1,816 (1.35)", "1.35", "results/phase6/marginal_yield_predicted_monotone.tsv", "row SVA ALL sgt_b t=1.0 | col marginal_yield_raw (1.352)"),
    ("chord slope at 1,816 (1.35)", "1.21", "results/phase6/marginal_yield_predicted_monotone.tsv", "row SVA ALL sgt_b t=0.5 | col marginal_yield_raw (1.210)"),
    ("rises from 1.21 at 1,362", "1.35", "results/phase6/marginal_yield_predicted_monotone.tsv", "row SVA ALL sgt_b t=1.0 | col marginal_yield_raw (1.352)"),
    ("rises from 1.21 at 1,362", "1.21", "results/phase6/marginal_yield_predicted_monotone.tsv", "row SVA ALL sgt_b t=0.5 | col marginal_yield_raw (1.210)"),
    ("rises from 1.21 at 1,362", "2,113", "results/phase6/stopping_thresholds_v3_monotone.tsv", "row SVA ALL sgt_b threshold 1.0 | col cohort_size_at_crossing_unconstrained (2113.1)"),
    ("moves this to 2,060", "2,060", "results/phase6/stopping_thresholds_v3_monotone.tsv", "row SVA ALL sgt_b threshold 1.0 | col cohort_size_at_crossing (2059.6)"),
    ("within 2\\%", "2", "results/phase5/validation_split_summary.tsv", "bound on |rel_err_mean| of gt/sgt_b, all designs up to 300to900 (max 0.0153, SVA)"),
    ("below 2\\%", "2", "results/phase5/validation_split_summary.tsv", "bound on |rel_err_mean| of gt/sgt_b, all designs up to 300to900 (max 0.0153, SVA)"),
    ("slopes 6--8", "6", "results/phase5/slope_validation_summary.tsv", "rows Alu/L1 A_increment_600_to_900_from_300 sgt_b | col rel_err_mean (-0.0645, -0.0642)"),
    ("slopes 6--8", "8", "results/phase5/slope_validation_summary.tsv", "row SVA A_increment_600_to_900_from_300 sgt_b | col rel_err_mean (-0.0762)"),
    ("6--8\\% low", "6", "results/phase5/slope_validation_summary.tsv", "rows Alu/L1 A_increment_600_to_900_from_300 sgt_b | col rel_err_mean (-0.0645, -0.0642)"),
    ("6--8\\% low", "8", "results/phase5/slope_validation_summary.tsv", "row SVA A_increment_600_to_900_from_300 sgt_b | col rel_err_mean (-0.0762)"),
    ("$+3\\%$ to $+17", "3", "results/phase5/yield_final_main.tsv", "row Alu locus main | col Y2_rel_correction_pct_min_cohort_mix (2.998)"),
    ("$+3\\%$ to $+17", "17", "results/phase5/yield_final_main.tsv", "rows Alu/L1 locus main | col Y2_rel_correction_pct_max_cohort_mix (16.65, 16.88)"),
    ("$+3$ to $+17", "3", "results/phase5/yield_final_main.tsv", "row Alu locus main | col Y2_rel_correction_pct_min_cohort_mix (2.998)"),
    ("$+3$ to $+17", "17", "results/phase5/yield_final_main.tsv", "rows Alu/L1 locus main | col Y2_rel_correction_pct_max_cohort_mix (16.65, 16.88)"),
    ("Genomes at 4.5x carry", "4.5", "results/phase4d/proxy_bin_to_coverage.tsv", "row 1-5 | col coverage_median (4.529)"),
    ("Genomes at 4.5x carry", "15", NOTATION, "plateau set: median support >= 15 (about 15x)"),
    ("Genomes at 4.5x carry", "0.27", "results/phase4d/depth_by_k_rate_ratios.tsv", "row Alu ont_only any k1 1-5 | col rate_ratio (0.2659)"),
    ("Genomes at 4.5x carry", "0.67", "results/phase4d/depth_by_k_rate_ratios.tsv", "row Alu ont_only any k3-5 1-5 | col rate_ratio (0.6740)"),
    ("Genomes at 4.5x carry", "0.76", "results/phase4d/depth_by_k_rate_ratios.tsv", "rows Alu ont_only any k2 / k6-20 1-5 | col rate_ratio (0.7645, 0.7606)"),
    ("The over-statement is 2.1", "2.1", "results/phase2b/README.md", "line 48 (pi(0) offset, Alu)"),
    ("The over-statement is 2.1", "1.3", "results/phase2b/README.md", "line 48 (pi(0) offset, L1)"),
    ("The over-statement is 2.1", "2.0", "results/phase2b/README.md", "line 48 (pi(0) offset, SVA)"),
    ("offsets about 2", "2", "results/phase2b/README.md", "line 48 (pi(0) offset 2.1, 1.3, 2.0%)"),
    ("other way, by about $-2", "2", "results/phase2b/README.md", "line 48 (pi(0) offset 2.1, 1.3, 2.0%)"),
    ("($Z_0=365$", "365", "results/phase2b/README.md", "pi(0) offset section (Z0: zero-carrier sites merged into loci, Alu)"),
    ("For L1 and SVA the counts are 83 of 84", "83", "results/phase4b/hprc_precision_pooled.tsv", "row 908 carrier any L1 ont_only k1 W200_R0.7 | col n_hit (83)"),
    ("For L1 and SVA the counts are 83 of 84", "84", "results/phase4b/hprc_precision_pooled.tsv", "row 908 carrier any L1 ont_only k1 W200_R0.7 | col n_cells_used (84)"),
    ("For L1 and SVA the counts are 83 of 84", "53", "results/phase4b/hprc_precision_pooled.tsv", "row 908 carrier any SVA ont_only k1 W50_R0.7 | col n_hit (53)"),
    ("For L1 and SVA the counts are 83 of 84", "55", "results/phase4b/hprc_precision_pooled.tsv", "row 908 carrier any SVA ont_only k1 W50_R0.7 | col n_cells_used (55)"),
    ("genomes at 4.5x carry 0.27 (0.20", "0.27", "results/phase4d/depth_by_k_rate_ratios.tsv", "row Alu ont_only any k1 1-5 | col rate_ratio (0.2659)"),
    ("genomes at 4.5x carry 0.27 (0.20", "0.20", "results/phase4d/depth_by_k_rate_ratios.tsv", "row Alu ont_only any k1 1-5 | col ci_lo (0.1988)"),
    ("genomes at 4.5x carry 0.27 (0.20", "0.36", "results/phase4d/depth_by_k_rate_ratios.tsv", "row Alu ont_only any k1 1-5 | col ci_hi (0.3557)"),
    ("genomes at 4.5x carry 0.27 (0.20", "4.5", "results/phase4d/proxy_bin_to_coverage.tsv", "row 1-5 | col coverage_median (4.529)"),
    ("85 were genotyped with no carrier", "85", "results/phase4g/loss_stage_child_C_cells.tsv", "row Alu 1 | col genotyped_AC0 (85)"),
    ("85 were genotyped with no carrier", "129", "results/phase4g/loss_stage_child_C_cells.tsv", "row Alu 1 | col n_C_cells (129)"),
    ("(L1: 24 of 25)", "24", "results/phase5/eas_check_c_hprc_precision_by_group.tsv", "row L1 ont_only EAS | col n_hit (24)"),
    ("(L1: 24 of 25)", "25", "results/phase5/eas_check_c_hprc_precision_by_group.tsv", "row L1 ont_only EAS | col n_cells (25)"),
    ("& Zou & $-4.2", "4.2", "results/phase5/slope_validation_summary.tsv", "row Alu A_increment_600_to_900_from_300 zou | col rel_err_mean (-0.0420)"),
    ("& Zou & $-4.2", "5.7", "results/phase5/slope_validation_summary.tsv", "row L1 A_increment_600_to_900_from_300 zou | col rel_err_mean (-0.0572)"),
    ("& Zou & $-4.2", "8.0", "results/phase5/slope_validation_summary.tsv", "row SVA A_increment_600_to_900_from_300 zou | col rel_err_mean (-0.0797)"),
    ("1000 Genomes", "1000", NOTATION, "project name"),
    ("95\\%", "95", NOTATION, "confidence level"),
    ("Adding 454 genomes is predicted", "454", NOTATION, "design: t = 0.5 of 908"),
    ("2,724 genomes", "2,724", NOTATION, "design: t = 2 for n = 908 (3 x 908)"),
    ("E=119=1{,}027-908", "119", "results/phase1/sample_overlap_matrix.tsv", "derived: 1,027 - 908"),
    ("E=119=1{,}027-908", "1,027", "results/phase1/sample_overlap_matrix.tsv", "row vienna_sniffles_1027 | col vienna_sniffles_1027"),
]


# Sentence keywords -> result files preferred for numbers in that sentence.
HINTS = [
    (r"times as many singleton|singleton ratio|singleton loci of genomes|for loci with 2 carriers|rate ratio|other loci|singleton depletion", [
        "results/phase4d/depth_by_k_rate_ratios.tsv", "results/phase4d/k2_model_check.tsv", "results/phase4d/proxy_bin_to_coverage.tsv"]),
    (r"\d\.?\d*x\b|coverage|median support", ["results/phase4d/proxy_bin_to_coverage.tsv", "results/phase5/loo_yield_by_depth_bin_jackknife.tsv",
                                                "results/phase4d/proxy_to_coverage_regression.tsv"]),
    (r"[Ss]lope", ["results/phase5/slope_validation_summary.tsv", "results/phase6/marginal_yield_predicted_monotone.tsv"]),
    (r"held-out|mean error|relative error|erred|under-predicted|bounds of", ["results/phase5/validation_split_summary.tsv",
        "results/phase5/validation_long_horizon.tsv", "results/phase5/validation_long_horizon_supplement_model_dependent.tsv"]),
    (r"raise the yield|Y_2|corrected|Y_3", ["results/phase5/yield_final_main.tsv", "results/phase5/yield_Y2_delly_design.tsv",
        "results/phase5/yield_final_supplement.tsv", "results/phase5/yield_Y2_Y3_by_design.tsv"]),
    (r"C cells|graph record|zero-carrier", ["results/phase4g/loss_stage_by_family.tsv"]),
    (r"[Aa]llocation|budget", ["results/phase6/allocation_main.tsv", "results/phase6/allocation.tsv"]),
    (r"caller that finds|worth|linear limit", ["results/phase6/genome_equivalents.tsv"]),
    (r"falls below|crosses|[Ss]topping", ["results/phase6/stopping_thresholds_v3_monotone.tsv"]),
    (r"carried once|454 genomes|frequency class|two to five times", ["results/phase5/new_loci_by_frequency_class_main.tsv",
        "results/phase5/frequency_class_validation.tsv"]),
]


def hint_files(sent):
    out = set()
    for rx, files in HINTS:
        if re.search(rx, sent):
            out.update(files)
    return out


def num_value(txt):
    t = txt.replace(",", "").replace("{,}", "")
    try:
        return float(t)
    except ValueError:
        return None




# ---------------------------------------------------------------- TSV index
FAMS = ("Alu", "L1", "SVA")
_TSV_CACHE = {}


def read_tsv(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", newline="") as fh:
        rd = csv.reader(fh, delimiter="\t")
        rows = list(rd)
    return rows


def tsv_rows(rel):
    if rel not in _TSV_CACHE:
        _TSV_CACHE[rel] = read_tsv(os.path.join(ROOT, rel))
    return _TSV_CACHE[rel]


def row_fams(r):
    toks = set()
    for c in r:
        if num_value(c) is None and c:
            toks.update(re.split(r"[^A-Za-z0-9]+", c))
    return frozenset(t for t in toks if t in FAMS)


def build_index():
    idx = {}
    files = sorted(glob.glob(os.path.join(ROOT, "results", "**", "*.tsv"), recursive=True))
    global FILEVALS
    FILEVALS = {}
    for p in files:
        rel = os.path.relpath(p, ROOT)
        try:
            rows = tsv_rows(rel)
        except Exception:
            continue
        if not rows:
            continue
        head = rows[0]
        body = rows[1:5000]
        for ri, r in enumerate(body):
            if not any(c and (c[0].isdigit() or c[0] in "-.") for c in r):
                continue
            keyparts = []
            nums = []
            for ci, c in enumerate(r):
                v = num_value(c)
                if v is None:
                    if c and len(c) < 60:
                        keyparts.append(c)
                else:
                    nums.append(v)
            rowkey = " ".join(keyparts[:5]) if keyparts else f"row {ri + 2}"
            nums_t = tuple(sorted({abs(x) for x in nums if math.isfinite(x)}))[:40]
            fv = FILEVALS.setdefault(rel, set())
            for x in nums_t:
                for y in (x, x * 100):
                    for d in (0, 1, 2, 3):
                        fv.add(round(y, d))
            fam = row_fams(r)
            for ci, c in enumerate(r):
                v = num_value(c)
                if v is None or ci >= len(head):
                    continue
                cell = (rel, rowkey, head[ci], v, nums_t, ri, fam)
                for cand in candidates(v):
                    idx.setdefault(cand, []).append(cell)
    return idx


def candidates(v):
    """Printed forms a stored value can take: rounding to 0-4 decimals, as is
    and times 100 (fractions printed as percent), absolute value."""
    out = set()
    if not math.isfinite(v):
        return out
    for x in (v, v * 100):
        x = abs(x)
        for d in range(0, 5):
            out.add(round(x, d))
    return out


def printed_parts(printed):
    """(magnitude, decimals, negative) of a printed token such as -0.07 or 2,353."""
    neg = printed.startswith("-")
    s = printed.replace(",", "").replace("{,}", "").lstrip("+-")
    d = len(s.split(".")[1]) if "." in s else 0
    return float(s), d, neg


def half_up(x, d):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def rounds_to(printed, v):
    """True if the stored cell v, as is or times 100, rounds (half up) to the
    printed magnitude. The cell is itself stored to a few decimals, so the printed
    value may differ from a half-up rounding of the stored digits by at most half a
    unit of the last stored digit."""
    p, d, _ = printed_parts(printed)
    s = repr(float(abs(v)))
    k = len(s.split(".")[1]) if "." in s and "e" not in s else 12
    eps = 0.5 * 10 ** (-k) if k <= 7 else 0.0
    for scale in (1, 100):
        x = abs(v) * scale
        if abs(half_up(x, d) - p) < 1e-9:
            return True
        if abs(x - p) <= 0.5 * 10 ** (-d) + eps * scale + 1e-9:
            return True
    return False


def sign_ok(printed, v, relation="same"):
    """Printed negative needs a negative cell; printed positive needs a positive
    cell, unless relation is abs (text prints the size of a negative cell)."""
    p, d, neg = printed_parts(printed)
    if v == 0 or round(abs(v), 6) == 0:
        return True
    if relation == "abs":
        return v < 0 and not neg
    return (v < 0) == neg


def check(printed, v, relation="same"):
    """Printed value agrees with cell v. compl: printed is one minus the cell."""
    if v is None:
        return False
    if relation == "ub":
        import math
        p, d, _ = printed_parts(printed)
        return abs(math.ceil(abs(v) * 10 ** d - 1e-9) / 10 ** d - p) < 1e-9
    if relation == "compl":
        return rounds_to(printed, 1 - v) and sign_ok(printed, 1 - v)
    return rounds_to(printed, v) and sign_ok(printed, v, relation)


def matches(printed, v):
    return rounds_to(printed, v) and sign_ok(printed, v)


def norm_ctx(c, n=60):
    c = re.sub(r"\\(ref|cite[pt]?|citealp|label|eqref)\{[^}]*\}", "", c)
    c = re.sub(r"[^A-Za-z0-9]", "", c)
    return c[:n]


def dec(txt):
    s = txt.replace(",", "").replace("{,}", "")
    return min(3, len(s.split(".")[1])) if "." in s else 0


FILEVALS = {}


# ---------------------------------------------------------------- text
NUM = re.compile(r"(?<![A-Za-z_\\])[-+]?\d{1,3}(?:(?:,|\{,\})\d{3})+(?:\.\d+)?|(?<![A-Za-z_\\\d])[-+]?\d+(?:\.\d+)?")
NOTATION_CTX = re.compile(
    r"(\\pi\(\s*$|\\Phi[_^]?\{?\^?\w*\}?_?$|_\{?$|\^\{?$|[kltjm]\s*(=|\\ge|\\le|>|<)\s*$|\\(ge|le)\s*$|\bS$|Table~S$|Proposition~S$|Section~S$|Figure~S$|Tables~S$|[A-Za-z]\($|t=$|n=$|\\binom\s*$|\\sum_\{?\w*=?$)"
)
FAM_RX = re.compile(r"\b(Alu|L1|SVA)\b")


def split_sentences(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\(label|ref|eqref|cite[pt]?|citealp|includegraphics|path|url)(\[[^\]]*\])*\{[^}]*\}", lambda m: "\\" + m.group(1) + "{}", t)
    t = re.sub(r"\s+", " ", t)
    parts = re.split(r"(?<=[.?!])\s+(?=[A-Z\\($])|\\\\|\\midrule|\\toprule|\\bottomrule|\\item", t)
    return [p.strip() for p in parts if p and re.search(r"\d", p)]


def table_info(seg):
    """Column to family map of a tabular segment, from its first row naming two or
    more families."""
    body = re.sub(r"\\begin\{tabular\}\{[^}]*\}", "", seg).replace("\\end{tabular}", "")
    for row in re.split(r"\\\\", body):
        cells = [c.strip() for c in re.sub(r"\\(midrule|toprule|bottomrule)", "", row).split("&")]
        hits = {}
        for i, c in enumerate(cells):
            m = re.match(r"(Alu|L1|SVA)\b", c)
            if m:
                hits[i] = m.group(1)
        if len(hits) >= 2:
            return hits
    return {}


def sections_and_sentences(path, label):
    """List of dicts: label, sec, top, sent and, for table rows, the family of
    each column (famcols) and of the row (rowfam)."""
    s = open(path).read()
    s = s.split("\\begin{document}", 1)[1].split("\\bibliographystyle", 1)[0]
    out = []
    sec = "front"
    top = "front"
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", s, re.S)
    if not abstract:  # journal template: \abstract{...} on one line
        abstract = re.search(r"\\abstract\{(.*)\}\n", s)
    chunks = re.split(r"(\\(?:sub)?section\*?\{[^}]*(?:\{[^}]*\}[^}]*)*\})", s)
    for ch in chunks:
        m = re.match(r"\\(sub)?section\*?\{(.*)\}$", ch, re.S)
        if m:
            sec = m.group(2)
            if not m.group(1):
                top = sec
            continue
        if abstract and abstract.group(1) in ch:
            pre, post = ch.split(abstract.group(1), 1)
            out += [dict(sec="Abstract", top="Abstract", sent=x) for x in split_sentences(abstract.group(1))]
            ch = post
        for seg in re.split(r"(\\begin\{tabular\}.*?\\end\{tabular\})", ch, flags=re.S):
            if seg.startswith("\\begin{tabular}"):
                famcols = table_info(seg)
                body = re.sub(r"\\begin\{tabular\}\{[^}]*\}", "", seg).replace("\\end{tabular}", "")
                rowfam = None
                for row in re.split(r"\\\\", body):
                    first = re.sub(r"\\(midrule|toprule|bottomrule|quad)", "", row).split("&")[0].strip()
                    mm = re.match(r"(Alu|L1|SVA)\b", first)
                    if mm:
                        rowfam = mm.group(1)
                    elif first and not first.startswith("validation") and not first.startswith("$") and not famcols:
                        pass
                    for x in split_sentences(row):
                        out.append(dict(sec=sec, top=top, sent=x, famcols=famcols, rowfam=rowfam if not famcols else None))
            else:
                out += [dict(sec=sec, top=top, sent=x) for x in split_sentences(seg)]
    for o in out:
        o["label"] = label
        o["sectitle"] = f"{label}: {o['sec']}"
    return out


def numbers_in(sent):
    res = []
    for m in NUM.finditer(sent):
        txt = m.group(0)
        pre = sent[max(0, m.start() - 25):m.start()]
        if txt[0] in "+-" and pre and (pre[-1] in "-(" or pre.endswith("to ")) and not pre.endswith("$"):
            txt = txt[1:]  # dash of a range such as 8.68--9.21, not a sign
        notation = bool(NOTATION_CTX.search(pre))
        if re.search(r"\\(cite|ref|label|eqref)\{$", pre):
            continue
        in_math = len(re.findall(r"(?<!\\)\$", sent[:m.start()])) % 2 == 1
        if in_math and re.fullmatch(r"[-+]?\d", txt) and not sent[m.end():].startswith("\\%"):
            notation = True  # single-digit integer inside a formula
        post = sent[m.end():m.end() + 30]
        if pre.endswith("(") and post.startswith(")") and re.fullmatch(r"\d", txt):
            notation = True  # enumeration label such as (2)
        if re.match(r"(--\d+)?\s*(assembly )?carriers|\s*replicates|\s*random (training )?sets", post) or \
                re.search(r"(more than|with|at least) $", pre) and re.match(r"\s*(assembly )?carriers", post):
            notation = True  # class boundary or design constant
        hint = {"results/phase4d/proxy_bin_to_coverage.tsv"} if re.match(r"x\b", post) else None
        res.append(dict(txt=txt.lstrip("+"), notation=notation, hint=hint, start=m.start(), end=m.end()))
    return res


def family_of(o, n, sent):
    """Family (Alu, L1, SVA) a number refers to, or None."""
    if o.get("famcols"):
        col = sent[:n["start"]].count("&")
        return o["famcols"].get(col)
    if o.get("rowfam"):
        return o["rowfam"]
    toks = [(m.start(), m.group(1)) for m in FAM_RX.finditer(sent)]
    if len({t for _, t in toks}) == 0:
        return None
    if len({t for _, t in toks}) == 1:
        return toks[0][1]
    after = [(p, t) for p, t in toks if p >= n["end"]]
    if after:
        p, t = after[0]
        gap = sent[n["end"]:p]
        gap = re.sub(r"[-+]?\d[\d,.]*|\\%|\$|\bCI\b|\bto\b|\band\b|\bfor\b|[()\s,;-]", "", gap)
        if gap == "":
            return t
    before = [(p, t) for p, t in toks if p < n["start"]]
    if before:
        return before[-1][1]
    return after[0][1] if after else None


# ---------------------------------------------------------------- overrides file
def load_overrides():
    out = {}
    if not os.path.exists(OVR):
        return out
    with open(OVR, newline="") as fh:
        rd = csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t")
        for r in rd:
            out[(r["label"], r["key"], r["value"], int(r["nth"]))] = r
    return out


def lookup_cell(source, where, col):
    """Cell (row number, value, rowkey) of a TSV source; where is R<n> or
    col=value;col=value and must select one row."""
    rows = tsv_rows(source)
    head = rows[0]
    body = rows[1:]
    if re.fullmatch(r"R\d+", where):
        ri = int(where[1:]) - 1
    else:
        conds = [c.split("=", 1) for c in where.split(";")]
        hit = [i for i, r in enumerate(body) if all(c in head and head.index(c) < len(r) and r[head.index(c)] == v for c, v in conds)]
        if len(hit) != 1:
            raise ValueError(f"{source}: {where} selects {len(hit)} rows")
        ri = hit[0]
    v = num_value(body[ri][head.index(col)])
    keyparts = [c for c in body[ri] if num_value(c) is None and c and len(c) < 60]
    return ri + 1, v, " ".join(keyparts[:5])


def verify(printed, source, where, col, relation):
    """Re-read the cell; True if it rounds to the printed value with the same sign."""
    ri, v, _ = lookup_cell(source, where, col)
    return check(printed, v, relation)


# ---------------------------------------------------------------- main
def in_scope(o):
    return o["label"] == "main" and (o["top"] in ("Abstract", "Results"))


def source_kind(f):
    if f.startswith("notation") or f.startswith("data path"):
        return "notation"
    if f == "UNMATCHED":
        return "unmatched"
    if f.endswith(".tsv") or f.endswith(".tsv.gz"):
        return "tsv"
    if f.endswith("README.md"):
        return "readme"
    if f.startswith("notes/"):
        return "notes"
    if f.startswith("theory/"):
        return "theory"
    return "other"


def main():
    propose = None
    if "--propose" in sys.argv:
        propose = sys.argv[sys.argv.index("--propose") + 1]
    old = {}
    try:
        import subprocess
        txt = subprocess.run(["git", "-C", ROOT, "show", "HEAD:paper/number_sources.tsv"], capture_output=True, text=True, check=True).stdout
    except Exception:
        txt = open(OLD).read()
    with io.StringIO(txt) as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        for r in rd:
            old.setdefault(r["value_as_printed"], []).append(r)
    idx = build_index()
    ovr = load_overrides()
    used_ovr = set()
    rows = []
    prop = []
    errors = []
    disagree = []
    dis_keys = set()
    stats = {"checked": 0, "auto_unchecked": 0}
    seen = {}
    for path, label in ((os.path.join(PAPER, "main.tex"), "main"), (os.path.join(PAPER, "supplement.tex"), "supplement")):
        for o in sections_and_sentences(path, label):
            sec, sent = o["sectitle"], o["sent"]
            nums = numbers_in(sent)
            if "Data availability" in sec or "s3://" in sent:
                for n in nums:
                    n["notation"] = True
            if not nums:
                continue
            scope = in_scope(o)
            vals = [num_value(n["txt"].lstrip("-")) for n in nums]
            ctx = re.sub(r"\s+", " ", sent)[:150]
            key80 = norm_ctx(sent, 80)
            for n, v in zip(nums, vals):
                txt, notation, nhint = n["txt"], n["notation"], n["hint"]
                if v is None:
                    continue
                kk = (label, key80, txt)
                seen[kk] = seen.get(kk, 0) + 1
                nth = seen[kk]
                src = None
                mtype = "auto_unchecked"
                cell = ""
                relation = "same"
                okey = (label, key80, txt, nth)
                if okey in ovr:
                    r = ovr[okey]
                    used_ovr.add(okey)
                    relation = r["relation"] or "same"
                    if r["where"]:
                        try:
                            ri, cv, rk = lookup_cell(r["source"], r["where"], r["col"])
                            ok = check(txt, cv, relation)
                        except Exception as e:
                            ok, ri, cv, rk = False, 0, None, str(e)
                        if not ok:
                            msg = f"{sec} | {txt} | {r['source']} {r['where']} {r['col']} = {cv}"
                            if r["note"].startswith("DISAGREES"):
                                disagree.append(msg + " | " + r["note"])
                                dis_keys.add(okey)
                            else:
                                errors.append("override fails: " + msg)
                        src = (r["source"], f"row {rk} | col {r['col']} ({cv:.6g})" if cv is not None else "")
                        cell = f"R{ri}:{r['col']}"
                    else:
                        src = (r["source"], r["note"])
                    mtype = "auto_unchecked" if okey in dis_keys else "checked"
                if src is None and not scope:
                    for sub, val, f, cr in OVERRIDES:
                        if sub in sent and val.replace(",", "") == txt.lstrip("-").replace(",", "").replace("{,}", ""):
                            src = (f, cr); mtype = "checked"; break
                if src is None and not scope:
                    key50 = norm_ctx(ctx)
                    for r in old.get(txt.lstrip("-"), []) + (old.get(txt, []) if txt.startswith("-") else []):
                        f = r["source_file"]
                        if norm_ctx(r["context"]) == key50 and f not in SUPERSEDED and f != "UNMATCHED" and \
                                (f.startswith("notation") or f.startswith("data path") or
                                 os.path.exists(os.path.join(ROOT, f.split(" ")[0]))):
                            src = (f, r["column_row"])
                            break
                fam = family_of(o, n, sent)
                if src is None and notation:
                    src = (NOTATION, "index, horizon, label or design constant in the text")
                if src is None:
                    cells = [c for c in idx.get(round(v, dec(txt)), []) if matches(txt, c[3])]
                    if len(cells) > 3000:
                        of = {REPLACED_BY.get(r["source_file"], r["source_file"]) for r in old.get(txt, [])}
                        hf = nhint or hint_files(sent)
                        cells = [c for c in cells if c[0] in of or c[0] in hf] or cells[:3000]
                    if cells:
                        hinted = nhint or hint_files(sent)
                        grp = sent
                        if o.get("famcols") or o.get("rowfam"):
                            cs = sent.split("&")
                            grp = cs[min(sent[:n["start"]].count("&"), len(cs) - 1)]
                        gnums = [(m["txt"], num_value(m["txt"].lstrip("-"))) for m in numbers_in(grp)]
                        others = [x for t, x in gnums if x is not None and x != v]
                        others_t = [t for t, x in gnums if x is not None and x != v]
                        oldfiles = {REPLACED_BY.get(r["source_file"], r["source_file"]) for r in old.get(txt, []) + old.get(txt.lstrip("-"), [])}

                        def famscore(c):
                            if fam is None:
                                return 1
                            if fam in c[6]:
                                return 2
                            return 1 if not c[6] else 0

                        def score(c):
                            co = sum(any(abs(o_ - abs(y)) < 0.006 * max(1, abs(o_)) or abs(o_ - abs(y) * 100) < 0.006 * max(1, abs(o_)) for y in c[4]) for o_ in others)
                            fco = sum(round(o_, dec(o_t)) in FILEVALS.get(c[0], ()) for o_, o_t in zip(others, others_t))
                            return (bool(nhint) and c[0] in nhint, c[0] in hinted, famscore(c), c[0] not in SUPERSEDED, co, fco, c[0] in oldfiles, "_main" in c[0] or "v3" in c[0], -c[5])
                        best = max(cells, key=score)
                        sc = score(best)
                        small = ("." not in txt and v < 30) or (len(txt.replace(".", "").replace(",", "").lstrip("0-")) <= 2 and sc[4] == 0)
                        if not small or sc[1] or sc[4] >= 1 or sc[6]:
                            src = (best[0], f"row {best[1]} | col {best[2]} ({best[3]:.6g})")
                            cell = f"R{best[5] + 1}:{best[2]}"
                            if propose and scope:
                                prop.append((o, n, key80, nth, best, fam))
                if src is None and not scope:
                    cand = [r for r in old.get(txt, []) + old.get(txt.lstrip("-"), [])]
                    cand_same = [r for r in cand if r["context"][:60] == ctx[:60]] or cand
                    if cand_same:
                        r = cand_same[0]
                        src = (r["source_file"], r["column_row"])
                if src is None:
                    if "." not in txt and v <= 20:
                        src = (NOTATION, "index, count of items or design constant defined in the text")
                    else:
                        src = ("UNMATCHED", "")
                if propose and scope and mtype != "checked":
                    if not cell:
                        prop.append((o, n, key80, nth, None, src))
                rows.append([sec, txt, src[0], src[1], ctx, mtype, cell, relation, scope])
    for k in ovr:
        if k not in used_ovr:
            errors.append(f"unused override: {k}")
    # downgrade inline overrides that point to a TSV but carry no verifiable cell
    final = []
    kinds = {}
    for sec, txt, f, cr, ctx, mtype, cell, relation, scope in rows:
        if mtype == "checked" and source_kind(f) == "tsv" and not cell:
            mtype = "auto_unchecked"
        final.append([sec, txt, f, cr, ctx, mtype, cell, relation])
        stats[mtype] += 1
        kinds[(scope, mtype, source_kind(f))] = kinds.get((scope, mtype, source_kind(f)), 0) + 1
        if scope and mtype != "checked" and not any(txt == d.split(" | ")[1] and sec == d.split(" | ")[0] for d in disagree):
            errors.append(f"in scope, not checked: {sec} | {txt} | {f} | {cr}")
    if propose:
        with open(propose, "w") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n")
            for o, n, key80, nth, best, extra in prop:
                s = o["sent"]
                loc = s[max(0, n["start"] - 45):n["start"]] + "<<" + n["txt"] + ">>" + s[n["end"]:n["end"] + 20]
                if best is not None:
                    w.writerow([o["label"], key80, n["txt"], nth, best[0], f"R{best[5] + 1}", best[2], "same", extra or "", f"{best[3]:.6g}", best[1], loc])
                else:
                    w.writerow([o["label"], key80, n["txt"], nth, extra[0], "", "", "same", "", "", extra[1], loc])
    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["section", "value_as_printed", "source_file", "column_row", "context", "match_type", "cell", "relation"])
        w.writerows(final)
    print(len(final), stats, file=sys.stderr)
    for d in disagree:
        print("DISAGREES (printed value differs from its source cell):", d, file=sys.stderr)
    for sc_, lab in ((False, "all rows"), (True, "abstract+tables+Results")):
        part = {}
        for (a_, m_, k_), c_ in kinds.items():
            if sc_ and not a_:
                continue
            part[(m_, k_)] = part.get((m_, k_), 0) + c_
        print(lab, sorted(part.items()), file=sys.stderr)
    for e in errors:
        print(e, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
