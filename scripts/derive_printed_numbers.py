"""Derived numbers printed in the manuscript that no result table holds directly.

Each value is computed from result tables and written, with its formula, to
results/derived/derived_numbers.tsv. paper/number_sources.tsv points to these rows.
Run with: python3 -I scripts/derive_printed_numbers.py
"""
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def read(rel):
    with open(os.path.join(RES, rel), newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def one(rows, **kw):
    hit = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    assert len(hit) == 1, (kw, len(hit))
    return hit[0]


out = []


def add(key, value, formula, inputs):
    out.append((key, repr(float(value)), formula, inputs))


# Plateau cut: coverage that a median support of 15 corresponds to.
reg = one(read("phase4d/proxy_to_coverage_regression.tsv"), model="coverage = a + b * proxy")
a, b = float(reg["a"]), float(reg["b"])
add("plateau_cut_coverage_x", a + b * 15, "a + b * 15 (median support 15)", "phase4d/proxy_to_coverage_regression.tsv")

add("plateau_support10_cut_coverage_x", a + b * 10, "a + b * 10 (median support 10)", "phase4d/proxy_to_coverage_regression.tsv")

# Ratio of the cohort-mix to the plateau value of Y1.
tot = read("phase5/loo_yield_overall_jackknife.tsv")
binned = read("phase5/loo_yield_by_depth_bin_jackknife.tsv")
for fam in ("Alu", "L1", "SVA"):
    mix = float(one(tot, family=fam, origin="all")["yield_mean"]) if "origin" in tot[0] else None
    pl = float(one(binned, family=fam, origin="all", depth_bin="plateau>=15")["yield_mean"])
    add(f"y1_cohort_mix_over_plateau_{fam}", mix / pl, "Y1 cohort mix / Y1 plateau", "phase5/loo_yield_overall_jackknife.tsv; phase5/loo_yield_by_depth_bin_jackknife.tsv")

# Share of the summed greedy gain that comes from Alu.
alloc = read("phase6/allocation_main.tsv")
for m in ("100", "500", "1000"):
    alu = float(one(alloc, family="Alu", budget=m)["greedy_total_new_loci"])
    allf = float(one(alloc, family="Alu+L1+SVA", budget=m)["greedy_total_new_loci"])
    add(f"alu_share_of_summed_greedy_pct_budget{m}", 100 * alu / allf, "100 * Alu greedy total / summed greedy total", "phase6/allocation_main.tsv")

# Range of slope under-prediction over the SGT-b and Zou slope tests.
sl = read("phase5/slope_validation_summary.tsv")
errs = [abs(float(r["rel_err_mean"])) * 100 for r in sl if r["estimator"].startswith("sgt_b") or r["estimator"] == "zou"]
add("slope_underprediction_min_pct", min(errs), "min |rel_err_mean| over SGT-b and Zou slope tests", "phase5/slope_validation_summary.tsv")
add("slope_underprediction_max_pct", max(errs), "max |rel_err_mean| over SGT-b and Zou slope tests", "phase5/slope_validation_summary.tsv")

# Largest error of the mean on the 606 to 908 splits, classes k=1, k=2-5 and all new, SVA k=2-5 excluded.
nl = read("phase5/new_loci_by_frequency_class_main.tsv")
vals = [abs(float(r["validation_error_of_means_pct"])) for r in nl
        if r["validation_design"] == "606to908" and r["frequency_class"] in ("k=1", "k=2-5", "all new")
        and not (r["family"] == "SVA" and r["frequency_class"] == "k=2-5")]
add("max_abs_error_of_means_606to908_excl_sva_k2_5_pct", max(vals), "max |validation_error_of_means_pct|, SVA k=2-5 excluded", "phase5/new_loci_by_frequency_class_main.tsv")

# Trio children that are among the 908: singleton loci carried by a parent.
cp = read("phase4b/child_private_in_parent.tsv")
sel = [r for r in cp if r["family"] == "all" and r["origin"] == "all"]
assert len(sel) == 2
add("trio_children_in_908_private_loci", sum(float(r["n_child_private_in_908"]) for r in sel), "sum over the two children of n_child_private_in_908", "phase4b/child_private_in_parent.tsv")
add("trio_children_in_908_private_loci_in_parent", sum(float(r["n_in_either_parent"]) for r in sel), "sum over the two children of n_in_either_parent", "phase4b/child_private_in_parent.tsv")

# Largest absolute error of the mean over the forward splits (GT and SGT-b).
vs = read("phase5/validation_split_summary.tsv")
fe = [abs(float(r["rel_err_mean"])) * 100 for r in vs if r["estimator"] in ("gt", "sgt_b") and r["rel_err_mean"] not in ("", "NA")]
add("forward_split_max_abs_mean_error_pct", max(fe), "max |rel_err_mean| over GT and SGT-b rows", "phase5/validation_split_summary.tsv")

# Bias of the naive prediction, R(r,t,sigma)-1 in percent, from the closed form of the
# power-law proposition: R = (b_N^s - a_N^s) / (b_T^s - a_T^s), with a_N = 1 + t(1-r),
# b_N = 1 + t, a_T = r, b_T = r(1+t). Checked against the 0.3, 0.90 row of the table.
def naive_bias_pct(sigma, r, t):
    n = (1 + t) ** sigma - (1 + t * (1 - r)) ** sigma
    d = (r * (1 + t)) ** sigma - r ** sigma
    return 100 * (n / d - 1)


assert [round(naive_bias_pct(0.3, 0.9, t), 1) for t in (0.122, 1, 3, 8.08)] == [-7.5, -9.7, -13.2, -18.2]
for t in (0.122, 1, 3, 8.08):
    add(f"naive_bias_pct_sigma0.5_r0.90_t{t}", naive_bias_pct(0.5, 0.9, t), "100 * (R(r,t,sigma) - 1), power-law closed form", "closed form in the supplement")

dst = os.path.join(RES, "derived", "derived_numbers.tsv")
os.makedirs(os.path.dirname(dst), exist_ok=True)
with open(dst, "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t", lineterminator="\n")
    w.writerow(["key", "value", "formula", "inputs"])
    w.writerows(out)
print(len(out), "derived numbers written to", dst)
