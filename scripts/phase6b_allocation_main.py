"""Reviewer item 5: allocation main table leading with Alu alone, then the summed result with the family weights named. Output results/phase6/allocation_main.tsv (from allocation.tsv, SGT-binomial)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase5_lib import *
a = pd.read_csv(os.path.join(OUT6, "allocation.tsv"), sep="\t"); a = a[a.estimator == "sgt_b"].copy()
a["order"] = a.family.map({"Alu": 0, "L1": 1, "SVA": 2, "Alu+L1+SVA": 3})
a["family_weights"] = np.where(a.family == "Alu+L1+SVA", "raw yields: each family counts in new loci, so Alu (cohort yield 8.94 vs L1 2.48, SVA 1.41 per genome) dominates the sum", "single family")
cols = ["family", "budget", "greedy_total_new_loci", "greedy_total_lo", "greedy_total_hi", "proportional_total", "gain_over_proportional_pct", "gain_over_proportional_lo", "gain_over_proportional_hi",
        "alloc_AFR", "alloc_AMR", "alloc_EAS", "alloc_EUR", "alloc_SAS", "family_weights"]
a.sort_values(["order", "budget"])[cols].round(3).to_csv(os.path.join(OUT6, "allocation_main.tsv"), sep="\t", index=False)
s = a[a.family == "Alu+L1+SVA"].set_index("budget"); al = a[a.family == "Alu"].set_index("budget")
print((al.greedy_total_new_loci / s.greedy_total_new_loci).round(3))
print(a.sort_values(["order", "budget"])[["family", "budget", "gain_over_proportional_pct", "gain_over_proportional_lo", "gain_over_proportional_hi"]].round(1).to_string())
