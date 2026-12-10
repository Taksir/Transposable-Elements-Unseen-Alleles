#!/usr/bin/env python3
"""Phase 4c summary plot: A / B / C1 / C2 shares of HPRC-assembly MEI insertions by family and HPRC allele-count class (plateau-depth samples, primary matching)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4c_lib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = pd.read_csv(os.path.join(OUT4C, "three_way_pooled.tsv"), sep="\t", keep_default_na=False, na_values=[""])
q = P[(P.config == "W200_R0.7") & (P["filter"] == "all") & (P.depth_group == "plateau_ge10") & (P.stratum == "familyxac_class")]
fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
cols = {"A": "#2a6f97", "B": "#e9c46a", "C1": "#e76f51", "C2": "#9b2226"}
for a, fam in zip(ax, FAMILIES):
    d = q[q.family == fam].set_index("ac_class").loc[["1", "2-5", "6-20", ">20"]]
    N = d.N.values; x = np.arange(4); bot = np.zeros(4)
    for lab, v in [("A", d.nA / d.N), ("B", (d.nB_missing + d.nB_ref) / d.N), ("C1", d.nC1 / d.N), ("C2", d.nC2 / d.N)]:
        a.bar(x, v, bottom=bot, color=cols[lab], label=lab, width=0.7); bot += v.values
    a.errorbar(x, 1 - d.C_share, yerr=[d.C_share_hi - d.C_share, d.C_share - d.C_share_lo], fmt="none", color="k", lw=1, capsize=2)
    a.set_xticks(x); a.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(d.index, N)], fontsize=8); a.set_title(fam); a.set_xlabel("HPRC haplotype count (of 462)")
ax[0].set_ylabel("share of assembly MEI insertions"); ax[0].set_ylim(0, 1)
ax[-1].legend(title="Vienna", loc="lower right", fontsize=8)
fig.suptitle("38 HPRC-shared samples at plateau depth (proxy >= 10), W200 R0.7; bars: 95% sample-bootstrap interval of A+B", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT4C, "phase4c_summary.png"), dpi=150)
