#!/usr/bin/env python3
"""Phase 4b summary plot: results/phase4b/phase4b_summary.png (reads the phase-4b TSVs and the cached support cells / GQ matrix)."""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase4b_lib import *
COL = {"Alu": "#1b6ca8", "L1": "#d98a00", "SVA": "#3a9d5d"}
fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
# a transmission
T = pd.read_csv(os.path.join(OUT4B, "transmission_pooled.tsv"), sep="\t")
a = ax[0, 0]; x = 0; ticks = []
for fam in FAMILIES:
    for lab, cls, org, hatch in (("ont_only parent-private", "parent_private", "ont_only", None), ("panel_seeded parent-private", "parent_private", "panel_seeded", "//"),
                                 ("common sites (benchmark)", "benchmark_common_k908>=20_other_parent_noncarrier", "panel_seeded", "..")):
        r = T[(T.site_class == cls) & (T.parent_genotype == "het") & (T.family == fam) & (T.origin == org)].iloc[0]
        a.bar(x, r.transmission_rate, color=COL[fam], hatch=hatch, alpha=0.9 if hatch is None else 0.5, edgecolor="k", linewidth=0.5)
        a.errorbar(x, r.transmission_rate, yerr=[[r.transmission_rate - r.ci_lo], [r.ci_hi - r.transmission_rate]], color="k", capsize=3)
        a.text(x, 0.02, f"n={int(r.n_denominator)}", ha="center", fontsize=7, rotation=90, color="k")
        x += 1
    ticks.append(x - 2); x += 0.6
a.axhline(0.5, color="gray", ls=":"); a.set_xticks(ticks); a.set_xticklabels(FAMILIES); a.set_ylim(0, 1.05)
a.set_ylabel("share carried by child (het parent)"); a.set_title("a  Transmission, parent-private sites\n(bars: ont_only | panel_seeded | common benchmark)", fontsize=10)
# b HPRC precision
H = pd.read_csv(os.path.join(OUT4B, "hprc_precision_pooled.tsv"), sep="\t")
a = ax[0, 1]
for i, fam in enumerate(FAMILIES):
    for org, mk, off in (("ont_only", "o", -0.12), ("all", "s", 0.12)):
        r = H[(H.kdef == 908) & (H.cell_type == "carrier") & (H.vienna_genotype == "any") & (H.config == "W200_R0.7") & (H.family == fam) & (H.origin == org)].set_index("k_class").reindex(["k1", "k2", "k3-5", "k>5"])
        xx = np.arange(4) + off + (i - 1) * 0.0
        a.errorbar(xx + (i - 1) * 0.06, r.share, yerr=[r.share - r.wilson_lo, r.wilson_hi - r.share], fmt=mk, color=COL[fam], mfc=COL[fam] if org == "ont_only" else "white", capsize=2, label=f"{fam} {org}")
a.set_xticks(range(4)); a.set_xticklabels(["k=1", "k=2", "k=3-5", "k>5"]); a.set_ylim(0.6, 1.01); a.legend(fontsize=7, ncol=2, loc="lower left")
a.set_ylabel("carrier sites matched in own HPRC assembly"); a.set_title("b  HPRC precision, 41 non-panel samples (908 def.)", fontsize=10)
# c Delly RV
c = pd.read_csv(os.path.join(W4B, "support_cells.tsv.gz"), sep="\t", keep_default_na=False, na_values=[""])
a = ax[0, 2]; bins = np.arange(0, 31)
for lab, m, ls in (("Alu singleton (k908=1)", (c.family == "Alu") & (c.k908 == 1) & c.in908, "-"), ("Alu common (k908>=20)", (c.family == "Alu") & (c.k908 >= 20) & c.in908, "--")):
    v = c[m & c.delly_RV.notna()].delly_RV.clip(upper=30)
    a.hist(v, bins=bins, density=True, histtype="step", ls=ls, lw=2, color=COL["Alu"] if ls == "-" else "#555", label=lab)
a.set_xlabel("DELLY RV (junction reads) in carrier, clipped at 30"); a.set_ylabel("density"); a.legend(fontsize=8); a.set_title("c  DELLY variant-read support of carriers", fontsize=10)
# d GQ
GQ = np.load(os.path.join(W4B, "gq967.npy")); sites, s967, in908, G = load_all(); aut = sites.autosome.values == 1
a = ax[1, 0]
for fam in FAMILIES:
    for lab, cm, ls in (("singleton", sites.k908.values == 1, "-"), ("common", sites.k908.values >= 20, "--")):
        m = aut & cm & (sites.family.values == fam); mm = (G[m] >= 1) & in908[None, :]; g = np.sort(GQ[m][mm].astype(float)); g = g[g >= 0]
        a.plot(np.clip(g, 0, 1500), np.arange(1, len(g) + 1) / len(g), color=COL[fam], ls=ls, label=f"{fam} {lab}")
a.set_xlabel("GQ of carrier genotype (clipped 1500)"); a.set_ylabel("ECDF"); a.legend(fontsize=7); a.set_title("d  Genotype quality, singleton vs common carriers", fontsize=10)
# e Sniffles record share
S = pd.read_csv(os.path.join(OUT4B, "support_summary.tsv"), sep="\t"); a = ax[1, 1]
w = 0.27
for i, (g, lab) in enumerate((("k1_908", "k=1"), ("k3-5_908", "k=3-5"), ("common_k908>=20", "common"))):
    r = S[(S.group == g) & (S.origin == "ont_only") & S.family.isin(FAMILIES)].set_index("family").reindex(FAMILIES)
    a.bar(np.arange(3) + (i - 1) * w, r.snu_has_matched_record, w, color=["#9bc2e0", "#6aa3cc", "#1b6ca8"][i], label=lab)
a.set_xticks(range(3)); a.set_xticklabels(FAMILIES); a.set_ylabel("ont_only sites with a Sniffles record (W200_R0.7)"); a.legend(fontsize=8); a.set_title("e  Sniffles (1,027 merge) record present", fontsize=10)
# f depth
B = pd.read_csv(os.path.join(OUT4B, "depth_singleton_binned_means.tsv"), sep="\t"); a = ax[1, 2]
for fam in FAMILIES:
    r = B[(B.family == fam) & (B.origin == "all") & (B.group == "ALL")]
    a.plot(range(len(r)), r.mean_singletons, "o-", color=COL[fam], label=fam)
a.set_xticks(range(6)); a.set_xticklabels(["1-5", "6-9", "10-14", "15-19", "20-29", "30+"]); a.set_xlabel("depth proxy bin (median DR+DV)"); a.set_ylabel("mean singletons per sample (k908=1)"); a.legend(fontsize=8)
a.set_title("f  Singleton counts per sample vs depth", fontsize=10)
for x_ in ax.ravel(): x_.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(OUT4B, "phase4b_summary.png"), dpi=130)
